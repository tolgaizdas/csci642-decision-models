"""Step 3-4: GRPO for MiniVLA on LIBERO-Object, rewarded by the simulator or by Elephant-1 (MiniVLA env, 2 GPUs).

    python grpo_minivla.py --repo OPENVLA_MINI_DIR --ckpt SFT_RUN/checkpoints/step-*.pt --reward judge \
        --judge-py DM_PYTHON --judge-server .../judge_server.py --onejev ONEJEV_DIR --out RUN_DIR

One iteration (v3 follows SimpleVLA-RL's recipe where it applies: large batch, dynamic sampling, clip-higher, no KL):
  1. In waves of --parallel groups: pick a task; each group of the wave gets its own fresh random start layout
     (env.reset(), never one of LIBERO's 50 fixed evaluation layouts) and runs --G attempts from it in lockstep. The
     policy samples the 7 action tokens of all the wave's attempts in one batched call (temperature --temperature,
     restricted to the 256 action tokens). Episodes stop at success or at 280 steps, like the evaluation. Waves
     continue until --groups groups have a score spread >= --min-spread (others are replaced), at most --max-waves.
  2. Score every attempt (--reward):
       sim       1 if LIBERO's success check fired, else 0
       judge     Elephant-1's p_cor on the attempt's final 448 px front-camera photo: "Which item is inside the
                 basket?", probability of the commanded item (Experiment 2's question, photo and judge server)
       shuffled  the judge's scores shuffled within the group (control: same reward distribution, no signal)
     The simulator's success is always recorded, but only `sim` trains on it.
  3. Advantage of an attempt = its score - the group's mean score (no division by the group's spread).
  4. Update on every step of the kept attempts (subsampled to --max-samples): clipped policy-gradient loss on the
     log-probabilities of the 7 action tokens (renormalized over the action tokens, as sampled), clip range
     [1 - --clip-low, 1 + --clip-high], mean over the 7 tokens, then each step weighted by 1 / its attempt's length
     so every attempt counts equally (a failure runs 280 steps, a success ~130). AdamW lr --lr, grad-norm clip 1,
     no KL term, vision encoder frozen unless --train-vision. "Old" log-probs come from a no-grad pass with the
     pre-update weights (same train mode as the update; kl0 in the log checks they match); then --updates optimizer
     steps per iteration, each accumulating gradients over --minibatch-sized chunks.
     (v1 took one optimizer step per 16-step minibatch, 128 per iteration, at lr 5e-6 with the vision encoder
     training and per-step weighting: success fell from 43% to ~23% within 10 iterations even with the sim reward.
     v2: 8 updates per iteration, lr 1e-6, 4 groups (32 attempts) per iteration, no group replacement: stable but
     flat, 43% -> 42% after 10 iterations with the sim reward.)

Every --eval-every iterations a checkpoint is saved and evaluated greedily (eval_libero.py, --eval-layouts start
layouts per task) in the background on the judge's GPU. Writes RUN_DIR/iters.jsonl (one line per iteration),
RUN_DIR/frames/ (final photos), RUN_DIR/checkpoints/, RUN_DIR/eval/.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

SUITE, NAME, MAX_STEPS, WAIT = "libero_object", "libero_object_no_noops", 280, 10
OBJS = ["alphabet_soup", "bbq_sauce", "butter", "chocolate_pudding", "cream_cheese", "ketchup", "milk", "orange_juice",
        "salad_dressing", "tomato_sauce"]
HERE = os.path.dirname(os.path.abspath(__file__))


def task_target(lang):
    """the commanded object, as Experiment 2's libero_bc.task_target"""
    for o in sorted(OBJS, key=len, reverse=True):
        if o.replace("_", " ") in lang: return o
    raise ValueError(lang)


# ------------------------------------------------------------------------------------------- environment workers
def env_worker(conn, repo):
    sys.path.insert(0, repo)
    from PIL import Image
    from libero.libero import benchmark
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image
    suite = benchmark.get_benchmark_dict()[SUITE]()
    env, cur = None, None
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            tid, state, seed = arg
            if tid != cur:
                if env is not None: env.close()
                env, desc = get_libero_env(suite.get_task(tid), "prismatic", resolution=224); cur = tid
            if state is None:       # sample a new layout from the task's placement regions
                np.random.seed(seed); env.seed(seed); env.reset(); state = env.get_sim_state()
            env.reset()
            obs = env.set_init_state(state)
            for _ in range(WAIT): obs, _, _, _ = env.step(get_libero_dummy_action("prismatic"))
            conn.send((get_libero_image(obs, 224), state, desc))
        elif cmd == "step":
            obs, _, done, _ = env.step(arg)
            conn.send((get_libero_image(obs, 224), bool(done)))
        elif cmd == "final":        # Experiment 2's judge photo and LIBERO's own "in basket" predicate
            e = env.env
            Image.fromarray(e.sim.render(camera_name="agentview", width=448, height=448)[::-1].copy()).save(arg)
            oc = {}
            for name in e.objects_dict:
                if name.startswith("basket"): continue
                try: oc[name[:-2]] = bool(e._eval_predicate(["in", name, "basket_1_contain_region"]))
                except Exception: oc[name[:-2]] = False
            conn.send(oc)
        elif cmd == "close":
            if env is not None: env.close()
            conn.send(None); return


class Judge:
    """Experiment 2's LIBERO judge server (Elephant-1 in the decision-model environment), one JSON line per request"""

    def __init__(self, python, server, model, onejev, gpu, log):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(PYTHONPATH=onejev, CUDA_VISIBLE_DEVICES=str(gpu))
        self.log = log
        self.p = subprocess.Popen([python, server, "--model", model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(log, "w"), text=True, env=env)
        line = self.p.stdout.readline()
        if not line: raise RuntimeError(f"judge exited during start-up; see {log}")
        print("judge ready:", line.strip(), flush=True)

    def score(self, items):
        self.p.stdin.write(json.dumps({"items": items}) + "\n"); self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line: raise RuntimeError(f"judge died; see {self.log}")
        return json.loads(line)


# ------------------------------------------------------------------------------------------- policy helpers
class Policy:
    def __init__(self, a):
        import torch
        from prismatic.models.load import load_vla
        from prismatic.models.vlms.prismatic import PrismaticVLM
        self.torch, self.PrismaticVLM = torch, PrismaticVLM
        vla = load_vla(a.ckpt, hf_token=None, load_for_training=False)
        vla.requires_grad_(True)
        if a.freeze_vision: vla.vision_backbone.requires_grad_(False)
        llm = vla.llm_backbone.llm
        llm.enable_input_require_grads(); llm.gradient_checkpointing_enable()
        self.vla = vla.to("cuda:0")
        self.tok, self.at = vla.llm_backbone.tokenizer, vla.action_tokenizer
        self.tf = vla.vision_backbone.get_image_transform()
        self.n_patches = vla.vision_backbone.num_patches
        self.lo, self.hi = self.at.tokenizer_len - self.at.n_bins, self.at.tokenizer_len   # action token ids [lo, hi)
        st = vla.get_action_stats(NAME)
        self.mask = np.array(st.get("mask", np.ones_like(st["q01"], dtype=bool)))
        self.q01, self.q99 = np.array(st["q01"]), np.array(st["q99"])
        self.prompts = {}
        self.params = [p for p in vla.parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=a.lr, weight_decay=0.0)
        self.a = a

    def prompt_ids(self, desc):
        if desc not in self.prompts:
            pb = self.vla.get_prompt_builder()
            pb.add_turn(role="human", message=f"What action should the robot take to {desc.lower()}?")
            self.prompts[desc] = self.tok(pb.get_prompt(), truncation=True).input_ids
        return self.prompts[desc]

    def pixels(self, imgs):
        from PIL import Image
        pv = [self.tf(Image.fromarray(im)) for im in imgs]
        if isinstance(pv[0], dict): return {k: self.torch.stack([p[k] for p in pv]).to("cuda:0") for k in pv[0]}
        return self.torch.stack(pv).to("cuda:0")

    def sample(self, imgs, desc):
        """-> action token ids [n, 7] (sampled over the action tokens only), env actions [n, 7]"""
        torch = self.torch
        from transformers import LogitsProcessor, LogitsProcessorList
        lo, hi = self.lo, self.hi

        class OnlyActions(LogitsProcessor):
            def __call__(self, input_ids, scores):
                scores[:, :lo] = -float("inf"); scores[:, hi:] = -float("inf"); return scores

        ids = torch.tensor([self.prompt_ids(desc)] * len(imgs), device="cuda:0")
        self.vla.eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = super(self.PrismaticVLM, self.vla).generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=self.pixels(imgs), max_new_tokens=7,
                do_sample=True, temperature=self.a.temperature, top_k=0, top_p=1.0, use_cache=True,
                logits_processor=LogitsProcessorList([OnlyActions()]))
        tok = out[:, -7:].cpu().numpy()
        norm = self.at.decode_token_ids_to_actions(tok)                       # [-1, 1]
        act = np.where(self.mask, 0.5 * (norm + 1) * (self.q99 - self.q01) + self.q01, norm)
        act[:, -1] = np.where(act[:, -1] > 0.5, -1.0, 1.0)  # gripper: [0,1] -> binarized [-1,+1], then flipped (as eval)
        return tok, act

    def logprobs(self, imgs, descs, toks, grad):
        """log-probs [n, 7] of the given action tokens, renormalized over the action tokens"""
        torch = self.torch
        P = [self.prompt_ids(d) for d in descs]
        L = max(len(p) for p in P) + 7
        pad = self.tok.pad_token_id
        ids = torch.full((len(P), L), pad, dtype=torch.long)
        for i, (p, t) in enumerate(zip(P, toks)): ids[i, :len(p) + 7] = torch.tensor(list(p) + list(t))
        am = ids.ne(pad)
        for i, p in enumerate(P): am[i, :len(p) + 7] = True
        ids, am = ids.to("cuda:0"), am.to("cuda:0")
        with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.vla(input_ids=ids, attention_mask=am, pixel_values=self.pixels(imgs)).logits
            # the token at text position q is predicted at logit index n_patches + q - 1 (patches follow <BOS>)
            idx = torch.tensor([[self.n_patches + len(p) - 1 + j for j in range(7)] for p in P], device="cuda:0")
            sel = torch.gather(logits, 1, idx[..., None].expand(-1, -1, logits.shape[-1]))[..., self.lo:self.hi]
            lp = torch.log_softmax(sel.float(), dim=-1)
            return torch.gather(lp, 2, (torch.as_tensor(np.asarray(toks), device="cuda:0") - self.lo)[..., None])[..., 0]

    def save(self, path):
        sd = {k: {n: p.detach().cpu() for n, p in getattr(self.vla, k).state_dict().items()}
              for k in ("vision_backbone", "projector", "llm_backbone")}
        self.torch.save({"model": sd}, path)


# ------------------------------------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True, help="warm-started MiniVLA (sft run)/checkpoints/step-*.pt")
    ap.add_argument("--reward", choices=["sim", "judge", "shuffled"], required=True)
    ap.add_argument("--judge-py"); ap.add_argument("--judge-server"); ap.add_argument("--onejev")
    ap.add_argument("--judge-model", default="baselabs/elephant-1")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--groups", type=int, default=16, help="groups with a score spread used per iteration")
    ap.add_argument("--parallel", type=int, default=4, help="groups rolled out at once (G x this env workers)")
    ap.add_argument("--max-waves", type=int, default=8, help="cap on waves per iteration (dynamic sampling)")
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--clip-low", type=float, default=0.2)
    ap.add_argument("--clip-high", type=float, default=0.28)
    ap.add_argument("--minibatch", type=int, default=16, help="forward/backward chunk (gradients accumulate)")
    ap.add_argument("--updates", type=int, default=4, help="optimizer steps per iteration")
    ap.add_argument("--max-samples", type=int, default=8192, help="steps used per update (uniform subsample)")
    ap.add_argument("--min-spread", type=float, default=0.05,
                    help="replace groups whose max-min score is below this (all-fail/all-success groups)")
    ap.add_argument("--train-vision", dest="freeze_vision", action="store_false",
                    help="also update the vision encoder (frozen by default)")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-layouts", type=int, default=10)
    ap.add_argument("--eval-workers", type=int, default=4)
    ap.add_argument("--keep-ckpts", type=int, default=2, help="newest checkpoints kept on disk (the last is always kept)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    import multiprocessing as mp
    import torch
    from libero.libero import benchmark
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    for d in ("frames", "checkpoints", "eval"): os.makedirs(os.path.join(a.out, d), exist_ok=True)
    run_dir_ckpt = os.path.dirname(os.path.dirname(a.ckpt))
    for f in ("config.json", "dataset_statistics.json"):       # so load_vla can read our checkpoints
        if not os.path.exists(os.path.join(a.out, f)):
            import shutil; shutil.copy(os.path.join(run_dir_ckpt, f), os.path.join(a.out, f))
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    n_tasks = benchmark.get_benchmark_dict()[SUITE]().n_tasks

    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for _ in range(a.G * a.parallel):
        c1, c2 = ctx.Pipe(); p = ctx.Process(target=env_worker, args=(c2, a.repo), daemon=True); p.start()
        conns.append(c1); procs.append(p)
    judge = None
    if a.reward in ("judge", "shuffled"):
        judge = Judge(a.judge_py, a.judge_server, a.judge_model, a.onejev, 1, os.path.join(a.out, "judge.log"))
    pol = Policy(a)
    log = open(os.path.join(a.out, "iters.jsonl"), "a")
    evals, saved = [], []

    for it in range(1, a.iters + 1):
        t0 = time.time()
        samples, rows = [], []
        fdir = os.path.join(a.out, "frames", f"it{it:04d}"); os.makedirs(fdir, exist_ok=True)
        # Waves of --parallel groups. A wave's groups share one task (so the policy samples all its attempts in one
        # batched call) but each has its own fresh random layout. Waves continue until --groups groups have a score
        # spread (dynamic sampling: groups whose attempts all score about the same are replaced), at most
        # --max-waves waves per iteration.
        n_kept, wave = 0, 0
        while n_kept < a.groups and wave < a.max_waves:
            P = min(a.parallel, a.groups - n_kept)
            tid = int(rng.integers(n_tasks))
            W = [conns[p * a.G:(p + 1) * a.G] for p in range(P)]        # this wave's workers, per group
            for cs in W: cs[0].send(("reset", (tid, None, int(rng.integers(1 << 30)))))
            firsts = [cs[0].recv() for cs in W]
            desc = firsts[0][2]
            for cs, (_, state, _) in zip(W, firsts):
                for c in cs[1:]: c.send(("reset", (tid, state, 0)))
            flat = [c for cs in W for c in cs]
            imgs = [x for cs, f in zip(W, firsts) for x in [f[0]] + [c.recv()[0] for c in cs[1:]]]
            traj = [dict(imgs=[], toks=[], success=False) for _ in flat]
            active = list(range(len(flat)))
            for t in range(MAX_STEPS):
                if not active: break
                tok, act = pol.sample([imgs[i] for i in active], desc)
                for k, i in enumerate(active):
                    traj[i]["imgs"].append(imgs[i]); traj[i]["toks"].append(tok[k]); flat[i].send(("step", act[k].tolist()))
                still = []
                for i in active:
                    imgs[i], done = flat[i].recv()
                    if done: traj[i]["success"] = True
                    else: still.append(i)
                active = still
            for p in range(P):
                g = len(rows)
                tr_g = traj[p * a.G:(p + 1) * a.G]
                items = []
                for i, c in enumerate(W[p]):
                    path = os.path.join(fdir, f"g{g}_a{i}.png"); c.send(("final", path)); oc = c.recv()
                    items.append(dict(image=path, target=task_target(desc.lower()), scene=sorted(oc)))
                sim = np.array([float(tr["success"]) for tr in tr_g])
                pcor = np.array(judge.score(items)["p_cor"]) if judge else np.full(a.G, np.nan)
                score = {"sim": sim, "judge": pcor, "shuffled": rng.permutation(pcor) if judge else None}[a.reward]
                keep = bool(score.max() - score.min() >= a.min_spread) and n_kept < a.groups
                n_kept += keep
                adv = score - score.mean()
                rows.append(dict(task=tid, wave=wave, sim=sim.tolist(),
                                 p_cor=[round(float(x), 4) for x in pcor] if judge else None,
                                 keep=keep, steps=[len(tr["toks"]) for tr in tr_g]))
                if keep:
                    for i, tr in enumerate(tr_g):
                        if adv[i] == 0: continue
                        w = 1.0 / len(tr["toks"])     # every attempt carries the same total weight, however long it ran
                        samples += [(im, desc, tk, float(adv[i]), w) for im, tk in zip(tr["imgs"], tr["toks"])]
            wave += 1
        t_roll = time.time() - t0

        # ---- update
        stats = dict(loss=[], clipfrac=[], kl=[], kl0=None)
        if samples:
            if len(samples) > a.max_samples:
                samples = [samples[j] for j in rng.choice(len(samples), a.max_samples, replace=False)]
            order = rng.permutation(len(samples))
            mbs = [[samples[j] for j in order[s:s + a.minibatch]] for s in range(0, len(order), a.minibatch)]
            # Both passes run in train mode (no dropout in MiniVLA; train mode only switches on gradient
            # checkpointing), so before the first optimizer step the ratio is 1 up to bf16 noise; kl0 logs that check.
            pol.vla.train()
            with torch.no_grad():
                old = [pol.logprobs([m[0] for m in mb], [m[1] for m in mb], [m[2] for m in mb], grad=False) for mb in mbs]
            # a.updates optimizer steps per iteration; each accumulates gradients over several minibatches and
            # weights steps by w (1 / attempt length), normalized within the step.
            n_up = max(1, min(a.updates, len(mbs)))
            chunks = [list(range(len(mbs)))[k::n_up] for k in range(n_up)]
            for ci, chunk in enumerate(chunks):
                wsum = sum(m[4] for j in chunk for m in mbs[j])
                for j in chunk:
                    mb, lp_old = mbs[j], old[j]
                    adv = torch.tensor([m[3] for m in mb], device="cuda:0")[:, None]
                    w = torch.tensor([m[4] for m in mb], device="cuda:0")
                    lp = pol.logprobs([m[0] for m in mb], [m[1] for m in mb], [m[2] for m in mb], grad=True)
                    ratio = torch.exp(lp - lp_old)
                    obj = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - a.clip_low, 1 + a.clip_high) * adv)
                    loss = -(obj.mean(1) * w).sum() / wsum
                    loss.backward()
                    with torch.no_grad():
                        stats["loss"].append(loss.item() * len(chunk))
                        stats["clipfrac"].append(((ratio - 1).abs() > a.clip_low).float().mean().item())
                        stats["kl"].append((lp_old - lp).mean().item())
                        if ci == 0 and j == chunk[0]: stats["kl0"] = float((lp_old - lp).abs().mean().item())
                torch.nn.utils.clip_grad_norm_(pol.params, 1.0)
                pol.opt.step(); pol.opt.zero_grad(set_to_none=True)
        sims = np.array([s for r in rows for s in r["sim"]])
        rec = dict(iter=it, reward=a.reward, rollout_success=float(sims.mean()),
                   groups_kept=sum(r["keep"] for r in rows), groups_rolled=len(rows), waves=wave,
                   samples=len(samples), temperature=a.temperature,
                   loss=float(np.mean(stats["loss"])) if stats["loss"] else None,
                   clipfrac=float(np.mean(stats["clipfrac"])) if stats["clipfrac"] else None,
                   approx_kl=float(np.mean(stats["kl"])) if stats["kl"] else None, kl0=stats["kl0"],
                   sec_rollout=round(t_roll), sec_total=round(time.time() - t0), groups=rows)
        if judge:
            P = np.array([p for r in rows for p in r["p_cor"]])
            rec["judge_mean"] = float(P.mean())
            pos, neg = P[sims == 1], P[sims == 0]
            rec["judge_auc"] = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) \
                if len(pos) and len(neg) else None
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps({k: v for k, v in rec.items() if k != "groups"}), flush=True)

        # ---- checkpoint + background evaluation on the judge's GPU
        if it % a.eval_every == 0 or it == a.iters:
            ck = os.path.join(a.out, "checkpoints", f"step-{it:06d}-epoch-00-loss=0.0000.pt")
            pol.save(ck); saved.append(ck)
            out = os.path.join(a.out, "eval", f"it{it:04d}-L{a.eval_layouts}")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="1" if torch.cuda.device_count() > 1 else "0")
            evals.append(subprocess.Popen(
                [sys.executable, os.path.join(HERE, "eval_libero.py"), "--repo", a.repo, "--ckpt", ck, "--suite", SUITE,
                 "--unnorm-key", NAME, "--layouts", str(a.eval_layouts), "--workers", str(a.eval_workers), "--out", out],
                stdout=open(out + ".log", "w"), stderr=subprocess.STDOUT, env=env))
            for old_ck in saved[:-a.keep_ckpts]:    # evals that read an old checkpoint have finished loading it by now
                if os.path.exists(old_ck) and all(p.poll() is not None for p in evals[:-1]): os.remove(old_ck)

    for p in evals: p.wait()
    for c in conns: c.send(("close", None))
    for c in conns: c.recv()          # wait for each env worker to close before exiting (avoids BrokenPipe noise)
    print("done", flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
