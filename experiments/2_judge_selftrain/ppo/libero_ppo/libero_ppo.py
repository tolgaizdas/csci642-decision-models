"""PPO on LIBERO-Object for Experiment 2's controller, rewarded by the Elephant-1 judge or the simulator.

    python libero_ppo.py --init BASE_DIR --demos demos.npz --reward judge --judge_py PY_DM --out RUN_DIR

Runs in the LIBERO environment (Python 3.10, CPU simulation). The judge runs in a separate decision-model process
(judge_server.py, GPU) because OneJev needs the other environment.

Policy: Experiment 2's controller (32 state numbers -> 3x512 MLP -> 7-d action), started from the 5-demos-per-task BC
policy. The 6 arm dimensions are sampled from a Gaussian around the network's output (learned, state-independent
std); the gripper stays the network's open/closed decision unless --grip stochastic.

Each training episode is a random task and start layout, at most 280 steps, then release + lift and one final photo,
exactly like Experiment 2's practice attempts. One reward per episode:
    priv          the simulator's success check after release + lift (Experiment 2's "success")
    priv_end      the standard LIBERO check when the policy stops
    judge         Elephant-1's P(commanded item) to "Which item is inside the basket?" (p_cor)
    judge_yes     Elephant-1's P(yes) to "Is the <item> inside the basket?" (p_yes)
    judge01       judge thresholded at 0.5
    judge_margin  judge minus the largest other option's probability, in [-1, 1]

The update follows ll_rl.py: GAE (gamma 0.99, lambda 0.95) on the terminal reward, clip 0.2, 5 epochs of 512-sample
minibatches, 2 critic warm-up iterations, plus a BC term on the demos weighted 0.5 * 0.97**iteration.
Evaluation uses LIBERO's official 50 start layouts x 10 tasks with deterministic actions, the same 500 episodes as
Experiment 2's filtered-BC results, so iteration 0 reproduces the starting policy's number.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))  # Experiment 2's libero_bc.py
sys.path.insert(0, HERE)
import libero_bc as L  # noqa: E402


def make_value(h=256):
    """The critic: state -> value."""
    import torch.nn as nn

    return nn.Sequential(nn.Linear(L.OBS_DIM, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))


# --- Episodes (run in worker processes) ---


def _episode(args):
    """One episode; returns its record plus the (obs, arm action, gripper) sequence used for the update."""
    import torch

    torch.set_num_threads(1)
    sd, mu, sdv, log_std, tid, seed, idx, mode, stoch_grip, img_dir = args

    pi = L.make_policy()
    pi.load_state_dict(sd)
    pi.eval()
    env, task = L.make_env(tid)
    target = L.task_target(task)
    env.seed(seed)
    env.reset()
    if mode == "eval":
        env.set_init_state(L._suite().get_task_init_states(tid)[idx])
    rng = np.random.default_rng(seed)
    std = np.exp(log_std)
    for _ in range(5):
        env.step(L.OPEN)  # settle, as in LIBERO's evaluation

    O, U, G = [], [], []
    for _ in range(L.MAX_STEPS):
        x = ((L.obs_vec(env, target) - mu) / sdv).astype(np.float32)
        with torch.no_grad():
            p = pi(torch.from_numpy(x)[None])[0].numpy()
        if mode == "train":
            u = p[:6] + std * rng.standard_normal(6)
            g = bool(rng.random() < 1.0 / (1.0 + np.exp(-p[6]))) if stoch_grip else bool(p[6] > 0)
        else:  # deterministic: identical to libero_bc.load_policy with no noise
            u, g = p[:6], bool(p[6] > 0)

        O.append(x)
        U.append(u.astype(np.float32))
        G.append(float(g))
        _, _, done, _ = env.step(np.concatenate([np.clip(u, -1, 1), [1.0 if g else -1.0]]))
        if done:
            break
    succ_end = bool(env.env._check_success())

    # Release and lift the open hand so the photo shows the outcome.
    for _ in range(5):
        env.step(L.OPEN)
    for _ in range(15):
        env.step(L.LIFT)

    oc = L.outcomes(env)
    rec = dict(
        task=tid,
        idx=idx,
        seed=seed,
        target=target,
        success=bool(env.env._check_success()),
        success_at_end=succ_end,
        steps=len(O),
        scene=sorted(oc.keys()),
    )

    if img_dir:
        from PIL import Image

        rec["image"] = os.path.join(img_dir, f"{tid}_{seed}_{idx}.png")
        Image.fromarray(L.render(env)).save(rec["image"])
    env.close()
    rec.update(obs=np.array(O, np.float32), u=np.array(U, np.float32), g=np.array(G, np.float32))
    return rec


# --- Judge process ---


class JudgeClient:
    """Starts judge_server.py and talks to it over a pipe (see that file for the protocol)."""

    def __init__(self, python, model, onejev, log):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = onejev
        self.log = log
        self.p = subprocess.Popen(
            [python, os.path.join(HERE, "judge_server.py"), "--model", model],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=open(log, "w"),
            text=True,
            env=env,
        )
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"judge process exited during start-up; see {log}")
        print("judge ready:", line.strip(), flush=True)

    def score(self, items):
        self.p.stdin.write(json.dumps({"items": items}) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"judge process died; see {self.log}")
        return json.loads(line)

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=120)


# --- PPO ---


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="BC policy dir (policy.pt with pi/mu/sd)")
    ap.add_argument("--demos", required=True, help="demos.npz; the BC term uses the first --k demos per task")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument(
        "--reward",
        default="priv",
        choices=["priv", "priv_end", "judge", "judge_yes", "judge01", "judge_margin", "none"],
    )
    ap.add_argument("--judge", default="baselabs/elephant-1")
    ap.add_argument("--judge_py", default=None, help="decision-model Python for judge_server.py")
    ap.add_argument("--onejev", default="", help="OneJev checkout for the judge process's PYTHONPATH")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--eps", type=int, default=128)
    ap.add_argument("--eval_per_task", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--bc_w", type=float, default=0.5)
    ap.add_argument(
        "--lr",
        type=float,
        default=3e-6,
        help="actor lr; 1e-4 (ll_rl.py) moves this 3x512 controller ~90x past target_kl in one Adam step",
    )
    ap.add_argument("--init_std", type=float, default=0.05, help="initial std of the arm-action Gaussian")
    ap.add_argument("--grip", default="det", choices=["det", "stochastic"])
    ap.add_argument(
        "--target_kl",
        type=float,
        default=0.02,
        help="stop an iteration's epochs past this approximate KL (0 = off, as ll_rl.py)",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    stoch = a.grip == "stochastic"

    # Policy (from the BC checkpoint), its action std, the critic and the demos for the BC term.
    ck = torch.load(os.path.join(a.init, "policy.pt"))
    pi = L.make_policy()
    pi.load_state_dict(ck["pi"])
    mu_t, sd_t = ck["mu"], ck["sd"]
    mu, sdv = mu_t.numpy(), sd_t.numpy()
    log_std = torch.nn.Parameter(torch.full((6,), float(np.log(a.init_std))))
    vf = make_value()
    opt_pi = torch.optim.Adam(list(pi.parameters()) + [log_std], lr=a.lr)
    opt_v = torch.optim.Adam(vf.parameters(), lr=1e-3)
    DO, DA = L.demo_set(a.demos, a.k)
    DX = torch.tensor((DO - mu) / sdv, dtype=torch.float32)
    DY = torch.tensor(DA, dtype=torch.float32)

    judge = None
    if a.reward.startswith("judge"):
        if not a.judge_py:
            raise SystemExit("--judge_py is required for judge rewards")
        judge = JudgeClient(a.judge_py, a.judge, a.onejev, os.path.join(a.out, "judge_server.log"))
    pool = get_context("spawn").Pool(a.procs)
    args = {k: v for k, v in vars(a).items()}
    args.update(eval_n=10 * a.eval_per_task, demos_from=a.demos)  # keys ppo_report.py checks
    log = dict(args=args, curve=[], judge_acc=[], train=[])

    def state():
        return {k: v.detach().clone() for k, v in pi.state_dict().items()}

    def save(name):
        ckpt = {"pi": state(), "mu": mu_t, "sd": sd_t, "log_std": log_std.detach().clone()}
        torch.save(ckpt, os.path.join(a.out, name))

    def evaluate(it):
        """Deterministic success on the 500 official episodes; logs and saves a checkpoint."""
        sd = state()
        jobs = [
            (sd, mu, sdv, log_std.detach().numpy(), t, 7 + i, i, "eval", False, None)
            for t in range(10)
            for i in range(a.eval_per_task)
        ]
        R = pool.map(_episode, jobs, chunksize=1)
        s = dict(
            it=it,
            success=float(np.mean([r["success"] for r in R])),
            success_at_end=float(np.mean([r["success_at_end"] for r in R])),
            steps=float(np.mean([r["steps"] for r in R])),
            by_task={t: float(np.mean([r["success"] for r in R if r["task"] == t])) for t in range(10)},
        )
        log["curve"].append(s)
        print("eval", {k: v for k, v in s.items() if k != "by_task"}, flush=True)
        json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
        save(f"policy_it{it}.pt")

    def logp(X, U, G):
        """Log-probability of the taken actions under the current policy."""
        p = pi(X)
        ls = log_std
        lp = (-0.5 * ((U - p[:, :6]) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1)
        if stoch:
            lp = lp + G * F.logsigmoid(p[:, 6]) + (1 - G) * F.logsigmoid(-p[:, 6])
        return lp

    t0 = time.time()
    evaluate(0)

    for it in range(1, a.iters + 1 if a.reward != "none" else 1):
        # 1. Collect a batch of training episodes (photos go to a temporary folder for the judge).
        img_dir = tempfile.mkdtemp(prefix=f"ppo_it{it}_", dir=os.environ.get("TMPDIR")) if judge else None
        sd = state()
        seeds = [1_000_000 + 100_000 * a.seed + 1000 * it + i for i in range(a.eps)]
        jobs = [
            (sd, mu, sdv, log_std.detach().numpy(), i % 10, s, i, "train", stoch, img_dir) for i, s in enumerate(seeds)
        ]
        eps = pool.map(_episode, jobs, chunksize=1)
        y = np.array([e["success"] for e in eps])

        # 2. One reward per episode, from the judge or the simulator.
        if judge:
            sc = judge.score([{"image": e["image"], "target": e["target"], "scene": e["scene"]} for e in eps])
            shutil.rmtree(img_dir, ignore_errors=True)
            if a.reward == "judge_margin":  # the judge "says success" when the commanded item is its top answer
                r = np.array(sc["p_margin"])
                pr = r > 0
            else:
                pj = np.array(sc["p_yes"] if a.reward == "judge_yes" else sc["p_cor"])
                r = (pj >= 0.5).astype(float) if a.reward == "judge01" else pj
                pr = pj >= 0.5
            log["judge_acc"].append(
                dict(
                    it=it,
                    acc=float((pr == y).mean()),
                    fp=float((pr & ~y).mean()),
                    fn=float((~pr & y).mean()),
                    pos_rate=float(y.mean()),
                )
            )
        elif a.reward == "priv_end":
            r = np.array([float(e["success_at_end"]) for e in eps])
        else:
            r = y.astype(float)

        # 3. Advantages: the reward sits on the last policy step; GAE with the critic.
        O = torch.tensor(np.concatenate([e["obs"] for e in eps]))
        U = torch.tensor(np.concatenate([e["u"] for e in eps]))
        G = torch.tensor(np.concatenate([e["g"] for e in eps]))
        with torch.no_grad():
            V = vf(O).squeeze(-1).numpy()
            LP0 = logp(O, U, G)
        adv, ret, i0 = np.zeros(len(O), np.float32), np.zeros(len(O), np.float32), 0
        for e, re in zip(eps, r):
            n = e["steps"]
            v = V[i0 : i0 + n]
            rew = np.zeros(n)
            rew[-1] = re
            g_, lam, last = 0.99, 0.95, 0.0
            for t in reversed(range(n)):
                nv = v[t + 1] if t + 1 < n else 0.0
                d = rew[t] + g_ * nv - v[t]
                last = d + g_ * lam * last
                adv[i0 + t] = last
            ret[i0 : i0 + n] = adv[i0 : i0 + n] + v
            i0 += n

        # 4. PPO update, stopping early once the policy has moved past target_kl.
        adv_t = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-8))
        ret_t = torch.tensor(ret)
        kls, clips, n_ep, stopped = [], [], 0, False
        for _ in range(5):
            if stopped:
                break
            perm = torch.randperm(len(O))
            n_ep += 1
            for j in range(0, len(O), 512):
                b = perm[j : j + 512]
                lv = ((vf(O[b]).squeeze(-1) - ret_t[b]) ** 2).mean()
                opt_v.zero_grad()
                lv.backward()
                opt_v.step()
                if it <= 2 or stopped:
                    continue  # critic warm-up / policy update stopped for this iteration
                lr_ = logp(O[b], U[b], G[b]) - LP0[b]
                ratio = lr_.exp()
                with torch.no_grad():  # approximate KL(old || new) and clip fraction, as in CleanRL
                    kls.append(float(((ratio - 1) - lr_).mean()))
                    clips.append(float(((ratio - 1).abs() > 0.2).float().mean()))
                if a.target_kl and kls[-1] > 1.5 * a.target_kl:  # moved far enough from the data-collecting policy
                    stopped = True
                    continue
                lp = -torch.min(ratio * adv_t[b], ratio.clamp(0.8, 1.2) * adv_t[b]).mean()

                # BC term on the demos, decaying over iterations.
                k = torch.randint(0, len(DX), (256,))
                pd = pi(DX[k])
                bc_grip = F.binary_cross_entropy_with_logits(pd[:, 6], (DY[k, 6] > 0).float())
                lbc = ((pd[:, :6] - DY[k, :6]) ** 2).mean() + 0.5 * bc_grip

                loss = lp + a.bc_w * (0.97**it) * lbc
                opt_pi.zero_grad()
                loss.backward()
                opt_pi.step()

        # 5. Log.
        tr = dict(
            it=it,
            success=float(y.mean()),
            success_at_end=float(np.mean([e["success_at_end"] for e in eps])),
            reward=float(np.mean(r)),
            steps=int(len(O)),
            std=float(log_std.detach().exp().mean()),
            sec=time.time() - t0,
            epochs=n_ep,
            kl=float(np.mean(kls)) if kls else 0.0,
            clipfrac=float(np.mean(clips)) if clips else 0.0,
        )
        log["train"].append(tr)

        line = (
            f"it {it} train_success {tr['success']:.3f} reward {tr['reward']:.3f} steps {tr['steps']} "
            f"std {tr['std']:.3f} epochs {n_ep} kl {tr['kl']:.4f} clip {tr['clipfrac']:.2f} {tr['sec']:.0f}s"
        )
        if judge:
            line += f" judge_acc {log['judge_acc'][-1]['acc']:.3f} fp {log['judge_acc'][-1]['fp']:.3f}"
        print(line, flush=True)

        if it % a.eval_every == 0:
            evaluate(it)

    if a.reward != "none" and a.iters % a.eval_every:
        evaluate(a.iters)
    save("policy.pt")
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
    pool.close()
    if judge:
        judge.close()


if __name__ == "__main__":
    main()
