"""RL fine-tuning of the learned controller (PPO actor-critic + a DAPG-style BC term on the demos), with the
episode reward coming from one of:
    priv      privileged simulator check: the object ended up in the commanded tray / on the commanded block
    judge     a decision model looks at the final camera image and answers a yes/no question
              ("Is object 3 inside tray A?"); reward = P(yes)
    judge01   same, thresholded at 0.5
    none      no RL updates (just evaluate the init)

    python ll_rl.py --init runs_ll/bc40 --reward priv --iters 40 --out runs_ll/ppo_priv
    python ll_rl.py --init runs_ll/bc40 --reward judge --judge qev:elephant-1 --out runs_ll/ppo_judge   (GPU)
RL episodes only use tray / on-block destinations, which a judge can check from the image.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from multiprocessing import get_context

import numpy as np
import torch
import torch.nn as nn

import ll
from ll_train import EVAL_SEED0, Policy, fit_bc, scene
from tasks3d import marked_image, oid_num, rid_letter

JUDGE_STATE = ("Camera image (top-down view from behind the robot; the robot's left is the image's left, the robot base is at "
               "the bottom edge). Objects carry white number labels and trays carry letter labels: <image:1>")


YESNO = [{"key": "yes", "desc": "yes"}, {"key": "no", "desc": "no"}]


def question(oid, dest):
    if dest.startswith("on:"): return f"Is object {oid_num(oid)} resting on top of object {oid_num(dest[3:])}?"
    if dest == "table": return f"Is object {oid_num(oid)} lying directly on the table, outside every tray?"
    return f"Is object {oid_num(oid)} inside tray {rid_letter(dest)}?"


def outcome_options(truth_keys):
    """mutually exclusive outcomes for the moved object: every tray, on top of every block, or on the table"""
    opts = []
    for d in truth_keys:
        if d.startswith("on:"): desc = f"on top of object {oid_num(d[3:])}"
        elif d == "table": desc = "lying directly on the table, outside every tray"
        else: desc = f"inside tray {rid_letter(d)}"
        opts.append({"key": d, "desc": desc})
    return opts


def outcome_question(oid):
    return f"Where is object {oid_num(oid)} now? Choose its location."


def rl_episode(seed, state, stochastic=True, want_img=False, slip_p=0.1):
    torch.set_num_threads(1)
    pi = Policy(); pi.load_state_dict(state); pi.eval()
    w, sim, rng = scene(seed)
    nrng = np.random.default_rng(seed + 7)
    choices = []
    for o in sorted(w.objs):
        if not w.accessible(o): continue
        ds = list(w.recs) + [f"on:{b}" for b, ob in w.objs.items() if b != o and ob.name == "block" and w.accessible(b)]
        if ds: choices.append((o, ds))
    if choices:
        oid, ds = rng.choice(choices); dest = rng.choice(ds)
    else:
        oid, dest = rng.choice([o for o in w.objs if w.accessible(o)]), "table"
    O, A = [], []

    def fn(o):
        with torch.no_grad():
            m = pi.mu(torch.as_tensor(o).float()).numpy()
        a = m + nrng.standard_normal(m.shape) * np.exp(pi.log_std.detach().numpy()) if stochastic else m
        O.append(o); A.append(a)
        return a

    ll.ready(sim, sim.obj_pos(oid)[:2])
    sk = ll.run_skill(sim, fn, "pick", oid, slip_p=slip_p, rng=nrng)
    if sk.success:
        w.sync()
        if dest.startswith("on:") and not w.accessible(dest[3:]): dest = "table"
        X, Y, z = w.place_target(dest)
        goal = np.array([X, Y, z + sim.half_h(oid) + 0.008])
        ll.run_skill(sim, fn, "place", oid, goal, rng=nrng)
    if sim.held is not None: sim.detach(); sim.held = None
    sim.d.ctrl[7] = 255
    ll.retract(sim); sim.step_for(0.3)
    w.sync()
    loc = w.objs[oid].loc
    def truth(d):
        if d.startswith("on:"):   # geometric check (sync() labels a stack inside a tray as "in the tray")
            b = d[3:]; p, q = sim.obj_pos(oid), sim.obj_pos(b); hb = sim.half_h(b)
            return bool(max(abs(p[0] - q[0]), abs(p[1] - q[1])) < hb + 0.006 and p[2] - sim.half_h(oid) > q[2] + hb * 0.6)
        return loc == d

    ok = truth(dest)
    alts = list(w.recs) + ["table"] + [f"on:{b}" for b, ob in w.objs.items() if b != oid and ob.name == "block"]
    out = dict(seed=seed, oid=oid, dest=dest, pick=sk.success, success=bool(ok), steps=len(O), q=question(oid, dest),
               truth={d: truth(d) for d in alts}, obs=np.array(O, np.float32), act=np.array(A, np.float32))
    if want_img: out["img"] = np.asarray(marked_image(w, sim))
    return out


def _w(args): return rl_episode(*args)


class Value(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(ll.OBS_DIM, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, o): return self.v(o).squeeze(-1)


def logp(pi, o, a):
    mu, ls = pi(o), pi.log_std
    return (-0.5 * ((a - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1)


class Judge:
    def __init__(self, spec):
        from PIL import Image
        self.Image = Image
        kind, name = spec.split(":", 1)
        self.rm = None
        if kind == "rm":   # ordinary-VLM reward model with a scalar head (reward_model.py); yes/no success question only
            from reward_model import RewardScorer
            self.rm = RewardScorer(name)
            return
        if kind not in ("qev", "qev_cfg"):
            raise ValueError(f"Unknown judge backend {kind!r}; use qev:, qev_cfg:, or rm:")
        import models3d
        adapter = None
        if "+" in name: name, adapter = name.split("+", 1)
        self.be = models3d.QEV(name, adapter=adapter, configured=(kind == "qev_cfg"))
        self.Image = Image

    def __call__(self, eps, mode="yesno"):
        """yesno: P(yes) to the success question. outcome: dict P(outcome) over mutually exclusive outcomes."""
        if self.rm is not None:
            if mode != "yesno": raise ValueError("an rm: judge only scores the yes/no success question")
            imgs = [self.Image.fromarray(e["img"]) if isinstance(e["img"], np.ndarray) else e["img"] for e in eps]
            return self.rm.score(imgs, [e["q"] for e in eps])
        out = []
        for e in eps:
            img = self.Image.fromarray(e["img"]) if isinstance(e["img"], np.ndarray) else e["img"]
            out.append(self.p_yes(img, e["q"]) if mode == "yesno" else self.outcome(img, e["oid"], list(e["truth"])))
        return out

    def outcome(self, img, oid, keys, reverse=False):
        opts = outcome_options(keys)
        if reverse: opts = opts[::-1]
        it = {"state": JUDGE_STATE, "image": img, "instructions": outcome_question(oid), "options": opts}
        probs = self.be.decide([it])[0][2]
        return {o["key"]: float(p) for o, p in zip(opts, probs)}

    def p_yes(self, img, q, mode="choice"):
        if self.rm is not None: return self.rm.score([img], [q])[0]
        it = {"state": JUDGE_STATE, "image": img, "instructions": q, "options": YESNO}
        if mode == "noul":
            return self.be.noul(it, q)[0]
        return float(self.be.decide([it])[0][2][0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True); ap.add_argument("--demos_from", default=None, help="dir with demos.npz for the BC term")
    ap.add_argument("--reward", default="priv", choices=["priv", "judge", "judge01", "cor", "cor_margin", "none"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--judge", default="qev:elephant-1")
    ap.add_argument("--iters", type=int, default=40); ap.add_argument("--eps", type=int, default=64)
    ap.add_argument("--eval_n", type=int, default=200); ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--procs", type=int, default=8); ap.add_argument("--bc_w", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    pool = get_context("spawn").Pool(a.procs)
    pi = Policy(); pi.load_state_dict(torch.load(os.path.join(a.init, "policy.pt"))); pi.log_std.data[:] = -1.2
    vf = Value()
    opt_pi = torch.optim.Adam(pi.parameters(), lr=a.lr)
    opt_v = torch.optim.Adam(vf.parameters(), lr=1e-3)
    demos = np.load(os.path.join(a.demos_from or a.init, "demos.npz"))
    DX, DY = torch.tensor(demos["obs"]), torch.tensor(demos["act"]).clamp(-1, 1)
    judge = Judge(a.judge) if a.reward.startswith(("judge", "cor")) else None
    ev_seeds = list(range(EVAL_SEED0, EVAL_SEED0 + a.eval_n))
    log = dict(args=vars(a), curve=[], judge_acc=[])

    def evaluate(it):
        sd = {k: v.clone() for k, v in pi.state_dict().items()}
        R = pool.map(_w, [(s, sd, False, False) for s in ev_seeds], chunksize=1)
        s = dict(it=it, success=float(np.mean([r["success"] for r in R])), pick=float(np.mean([r["pick"] for r in R])),
                 steps=float(np.mean([r["steps"] for r in R])))
        log["curve"].append(s); print("eval", s, flush=True)
        json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
        torch.save(sd, os.path.join(a.out, f"policy_it{it}.pt"))   # every evaluated checkpoint, for videos

    t0 = time.time()
    evaluate(0)
    seed = 300000 + 20000 * a.seed
    for it in range(1, a.iters + 1 if a.reward != "none" else 1):
        sd = {k: v.clone() for k, v in pi.state_dict().items()}
        eps = pool.map(_w, [(s, sd, True, judge is not None) for s in range(seed, seed + a.eps)], chunksize=1)
        seed += a.eps
        if judge is not None and a.reward.startswith("cor"):
            pd = judge(eps, mode="outcome")
            pc = [d.get(e["dest"], 0.0) for d, e in zip(pd, eps)]
            pm = [d.get(e["dest"], 0.0) - max([v for k, v in d.items() if k != e["dest"]] or [0.0]) for d, e in zip(pd, eps)]
            r = pc if a.reward == "cor" else pm
            y = np.array([e["success"] for e in eps]); pr = np.array([max(d, key=d.get) == e["dest"] for d, e in zip(pd, eps)])
            log["judge_acc"].append(dict(it=it, acc=float((pr == y).mean()), fp=float((pr & ~y).mean()), fn=float((~pr & y).mean()),
                                         pos_rate=float(y.mean())))
        elif judge is not None:
            pj = judge(eps)
            r = [p if a.reward == "judge" else float(p >= 0.5) for p in pj]
            y = np.array([e["success"] for e in eps]); pr = np.array(pj) >= 0.5
            log["judge_acc"].append(dict(it=it, acc=float((pr == y).mean()), fp=float((pr & ~y).mean()), fn=float((~pr & y).mean()),
                                         pos_rate=float(y.mean())))
        else:
            r = [float(e["success"]) for e in eps]
        # returns: terminal reward on the last step, GAE with the critic
        O = torch.tensor(np.concatenate([e["obs"] for e in eps])); A = torch.tensor(np.concatenate([e["act"] for e in eps]))
        with torch.no_grad():
            V = vf(O).numpy(); LP0 = logp(pi, O, A)
        adv, ret, i0 = np.zeros(len(O), np.float32), np.zeros(len(O), np.float32), 0
        for e, re in zip(eps, r):
            n = e["steps"]; v = V[i0:i0 + n]; rew = np.zeros(n); rew[-1] = re
            g, lam, last = 0.99, 0.95, 0.0
            for t in reversed(range(n)):
                nv = v[t + 1] if t + 1 < n else 0.0
                d = rew[t] + g * nv - v[t]; last = d + g * lam * last; adv[i0 + t] = last
            ret[i0:i0 + n] = adv[i0:i0 + n] + v; i0 += n
        adv_t = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-8)); ret_t = torch.tensor(ret)
        for ep in range(5):
            perm = torch.randperm(len(O))
            for j in range(0, len(O), 512):
                b = perm[j:j + 512]
                lv = ((vf(O[b]) - ret_t[b]) ** 2).mean()
                opt_v.zero_grad(); lv.backward(); opt_v.step()
                if it <= 2: continue   # critic warm-up
                ratio = (logp(pi, O[b], A[b]) - LP0[b]).exp()
                lp = -torch.min(ratio * adv_t[b], ratio.clamp(0.8, 1.2) * adv_t[b]).mean()
                k = torch.randint(0, len(DX), (256,))
                lbc = ((pi(DX[k]) - DY[k]) ** 2).mean()
                loss = lp + a.bc_w * (0.97 ** it) * lbc
                opt_pi.zero_grad(); loss.backward(); opt_pi.step()
        tr = float(np.mean([e["success"] for e in eps]))
        print(f"it {it} train_success {tr:.3f} reward {np.mean(r):.3f} steps {len(O)} {time.time() - t0:.0f}s"
              + (f" judge_acc {log['judge_acc'][-1]['acc']:.3f}" if judge else ""), flush=True)
        log.setdefault("train", []).append(dict(it=it, success=tr, reward=float(np.mean(r))))
        if it % a.eval_every == 0: evaluate(it)
    if a.reward != "none" and log["curve"][-1]["it"] != a.iters:
        evaluate(a.iters)
    torch.save(pi.state_dict(), os.path.join(a.out, "policy.pt"))
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
    pool.close(); pool.join()


if __name__ == "__main__":
    main()
