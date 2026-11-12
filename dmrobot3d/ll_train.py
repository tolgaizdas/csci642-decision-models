"""Train the learned low-level controller (ll.py): expert demos -> behavioral cloning -> DAgger.

    python ll_train.py expert --n 50
    python ll_train.py bc --demos 20 --out runs_ll/bc20
    python ll_train.py dagger --demos 20 --iters 4 --per_iter 20 --out runs_ll/dagger20
Each episode: a random SkillTable-3D scene, pick a random accessible object, then place it at a random valid
destination (tray, table or on a block), with the targets the phase-2 controller would use. Evaluation uses
held-out scene seeds (>= 900000).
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
from tasks3d import FAMILIES3, build_sim, make_task3

EVAL_SEED0 = 900000


# ------------------------------------------------------------------------------------------- policy
class Policy(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.mu = nn.Sequential(nn.Linear(ll.OBS_DIM, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, ll.ACT_DIM))
        self.log_std = nn.Parameter(torch.full((ll.ACT_DIM,), -1.0))

    def forward(self, o):
        return self.mu(o)

    def act(self, o, stochastic=False, rng=None):
        with torch.no_grad():
            m = self.mu(torch.as_tensor(o).float()).numpy()
        if stochastic:
            m = m + (rng or np.random).standard_normal(m.shape) * np.exp(self.log_std.detach().numpy())
        return m


def as_fn(state, stochastic=False, seed=0):
    if state is None: return None
    torch.set_num_threads(1)
    pi = Policy(); pi.load_state_dict(state); pi.eval()
    rng = np.random.default_rng(seed)
    return lambda o: pi.act(o, stochastic, rng)


# ------------------------------------------------------------------------------------------- episodes
def scene(seed):
    rng = random.Random(seed)
    task = make_task3(FAMILIES3[seed % len(FAMILIES3)], rng)
    sim = build_sim(task, rng)
    return task.w, sim, rng


def episode(seed, policy_fn=None, beta=0.0, record=False, slip_p=0.1, judge_img=False, disturb=0.0):
    """pick + place one random object. policy_fn None = expert. Returns dict with per-skill outcome, data, info."""
    w, sim, rng = scene(seed)
    nrng = np.random.default_rng(seed)
    cands = [o for o in w.objs if w.accessible(o)]
    oid = rng.choice(cands)
    data = [] if record else None
    out = dict(seed=seed, oid=oid)

    def maybe_disturb(sk):  # a person nudges the target object mid-skill (pick phase only)
        if disturb > 0 and sk.mode == "pick" and sim.held is None and nrng.random() < disturb:
            p = sim.obj_pos(oid)
            ang = nrng.uniform(0, 2 * np.pi); r = nrng.uniform(0.03, 0.07)
            X, Y = np.clip(p[0] + r * np.cos(ang), 0.2, 0.6), np.clip(p[1] + r * np.sin(ang), -0.3, 0.3)
            sim.teleport(oid, X, Y)
            sk.z0 = sim.obj_pos(oid)[2]

    ll.ready(sim, sim.obj_pos(oid)[:2])
    sk = ll.run_skill(sim, policy_fn, "pick", oid, slip_p=slip_p, rng=nrng, record=data, beta=beta, on_step=maybe_disturb)
    out.update(pick=sk.success, pick_steps=sk.k, attempts=sk.attempts)
    if not sk.success:
        out.update(place=False, success=False)
        return out, data
    w.sync()
    dests = list(w.recs) + ["table"] + [f"on:{b}" for b, ob in w.objs.items()
                                         if b != oid and ob.name == "block" and w.accessible(b)]
    dest = rng.choice(dests)
    X, Y, z = w.place_target(dest)
    goal = np.array([X, Y, z + sim.half_h(oid) + 0.008])
    sk2 = ll.run_skill(sim, policy_fn, "place", oid, goal, rng=nrng, record=data, beta=beta)
    if sim.held is not None: sim.detach(); sim.held = None
    out.update(place=sk2.success, place_steps=sk2.k, dest=dest.split(":")[0], success=sk2.success)
    if judge_img:
        ll.retract(sim); sim.step_for(0.3)
        w.sync()
        out["landed"] = w.objs[oid].loc
        out["img"] = sim.render("obs")
    return out, data


def _work(args):
    seed, state, beta, record, stochastic, kw = args
    fn = as_fn(state, stochastic, seed)
    return episode(seed, fn, beta, record, **kw)


class Runner:
    def __init__(self, procs=8):
        self.pool = get_context("spawn").Pool(procs)

    def run(self, seeds, state=None, beta=0.0, record=False, stochastic=False, **kw):
        return self.pool.map(_work, [(s, state, beta, record, stochastic, kw) for s in seeds], chunksize=1)


def summarize(res):
    r = [o for o, _ in res]
    pk = [o["pick"] for o in r]; pl = [o["place"] for o in r if o["pick"]]
    return dict(n=len(r), success=float(np.mean([o["success"] for o in r])), pick=float(np.mean(pk)),
                place_given_pick=float(np.mean(pl)) if pl else 0.0,
                steps=float(np.mean([o.get("pick_steps", 0) + o.get("place_steps", 0) for o in r])))


# ------------------------------------------------------------------------------------------- training
def fit_bc(D, pi=None, epochs=60, lr=1e-3, wd=1e-5, seed=0):
    torch.manual_seed(seed)
    pi = pi or Policy()
    X = torch.tensor(np.array([o for o, _ in D]), dtype=torch.float32)
    Y = torch.tensor(np.array([a for _, a in D]), dtype=torch.float32).clamp(-1, 1)
    opt = torch.optim.Adam(pi.mu.parameters(), lr=lr, weight_decay=wd)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            b = perm[i:i + 256]
            loss = ((pi(X[b]) - Y[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return pi, float(loss)


def flat(res):
    return [x for _, d in res for x in d]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["expert", "bc", "dagger"])
    ap.add_argument("--n", type=int, default=200, help="eval episodes")
    ap.add_argument("--demos", type=int, default=20)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--per_iter", type=int, default=20)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--disturb", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    R = Runner(a.procs)
    t0 = time.time()
    ev = list(range(EVAL_SEED0, EVAL_SEED0 + a.n))
    log = dict(mode=a.mode, demos=a.demos, curve=[])
    if a.mode == "expert":
        s = summarize(R.run(ev, disturb=a.disturb)); print("expert", s, f"{time.time() - t0:.0f}s"); raise SystemExit
    demo = R.run(list(range(a.demos)), record=True)
    D = flat(demo)
    pi, loss = fit_bc(D)
    s = summarize(R.run(ev, pi.state_dict(), disturb=a.disturb))
    log["curve"].append(dict(it=0, episodes=a.demos, samples=len(D), loss=loss, **s))
    print("bc", a.demos, "samples", len(D), s, f"{time.time() - t0:.0f}s", flush=True)
    if a.mode == "dagger":
        seed = 100000
        for it in range(1, a.iters + 1):
            beta = 0.5 ** it
            new = R.run(list(range(seed, seed + a.per_iter)), pi.state_dict(), beta=beta, record=True); seed += a.per_iter
            D += flat(new)
            pi, loss = fit_bc(D)
            s = summarize(R.run(ev, pi.state_dict(), disturb=a.disturb))
            log["curve"].append(dict(it=it, episodes=a.demos + it * a.per_iter, samples=len(D), loss=loss, **s))
            print("dagger it", it, "samples", len(D), s, f"{time.time() - t0:.0f}s", flush=True)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        torch.save(pi.state_dict(), os.path.join(a.out, "policy.pt"))
        np.savez_compressed(os.path.join(a.out, "demos.npz"), obs=np.array([o for o, _ in D], np.float32),
                            act=np.array([x for _, x in D], np.float32))
        json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
