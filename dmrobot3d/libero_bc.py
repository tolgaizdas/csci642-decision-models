"""LIBERO-Object (existing benchmark + human demos): a state-based BC controller, rollouts, and judge-filtered
self-improvement. Runs in the LIBERO venv (robosuite 1.4, python 3.10); the decision-model judge runs separately
(libero_judge.py, OneJev venv) on the saved final images.

    python libero_bc.py extract --hdf5_dir DIR --out lib/demos.npz            replay demo states -> low-dim obs
    python libero_bc.py train --demos lib/demos.npz --k 10 --out lib/bc_k10   BC on k demos per task
    python libero_bc.py rollout --policy lib/bc_k10 --mode eval --out lib/bc_k10/eval     official 50 init states x 10 tasks
    python libero_bc.py rollout --policy lib/bc_k10 --mode explore --n 40 --seed0 1000 --out lib/r1/roll   random resets
    python libero_bc.py retrain --demos lib/demos.npz --k 10 --add lib/r1/roll --filter FILE.json --out lib/r1/pol
Obs (32): eef pos, eef quat, gripper qpos, target-object pos/quat (relative to eef), basket pos relative to eef and to the
target, one-hot of the target object type. Action: the dataset's 7-d OSC delta (gripper binarised).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from multiprocessing import get_context

import numpy as np

SUITE = "libero_object"
OBJS = ["alphabet_soup", "bbq_sauce", "butter", "chocolate_pudding", "cream_cheese", "ketchup", "milk", "orange_juice",
        "salad_dressing", "tomato_sauce"]
NICE = {o: o.replace("_", " ").replace("bbq", "BBQ") for o in OBJS}
OBS_DIM = 32
MAX_STEPS = 280
IMG = 448


def _suite():
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()[SUITE]()


def task_target(task):
    lang = task.language
    for o in sorted(OBJS, key=len, reverse=True):
        if o.replace("_", " ") in lang: return o
    raise ValueError(lang)


def make_env(task_id, render=False):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    t = _suite().get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128, use_camera_obs=False)
    return env, t


def _body_pose(env, name):
    e = env.env
    bid = e.obj_body_id[name]
    return np.array(e.sim.data.body_xpos[bid]), np.array(e.sim.data.body_xquat[bid])


def obs_vec(env, target):
    e = env.env
    rob = e.robots[0]
    eef = np.array(e.sim.data.site_xpos[rob.eef_site_id])
    import robosuite.utils.transform_utils as T
    eq = T.convert_quat(np.array(e.sim.data.get_body_xquat(rob.robot_model.eef_name)), to="xyzw")
    grip = np.array([e.sim.data.qpos[x] for x in rob._ref_gripper_joint_pos_indexes])
    op, oq = _body_pose(env, target + "_1")
    bp, _ = _body_pose(env, "basket_1")
    oh = np.zeros(len(OBJS)); oh[OBJS.index(target)] = 1
    return np.concatenate([eef, eq, grip, op - eef, oq, bp - eef, bp - op, oh, [0.0, 0.0, 0.0]]).astype(np.float32)[:OBS_DIM]


def outcomes(env):
    """which objects are inside the basket (BDDL predicate, the benchmark's own check)"""
    e = env.env
    res = {}
    for name in e.objects_dict:
        if name.startswith("basket"): continue
        try: res[name[:-2]] = bool(e._eval_predicate(["in", name, "basket_1_contain_region"]))
        except Exception: res[name[:-2]] = False
    return res


def render(env, size=IMG):
    img = env.env.sim.render(camera_name="agentview", width=size, height=size)
    return img[::-1].copy()   # opengl convention -> upright


# ------------------------------------------------------------------------------------------- demo extraction
def _extract_one(path):
    import h5py
    f = h5py.File(path, "r")
    d = f["data"]
    lang = json.loads(d.attrs["problem_info"])["language_instruction"]
    suite = _suite()
    tid = [i for i in range(suite.n_tasks) if suite.get_task(i).language == lang][0]
    env, task = make_env(tid)
    target = task_target(task)
    env.reset()
    out = []
    for k in sorted(d.keys(), key=lambda s: int(s.split("_")[1])):
        S, A = d[k]["states"][:], d[k]["actions"][:]
        O = []
        for s in S:
            env.env.sim.set_state_from_flattened(s); env.env.sim.forward()
            O.append(obs_vec(env, target))
        out.append(dict(task=tid, demo=int(k.split("_")[1]), obs=np.array(O), act=A.astype(np.float32)))
    env.close()
    return out


def extract(a):
    files = sorted(glob.glob(os.path.join(a.hdf5_dir, "*.hdf5")))
    with get_context("spawn").Pool(min(len(files), a.procs)) as p:
        R = [x for r in p.map(_extract_one, files) for x in r]
    np.savez_compressed(a.out, task=np.array([r["task"] for r in R]), demo=np.array([r["demo"] for r in R]),
                        obs=np.array([r["obs"] for r in R], dtype=object), act=np.array([r["act"] for r in R], dtype=object))
    print("demos", len(R), "steps", sum(len(r["act"]) for r in R))


# ------------------------------------------------------------------------------------------- policy
def _torch():
    import torch, torch.nn as nn
    return torch, nn


def make_policy(h=512):
    torch, nn = _torch()
    return nn.Sequential(nn.Linear(OBS_DIM, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 7))


def fit(O, A, out, steps=20000, seed=0, log=None):
    torch, nn = _torch()
    torch.manual_seed(seed)
    X = torch.tensor(np.asarray(O, np.float32)); Y = torch.tensor(np.asarray(A, np.float32))
    mu, sd = X.mean(0), X.std(0) + 1e-3
    sd[-3:] = 1.0
    pi = make_policy(); opt = torch.optim.AdamW(pi.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for i in range(steps):
        b = torch.randint(0, len(X), (512,))
        x = (X[b] - mu) / sd + 0.01 * torch.randn(512, OBS_DIM)
        p = pi(x)
        loss = ((p[:, :6] - Y[b, :6]) ** 2).mean() + 0.5 * nn.functional.binary_cross_entropy_with_logits(p[:, 6], (Y[b, 6] > 0).float())
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if log and i % 5000 == 0: print(f"step {i} loss {loss.item():.4f}", flush=True)
    os.makedirs(out, exist_ok=True)
    torch.save({"pi": pi.state_dict(), "mu": mu, "sd": sd}, os.path.join(out, "policy.pt"))
    return pi


def load_policy(d):
    torch, _ = _torch()
    ck = torch.load(os.path.join(d, "policy.pt"))
    pi = make_policy(); pi.load_state_dict(ck["pi"]); pi.eval()
    mu, sd = ck["mu"].numpy(), ck["sd"].numpy()

    def act(o, noise=0.0, rng=None):
        with torch.no_grad():
            p = pi(torch.tensor((o - mu) / sd).float()[None])[0].numpy()
        a = np.concatenate([np.clip(p[:6], -1, 1), [1.0 if p[6] > 0 else -1.0]])
        if noise > 0: a[:6] = np.clip(a[:6] + noise * rng.standard_normal(6), -1, 1)
        return a
    return act


def demo_set(path, k, seed=0):
    D = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(seed)
    O, A = [], []
    for t in sorted(set(D["task"].tolist())):
        idx = np.where(D["task"] == t)[0]
        idx = idx[np.argsort(D["demo"][idx])][:k]   # first k demos of each task (fixed, nested across k)
        for i in idx: O.append(D["obs"][i]); A.append(D["act"][i])
    return np.concatenate(O), np.concatenate(A)


def train(a):
    O, A = demo_set(a.demos, a.k)
    print("train steps", len(O))
    fit(O, A, a.out, steps=a.steps, seed=a.seed, log=True)


# ------------------------------------------------------------------------------------------- rollouts
def _roll(args):
    import torch
    torch.set_num_threads(1)
    pol, tid, idx, mode, seed, noise, save_dir = args
    act = load_policy(pol)
    env, task = make_env(tid)
    target = task_target(task)
    env.seed(seed); env.reset()
    if mode == "eval":
        env.set_init_state(_suite().get_task_init_states(tid)[idx])
    rng = np.random.default_rng(seed)
    for _ in range(5): env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))   # settle (as in LIBERO eval)
    O, Aa, done = [], [], False
    for t in range(MAX_STEPS):
        o = obs_vec(env, target); a = act(o, noise, rng)
        O.append(o); Aa.append(a)
        _, r, done, info = env.step(a)
        if done: break
    for _ in range(5): env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))    # release
    for _ in range(15): env.step(np.array([0, 0, 0.6, 0, 0, 0, -1.0]))  # lift the open hand so the final image shows the outcome
    oc = outcomes(env)
    succ = bool(env.env._check_success())
    rec = dict(task=tid, idx=idx, seed=seed, target=target, success=succ, steps=len(O), outcomes=oc,
               scene=sorted(oc.keys()))
    if save_dir:
        from PIL import Image
        Image.fromarray(render(env)).save(os.path.join(save_dir, "img", f"{tid}_{seed}_{idx}.png"))
        rec["image"] = f"img/{tid}_{seed}_{idx}.png"
        np.savez_compressed(os.path.join(save_dir, "traj", f"{tid}_{seed}_{idx}.npz"), obs=np.array(O), act=np.array(Aa))
        rec["traj"] = f"traj/{tid}_{seed}_{idx}.npz"
    env.close()
    return rec


def rollout(a):
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True); os.makedirs(os.path.join(a.out, "traj"), exist_ok=True)
    tasks = [int(x) for x in a.tasks.split(",")] if a.tasks else list(range(10))
    if a.mode == "eval":
        jobs = [(a.policy, t, i, "eval", 7 + i, 0.0, a.out if a.save else None) for t in tasks for i in range(a.n or 50)]
    else:
        jobs = [(a.policy, t, i, "explore", a.seed0 + 1000 * t + i, a.noise, a.out) for t in tasks for i in range(a.n)]
    t0 = time.time()
    with get_context("spawn").Pool(a.procs) as p, open(os.path.join(a.out, "items.jsonl"), "w") as f:
        R = []
        for r in p.imap_unordered(_roll, jobs, chunksize=1):
            R.append(r); f.write(json.dumps(r) + "\n"); f.flush()
    s = dict(n=len(R), success=float(np.mean([r["success"] for r in R])),
             by_task={t: float(np.mean([r["success"] for r in R if r["task"] == t])) for t in tasks}, sec=time.time() - t0)
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(s))


def _replay_one(args):
    """re-run a saved explore episode open-loop from its seed and recorded actions; re-render the final image"""
    roll, it, out = args
    env, task = make_env(it["task"])
    env.seed(it["seed"]); env.reset()
    for _ in range(5): env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    for a in np.load(os.path.join(roll, it["traj"]))["act"]: env.step(a)
    for _ in range(5): env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    for _ in range(15): env.step(np.array([0, 0, 0.6, 0, 0, 0, -1.0]))
    oc = outcomes(env); succ = bool(env.env._check_success())
    from PIL import Image
    Image.fromarray(render(env)).save(os.path.join(out, it["image"]))
    env.close()
    return dict(image=it["image"], success=succ, outcomes=oc, match=(succ == it["success"] and oc == it["outcomes"]))


def replay(a):
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    items = [json.loads(l) for l in open(os.path.join(a.roll, "items.jsonl"))]
    with get_context("spawn").Pool(a.procs) as p:
        R = list(p.imap_unordered(_replay_one, [(a.roll, it, a.out) for it in items], chunksize=1))
    with open(os.path.join(a.out, "replay.jsonl"), "w") as f:
        for r in R: f.write(json.dumps(r) + "\n")
    print(json.dumps({"n": len(R), "match": int(sum(r["match"] for r in R)), "success": int(sum(r["success"] for r in R))}))


def retrain(a):
    """BC from scratch on the k demos per task + rollouts accepted by a filter (a JSON {image: score} or 'oracle'/'all')"""
    O, A = demo_set(a.demos, a.k)
    O, A = [O], [A]
    n_acc = n_bad = 0
    adds = a.add.split(",") if a.add else []
    filts = a.filter.split(",")
    if len(filts) == 1: filts = filts * len(adds)
    for d, flt in zip(adds, filts):
        items = [json.loads(l) for l in open(os.path.join(d, "items.jsonl"))]
        score = json.load(open(flt)) if flt not in ("oracle", "all") else None
        for it in items:
            if flt == "oracle": ok = it["success"]
            elif flt == "all": ok = True
            else: ok = score.get(it["image"], 0.0) >= a.thresh
            if not ok: continue
            z = np.load(os.path.join(d, it["traj"]))
            O.append(z["obs"]); A.append(z["act"]); n_acc += 1; n_bad += (not it["success"])
    O, A = np.concatenate(O), np.concatenate(A)
    info = dict(accepted=n_acc, contaminated=n_bad, contamination=n_bad / max(1, n_acc), steps=len(O))
    print(json.dumps(info))
    fit(O, A, a.out, steps=a.steps, seed=a.seed)
    json.dump(info, open(os.path.join(a.out, "filter_info.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--hdf5_dir", required=True); e.add_argument("--out", required=True); e.add_argument("--procs", type=int, default=10)
    t = sub.add_parser("train"); t.add_argument("--demos", required=True); t.add_argument("--k", type=int, default=10)
    t.add_argument("--steps", type=int, default=20000); t.add_argument("--seed", type=int, default=0); t.add_argument("--out", required=True)
    r = sub.add_parser("rollout"); r.add_argument("--policy", required=True); r.add_argument("--mode", default="eval", choices=["eval", "explore"])
    r.add_argument("--n", type=int, default=0); r.add_argument("--seed0", type=int, default=1000); r.add_argument("--noise", type=float, default=0.1)
    r.add_argument("--tasks", default=""); r.add_argument("--procs", type=int, default=10); r.add_argument("--save", action="store_true")
    r.add_argument("--out", required=True)
    g = sub.add_parser("retrain"); g.add_argument("--demos", required=True); g.add_argument("--k", type=int, default=10)
    g.add_argument("--add", required=True); g.add_argument("--filter", required=True); g.add_argument("--thresh", type=float, default=0.5)
    g.add_argument("--steps", type=int, default=20000); g.add_argument("--seed", type=int, default=0); g.add_argument("--out", required=True)
    q = sub.add_parser("replay"); q.add_argument("--roll", required=True); q.add_argument("--out", required=True); q.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    {"extract": extract, "train": train, "rollout": rollout, "retrain": retrain, "replay": replay}[a.cmd](a)
