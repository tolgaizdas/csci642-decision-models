"""LIBERO-Object: the robot's controller (a small behaviour-cloning network), its practice attempts, and retraining
on the attempts a filter keeps. Runs in the LIBERO environment (Python 3.10, robosuite 1.4) on CPU.

    python libero_bc.py extract --hdf5_dir DIR --out demos.npz             # human demos -> (observation, action) pairs
    python libero_bc.py train   --demos demos.npz --k 5 --out base          # imitate the first k demos of each task
    python libero_bc.py rollout --policy base --mode eval --out base/eval   # official 50 start layouts x 10 tasks
    python libero_bc.py rollout --policy base --mode explore --n 30 --seed0 100000 --noise 0.1 --out practice
    python libero_bc.py retrain --demos demos.npz --k 5 --add practice --keep filter.json --seed 0 --out pol

The controller does not use the camera. Its observation (32 numbers) is the hand pose, gripper opening, target-object
pose and basket position relative to the hand, and which object is the target. Its action is the dataset's 7-d arm
command.

Success is LIBERO's own check (the commanded object is inside the basket), recorded twice per attempt:
  success_at_end  when the policy stopped (LIBERO reported success, or the 280-step limit): the standard definition
  success         after the arm then opens and lifts away so the photo shows the basket; the definition the original
                  runs used, slightly more lenient (an object released over the basket can drop in)
After each attempt one 448x448 photo is taken from the front ("agentview") camera; this is what the judge sees.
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
OBJS = [
    "alphabet_soup",
    "bbq_sauce",
    "butter",
    "chocolate_pudding",
    "cream_cheese",
    "ketchup",
    "milk",
    "orange_juice",
    "salad_dressing",
    "tomato_sauce",
]

OBS_DIM = 32
MAX_STEPS = 280  # LIBERO's step limit for libero_object
IMG = 448
OPEN, LIFT = np.array([0, 0, 0, 0, 0, 0, -1.0]), np.array([0, 0, 0.6, 0, 0, 0, -1.0])


# --- Environment ---


def _suite():
    from libero.libero import benchmark

    return benchmark.get_benchmark_dict()[SUITE]()


def task_target(task):
    """The object a task's instruction names."""
    lang = task.language
    for o in sorted(OBJS, key=len, reverse=True):
        if o.replace("_", " ") in lang:
            return o
    raise ValueError(lang)


def make_env(task_id):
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
    """The controller's 32-number observation."""
    import robosuite.utils.transform_utils as T

    e = env.env
    rob = e.robots[0]
    eef = np.array(e.sim.data.site_xpos[rob.eef_site_id])
    eq = T.convert_quat(np.array(e.sim.data.get_body_xquat(rob.robot_model.eef_name)), to="xyzw")
    grip = np.array([e.sim.data.qpos[x] for x in rob._ref_gripper_joint_pos_indexes])

    op, oq = _body_pose(env, target + "_1")
    bp, _ = _body_pose(env, "basket_1")
    oh = np.zeros(len(OBJS))
    oh[OBJS.index(target)] = 1

    v = np.concatenate([eef, eq, grip, op - eef, oq, bp - eef, bp - op, oh, [0.0, 0.0, 0.0]])
    return v.astype(np.float32)[:OBS_DIM]


def outcomes(env):
    """Which objects are inside the basket (LIBERO's own 'in basket' predicate)."""
    e = env.env
    res = {}
    for name in e.objects_dict:
        if name.startswith("basket"):
            continue
        try:
            res[name[:-2]] = bool(e._eval_predicate(["in", name, "basket_1_contain_region"]))
        except Exception:
            res[name[:-2]] = False
    return res


def render(env, size=IMG):
    img = env.env.sim.render(camera_name="agentview", width=size, height=size)
    return img[::-1].copy()  # OpenGL convention -> upright


# --- Demos ---


def _extract_one(path):
    """Replay one task's demos and compute our observations for every recorded state."""
    import h5py

    with h5py.File(path, "r") as f:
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
                env.env.sim.set_state_from_flattened(s)
                env.env.sim.forward()
                O.append(obs_vec(env, target))
            out.append(dict(task=tid, demo=int(k.split("_")[1]), obs=np.array(O), act=A.astype(np.float32)))
    env.close()
    return out


def extract(a):
    files = sorted(glob.glob(os.path.join(a.hdf5_dir, "*.hdf5")))
    if not files:
        raise SystemExit(f"no .hdf5 files in {a.hdf5_dir}")

    with get_context("spawn").Pool(min(len(files), a.procs)) as p:
        R = [x for r in p.map(_extract_one, files) for x in r]

    np.savez_compressed(
        a.out,
        task=np.array([r["task"] for r in R]),
        demo=np.array([r["demo"] for r in R]),
        obs=np.array([r["obs"] for r in R], dtype=object),
        act=np.array([r["act"] for r in R], dtype=object),
    )
    print("demos", len(R), "steps", sum(len(r["act"]) for r in R))


def demo_set(path, k):
    """The first k human demos of every task (fixed and nested: the k=5 set is inside the k=10 set)."""
    D = np.load(path, allow_pickle=True)
    O, A = [], []
    for t in sorted(set(D["task"].tolist())):
        idx = np.where(D["task"] == t)[0]
        idx = idx[np.argsort(D["demo"][idx])][:k]
        for i in idx:
            O.append(D["obs"][i])
            A.append(D["act"][i])
    return np.concatenate(O), np.concatenate(A)


# --- Policy ---


def make_policy(h=512):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(OBS_DIM, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 7)
    )


def fit(O, A, out, steps=20000, seed=0, log=False):
    """Behaviour cloning: regress the 6 arm dimensions, classify the gripper (open/closed)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    X = torch.tensor(np.asarray(O, np.float32))
    Y = torch.tensor(np.asarray(A, np.float32))
    mu, sd = X.mean(0), X.std(0) + 1e-3
    sd[-3:] = 1.0

    pi = make_policy()
    opt = torch.optim.AdamW(pi.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    for i in range(steps):
        b = torch.randint(0, len(X), (512,))
        x = (X[b] - mu) / sd + 0.01 * torch.randn(512, OBS_DIM)
        p = pi(x)
        arm_loss = ((p[:, :6] - Y[b, :6]) ** 2).mean()
        grip_loss = nn.functional.binary_cross_entropy_with_logits(p[:, 6], (Y[b, 6] > 0).float())
        loss = arm_loss + 0.5 * grip_loss

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and i % 5000 == 0:
            print(f"step {i} loss {loss.item():.4f}", flush=True)

    os.makedirs(out, exist_ok=True)
    torch.save({"pi": pi.state_dict(), "mu": mu, "sd": sd}, os.path.join(out, "policy.pt"))


def load_policy(d):
    """Load a saved policy as a function act(obs, noise, rng) -> 7-d action."""
    import torch

    ck = torch.load(os.path.join(d, "policy.pt"))
    pi = make_policy()
    pi.load_state_dict(ck["pi"])
    pi.eval()
    mu, sd = ck["mu"].numpy(), ck["sd"].numpy()

    def act(o, noise=0.0, rng=None):
        with torch.no_grad():
            p = pi(torch.tensor((o - mu) / sd).float()[None])[0].numpy()
        a = np.concatenate([np.clip(p[:6], -1, 1), [1.0 if p[6] > 0 else -1.0]])
        if noise > 0:
            a[:6] = np.clip(a[:6] + noise * rng.standard_normal(6), -1, 1)
        return a

    return act


def train(a):
    O, A = demo_set(a.demos, a.k)
    print("training pairs", len(O))
    fit(O, A, a.out, steps=a.steps, seed=a.seed, log=True)


# --- Rollouts ---


def _roll(args):
    """Run one episode; return its record (and save photo + trajectory when save_dir is set)."""
    import torch

    torch.set_num_threads(1)
    pol, tid, idx, mode, seed, noise, save_dir = args

    act = load_policy(pol)
    env, task = make_env(tid)
    target = task_target(task)
    env.seed(seed)
    env.reset()
    if mode == "eval":
        env.set_init_state(_suite().get_task_init_states(tid)[idx])
    rng = np.random.default_rng(seed)
    for _ in range(5):
        env.step(OPEN)  # settle (as in LIBERO's evaluation)

    O, Aa, done = [], [], False
    for _ in range(MAX_STEPS):
        o = obs_vec(env, target)
        a = act(o, noise, rng)
        O.append(o)
        Aa.append(a)
        _, r, done, info = env.step(a)
        if done:
            break
    succ_end = bool(env.env._check_success())

    # Release and lift the open hand so the final photo shows the outcome.
    for _ in range(5):
        env.step(OPEN)
    for _ in range(15):
        env.step(LIFT)

    oc = outcomes(env)
    succ = bool(env.env._check_success())
    rec = dict(
        task=tid,
        idx=idx,
        seed=seed,
        target=target,
        success=succ,
        success_at_end=succ_end,
        steps=len(O),
        outcomes=oc,
        scene=sorted(oc.keys()),
    )

    if save_dir:
        from PIL import Image

        name = f"{tid}_{seed}_{idx}"
        Image.fromarray(render(env)).save(os.path.join(save_dir, "img", f"{name}.png"))
        rec["image"] = f"img/{name}.png"
        np.savez_compressed(os.path.join(save_dir, "traj", f"{name}.npz"), obs=np.array(O), act=np.array(Aa))
        rec["traj"] = f"traj/{name}.npz"

    env.close()
    return rec


def rollout(a):
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "traj"), exist_ok=True)
    tasks = [int(x) for x in a.tasks.split(",")] if a.tasks else list(range(10))

    if a.mode == "eval":
        # Official start layouts, no noise; photos and trajectories only with --save.
        save = a.out if a.save else None
        jobs = [(a.policy, t, i, "eval", 7 + i, 0.0, save) for t in tasks for i in range(a.n or 50)]
    else:
        # Practice: random start layouts and noisy actions, always saved (the judge needs the photos).
        jobs = [(a.policy, t, i, "explore", a.seed0 + 1000 * t + i, a.noise, a.out) for t in tasks for i in range(a.n)]

    t0 = time.time()
    with get_context("spawn").Pool(a.procs) as p, open(os.path.join(a.out, "items.jsonl"), "w") as f:
        R = []
        for r in p.imap_unordered(_roll, jobs, chunksize=1):
            R.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()

    s = dict(
        n=len(R),
        success=float(np.mean([r["success"] for r in R])),
        success_at_end=float(np.mean([r["success_at_end"] for r in R])),
        by_task={t: float(np.mean([r["success"] for r in R if r["task"] == t])) for t in tasks},
        sec=time.time() - t0,
    )
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(s))


def retrain(a):
    """Behaviour cloning from scratch on the k demos per task plus the practice attempts in the keep file(s)."""
    O, A = demo_set(a.demos, a.k)
    O, A = [O], [A]

    adds = a.add.split(",") if a.add else []
    keeps = a.keep.split(",") if a.keep else []
    if len(keeps) != len(adds):
        raise SystemExit("--add and --keep need the same number of comma-separated entries")

    n_acc = n_bad = 0
    for d, kf in zip(adds, keeps):
        keep = set(json.load(open(kf))["keep"])
        for line in open(os.path.join(d, "items.jsonl")):
            it = json.loads(line)
            if it["image"] not in keep:
                continue
            z = np.load(os.path.join(d, it["traj"]))
            O.append(z["obs"])
            A.append(z["act"])
            n_acc += 1
            n_bad += not it["success"]
    O, A = np.concatenate(O), np.concatenate(A)

    info = dict(
        accepted=n_acc,
        accepted_failures=n_bad,
        contamination=n_bad / max(1, n_acc),
        training_pairs=len(O),
        seed=a.seed,
    )
    print(json.dumps(info))
    fit(O, A, a.out, steps=a.steps, seed=a.seed)
    json.dump(info, open(os.path.join(a.out, "filter_info.json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    cpus = os.cpu_count() or 8

    e = sub.add_parser("extract")
    e.add_argument("--hdf5_dir", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--procs", type=int, default=cpus)

    t = sub.add_parser("train")
    t.add_argument("--demos", required=True)
    t.add_argument("--k", type=int, default=5)
    t.add_argument("--steps", type=int, default=20000)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", required=True)

    r = sub.add_parser("rollout")
    r.add_argument("--policy", required=True)
    r.add_argument("--mode", default="eval", choices=["eval", "explore"])
    r.add_argument("--n", type=int, default=0, help="episodes per task (eval default 50)")
    r.add_argument("--seed0", type=int, default=100000)
    r.add_argument("--noise", type=float, default=0.1)
    r.add_argument("--tasks", default="")
    r.add_argument("--procs", type=int, default=cpus)
    r.add_argument("--save", action="store_true", help="eval: also save photos and trajectories")
    r.add_argument("--out", required=True)

    g = sub.add_parser("retrain")
    g.add_argument("--demos", required=True)
    g.add_argument("--k", type=int, default=5)
    g.add_argument("--add", default="", help="practice rollout dir(s), comma-separated (one per round)")
    g.add_argument("--keep", default="", help="filter JSON(s) {'keep': [image ids]}, one per --add dir")
    g.add_argument("--steps", type=int, default=20000)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--out", required=True)

    a = ap.parse_args()
    {"extract": extract, "train": train, "rollout": rollout, "retrain": retrain}[a.cmd](a)
