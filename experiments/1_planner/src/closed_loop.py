"""Closed-loop SkillTable-3D episodes: a policy picks every step and the scripted Panda arm carries it out.

    python closed_loop.py --policy dm:baselabs/elephant-1 --world dynamic --n 48 --out results/closed/elephant_zs_dynamic.jsonl

Worlds:
  static   nothing moves while the policy thinks, and thinking time is free
  dynamic  a simulated person moves an object about every 20 s, and the clock keeps running while the policy thinks
           (so a slow policy acts on an old picture)

An episode succeeds only if the policy says "done" and the goal is really met. It fails at the step limit
(3 x optimal + 4) or after 600 simulated seconds. Episode i uses seed 7000 + i and task family i mod 8, so every
policy sees the same scenes.

Output (JSONL): a summary line, then one line per episode.
"""

import argparse
import json
import os
import time

import numpy as np

from episode3d import Cfg3, Episode3
from tasks3d import FAMILIES3

WORLDS = {"static": dict(realtime=False, disturb_rate=0.0), "dynamic": dict(realtime=True, disturb_rate=0.05)}


def run(policy, eps, obs, log_every=10):
    """Step all unfinished episodes in lockstep, one batched policy call per round. Returns wall-clock seconds."""
    t0, rounds = time.time(), 0
    while True:
        active = [e for e in eps if e.result is None]
        if not active:
            break
        items = [e.item(obs) for e in active]
        for e, o in zip(active, policy.decide(items)):
            e.apply(o[0], o[1])

        rounds += 1
        if rounds % log_every == 0:
            finished = sum(e.result is not None for e in eps)
            print(f"[{time.time() - t0:6.0f}s] round {rounds}: {finished}/{len(eps)} finished", flush=True)
    return time.time() - t0


def summarize(res):
    """Aggregate per-episode results into one summary dict."""
    s = {
        "n": len(res),
        "successes": int(sum(r["success"] for r in res)),
        "success": float(np.mean([r["success"] for r in res])),
        "decision_acc": float(np.mean([r["acc"] for r in res])),
        "mean_sim_time": float(np.mean([r["sim_time"] for r in res])),
        "mean_think_time": float(np.mean([r["think_time"] for r in res])),
        "mean_steps": float(np.mean([r["steps"] for r in res])),
        "disturbances": float(np.mean([r["disturbances"] for r in res])),
        "ended": {k: sum(r["ended"] == k for r in res) for k in ("done", "timeout", "step_limit")},
    }

    fam = {}
    for r in res:
        fam.setdefault(r["family"], []).append(r["success"])
    s["by_family"] = {f: float(np.mean(v)) for f, v in sorted(fam.items())}
    return s


def save_video(frames, path, fps=25):
    import imageio

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--policy", required=True, help="oracle | random | dm:<model> | vllm:think:<model> | vllm:letter:<model>"
    )
    ap.add_argument("--world", required=True, choices=sorted(WORLDS))
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=7000, help="episode i uses seed + i")
    ap.add_argument("--obs", default="image", choices=["image", "text", "both"])
    ap.add_argument(
        "--lat", default=None, help='vLLM only: latency model JSON {"a": s, "b": s_per_token} from summarize_offline.py'
    )
    ap.add_argument("--slip", type=float, default=0.1, help="chance a grasp slips")
    ap.add_argument("--time_limit", type=float, default=600)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--video_eps", default="", help="comma list of episode indices to save as mp4")
    ap.add_argument("--caption", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from policies import make_policy  # heavy (loads model libraries), so imported only when running

    policy = make_policy(a.policy, seed=a.seed, lat=json.loads(a.lat) if a.lat else None, gpu_util=a.gpu_util)
    cfg = Cfg3(slip_p=a.slip, time_limit=a.time_limit, **WORLDS[a.world])

    vids = {int(x) for x in a.video_eps.split(",") if x != ""}
    cap = a.caption or getattr(policy, "name", a.policy)
    eps = [Episode3(FAMILIES3[i % len(FAMILIES3)], a.seed + i, cfg, video=i in vids, caption=cap) for i in range(a.n)]
    wall = run(policy, eps, a.obs)

    res = [e.result for e in eps]
    s = {"policy": a.policy, "world": a.world, "obs": a.obs, "seed0": a.seed, "wall_s": wall, **summarize(res)}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write(json.dumps(s) + "\n")
        for r in res:
            f.write(json.dumps(r) + "\n")

    for i in sorted(vids):
        if i < len(eps) and eps[i].sim.frames:
            save_video(eps[i].sim.frames, a.out.replace(".jsonl", f"_ep{i}.mp4"))
    print(json.dumps(s, indent=1))
