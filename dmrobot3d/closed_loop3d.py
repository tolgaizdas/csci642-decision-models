"""Closed-loop SkillTable-3D episodes with decision policies from models3d.py.

Episodes run in lockstep so a generative VLM can batch them; every decision is charged its batch-size-1 latency in
simulated time (measured wall time for one-request-at-a-time backends, the offline latency model a + b*tokens for
batched vLLM). static = no disturbances, latency not charged; dynamic = people move objects (Poisson) while the robot
thinks and the robot acts on the observation it decided from.

Options:
  --cascade_s2 vllm:think:Qwen/Qwen3.5-4B --tau 0.6   escalate low-confidence System-1 decisions to System 2
  --done_check 0.5                                      before stopping, ask the decision model "is the task done?" (noul)
  --video_eps 0,1,2                                     save mp4s of these episodes (top caption: policy + sim time)
"""
import argparse
import json
import os
import time

import numpy as np

from episode3d import Cfg3, Episode3, oracle_choice
from tasks3d import FAMILIES3

DONE_Q = ("Look at the camera image and the task instruction. Is the task instruction already completely satisfied, "
          "with the gripper empty, so that the robot can stop now?")


class Oracle:
    name = "oracle"
    def __init__(self, seed): self.rng = __import__("random").Random(seed)
    def decide(self, items): return [(oracle_choice(it, self.rng), 0.0, None, 0) for it in items]


class Random_:
    name = "random"
    def __init__(self, seed): self.rng = __import__("random").Random(seed)
    def decide(self, items): return [(self.rng.choice(it["options"])["key"], 0.0, None, 0) for it in items]


def run(backend, eps, obs, s2=None, tau=0.0, done_check=None, verifier=None, log_every=10, dump=None):
    t0, rounds = time.time(), 0
    while True:
        active = [e for e in eps if e.result is None]
        if not active: break
        items = [e.item(obs) for e in active]
        if dump is not None:   # on-policy states with oracle labels (DAgger)
            for e, it in zip(active, items): dump.append((e.seed, e.steps, it))
        outs = [list(o[:4]) + [False] for o in backend.decide(items)]
        if s2 is not None:   # System 1 -> System 2 cascade on low confidence
            esc = [i for i, o in enumerate(outs) if o[2] is None or float(np.max(o[2])) < tau]
            if esc:
                r2 = s2.decide([items[i] for i in esc])
                for i, r in zip(esc, r2):
                    outs[i] = [r[0] if r[0] is not None else outs[i][0], outs[i][1] + r[1], r[2], r[3], True]
        if done_check is not None:   # verify "done" with a yes/no question before stopping
            for i, o in enumerate(outs):
                if o[0] == "done" and items[i]["kind"] == "pick":
                    p_yes, lat = verifier.noul(items[i], DONE_Q)
                    o[1] += lat
                    if p_yes < done_check:
                        alt = [(p, opt["key"]) for p, opt in zip(o[2] if o[2] is not None else np.zeros(len(items[i]["options"])),
                                                                 items[i]["options"]) if opt["key"] != "done"]
                        if alt: o[0] = max(alt)[1]
                        active[i].n_overridden = getattr(active[i], "n_overridden", 0) + 1
        for e, o in zip(active, outs):
            e.apply(o[0], o[1], o[4])
        rounds += 1
        if rounds % log_every == 0:
            done = sum(e.result is not None for e in eps)
            print(f"[{time.time() - t0:6.0f}s] round {rounds}: {done}/{len(eps)} finished", flush=True)
    return time.time() - t0


def summarize(res):
    s = {"n": len(res), "success": float(np.mean([r["success"] for r in res])),
         "decision_acc": float(np.mean([r["acc"] for r in res])),
         "mean_sim_time": float(np.mean([r["sim_time"] for r in res])),
         "mean_think_time": float(np.mean([r["think_time"] for r in res])),
         "mean_steps": float(np.mean([r["steps"] for r in res])),
         "escalation_rate": float(np.sum([r["escalated"] for r in res]) / max(1, np.sum([r["steps"] for r in res]))),
         "disturbances": float(np.mean([r["disturbances"] for r in res])),
         "ended": {k: sum(r["ended"] == k for r in res) for k in ("done", "timeout", "step_limit")}}
    for d in (60, 120, 240):
        s[f"success@{d}s"] = float(np.mean([r["success"] and r["sim_time"] <= d for r in res]))
    fam = {}
    for r in res: fam.setdefault(r["family"], []).append(r["success"])
    s["by_family"] = {f: float(np.mean(v)) for f, v in sorted(fam.items())}
    return s


def save_video(frames, path, fps=25):
    import imageio
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, help="oracle | random | qev:<model> | vllm:<mode>:<model> | kev:<run>")
    ap.add_argument("--obs", default="image", choices=["image", "text", "both"])
    ap.add_argument("--lat", default=None, help='vllm batched: JSON latency model {"a":..,"b":..}')
    ap.add_argument("--cascade_s2", default=None)
    ap.add_argument("--s2_lat", default=None)
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--done_check", type=float, default=None)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--realtime", type=int, default=0)
    ap.add_argument("--disturb", type=float, default=0.0)
    ap.add_argument("--slip", type=float, default=0.1)
    ap.add_argument("--time_limit", type=float, default=600)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--video_eps", default="")
    ap.add_argument("--caption", default=None)
    ap.add_argument("--fams", default="all", help="all | train (no held-out families) | comma list")
    ap.add_argument("--ll", default=None, help="learned low-level controller policy.pt (replaces the scripted pick/place)")
    ap.add_argument("--dump", default=None, help="dir: save every visited decision state with oracle labels (DAgger)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from models3d import make_backend
    if a.backend == "oracle": be = Oracle(a.seed)
    elif a.backend == "random": be = Random_(a.seed)
    else: be = make_backend(a.backend, gpu_util=a.gpu_util, lat=json.loads(a.lat) if a.lat else None)
    s2 = make_backend(a.cascade_s2, gpu_util=a.gpu_util, lat=json.loads(a.s2_lat) if a.s2_lat else None) if a.cascade_s2 else None
    cfg = Cfg3(slip_p=a.slip, disturb_rate=a.disturb, realtime=bool(a.realtime), time_limit=a.time_limit)
    vids = {int(x) for x in a.video_eps.split(",") if x != ""}
    cap = a.caption or getattr(be, "name", a.backend)
    from tasks3d import HELDOUT3
    fams = FAMILIES3 if a.fams == "all" else [f for f in FAMILIES3 if f not in HELDOUT3] if a.fams == "train" else a.fams.split(",")
    eps = [Episode3(fams[i % len(fams)], a.seed + i, cfg, video=i in vids, caption=cap) for i in range(a.n)]
    if a.ll:   # learned closed-loop controller in place of the scripted skills
        import torch
        from ll import LearnedSkills
        from ll_train import as_fn
        sd = torch.load(a.ll)
        for e in eps:
            ls = LearnedSkills(e.sim, as_fn(sd, False, e.seed), rng=np.random.default_rng(e.seed))
            e.sim.pick, e.sim.place, e.ll = ls.pick, ls.place, ls
    dump = [] if a.dump else None
    wall = run(be, eps, a.obs, s2=s2, tau=a.tau, done_check=a.done_check, verifier=be if a.done_check is not None else None,
               dump=dump)
    if a.ll:
        for e in eps:
            e.result["skills"] = e.ll.log
    if dump:
        name = os.path.basename(a.out).replace(".jsonl", "")
        os.makedirs(f"{a.dump}/img/{name}", exist_ok=True)
        with open(f"{a.dump}/{name}.jsonl", "w") as f:
            for k, (seed, step, it) in enumerate(dump):
                p = f"img/{name}/{seed}_{step:02d}.png"
                it["image"].save(f"{a.dump}/{p}")
                rec = {"id": f"{name}-{k}", "family": it["family"], "episode": f"{name}-{seed}", "step": step, "kind": it["kind"],
                       "state_image": it["state"], "instructions_image": it["instructions"], "options_image": it["options"],
                       "valid": it["valid"], "image": p}
                f.write(json.dumps(rec) + "\n")
        print("dumped", len(dump), "states", flush=True)
    res = [e.result for e in eps]
    s = {"backend": a.backend, "obs": a.obs, "cascade_s2": a.cascade_s2, "tau": a.tau, "done_check": a.done_check,
         "realtime": a.realtime, "disturb": a.disturb, "wall_s": wall, **summarize(res),
         "overrides": int(sum(getattr(e, "n_overridden", 0) for e in eps))}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write(json.dumps(s) + "\n")
        for r in res: f.write(json.dumps(r) + "\n")
    for i in sorted(vids):
        if i < len(eps) and eps[i].sim.frames:
            save_video(eps[i].sim.frames, a.out.replace(".jsonl", f"_ep{i}.mp4"))
    print(json.dumps(s, indent=1))
