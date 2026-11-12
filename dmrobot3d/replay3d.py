"""Re-render closed-loop episodes from their logged decisions (choice, latency) with video, e.g. on a laptop.

    python replay3d.py results3d/e2/onejev4bft_dynamic.jsonl --eps 0,2 --caption "OneJev-4B fine-tuned" --out videos/
Uses the run's own settings (seed, realtime, disturbance rate); physics is re-simulated, so a replay can differ slightly
from the original run when contacts are sensitive. The summary line reports whether the replayed outcome matched.
"""
import argparse, json, os
from episode3d import Cfg3, Episode3
from tasks3d import FAMILIES3
from closed_loop3d import save_video

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--eps", default="0"); ap.add_argument("--caption", default="")
ap.add_argument("--seed", type=int, default=7000); ap.add_argument("--out", default="videos")
ap.add_argument("--ll", default=None, help="learned controller policy.pt the run used (closed_loop3d --ll)")
ap.add_argument("--fams", default="all")
a = ap.parse_args()
lines = [json.loads(l) for l in open(a.run)]
s, res = lines[0], lines[1:]
cfg = Cfg3(slip_p=0.1, disturb_rate=s["disturb"], realtime=bool(s["realtime"]), time_limit=600)
for i in [int(x) for x in a.eps.split(",")]:
    r = res[i]
    from tasks3d import HELDOUT3
    fams = FAMILIES3 if a.fams == "all" else [f for f in FAMILIES3 if f not in HELDOUT3] if a.fams == "train" else a.fams.split(",")
    ep = Episode3(fams[i % len(fams)], a.seed + i, cfg, video=True, caption=a.caption)
    if a.ll:
        import numpy as np, torch
        from ll import LearnedSkills
        from ll_train import as_fn
        ls = LearnedSkills(ep.sim, as_fn(torch.load(a.ll), False, ep.seed), rng=np.random.default_rng(ep.seed))
        ep.sim.pick, ep.sim.place = ls.pick, ls.place
    for choice, lat in r["trace"]:
        if ep.result is not None: break
        ep.item(s.get("obs", "image")); ep.apply(choice, lat)
    name = os.path.basename(a.run).replace(".jsonl", f"_ep{i}.mp4")
    save_video(ep.sim.frames, os.path.join(a.out, name))
    print(i, "original", r["success"], r["ended"], "| replay", ep.result and ep.result["success"], ep.result and ep.result["ended"])
