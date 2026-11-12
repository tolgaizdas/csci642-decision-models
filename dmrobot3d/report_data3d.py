"""Collect SkillTable-3D results (offline E1, closed loop E2, candidate selection) into one JSON for the write-up.

    python report_data3d.py <results3d dir> <out.json>
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks3d import HELDOUT3

R, OUT = sys.argv[1], sys.argv[2]


def head(p):
    return json.loads(open(p).readline())


def recs(p):
    return [json.loads(l) for l in list(open(p))[1:]]


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


data = {"e1": {}, "e2": {}, "pivot": {}, "cascade": None}
for p in sorted(glob.glob(f"{R}/e1/*.jsonl")):
    name = os.path.basename(p)[:-6]
    s, rs = head(p), recs(p)
    if "acc" not in s: continue
    data["e1"][name] = {"n": s["n"], "acc": s["acc"], "lat_ms": s["lat_median_s"] * 1000, "tok": s["mean_out_tokens"],
                        "parse_fail": s["parse_fail"], "obs": s.get("obs"),
                        "train_fam": float(np.mean([r["correct"] for r in rs if r["family"] not in HELDOUT3])),
                        "heldout_fam": float(np.mean([r["correct"] for r in rs if r["family"] in HELDOUT3])),
                        "by_family": s.get("by_family", {}),
                        "forced": float(np.mean([str(r.get("text", "")).startswith("[forced]") for r in rs]))}
for p in sorted(glob.glob(f"{R}/e2/*.jsonl")):
    name = os.path.basename(p)[:-6]
    s, rs = head(p), recs(p)
    k = sum(r["success"] for r in rs)
    data["e2"][name] = {"n": s["n"], "success": s["success"], "ci": wilson(k, s["n"]), "decision_acc": s["decision_acc"],
                        "think_s": s["mean_think_time"], "sim_s": s["mean_sim_time"], "steps": s["mean_steps"],
                        "s60": s.get("success@60s"), "ended": s.get("ended"), "disturbances": s.get("disturbances"),
                        "overrides": s.get("overrides"), "by_family": s.get("by_family")}
for p in sorted(glob.glob(f"{R}/pivot/*.jsonl")):
    name = os.path.basename(p)[:-6]
    s, rs = head(p), recs(p)
    k = sum(r["success"] for r in rs)
    data["pivot"][name] = {"n": s["n"], "rounds": s["rounds"], "success": s["success"], "ci": wilson(k, s["n"]),
                           "round1_pick_ok": s["round1_pick_ok"], "round1_any_valid": s["round1_any_valid"],
                           "lat_s": s["lat_per_scene_median_s"], "by_rel": s["by_rel"]}
c = f"{R}/e1/cascade_ft_q9think.json"
if os.path.exists(c): data["cascade"] = json.load(open(c))
json.dump(data, open(OUT, "w"), indent=1)
print("e1", len(data["e1"]), "e2", len(data["e2"]), "pivot", len(data["pivot"]))
