"""Summaries for SkillTable-3D offline results (results3d/e1/*.jsonl) + latency models for the closed loop.

    python analyze3d.py results3d/e1
"""
import glob
import json
import os
import sys

import numpy as np

from tasks3d import HELDOUT3

d = sys.argv[1] if len(sys.argv) > 1 else "results3d/e1"
runs = {}
for p in sorted(glob.glob(f"{d}/*.jsonl")):
    lines = [json.loads(l) for l in open(p)]
    if not lines or "acc" not in lines[0]: continue
    runs[os.path.basename(p)[:-6]] = (lines[0], lines[1:])

# common items (some runs use a subset)
common = set.intersection(*[set(r["id"] for r in recs) for _, recs in runs.values()]) if runs else set()
print(f"{len(common)} items common to all {len(runs)} runs\n")
print(f"{'run':34s} {'n':>4s} {'acc':>6s} {'acc@common':>10s} {'train-fam':>9s} {'heldout':>8s} {'pick':>6s} {'place':>6s} {'done':>6s} {'parse':>6s} {'lat_med':>8s} {'tok':>6s}")
lat_models = {}
for name, (s, recs) in runs.items():
    c = [r for r in recs if r["id"] in common]
    tr = [r["correct"] for r in recs if r["family"] not in HELDOUT3]
    ho = [r["correct"] for r in recs if r["family"] in HELDOUT3]
    pk = [r["correct"] for r in recs if r["kind"] == "pick"]
    pl = [r["correct"] for r in recs if r["kind"] == "place"]
    dn = [r["correct"] for r in recs if r["valid"] == ["done"]]
    print(f"{name:34s} {len(recs):4d} {s['acc']:6.3f} {np.mean([r['correct'] for r in c]) if c else float('nan'):10.3f} "
          f"{np.mean(tr) if tr else float('nan'):9.3f} {np.mean(ho) if ho else float('nan'):8.3f} {np.mean(pk):6.3f} {np.mean(pl):6.3f} "
          f"{np.mean(dn) if dn else float('nan'):6.3f} {s['parse_fail']:6.3f} {s['lat_median_s'] * 1000:7.0f}ms {s['mean_out_tokens']:6.0f}")
    timed = [(r["latency_s"], r["ntok"]) for r in recs if r.get("latency_s") is not None][3:]
    if timed:
        L, T = np.array(timed).T
        if T.std() > 0:
            b, a = np.polyfit(T, L, 1); lat_models[name] = {"a": float(max(a, 0.0)), "b": float(max(b, 0.0))}
        else:
            lat_models[name] = {"a": float(np.median(L)), "b": 0.0}
print("\nper family (acc):")
fams = sorted({r["family"] for _, recs in runs.values() for r in recs})
print(f"{'run':34s} " + " ".join(f"{f[:9]:>9s}" for f in fams))
for name, (s, recs) in runs.items():
    print(f"{name:34s} " + " ".join(f"{np.mean([r['correct'] for r in recs if r['family'] == f]) if any(r['family'] == f for r in recs) else float('nan'):9.3f}" for f in fams))
json.dump(lat_models, open(f"{d}/latency_models.json", "w"), indent=1)
print("\nlatency models:", json.dumps(lat_models))
