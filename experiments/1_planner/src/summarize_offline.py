"""Summarize offline_eval.py results and fit the latency model used for vLLM policies in the closed loop.

    python summarize_offline.py OFFLINE_DIR --out RESULTS/offline_summary.json

For every run with per-call timings, latency (s) is fitted as a + b * generated_tokens on the timed calls (the first 3
are dropped as warm-up). Writes OFFLINE_DIR/latency_models.json and a compact summary JSON (kept in git).
"""

import argparse
import glob
import json
import os

import numpy as np

from tasks3d import HELDOUT3

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--out", default="")
a = ap.parse_args()


def fmt(v):
    return f"{v:.3f}" if v is not None else "  -  "


runs = {}
for p in sorted(glob.glob(os.path.join(a.dir, "*.jsonl"))):
    lines = [json.loads(l) for l in open(p)]
    if not lines or "acc" not in lines[0]:
        continue
    runs[os.path.basename(p)[:-6]] = (lines[0], lines[1:])

common = set.intersection(*[{r["id"] for r in recs} for _, recs in runs.values()]) if runs else set()
print(f"{len(common)} decisions common to all {len(runs)} runs\n")
print(
    f"{'run':24s} {'n':>4s} {'acc':>6s} {'acc@common':>10s} {'train-fam':>9s} {'held-out':>8s} "
    f"{'parse':>6s} {'lat_med':>9s} {'tok':>6s}"
)

lat_models, summary = {}, {}
for name, (s, recs) in runs.items():
    c = [r["correct"] for r in recs if r["id"] in common]
    tr = [r["correct"] for r in recs if r["family"] not in HELDOUT3]
    ho = [r["correct"] for r in recs if r["family"] in HELDOUT3]
    row = {
        "n": len(recs),
        "acc": s["acc"],
        "acc_common": float(np.mean(c)) if c else None,
        "acc_train_families": float(np.mean(tr)) if tr else None,
        "acc_heldout_families": float(np.mean(ho)) if ho else None,
        "parse_fail": s["parse_fail"],
        "lat_median_s": s["lat_median_s"],
        "mean_out_tokens": s["mean_out_tokens"],
        "by_family": s["by_family"],
    }
    summary[name] = row
    print(
        f"{name:24s} {row['n']:4d} {row['acc']:6.3f} {fmt(row['acc_common']):>10s} "
        f"{fmt(row['acc_train_families']):>9s} {fmt(row['acc_heldout_families']):>8s} {row['parse_fail']:6.3f} "
        f"{row['lat_median_s'] * 1000:7.0f}ms {row['mean_out_tokens']:6.0f}"
    )

    # Latency model: a + b * tokens, fitted on the timed calls after 3 warm-up calls.
    timed = [(r["latency_s"], r["ntok"]) for r in recs if r.get("latency_s") is not None][3:]
    if timed:
        L, T = np.array(timed).T
        if T.std() > 0:
            b, c0 = np.polyfit(T, L, 1)
            lat_models[name] = {"a": float(max(c0, 0.0)), "b": float(max(b, 0.0))}
        else:
            lat_models[name] = {"a": float(np.median(L)), "b": 0.0}

json.dump(lat_models, open(os.path.join(a.dir, "latency_models.json"), "w"), indent=1)
print("\nlatency models:", json.dumps(lat_models))

if a.out:
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out = {"runs": summary, "common_decisions": len(common), "latency_models": lat_models}
    json.dump(out, open(a.out, "w"), indent=1)
