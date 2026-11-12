"""Collect phase-3 results into one JSON for the write-up.

    python report_data_p3.py <run_ll dir (local)> <results_p3 dir (Colab)> <out.json>
"""
import glob
import json
import math
import os
import sys

LL, P3, OUT = sys.argv[1], sys.argv[2], sys.argv[3]


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def head(p): return json.loads(open(p).readline())


def recs(p): return [json.loads(l) for l in list(open(p))[1:]]


D = {"ll_imitation": {}, "ppo": {}, "judge": {}, "hl": {}, "oracle_stack": {}, "stack": {}}
# A: imitation curves (local)
for d in sorted(glob.glob(f"{LL}/*/log.json")):
    name = os.path.basename(os.path.dirname(d)); L = json.load(open(d))
    if "curve" in L and L.get("mode") in ("bc", "dagger"):
        D["ll_imitation"][name] = L["curve"]
# B: PPO runs (local priv + Colab)
for d in sorted(glob.glob(f"{LL}/ppo_*/log.json")) + sorted(glob.glob(f"{P3}/ll/ppo_*/log.json")):
    name = os.path.basename(os.path.dirname(d)); L = json.load(open(d))
    src = "local" if d.startswith(LL) else "colab"
    D["ppo"][f"{name}@{src}"] = {"curve": L.get("curve", []), "train": L.get("train", []), "judge_acc": L.get("judge_acc", [])}
# B': judges
for p in sorted(glob.glob(f"{P3}/judge/*.json")):
    j = json.load(open(p)); j.pop("p", None)
    D["judge"][os.path.basename(p)[:-5]] = j
# C/D: closed loops
for p in sorted(glob.glob(f"{P3}/e2/*.jsonl")):
    name = os.path.basename(p)[:-6]
    if name.startswith("dagger_collect"): continue
    s, rs = head(p), recs(p)
    k = sum(r["success"] for r in rs)
    e = {"n": s["n"], "success": s["success"], "ci": wilson(k, s["n"]), "decision_acc": s["decision_acc"],
         "sim_s": s["mean_sim_time"], "ended": s["ended"], "by_family": s["by_family"]}
    (D["stack"] if name.startswith("stack_") else D["hl"])[name] = e
for p in sorted(glob.glob(f"{LL}/oracle_stack/*_*.jsonl")):
    name = os.path.basename(p)[:-6]
    s, rs = head(p), recs(p); k = sum(r["success"] for r in rs)
    D["oracle_stack"][name] = {"n": s["n"], "success": s["success"], "ci": wilson(k, s["n"]), "sim_s": s["mean_sim_time"]}
json.dump(D, open(OUT, "w"), indent=1)
print({k: len(v) for k, v in D.items()})
