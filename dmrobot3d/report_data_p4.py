"""Collect phase-4 (and remaining phase-3) results into one JSON.

    python report_data_p4.py <colab results dir (contains results_p3, results_p4, judge3d)> <out.json>
"""
import glob
import json
import math
import os
import sys

import numpy as np

R, OUT = sys.argv[1], sys.argv[2]


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def fp_at_tpr(y, s, tpr=0.9):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    thr = np.quantile(s[y], 1 - tpr)
    return float((s[~y] >= thr).mean())


def ece(y, s, bins=10):
    y, s = np.asarray(y, float), np.asarray(s, float)
    e = 0.0
    for b in range(bins):
        m = (s >= b / bins) & (s < (b + 1) / bins if b < bins - 1 else s <= 1)
        if m.any(): e += m.mean() * abs(y[m].mean() - s[m].mean())
    return float(e)


D = {"judge": {}, "ppo": {}, "libero": {}, "rr": {}, "hl": {}, "stack": {}}

# E4.1 judges on the SkillTable test set
items = [json.loads(l) for l in open(f"{R}/judge3d/test/items.jsonl")] if os.path.exists(f"{R}/judge3d/test/items.jsonl") else []
y = np.array([it["label"] for it in items])
kind = np.array(["on" if it["dest"].startswith("on:") else "table" if it["dest"] == "table" else "tray" for it in items])
for p in sorted(glob.glob(f"{R}/results_p4/judge/*.json")):
    j = json.load(open(p)); name = os.path.basename(p)[:-5]
    s = np.array(j["p"])
    e = {"mode": j["mode"], "acc@0.5": float(((s >= 0.5) == y).mean()), "auc": auc(y, s), "fp@tpr0.9": fp_at_tpr(y, s),
         "fp_rate@0.5": float((s[~y] >= 0.5).mean()), "fn_rate@0.5": float((s[y] < 0.5).mean()), "ece": ece(y, s)}
    if j.get("pd"):
        am = np.array([max(d, key=d.get) == it["dest"] for d, it in zip(j["pd"], items)])
        mg = np.array([d.get(it["dest"], 0) - max([v for k, v in d.items() if k != it["dest"]] or [0]) for d, it in zip(j["pd"], items)])
        e.update({"acc_argmax": float((am == y).mean()), "fp_rate_argmax": float(am[~y].mean()), "fn_rate_argmax": float((~am[y]).mean()),
                  "auc_margin": auc(y, mg), "fp@tpr0.9_margin": fp_at_tpr(y, mg)})
    e["by_dest"] = {k: {"n": int((kind == k).sum()), "auc": auc(y[kind == k], s[kind == k]),
                        "fp_rate@0.5": float((s[(kind == k) & ~y] >= 0.5).mean()) if ((kind == k) & ~y).any() else None}
                    for k in ("tray", "on", "table")}
    D["judge"][name] = e

# E4.2 PPO
for p in sorted(glob.glob(f"{R}/results_p4/ll/ppo4_*/log.json")) + sorted(glob.glob(f"{R}/results_p3/ll/ppo_*/log.json")):
    L = json.load(open(p)); name = os.path.basename(os.path.dirname(p))
    D["ppo"][name] = {"curve": L.get("curve", []), "train": L.get("train", []), "judge_acc": L.get("judge_acc", [])}
agg = {}
for name, v in D["ppo"].items():
    if not name.startswith("ppo4_"): continue
    rw = name[5:].rsplit("_s", 1)[0]
    c = {e["it"]: e["success"] for e in v["curve"]}
    late = [c[i] for i in (40, 50, 60) if i in c]
    agg.setdefault(rw, []).append({"seed": name.rsplit("_s", 1)[1], "late": float(np.mean(late)) if late else None, "it0": c.get(0),
                                   "final": c.get(60), "best": max(c.values()) if c else None,
                                   "judge_fp": float(np.mean([j["fp"] for j in v["judge_acc"]])) if v["judge_acc"] else None})
D["ppo_agg"] = {rw: {"seeds": v, "late_mean": float(np.mean([x["late"] for x in v if x["late"] is not None])) if v else None}
                for rw, v in agg.items()}

# E4.3 LIBERO
L = f"{R}/results_p4/libero"
for d in sorted(glob.glob(f"{L}/bc_k*/eval/summary.json")):
    D["libero"][d.split("/")[-3]] = json.load(open(d))
for F in ("oracle", "all", "yesno", "cor", "cormargin"):
    rows = []
    for r in (1, 2, 3):
        b = f"{L}/{F}/r{r}"
        if not os.path.exists(f"{b}/eval/summary.json"): continue
        e = json.load(open(f"{b}/eval/summary.json")); fi = json.load(open(f"{b}/pol/filter_info.json"))
        ro = json.load(open(f"{b}/roll/summary.json"))
        jm = json.load(open(f"{b}/judge/metrics.json")) if os.path.exists(f"{b}/judge/metrics.json") else None
        k = round(e["success"] * e["n"])
        rows.append({"round": r, "eval": e["success"], "ci": wilson(k, e["n"]), "explore": ro["success"], **fi, "judge": jm})
    D["libero"][F] = rows
# round-1 judge filters on the shared oracle/r1 rollouts, repeated over 3 BC training seeds (seeds_r1/aggregate.json)
if os.path.exists(f"{L}/judge_r1/metrics.json"): D["libero"]["judge_r1"] = json.load(open(f"{L}/judge_r1/metrics.json"))
if os.path.exists(f"{L}/seeds_r1/aggregate.json"): D["libero"]["seeds_r1"] = json.load(open(f"{L}/seeds_r1/aggregate.json"))
items = {json.loads(l)["image"]: json.loads(l) for l in open(f"{L}/oracle/r1/roll/items.jsonl")} if os.path.exists(f"{L}/oracle/r1/roll/items.jsonl") else {}
cov = {}
for name, f, t in [("oracle", None, None), ("oracle30", "oracle30", 0.5), ("yesno_t0.5", "yesno", 0.5), ("cor_t0.5", "cor", 0.5),
                   ("yesno_t0.1", "yesno", 0.1), ("cor_t0.1", "cor", 0.1)]:
    if not items: break
    acc = [k for k, v in items.items() if v["success"]] if f is None else \
          [k for k, v in json.load(open(f"{L}/judge_r1/filter_{f}.json")).items() if v >= t]
    good = [sum(1 for k in acc if items[k]["success"] and items[k]["task"] == i) for i in range(10)]
    cov[name] = {"good_per_task": good, "tasks_covered": sum(g > 0 for g in good), "bad": sum(1 for k in acc if not items[k]["success"])}
D["libero"]["coverage_r1"] = cov

# E4.4 RoboRewardBench
rrp = f"{R}/results_p4/rr/summary_all.json"
if not os.path.exists(rrp): rrp = f"{R}/results_p4/rr/summary.json"
if os.path.exists(rrp): D["rr"] = json.load(open(rrp))

# phase 3 leftovers: high-level DAgger and the full learned stack
for p in sorted(glob.glob(f"{R}/results_p3/e2/*.jsonl")):
    name = os.path.basename(p)[:-6]
    if name.startswith("dagger_collect"): continue
    lines = open(p).readlines()
    s = json.loads(lines[0]); rs = [json.loads(l) for l in lines[1:]]
    k = sum(r["success"] for r in rs)
    e = {"n": s["n"], "success": s["success"], "ci": wilson(k, s["n"]), "decision_acc": s.get("decision_acc"),
         "sim_s": s.get("mean_sim_time"), "ended": s.get("ended"), "by_family": s.get("by_family")}
    (D["stack"] if name.startswith("stack_") else D["hl"])[name] = e
json.dump(D, open(OUT, "w"), indent=1)
print({k: len(v) for k, v in D.items()})
