"""Offline System-1 -> System-2 cascade on SkillTable-3D decisions: the decision model answers when its top probability
is >= tau, otherwise the thinking VLM's answer is used (both runs must share item ids).

    python cascade3d.py results3d/e1/onejev4bft_img.jsonl results3d/e1/q4_think_img.jsonl
"""
import json
import sys

import numpy as np

s1 = {r["id"]: r for r in (json.loads(l) for l in list(open(sys.argv[1]))[1:])}
s2 = {r["id"]: r for r in (json.loads(l) for l in list(open(sys.argv[2]))[1:])}
ids = [i for i in s2 if i in s1]
lat2 = float(np.median([s2[i]["latency_s"] for i in ids if s2[i].get("latency_s")]))
lat1 = float(np.median([s1[i]["latency_s"] for i in ids]))
print(f"{len(ids)} shared items; S1 alone {np.mean([s1[i]['correct'] for i in ids]):.3f}, S2 alone {np.mean([s2[i]['correct'] for i in ids]):.3f}")
out = []
for tau in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]:
    esc = [max(s1[i]["probs"]) < tau for i in ids]
    acc = np.mean([(s2[i] if e else s1[i])["correct"] for i, e in zip(ids, esc)])
    rate = float(np.mean(esc))
    out.append({"tau": tau, "escalated": rate, "acc": float(acc), "mean_latency_s": lat1 + rate * lat2})
    print(f"tau={tau:4.2f} escalated={rate:5.1%} acc={acc:.3f} mean latency={lat1 + rate * lat2:6.2f}s")
json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else "/dev/null", "w"), indent=1)
