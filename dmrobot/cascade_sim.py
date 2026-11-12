"""Offline System-1/System-2 cascade on E1 predictions: S1 answers when max-prob >= tau, otherwise escalate to S2."""
import json, sys
import numpy as np
d = "results/e1"
s1n = sys.argv[1] if len(sys.argv) > 1 else "kev4b"
s2n = sys.argv[2] if len(sys.argv) > 2 else "q4_think"
load = lambda n: {r["id"]: r for r in map(json.loads, list(open(f"{d}/{n}.jsonl"))[1:])}
lm = json.load(open(f"{d}/latency_models.json"))
S1, S2 = load(s1n), load(s2n)
ids = sorted(set(S1) & set(S2))
s2lat = {i: lm[s2n]["a"] + lm[s2n]["b"] * S2[i]["ntok"] for i in ids}
s1lat = lm[s1n]["a"]
print(f"S1={s1n} S2={s2n} n={len(ids)}  S1 acc={np.mean([S1[i]['correct'] for i in ids]):.3f}  S2 acc={np.mean([S2[i]['correct'] for i in ids]):.3f}  S2 mean lat={np.mean(list(s2lat.values())):.2f}s")
both = np.mean([S1[i]["correct"] and S2[i]["correct"] for i in ids]); either = np.mean([S1[i]["correct"] or S2[i]["correct"] for i in ids])
print(f"  both correct {both:.3f}, oracle-router upper bound {either:.3f}")
print("  tau | escalated | acc | mean latency (s) | speed-up vs S2")
for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    esc = [max(S1[i]["probs"]) < tau for i in ids]
    acc = np.mean([S2[i]["correct"] if e else S1[i]["correct"] for i, e in zip(ids, esc)])
    lat = np.mean([s1lat + (s2lat[i] if e else 0) for i, e in zip(ids, esc)])
    print(f"  {tau:.2f} | {np.mean(esc):.2f} | {acc:.3f} | {lat:.2f} | {np.mean(list(s2lat.values()))/lat:.1f}x")
