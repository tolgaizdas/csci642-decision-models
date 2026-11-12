"""Summarise E1 (offline decision benchmark): accuracy on a common item subset, latency, latency model, calibration."""
import glob, json, sys, os
import numpy as np

d = sys.argv[1] if len(sys.argv) > 1 else "results/e1"
HELD = {"negation", "proximity", "commonsense"}
runs = {}
for p in sorted(glob.glob(f"{d}/*.jsonl")):
    L = [json.loads(l) for l in open(p)]
    runs[os.path.basename(p)[:-6]] = (L[0], L[1:])
common = set.intersection(*[{r["id"] for r in recs} for _, recs in runs.values()]) if runs else set()
print(f"common items: {len(common)}\n")
print("| run | acc (common) | acc train-fam | acc held-out fam | pick acc | place acc | median latency (s) | out tokens | lat model a + b*tok |")
print("|---|---|---|---|---|---|---|---|---|")
latmodels = {}
for name, (s, recs) in runs.items():
    c = [r for r in recs if r["id"] in common]
    acc = np.mean([r["correct"] for r in c])
    tr = np.mean([r["correct"] for r in c if r["family"] not in HELD])
    ho = np.mean([r["correct"] for r in c if r["family"] in HELD])
    pk = np.mean([r["correct"] for r in c if r["kind"] == "pick"])
    pl = np.mean([r["correct"] for r in c if r["kind"] == "place"])
    lr = [(r["latency_s"], r.get("ntok", 0)) for r in recs if "latency_s" in r]
    lat = np.array([x for x, _ in lr]); tok = np.array([t for _, t in lr], float)
    if len(lr) > 3 and tok.std() > 0:
        b, a = np.polyfit(tok, lat, 1)
    else:
        a, b = float(np.median(lat)), 0.0
    latmodels[name] = {"a": round(float(a), 4), "b": round(float(b), 6)}
    print(f"| {name} | {acc:.3f} | {tr:.3f} | {ho:.3f} | {pk:.3f} | {pl:.3f} | {np.median(lat):.3f} | {np.mean([r.get('ntok', 0) for r in recs]):.0f} | {a:.3f} + {b*1000:.2f}ms*tok |")

print("\nper-family accuracy (common items):")
fams = sorted({r["family"] for _, recs in runs.values() for r in recs})
print("| run | " + " | ".join(fams) + " |"); print("|---" * (len(fams) + 1) + "|")
for name, (s, recs) in runs.items():
    c = [r for r in recs if r["id"] in common]
    print(f"| {name} | " + " | ".join(f"{np.mean([r['correct'] for r in c if r['family']==f]):.2f}" for f in fams) + " |")

print("\nselective accuracy for probabilistic runs (coverage at which accuracy >= 0.95 / 0.98; ECE):")
for name, (s, recs) in runs.items():
    c = [r for r in recs if r["id"] in common and r.get("probs")]
    if not c: continue
    conf = np.array([max(r["probs"]) for r in c]); cor = np.array([r["correct"] for r in c], float)
    order = np.argsort(-conf); cum = np.cumsum(cor[order]) / np.arange(1, len(c) + 1)
    cov = lambda t: float(max([i + 1 for i in range(len(c)) if cum[i] >= t] or [0]) / len(c))
    bins = np.linspace(0, 1, 11); ece = 0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): ece += m.mean() * abs(cor[m].mean() - conf[m].mean())
    for tau in (0.5, 0.7, 0.9):
        m = conf >= tau
        print(f"  {name}: tau={tau}: coverage {m.mean():.2f}, acc on covered {cor[m].mean() if m.any() else float('nan'):.3f}, acc on rest {cor[~m].mean() if (~m).any() else float('nan'):.3f}")
    print(f"  {name}: cov@95%={cov(0.95):.2f} cov@98%={cov(0.98):.2f} ECE={ece:.3f}")
json.dump(latmodels, open(f"{d}/latency_models.json", "w"), indent=1)
print("\nlatency models ->", f"{d}/latency_models.json")
