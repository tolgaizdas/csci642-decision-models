"""Statistics for the planner experiment: success rates with 95% intervals, and tests for the comparisons we claim.

    python stats.py --closed RESULTS/closed --offline RESULTS/offline_summary.json --out RESULTS

Closed-loop files are named <policy>_<world>.jsonl, with policy names
  <model>_zs           a model without fine-tuning        (elephant_zs, qwen9b_zs)
  <model>_ft_s<seed>   that model fine-tuned with a seed  (elephant_ft_s0, qwen9b_ft_s0, ...)
  qwen4b_think         the reasoning baseline (--baseline)

Comparisons, per world:
  * every fine-tuned and zero-shot model vs the reasoning baseline
  * every fine-tuned run vs the same model without fine-tuning
  * Elephant-1 vs each other model at the same seed (and zero-shot vs zero-shot)

The primary test is McNemar's exact test on paired episodes (episode i always uses the same scene); Fisher's exact
test on all episodes is reported for reference. A difference is called "better" only if the paired p < 0.05.
Writes summary.json and summary.md into --out.
"""

import argparse
import glob
import json
import math
import os
import re

import numpy as np

ALPHA = 0.05
FT = re.compile(r"(.+)_ft_s(\d+)")


def wilson(k, n, z=1.96):
    """Wilson 95% interval for k successes out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_two_sided(k1, n1, k2, n2):
    """Two-sided Fisher exact test for k1/n1 vs k2/n2 successes."""
    K, N = k1 + k2, n1 + n2

    def p(x):
        return math.comb(K, x) * math.comb(N - K, n1 - x) / math.comb(N, n1)

    p0 = p(k1)
    return min(1.0, sum(p(x) for x in range(max(0, K - n2), min(K, n1) + 1) if p(x) <= p0 * (1 + 1e-9)))


def mcnemar_exact(b, c):
    """Exact McNemar test: b = A succeeded and B failed, c = the reverse."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def load(closed_dir):
    """{(policy, world): {"summary": ..., "eps": {seed: episode}}} from the closed-loop JSONL files."""
    runs = {}
    for p in sorted(glob.glob(os.path.join(closed_dir, "*.jsonl"))):
        name, world = os.path.basename(p)[:-6].rsplit("_", 1)
        lines = [json.loads(l) for l in open(p)]
        runs[(name, world)] = {"summary": lines[0], "eps": {r["seed"]: r for r in lines[1:]}}
    return runs


def describe(run):
    eps = list(run["eps"].values())
    n, k = len(eps), int(sum(r["success"] for r in eps))
    lo, hi = wilson(k, n)
    return {
        "n": n,
        "successes": k,
        "rate": k / n,
        "ci95": [lo, hi],
        "mean_think_s_per_episode": float(np.mean([r["think_time"] for r in eps])),
        "ended": run["summary"]["ended"],
    }


def compare(a, b):
    """Compare two runs: overall rates, Fisher test, and McNemar on the shared episodes."""
    A, B = a["eps"], b["eps"]
    ka, na = sum(r["success"] for r in A.values()), len(A)
    kb, nb = sum(r["success"] for r in B.values()), len(B)

    shared = sorted(set(A) & set(B))
    bb = sum(A[s]["success"] and not B[s]["success"] for s in shared)
    cc = sum(B[s]["success"] and not A[s]["success"] for s in shared)
    p_pair = mcnemar_exact(bb, cc)
    sa = sum(A[s]["success"] for s in shared) / max(1, len(shared))
    sb = sum(B[s]["success"] for s in shared) / max(1, len(shared))
    verdict = "no clear difference" if p_pair >= ALPHA else ("A better" if bb > cc else "B better")

    return {
        "rate_a": ka / na,
        "n_a": na,
        "rate_b": kb / nb,
        "n_b": nb,
        "p_fisher": fisher_two_sided(ka, na, kb, nb),
        "shared_episodes": len(shared),
        "rate_a_shared": sa,
        "rate_b_shared": sb,
        "a_only_success": int(bb),
        "b_only_success": int(cc),
        "p_paired": p_pair,
        "verdict": verdict,
    }


def comparison_pairs(names, baseline, reference):
    """The (A, B) policy pairs to compare; see the module docstring."""
    ft = {}  # model -> {seed: run name}
    for n in names:
        m = FT.fullmatch(n)
        if m:
            ft.setdefault(m.group(1), {})[int(m.group(2))] = n
    zs = {n[:-3]: n for n in names if n.endswith("_zs")}

    # Everything vs the reasoning baseline.
    pairs = []
    for model in sorted(ft):
        for s in sorted(ft[model]):
            pairs.append((ft[model][s], baseline))
    for model in sorted(zs):
        pairs.append((zs[model], baseline))

    # Fine-tuned vs the same model zero-shot.
    for model in sorted(ft):
        if model in zs:
            for s in sorted(ft[model]):
                pairs.append((ft[model][s], zs[model]))

    # The reference decision model vs every other model.
    for other in sorted(set(ft) | set(zs)):
        if other == reference:
            continue
        for s in sorted(set(ft.get(reference, {})) & set(ft.get(other, {}))):
            pairs.append((ft[reference][s], ft[other][s]))
        if reference in zs and other in zs:
            pairs.append((zs[reference], zs[other]))
    return pairs, ft, zs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--closed", required=True)
    ap.add_argument("--offline", default="")
    ap.add_argument("--baseline", default="qwen4b_think", help="the reasoning-VLM policy name")
    ap.add_argument(
        "--reference", default="elephant", help="the decision model compared with the other fine-tuned models"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = load(a.closed)
    worlds = sorted({w for _, w in runs})
    names = sorted({n for n, _ in runs})
    pairs, ft, zs = comparison_pairs(names, a.baseline, a.reference)

    S = {"policies": {}, "finetune_seeds": {}, "comparisons": {}, "latency": {}}
    for (n, w), r in runs.items():
        S["policies"].setdefault(w, {})[n] = describe(r)

    # Per world: spread over fine-tuning seeds, then the pairwise comparisons.
    for w in worlds:
        P = S["policies"][w]
        for model, seeds in sorted(ft.items()):
            got = [seeds[s] for s in sorted(seeds) if seeds[s] in P]
            rates = [P[n]["rate"] for n in got]
            if rates:
                S["finetune_seeds"].setdefault(w, {})[model] = {
                    "runs": got,
                    "rates": rates,
                    "mean": float(np.mean(rates)),
                    "sd": float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0,
                    "min": min(rates),
                    "max": max(rates),
                }
        for x, y in pairs:
            if (x, w) in runs and (y, w) in runs:
                S["comparisons"].setdefault(w, {})[f"{x} vs {y}"] = compare(runs[(x, w)], runs[(y, w)])

    # Speed ratios "baseline / policy": per decision (offline, batch size 1) and per episode (closed loop).
    others = sorted(zs.values()) + sorted(n for seeds in ft.values() for n in seeds.values())
    if a.offline and os.path.exists(a.offline):
        off = json.load(open(a.offline))["runs"]
        S["offline"] = {
            k: {kk: v[kk] for kk in ("n", "acc", "acc_heldout_families", "lat_median_s")} for k, v in off.items()
        }
        if a.baseline in off:
            for k in others:
                if k in off:
                    S["latency"][f"per decision: {a.baseline} / {k}"] = (
                        off[a.baseline]["lat_median_s"] / off[k]["lat_median_s"]
                    )
    for w in worlds:
        P = S["policies"][w]
        for k in others:
            if a.baseline in P and k in P and P[k]["mean_think_s_per_episode"] > 0:
                S["latency"][f"per episode, {w}: {a.baseline} / {k}"] = (
                    P[a.baseline]["mean_think_s_per_episode"] / P[k]["mean_think_s_per_episode"]
                )

    os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    md = render(S, worlds)
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write(md)
    print(md)


def pc(v):
    return f"{100 * v:.0f}%"


def render(S, worlds):
    """The summary as Markdown."""
    L = [
        "# Planner experiment: results",
        "",
        'Success = the policy said "done" and the goal was really met. 95% intervals are Wilson intervals. '
        '"_zs" = no fine-tuning, "_ft_s<n>" = fine-tuned with seed n.',
        "",
    ]
    for w in worlds:
        L += [
            f"## {w} world",
            "",
            "| Policy | Episodes | Successes | Success | 95% interval | Thinking per episode |",
            "|---|---|---|---|---|---|",
        ]
        for n, d in sorted(S["policies"][w].items(), key=lambda kv: -kv[1]["rate"]):
            ci = f"{pc(d['ci95'][0])}-{pc(d['ci95'][1])}"
            think = f"{d['mean_think_s_per_episode']:.1f} s"
            L.append(f"| {n} | {d['n']} | {d['successes']} | {pc(d['rate'])} | {ci} | {think} |")
        for model, f in S["finetune_seeds"].get(w, {}).items():
            L += [
                "",
                f"{model} fine-tuned over {len(f['rates'])} seed(s): mean {pc(f['mean'])}, sd {100 * f['sd']:.1f} points, "
                f"range {pc(f['min'])}-{pc(f['max'])}.",
            ]
        if w in S["comparisons"]:
            L += [
                "",
                "| Comparison (A vs B) | A | B | Same episodes | A-only / B-only successes | p (paired) | p (Fisher) | Verdict |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for k, c in S["comparisons"][w].items():
                L.append(
                    f"| {k} | {pc(c['rate_a'])} (n={c['n_a']}) | {pc(c['rate_b'])} (n={c['n_b']}) | {c['shared_episodes']}: "
                    f"{pc(c['rate_a_shared'])} vs {pc(c['rate_b_shared'])} | {c['a_only_success']} / {c['b_only_success']} | "
                    f"{c['p_paired']:.3g} | {c['p_fisher']:.3g} | {c['verdict']} |"
                )
        L.append("")
    if S.get("offline"):
        L += [
            "## Single decisions (offline, evaluation set)",
            "",
            "| Policy | Decisions | Accuracy | Held-out families | Median latency |",
            "|---|---|---|---|---|",
        ]
        for k, v in sorted(S["offline"].items()):
            ho = pc(v["acc_heldout_families"]) if v["acc_heldout_families"] is not None else "-"
            L.append(f"| {k} | {v['n']} | {pc(v['acc'])} | {ho} | {v['lat_median_s'] * 1000:.0f} ms |")
        L.append("")
    if S["latency"]:
        L += (
            ["## Speed ratios (how many times slower the reasoning baseline is)", ""]
            + [f"- {k}: {v:.0f}x" for k, v in S["latency"].items()]
            + [""]
        )
    return "\n".join(L)


if __name__ == "__main__":
    main()
