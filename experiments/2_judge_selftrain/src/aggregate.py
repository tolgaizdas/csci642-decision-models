"""Collect every retrain + evaluation run into one table, with the paired comparisons the claim needs.

    python aggregate.py --raw RAW_DIR --out RESULTS_DIR --k 1 3 5

Expects RAW_DIR/base/eval/summary.json (the starting policy) and
RAW_DIR/p<practice>/<rule>/s<seed>/{eval/summary.json, pol/filter_info.json}.

A run is one (practice seed, training seed) pair, and comparisons are paired on it: both rules learned from the same
practice attempts with the same training seed. The key comparison is judge_top{k} vs random_top{k} (same number of
attempts per task, with vs without the judge); if the judge does not beat random choice, the gain comes from the
per-task rule, not from the judge.

Writes summary.json, summary.md and runs.json (every run's numbers) into RESULTS_DIR.
"""

import argparse
import glob
import json
import os

import numpy as np

# Two-sided 95% critical values of Student's t, by degrees of freedom.
T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    12: 2.179,
    15: 2.131,
    20: 2.086,
    30: 2.042,
}


def t975(df):
    """t critical value for df degrees of freedom (the next tabulated df up; 1.96 beyond the table)."""
    return T975.get(df) or next((v for d, v in sorted(T975.items()) if d >= df), 1.96)


def load(raw):
    """One record per finished (practice seed, rule, training seed) run."""
    runs = []
    for ev in glob.glob(os.path.join(raw, "p*", "*", "s*", "eval", "summary.json")):
        parts = ev.replace("\\", "/").split("/")
        p, rule, s = parts[-5], parts[-4], parts[-3]
        e = json.load(open(ev))
        fi = os.path.join(os.path.dirname(os.path.dirname(ev)), "pol", "filter_info.json")
        info = json.load(open(fi)) if os.path.exists(fi) else {}
        runs.append(
            {
                "practice": int(p[1:]),
                "rule": rule,
                "seed": int(s[1:]),
                "success": e["success"],
                "success_at_end": e.get("success_at_end"),
                "n_eval": e["n"],
                "kept": info.get("accepted"),
                "kept_failures": info.get("accepted_failures"),
            }
        )
    return sorted(runs, key=lambda r: (r["rule"], r["practice"], r["seed"]))


def mean_sd(v):
    v = [x for x in v if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)


def paired(runs, a, b, key="success"):
    """Paired comparison of rules a and b over the runs both have, with a t-based 95% interval."""
    A = {(r["practice"], r["seed"]): r[key] for r in runs if r["rule"] == a}
    B = {(r["practice"], r["seed"]): r[key] for r in runs if r["rule"] == b}
    pairs = sorted(set(A) & set(B))
    if not pairs:
        return None

    d = np.array([A[p] - B[p] for p in pairs])
    m = float(d.mean())
    half = float(t975(len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    lo, hi = m - half, m + half

    if len(d) <= 1:
        verdict = "too few runs"
    elif lo > 0:
        verdict = "A better"
    elif hi < 0:
        verdict = "B better"
    else:
        verdict = "no clear difference"

    return {
        "pairs": len(d),
        "mean_diff": m,
        "ci95": [lo, hi],
        "a_wins": int((d > 0).sum()),
        "b_wins": int((d < 0).sum()),
        "verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    a = ap.parse_args()

    runs = load(a.raw)
    if not runs:
        raise SystemExit(f"no finished runs under {a.raw}")

    base = os.path.join(a.raw, "base", "eval", "summary.json")
    S = {
        "start_policy": json.load(open(base)) if os.path.exists(base) else None,
        "practice_seeds": sorted({r["practice"] for r in runs}),
        "train_seeds": sorted({r["seed"] for r in runs}),
        "rules": {},
        "comparisons": {},
    }

    # Per rule: mean and spread over runs.
    for rule in sorted({r["rule"] for r in runs}):
        R = [r for r in runs if r["rule"] == rule]
        m, sd = mean_sd([r["success"] for r in R])
        me, sde = mean_sd([r["success_at_end"] for r in R])
        km, _ = mean_sd([r["kept"] for r in R])
        kf, _ = mean_sd([r["kept_failures"] for r in R])
        S["rules"][rule] = {
            "runs": len(R),
            "success_mean": m,
            "success_sd": sd,
            "success_at_end_mean": me,
            "success_at_end_sd": sde,
            "kept_mean": km,
            "kept_failures_mean": kf,
        }

    # How much of the gap between keeping everything and a perfect judge each rule closes.
    R = S["rules"]
    if "all" in R and "oracle" in R:
        gap = R["oracle"]["success_mean"] - R["all"]["success_mean"]
        for d in R.values():
            d["gap_closed_all_to_oracle"] = (d["success_mean"] - R["all"]["success_mean"]) / gap if gap > 0 else None

    for k in a.k:
        for x, y in [
            (f"judge_top{k}", f"random_top{k}"),
            (f"judge_top{k}", "all"),
            (f"oracle_top{k}", f"judge_top{k}"),
            (f"random_top{k}", "all"),
            (f"judge_yesno_top{k}", f"random_top{k}"),
            (f"qwen9b_top{k}", f"random_top{k}"),
            (f"judge_top{k}", f"qwen9b_top{k}"),
            (f"elephant_bidir_top{k}", f"random_top{k}"),
            (f"elephant_bidir_top{k}", "all"),
            (f"elephant_bidir_top{k}", f"judge_top{k}"),
            (f"elephant_bidir_top{k}", f"qwen9b_top{k}"),
        ]:
            for key in ("success", "success_at_end"):
                c = paired(runs, x, y, key)
                if c:
                    S["comparisons"][f"{x} vs {y} [{key}]"] = c

    os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    json.dump(runs, open(os.path.join(a.out, "runs.json"), "w"), indent=1)
    md = render(S)
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write(md)
    print(md)


def pc(v):
    return "-" if v is None else f"{100 * v:.1f}%"


def pt(v):
    return "-" if v is None else f"{100 * v:.1f}"


def render(S):
    """The summary as Markdown."""
    L = [
        "# Judge for self-training (LIBERO-Object): results",
        "",
        f"Practice seeds: {S['practice_seeds']}; training seeds: {S['train_seeds']}. Each run = retrain on the 5 human "
        "demos per task plus the kept attempts, then 500 evaluation episodes on LIBERO's official start layouts.",
        "",
    ]
    if len(S["practice_seeds"]) == 1:
        L += [
            "Note: only one set of practice attempts, so the spread below is training-seed noise only; it understates "
            'the real run-to-run variation. Set PRACTICE_SEEDS="1 2 3" for a full estimate.',
            "",
        ]
    if S["start_policy"]:
        sp = S["start_policy"]
        L += [
            f"Starting policy (5 demos per task, no retraining): {pc(sp['success'])} "
            f"(standard LIBERO definition: {pc(sp.get('success_at_end'))}).",
            "",
        ]
    L += [
        "| Rule | Runs | Success (mean ± sd) | Standard LIBERO success | Attempts kept | of which failures "
        "| Gap closed (all -> oracle) |",
        "|---|---|---|---|---|---|---|",
    ]
    for rule, d in sorted(S["rules"].items(), key=lambda kv: -(kv[1]["success_mean"] or 0)):
        g = d.get("gap_closed_all_to_oracle")
        gap = "-" if g is None else f"{100 * g:.0f}%"
        L.append(
            f"| {rule} | {d['runs']} | {pc(d['success_mean'])} ± {pt(d['success_sd'])} | "
            f"{pc(d['success_at_end_mean'])} | {d['kept_mean']:.0f} | {d['kept_failures_mean']:.0f} | {gap} |"
        )
    L += [
        "",
        "## Paired comparisons (A vs B, same practice attempts and training seed)",
        "",
        "| Comparison | Pairs | Mean difference (points) | 95% interval | A wins / B wins | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for k, c in S["comparisons"].items():
        ci = f"{100 * c['ci95'][0]:+.1f} to {100 * c['ci95'][1]:+.1f}"
        L.append(
            f"| {k} | {c['pairs']} | {100 * c['mean_diff']:+.1f} | {ci} | {c['a_wins']} / {c['b_wins']} | "
            f"{c['verdict']} |"
        )
    L += [
        "",
        '"success" = the original definition (checked after the arm releases and lifts); "standard LIBERO success" = '
        "checked when the policy stops. The judge's claim holds only if judge_top{k} beats random_top{k}.",
        "",
    ]
    return "\n".join(L)


if __name__ == "__main__":
    main()
