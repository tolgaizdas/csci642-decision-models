"""Decide which practice attempts the robot learns from.

    python filters.py --rollouts PRACTICE_DIR --scores JUDGE_DIR/scores.jsonl --out FILTER_DIR --k 1 3 5 --seeds 0 1 2

Every rule picks from the same practice attempts and writes a keep-list JSON {"rule", "keep": [image ids], counts...}
that `libero_bc.py retrain` reads. The k values are fixed up front in config.sh and all are reported.

  all                     every attempt (no judge)
  oracle                  every real success (a perfect judge with no per-task limit)
  judge_top{k}            Elephant-1's k highest-scored attempts per task (outcome question, p_cor)   <- the method
  judge_yesno_top{k}      the same with the yes/no question (p_yes)
  random_top{k}_s{seed}   k random attempts per task, no judge                                     <- the control
  oracle_top{k}_s{seed}   up to k random real successes per task (a perfect judge, same per-task rule)
  judge_t0.5              every attempt scored >= 0.5 (the pre-registered rule; it made things worse)
  <name>_top{k} etc.      the same judge rules with another judge's scores (--extra NAME=scores.jsonl)

Random rules are drawn once per training seed, so their draw-to-draw variation is part of the seed spread.
Judge rules are skipped when --scores is not given.
"""

import argparse
import json
import os
import random
from collections import defaultdict


def write(out, rule, keep, items, label, note):
    """Write one keep-list and return its counts (without the list itself)."""
    by = {it["image"]: it for it in items}
    kept = [by[i] for i in sorted(keep)]
    good = [it for it in kept if it[label]]
    d = {
        "rule": rule,
        "description": note,
        "label": label,
        "kept": len(kept),
        "kept_success": len(good),
        "kept_failures": len(kept) - len(good),
        "tasks_with_kept_success": len({it["task"] for it in good}),
        "keep": [it["image"] for it in kept],
    }
    json.dump(d, open(os.path.join(out, f"{rule}.json"), "w"), indent=1)
    return {k: v for k, v in d.items() if k != "keep"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--scores", default="")
    ap.add_argument(
        "--extra", action="append", default=[], help="NAME=scores.jsonl: judge rules named NAME_top{k} etc."
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument(
        "--label",
        default="success",
        choices=["success", "success_at_end"],
        help="which success definition the perfect-judge rules use (default: the original one)",
    )
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    items = [json.loads(l) for l in open(os.path.join(a.rollouts, "items.jsonl"))]
    by_task = defaultdict(list)
    for it in sorted(items, key=lambda it: it["image"]):
        by_task[it["task"]].append(it)
    L = a.label

    # Rules without a judge.
    O = [
        write(a.out, "all", [it["image"] for it in items], items, L, "every practice attempt"),
        write(a.out, "oracle", [it["image"] for it in items if it[L]], items, L, "every real success"),
    ]

    # Random and perfect-judge controls, one draw per training seed.
    for k in a.k:
        for s in a.seeds:
            rng = random.Random(1000 * k + s)
            keep = [it["image"] for t in sorted(by_task) for it in rng.sample(by_task[t], min(k, len(by_task[t])))]
            note = f"{k} random attempts per task (seed {s}), no judge"
            O.append(write(a.out, f"random_top{k}_s{s}", keep, items, L, note))

            rng = random.Random(2000 * k + s)
            keep = []
            for t in sorted(by_task):
                good = [it for it in by_task[t] if it[L]]
                keep += [it["image"] for it in rng.sample(good, min(k, len(good)))]
            note = f"up to {k} random real successes per task (seed {s})"
            O.append(write(a.out, f"oracle_top{k}_s{s}", keep, items, L, note))

    # Judge rules, for Elephant-1 (--scores) and every --extra judge.
    judges = ([("judge", a.scores)] if a.scores else []) + [tuple(e.split("=", 1)) for e in a.extra]
    for name, path in judges:
        sc = {}
        for line in open(path):
            r = json.loads(line)
            sc[r["image"]] = r
        missing = [it["image"] for it in items if it["image"] not in sc]
        if missing:
            raise SystemExit(f"{len(missing)} practice photos have no {name} score, e.g. {missing[:3]}")

        for key, tag in (("p_cor", name), ("p_yes", f"{name}_yesno")):
            # Highest score first; ties broken by image id so the choice is deterministic.
            for k in a.k:
                keep = [
                    it["image"]
                    for t in sorted(by_task)
                    for it in sorted(by_task[t], key=lambda it: (-sc[it["image"]][key], it["image"]))[:k]
                ]
                note = f"the judge's {k} best attempts per task ({key})"
                O.append(write(a.out, f"{tag}_top{k}", keep, items, L, note))

            keep = [it["image"] for it in items if sc[it["image"]][key] >= 0.5]
            note = f"every attempt with {key} >= 0.5 (pre-registered rule)"
            O.append(write(a.out, f"{tag}_t0.5", keep, items, L, note))

    json.dump(O, open(os.path.join(a.out, "overview.json"), "w"), indent=1)

    print(f"{'rule':24s} {'kept':>5s} {'success':>8s} {'failures':>9s} {'tasks':>6s}")
    for o in O:
        print(
            f"{o['rule']:24s} {o['kept']:5d} {o['kept_success']:8d} {o['kept_failures']:9d} "
            f"{o['tasks_with_kept_success']:6d}"
        )


if __name__ == "__main__":
    main()
