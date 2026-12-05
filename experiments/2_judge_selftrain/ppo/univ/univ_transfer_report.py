"""Transfer test for the universal judges (run_univ.sh --variant xfer).

The trained judges are retrained without the held-out tasks, then compared on those tasks with
  (a) the same judges trained on every task, and
  (b) the zero-shot decision models, which never saw any task.
Reports held-out photo accuracy and one-seed PPO. Standard library only.
"""

import argparse
import json
import os
import statistics

# (trained-judge PPO reward, its zero-shot counterpart, held-out accuracy key of the trained judge,
#  held-out accuracy key of the zero-shot judge, row label)
ROWS = [
    ("rm_qwen", None, "qwen4b_rm", None, "Qwen3.5-4B reward model"),
    ("ft_elephant_yes", "zs_elephant_yes", "elephant_yesft_yes", "elephant_zs_yes", "Elephant-1, yes/no"),
    (
        "ft_elephant_margin",
        "zs_elephant_margin",
        "elephant_outcomeft_margin",
        "elephant_zs_margin",
        "Elephant-1, margin",
    ),
    ("ft_joey_yes", "zs_joey_yes", "joey_yesft_yes", "joey_zs_yes", "Joey-1, yes/no"),
    ("ft_joey_margin", "zs_joey_margin", "joey_outcomeft_margin", "joey_zs_margin", "Joey-1, margin"),
]

# Reference PPO runs shown above the judge rows
REFERENCES = [
    ("priv", "reference: ground truth (simulator, 0/1)"),
    ("dense", "reference: ManiSkill dense reward"),
]


def short(t):
    return t.replace("-v1", "")


def heldout(d, t, k):
    """Held-out accuracy of judge key k on task t from results dir d, or None."""
    p = os.path.join(d, f"heldout_{t}.json")
    if not k or not os.path.exists(p):
        return None
    v = json.load(open(p)).get(k)
    return v["acc"] if v else None


def curve(raw, t, runs, r):
    """(final success, mean success over the evaluations), or None if the run is unfinished."""
    if not r:
        return None
    d = os.path.join(raw, t, runs, r, "s0")
    if not os.path.exists(os.path.join(d, "policy.pt")):
        return None
    c = [x["success"] for x in json.load(open(os.path.join(d, "log.json")))["curve"]]
    return c[-1], statistics.mean(c)


def pct(x):
    return "" if x is None else f"{100 * x:.1f}"


def final_and_mean(c):
    return f"{pct(c[0])} / {pct(c[1])}" if c else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--main", required=True, help="main results dir (all tasks)")
    ap.add_argument("--results", required=True, help="this variant's results dir")
    ap.add_argument("--runs", required=True, help="this variant's run dir name under each task (runs_xfer)")
    ap.add_argument("--holdout", nargs="+", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    a = ap.parse_args()

    out = dict(holdout=a.holdout, train=a.train, heldout={}, ppo={})
    L = [
        "# Transfer to held-out tasks (one PPO seed)",
        "",
        f"Trained judges retrained on {', '.join(short(t) for t in a.train)} only, then used on the held-out tasks "
        f"{', '.join(short(t) for t in a.holdout)}. Compared with the same judges trained on every task, and with the "
        "zero-shot decision models (trained on none). The state MLP is left out: its input layout and task one-hot "
        "do not exist for an unseen task.",
        "",
        "## Held-out photo accuracy (%)",
        "",
        "| Judge | Task | Zero-shot | Trained on all tasks | Trained without this task | Training tasks, mean (without) |",
        "|---|---|---|---|---|---|",
    ]
    # Held-out photo accuracy.
    for _, _, k, zk, name in ROWS:
        tr = [heldout(a.results, t, k) for t in a.train]
        tr = [x for x in tr if x is not None]
        train_mean = pct(statistics.mean(tr)) if tr else ""
        for t in a.holdout:
            row = {
                "zero_shot": heldout(a.main, t, zk),
                "all_tasks": heldout(a.main, t, k),
                "without": heldout(a.results, t, k),
            }
            out["heldout"].setdefault(name, {})[t] = row
            cells = [pct(row["zero_shot"]), pct(row["all_tasks"]), pct(row["without"]), train_mean]
            L.append(f"| {name} | {short(t)} | " + " | ".join(cells) + " |")

    # PPO on the held-out tasks.
    L += [
        "",
        "## PPO on the held-out tasks: success at the end of training / mean over the training curve (%)",
        "",
        "| Reward | Task | Zero-shot | Trained on all tasks | Trained without this task |",
        "|---|---|---|---|---|",
    ]
    for t in a.holdout:
        s = json.load(open(os.path.join(a.raw, t, "start.json")))["success"]
        for r0, lab in REFERENCES:
            c = curve(a.raw, t, "runs", r0)
            L.append(f"| {lab} | {short(t)} | {final_and_mean(c)} | | |")
        for r, zr, _, _, name in ROWS:
            cs = {
                "zero_shot": curve(a.raw, t, "runs", zr),
                "all_tasks": curve(a.raw, t, "runs", r),
                "without": curve(a.raw, t, a.runs, r),
            }
            out["ppo"].setdefault(name, {})[t] = cs
            L.append(f"| {name} | {short(t)} | " + " | ".join(final_and_mean(c) for c in cs.values()) + " |")
        L.append(f"| *start policy* | {short(t)} | {pct(s)} | | |")
    L.append("")

    os.makedirs(a.results, exist_ok=True)
    json.dump(out, open(os.path.join(a.results, "summary.json"), "w"), indent=1)
    open(os.path.join(a.results, "summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
