"""Summarize completed SkillTable-3D PPO runs, separately from the LIBERO results. Standard library only."""

import argparse
import json
from pathlib import Path
import statistics


def collect(runs):
    """One row per finished run (a run directory with policy.pt and a final evaluation)."""
    rows = []
    for path in sorted(Path(runs).glob("*/s*/log.json")):
        if not (path.parent / "policy.pt").is_file():
            continue
        log = json.loads(path.read_text())
        args, curve = log["args"], log["curve"]
        expected = 0 if args["reward"] == "none" else args["iters"]
        if not curve or curve[-1]["it"] != expected:
            raise ValueError(f"{path}: final policy has no evaluation at iteration {expected}")
        rows.append(
            dict(
                method=path.parent.parent.name,
                seed=args["seed"],
                args=args,
                initial=curve[0]["success"],
                final=curve[-1]["success"],
                gain=curve[-1]["success"] - curve[0]["success"],
                curve=curve,
                **({"final_stacked": curve[-1]["stacked"]} if "stacked" in curve[-1] else {}),
                judge_acc=log.get("judge_acc", []),
            )
        )
    return rows


def summarize(rows):
    """Mean and sd over seeds per method; refuses to pool runs with different settings."""
    groups = {}
    for row in rows:
        groups.setdefault(row["method"], []).append(row)

    result = {}
    # Refuse to pool different budgets or judge models under one method label.
    settings = ("init", "demos_from", "judge", "reward", "iters", "eps", "eval_n", "eval_every", "bc_w", "lr")
    for method, group in sorted(groups.items()):
        if len({r["seed"] for r in group}) != len(group):
            raise ValueError(f"{method}: duplicate PPO seeds")
        for key in settings:
            if len({json.dumps(r["args"].get(key), sort_keys=True) for r in group}) > 1:
                raise ValueError(f"{method}: mixed {key} settings; report these runs separately")

        stats = {"n": len(group), "seeds": [r["seed"] for r in group], "args": group[0]["args"]}
        for key in ("initial", "final", "gain", "final_stacked"):
            if not all(key in r for r in group):
                continue
            vals = [r[key] for r in group]
            stats[key] = {"mean": statistics.mean(vals), "sd": statistics.stdev(vals) if len(vals) > 1 else None}
        result[method] = stats
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--libero", action="store_true", help="LIBERO-Object PPO (libero_ppo.py) instead of SkillTable-3D")
    ap.add_argument(
        "--maniskill", action="store_true", help="ManiSkill3 StackCube PPO (ms_ppo.py) instead of SkillTable-3D"
    )
    a = ap.parse_args()

    rows = collect(a.runs)
    if not rows:
        raise SystemExit(f"No completed PPO runs in {a.runs}")
    summary = summarize(rows)

    if a.libero:
        title = "LIBERO-Object"
        where = "LIBERO's official 50 start layouts x 10 tasks (the 500 episodes of the filtered-BC results)"
    elif a.maniskill:
        title = "ManiSkill3 StackCube-v1"
        where = "500 fixed StackCube layouts (ManiSkill's official success check after release + lift)"
    else:
        title = "SkillTable-3D"
        where = "the fixed held-out scene seeds starting at 900000"

    lines = [
        f"# Experiment 2: {title} judge-reward PPO",
        "",
        f"Simulator-checked success on {where}. "
        "Numbers are percentages; sd is across PPO seeds sharing one BC initialization.",
        "",
        "| Reward | Seeds | BC init | Final success (mean ± sd) | Gain (points) |"
        + (" Final stacked (mean ± sd) |" if a.maniskill else ""),
        "|---|---|---|---|---|" + ("---|" if a.maniskill else ""),
    ]
    for method, stats in summary.items():
        sd = stats["final"]["sd"]
        spread = f" ± {100 * sd:.1f}" if sd is not None else " (one seed)"
        row = (
            f"| {method} | {stats['n']} | {100 * stats['initial']['mean']:.1f} | "
            f"{100 * stats['final']['mean']:.1f}{spread} | {100 * stats['gain']['mean']:+.1f} |"
        )
        # "Stacked": red cube on green and released, without the GPU-jitter static test.
        if a.maniskill and "final_stacked" in stats:
            st = stats["final_stacked"]
            row += f" {100 * st['mean']:.1f}" + (f" ± {100 * st['sd']:.1f}" if st["sd"] is not None else "") + " |"
        lines.append(row)

    note = "Judge-reward runs use model scores for training; simulator checks supply evaluation and diagnostics. "
    if not (a.libero or a.maniskill):
        note += f"These {title} results are separate from the LIBERO filtered-BC results. "
    note += "Different methods may have different configured budgets; inspect summary.json before comparing them."
    lines += ["", note, ""]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
