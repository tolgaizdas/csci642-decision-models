"""Summarize the universal-judge ManiSkill experiment (run_univ.sh).

Reports the start policies, held-out judge accuracy per task, and one-seed PPO results per task and reward.
Standard library only.
"""

import argparse
import glob
import json
import os
import statistics

# PPO reward -> the held-out key (ms_rm_eval.py) of the judge that produced it
JUDGE_OF = {
    "zs_elephant_yes": "elephant_zs_yes",
    "zs_elephant_margin": "elephant_zs_margin",
    "zs_joey_yes": "joey_zs_yes",
    "zs_joey_margin": "joey_zs_margin",
    "rm_qwen": "qwen4b_rm",
    "rm_qwen9b": "qwen9b_rm",
    "mlp": "mlp_rm",
    "ft_elephant_yes": "elephant_yesft_yes",
    "ft_elephant_margin": "elephant_outcomeft_margin",
    "ft_joey_yes": "joey_yesft_yes",
    "ft_joey_margin": "joey_outcomeft_margin",
    "vlm_yes": "qwen_zs_yes",
    "vlm_margin": "qwen_zs_margin",
    "ft_qwen_yes": "qwen_yesft_yes",
    "ft_qwen_margin": "qwen_outcomeft_margin",
    "roboreward": "roboreward_progress",
}

# PPO reward -> its row label in the report (also the row order)
LABELS = {
    "priv": "ground truth (simulator, 0/1)",
    "dense": "ManiSkill dense shaped reward",
    "zs_elephant_yes": "Elephant-1 zero-shot, yes/no",
    "zs_elephant_margin": "Elephant-1 zero-shot, margin",
    "zs_joey_yes": "Joey-1 zero-shot, yes/no",
    "zs_joey_margin": "Joey-1 zero-shot, margin",
    "rm_qwen": "Qwen3.5-4B reward model (pooled labels)",
    "rm_qwen9b": "Qwen3.5-9B reward model (pooled labels)",
    "mlp": "state MLP reward model (pooled labels, privileged state)",
    "ft_elephant_yes": "Elephant-1 fine-tuned (pooled), yes/no",
    "ft_elephant_margin": "Elephant-1 fine-tuned (pooled), margin",
    "ft_joey_yes": "Joey-1 fine-tuned (pooled), yes/no",
    "ft_joey_margin": "Joey-1 fine-tuned (pooled), margin",
    "vlm_yes": "Qwen3.5-4B zero-shot (general VLM), yes/no",
    "vlm_margin": "Qwen3.5-4B zero-shot (general VLM), margin",
    "roboreward": "RoboReward-8B zero-shot, progress score",
    "ft_qwen_yes": "Qwen3.5-4B fine-tuned (pooled), yes/no",
    "ft_qwen_margin": "Qwen3.5-4B fine-tuned (pooled), margin",
}


def short(t):
    return t.replace("-v1", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    a = ap.parse_args()

    # Collect start policies, held-out judge accuracy and finished PPO runs.
    out = dict(start={}, heldout={}, ppo={})
    for t in a.tasks:
        sj = os.path.join(a.raw, t, "start.json")
        if os.path.exists(sj):
            out["start"][t] = json.load(open(sj))

        hj = os.path.join(a.results, f"heldout_{t}.json")
        if os.path.exists(hj):
            out["heldout"][t] = json.load(open(hj))
        # Judges evaluated in separate jobs; the main file wins if a key is in both.
        for pj in sorted(glob.glob(os.path.join(a.results, "parts", f"{t}_*.json"))):
            for k, v in json.load(open(pj)).items():
                out["heldout"].setdefault(t, {}).setdefault(k, v)

        rd = os.path.join(a.raw, t, "runs")
        for r in sorted(os.listdir(rd)) if os.path.isdir(rd) else []:
            lj = os.path.join(rd, r, "s0", "log.json")
            if not os.path.exists(os.path.join(rd, r, "s0", "policy.pt")):
                continue  # unfinished
            c = json.load(open(lj))["curve"]
            out["ppo"].setdefault(r, {})[t] = dict(start=c[0]["success"], final=c[-1]["success"], it=c[-1]["it"])

    os.makedirs(a.results, exist_ok=True)
    json.dump(out, open(os.path.join(a.results, "summary.json"), "w"), indent=1)

    # Markdown report.
    L = [
        "# Universal judges across ManiSkill3 tasks (one PPO seed)",
        "",
        "## Start policies",
        "",
        "| Task | Start policy | Success at the end of the episode | Usable |",
        "|---|---|---|---|",
    ]
    for t in a.tasks:
        s = out["start"].get(t)
        if s:
            usable = "yes" if s["usable"] else "**no**"
            L.append(f"| {short(t)} | {s['source']} | {100 * s['success']:.1f}% | {usable} |")
        else:
            L.append(f"| {short(t)} | pending |  |  |")

    tasks = [t for t in a.tasks if t in out["heldout"]]
    if tasks:
        held = out["heldout"]
        # Every judge key that has an accuracy, in first-seen order.
        keys = [k for t in tasks for k, v in held[t].items() if isinstance(v, dict) and "acc" in v]
        keys = list(dict.fromkeys(keys))
        L += [
            "",
            "## Held-out judge accuracy (balanced photos: about 45% successes per task)",
            "",
            "Accuracy = the judge's verdict (score >= 0.5, or margin > 0) agrees with ManiSkill's success check.",
            "",
            "| Judge | " + " | ".join(short(t) for t in tasks) + " | Mean |",
            "|---|" + "---|" * (len(tasks) + 1),
        ]
        for k in keys:
            cells = [f"{100 * held[t][k]['acc']:.1f}" if k in held[t] else "" for t in tasks]
            v = [held[t][k]["acc"] for t in tasks if k in held[t]]
            L.append(f"| {k} | " + " | ".join(cells) + f" | {100 * statistics.mean(v):.1f} |")

    if out["ppo"]:
        L += [
            "",
            "## PPO: simulator-checked success at the end of training (one seed, 500 evaluation episodes)",
            "",
            "| Reward | " + " | ".join(short(t) for t in a.tasks) + " | Mean gain |",
            "|---|" + "---|" * (len(a.tasks) + 1),
        ]
        start = [f"{100 * out['start'][t]['success']:.1f}" if t in out["start"] else "" for t in a.tasks]
        L.append("| start policy | " + " | ".join(start) + " | |")
        for r in [r for r in LABELS if r in out["ppo"]]:
            row = out["ppo"][r]
            cells = [f"{100 * row[t]['final']:.1f}" if t in row else "" for t in a.tasks]
            gain = [row[t]["final"] - row[t]["start"] for t in a.tasks if t in row]
            L.append(f"| {LABELS[r]} | " + " | ".join(cells) + f" | {100 * statistics.mean(gain):+.1f} |")

    L.append("")
    open(os.path.join(a.results, "summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
