"""Draw the milestone report's PPO figure (success vs PPO iteration for three terminal rewards) from results/.

    python report/make_ppo_figure.py --out milestone/figs/ppo_judge.pdf
    python report/make_ppo_figure.py --repeat --out ppo_with_repeat.pdf    also draw the repeated fine-tuned-judge run
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
RUNS = [
    ("Simulator ground-truth reward", "run_ll/ppo_priv128/log.json", "s", "#555555"),
    ("Zero-shot Elephant-1 judge", "run_p3/results_p3/ll/ppo_judge_elephant-1/log.json", "o", "#e07b39"),
    ("Fine-tuned Elephant-1 judge", "run_p3/results_p3/ll/ppo_judge_merged/log.json", "^", "#2f6fd6"),
]
REPEAT = ("Fine-tuned judge, repeat", "run_p3/results_p3/ll/ppo_judge_ft_l4/log.json", "v", "#7fa8e8")


def curve(path):
    c = json.load(open(os.path.join(R, path)))["curve"]
    return [p["it"] for p in c], [p["success"] for p in c]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ppo_judge.pdf")
    ap.add_argument("--repeat", action="store_true")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    for name, path, m, col in RUNS + ([REPEAT] if a.repeat else []):
        x, y = curve(path)
        ax.plot(x, y, marker=m, markersize=4, linewidth=1.5, color=col, label=name)
        print(f"{name:32s} " + "  ".join(f"{i}:{s:.3f}" for i, s in zip(x, y)))
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("Pick-and-place success")
    ax.set_ylim(0.5, 0.95)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out)
    print("wrote", a.out)
