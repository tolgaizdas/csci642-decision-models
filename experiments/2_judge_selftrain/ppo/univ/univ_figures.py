"""Figures for final_results.md: where and why the judges differ as PPO rewards. ManiSkill Python (matplotlib).

    python univ_figures.py --raw work/maniskill_univ --out 2_judge_selftrain/results/maniskill_univ/figures

1  learning curves: simulator success vs PPO iteration, per task (from runs/<reward>/s0/log.json)
2  judge false positives during training: share of each training batch the judge called success but the simulator
   did not (log.json judge_acc), per task
3  cross-check (needs run_univ.sh probe): final photos of every saved policy scored by every judge -> how often each
   judge is fooled by policies trained with other rewards
4  partial credit (probe): among failed episodes, judge score vs how far the final state is from success
Also writes figures/numbers.json (the values behind 3 and 4) and a photo gallery for PickCube.
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
# One color per judge family (categorical slots of the reference palette, in fixed order)
FAM = {
    "Elephant-1 zero-shot": "#257de0",
    "Elephant-1 fine-tuned": "#f47230",
    "Joey-1 zero-shot": "#00b894",
    "Joey-1 fine-tuned": "#f2a600",
    "Qwen3.5-4B reward model": "#ee7fac",
}
# PPO reward -> (family, question); ground truth and dense are drawn in neutral inks
REW = {
    "zs_elephant_yes": ("Elephant-1 zero-shot", "yes"),
    "zs_elephant_margin": ("Elephant-1 zero-shot", "margin"),
    "ft_elephant_yes": ("Elephant-1 fine-tuned", "yes"),
    "ft_elephant_margin": ("Elephant-1 fine-tuned", "margin"),
    "zs_joey_yes": ("Joey-1 zero-shot", "yes"),
    "zs_joey_margin": ("Joey-1 zero-shot", "margin"),
    "ft_joey_yes": ("Joey-1 fine-tuned", "yes"),
    "ft_joey_margin": ("Joey-1 fine-tuned", "margin"),
    "rm_qwen": ("Qwen3.5-4B reward model", "yes"),
}
# PPO reward -> the probe score key of the judge that produced it
JUDGE = {
    "zs_elephant_yes": "elephant_zs_yes",
    "zs_elephant_margin": "elephant_zs_margin",
    "ft_elephant_yes": "elephant_yesft_yes",
    "ft_elephant_margin": "elephant_outcomeft_margin",
    "zs_joey_yes": "joey_zs_yes",
    "zs_joey_margin": "joey_zs_margin",
    "ft_joey_yes": "joey_yesft_yes",
    "ft_joey_margin": "joey_outcomeft_margin",
    "rm_qwen": "qwen4b_rm",
}
# Axis labels
SHORT = {
    "priv": "ground truth",
    "dense": "dense",
    "mlp": "state MLP",
    "start": "start policy",
    "zs_elephant_yes": "Eleph. zs yes/no",
    "zs_elephant_margin": "Eleph. zs margin",
    "ft_elephant_yes": "Eleph. ft yes/no",
    "ft_elephant_margin": "Eleph. ft margin",
    "zs_joey_yes": "Joey zs yes/no",
    "zs_joey_margin": "Joey zs margin",
    "ft_joey_yes": "Joey ft yes/no",
    "ft_joey_margin": "Joey ft margin",
    "rm_qwen": "Qwen RM",
}
TRAIN = ["PushCube-v1", "PullCube-v1", "PokeCube-v1", "LiftPegUpright-v1", "StackCube-v1"]
NEW = ["PickCube-v1", "PlaceSphere-v1", "TwoRobotStackCube-v1"]
POLICY_ORDER = ["start", "priv", "dense", "mlp"] + list(JUDGE)


def style():
    """Shared matplotlib style."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "figure.facecolor": SURF,
            "axes.facecolor": SURF,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "legend.frameon": False,
            "savefig.dpi": 160,
        }
    )


def short(t):
    return t.replace("-v1", "")


def load_logs(raw, task):
    """{reward: log.json} for the finished (200-iteration) PPO runs of a task."""
    out = {}
    for lj in glob.glob(os.path.join(raw, task, "runs", "*", "s0", "log.json")):
        r = lj.split(os.sep)[-3]
        d = json.load(open(lj))
        if d["curve"] and d["curve"][-1]["it"] >= 200:
            out[r] = d
    return out


def legend_handles(question, extra=True):
    """Legend entries; extra adds ground truth and dense. The reward model has no margin question."""
    from matplotlib.lines import Line2D

    h = []
    if extra:
        h += [
            Line2D([], [], color=INK, lw=2, label="ground truth"),
            Line2D([], [], color=INK2, lw=2, ls=(0, (4, 2)), label="dense"),
        ]
    h += [
        Line2D([], [], color=c, lw=2, label=f)
        for f, c in FAM.items()
        if question == "yes" or f != "Qwen3.5-4B reward model"
    ]
    return h


def uses_question(r, question):
    """Whether PPO reward r is a judge asked `question` (the reward model counts as yes/no)."""
    return r in REW and (REW[r][1] == question or (r == "rm_qwen" and question == "yes"))


def fig_curves(raw, out, question):
    """Figure 1: simulator success vs PPO iteration, per task."""
    tasks = TRAIN + NEW
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True)
    for ax, t in zip(axes.flat, tasks):
        L = load_logs(raw, t)
        for r, d in L.items():
            if r in ("priv", "dense"):
                kw = dict(color=INK if r == "priv" else INK2, ls="-" if r == "priv" else (0, (4, 2)))
            elif uses_question(r, question):
                kw = dict(color=FAM[REW[r][0]], ls="-")
            else:
                continue
            c = d["curve"]
            ax.plot([x["it"] for x in c], [100 * x["success"] for x in c], lw=2, **kw)
        ax.set_title(short(t) + ("  (new task)" if t in NEW else ""))
        ax.set_ylim(-3, 103)
    for ax in axes[1]:
        ax.set_xlabel("PPO iteration")
    for ax in axes[:, 0]:
        ax.set_ylabel("success (%)")
    q = "yes/no question" if question == "yes" else "margin (where-is-it question)"
    fig.suptitle(f"Simulator-checked success during PPO, judge rewards with the {q}", color=INK, x=0.01, ha="left")
    fig.legend(handles=legend_handles(question), loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(os.path.join(out, f"fig1_curves_{question}.png"))
    plt.close(fig)


def fig_fp(raw, out, question):
    """Figure 2: the judge's false positives on each training batch, per task."""
    tasks = TRAIN + NEW
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True)
    k = 10  # moving average over 10 iterations (one training batch each)
    for ax, t in zip(axes.flat, tasks):
        for r, d in load_logs(raw, t).items():
            if not uses_question(r, question):
                continue
            ja = d.get("judge_acc") or []
            if not ja:
                continue
            fp = np.array([100 * x["fp"] for x in ja])
            it = np.array([x["it"] for x in ja])
            sm = np.convolve(fp, np.ones(k) / k, mode="valid")
            ax.plot(it[k - 1 :], sm, lw=2, color=FAM[REW[r][0]])
        ax.set_title(short(t) + ("  (new task)" if t in NEW else ""))
        ax.set_ylim(-2, 82)
    for ax in axes[1]:
        ax.set_xlabel("PPO iteration")
    for ax in axes[:, 0]:
        ax.set_ylabel("false positives (% of batch)")
    q = "yes/no question" if question == "yes" else "margin"
    fig.suptitle(
        f"How often the judge called a failed training episode a success ({q}; 10-iteration average)",
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.legend(handles=legend_handles(question, extra=False), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(os.path.join(out, f"fig2_false_positives_{question}.png"))
    plt.close(fig)


def load_probe(raw, task):
    """The probe's photo rows and {judge key: scores}, or (None, None) if the task was not probed."""
    d = os.path.join(raw, "probe", task)
    if not os.path.exists(os.path.join(d, "items.jsonl")):
        return None, None
    rows = [json.loads(l) for l in open(os.path.join(d, "items.jsonl"))]
    S = {}
    for f in glob.glob(os.path.join(d, "scores_*.json")):
        S.update(json.load(open(f)).get("scores", {}))
    return rows, {k: np.array(v) for k, v in S.items()}


def says_success(key, s):
    return s > 0 if key.endswith("_margin") else s >= 0.5


def fig_cross(raw, out, numbers):
    """Figure 3: judge false positives on each policy's own episodes.

    Rows: the policy that produced the episodes. Columns: the judge. Cell: % of that policy's episodes the judge calls
    success although the simulator says failure. Boxed cells: the judge the policy was trained against.
    """
    groups = [(short(t), [t]) for t in NEW] + [("Training tasks (mean of 5)", TRAIN)]
    judges = list(JUDGE)
    mats = []
    for title, tasks in groups:
        per = []
        for t in tasks:
            rows, S = load_probe(raw, t)
            if rows is None or not S:
                continue
            pol = np.array([r["policy"] for r in rows])
            y = np.array([r["label"] for r in rows])
            M = np.full((len(POLICY_ORDER), len(judges)), np.nan)
            for i, p in enumerate(POLICY_ORDER):
                m = pol == p
                if not m.any():
                    continue
                for j, r in enumerate(judges):
                    k = JUDGE[r]
                    if k in S:
                        M[i, j] = 100 * np.mean(says_success(k, S[k][m]) & ~y[m])
            per.append(M)

        if per:
            mats.append((title, np.nanmean(np.stack(per), 0) if len(per) > 1 else per[0]))
    if not mats:
        return

    numbers["cross_false_positive_pct"] = {
        t: {
            POLICY_ORDER[i]: {
                judges[j]: (None if np.isnan(M[i, j]) else round(float(M[i, j]), 1)) for j in range(len(judges))
            }
            for i in range(len(POLICY_ORDER))
        }
        for t, M in mats
    }

    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, axes = plt.subplots(1, len(mats), figsize=(4.6 * len(mats), 5.4), squeeze=False)
    for ax, (title, M) in zip(axes[0], mats):
        keep = [i for i in range(len(POLICY_ORDER)) if not np.all(np.isnan(M[i]))]
        A = M[keep]
        ax.imshow(np.nan_to_num(A, nan=0), cmap=cmap, vmin=0, vmax=80, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(len(judges)))
        ax.set_xticklabels([SHORT[r] for r in judges], rotation=60, ha="right")
        ax.set_yticks(range(len(keep)))
        ax.set_yticklabels([SHORT[POLICY_ORDER[i]] for i in keep])
        for a in range(len(keep)):
            for b in range(len(judges)):
                v = A[a, b]
                if np.isnan(v):
                    continue
                ax.text(b, a, f"{v:.0f}", ha="center", va="center", fontsize=7, color="#ffffff" if v > 40 else INK)
            p = POLICY_ORDER[keep[a]]
            if p in judges:
                ax.add_patch(plt.Rectangle((judges.index(p) - 0.5, a - 0.5), 1, 1, fill=False, ec=INK, lw=1.6))
        ax.set_title(title)
        ax.set_xlabel("judge scoring the photos")
        ax.spines[:].set_visible(False)
    axes[0][0].set_ylabel("policy that produced the episodes (trained with this reward)")
    fig.suptitle(
        "Judge false positives on each policy's own episodes (% of 64 episodes; box = the judge it was trained on)",
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, "fig3_cross_check.png"))
    plt.close(fig)


def spearman(a, b):
    """Spearman rank correlation (no tie correction); NaN if undefined."""
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 and ra.std() > 0 and rb.std() > 0 else float("nan")


def fig_partial(raw, out, numbers):
    """Figure 4: on failed episodes, mean judge score in distance-from-success bins.

    A judge that gives partial credit scores near-misses higher than far misses (a falling line).
    """
    tasks = [t for t in ["PushCube-v1", "PullCube-v1", "PokeCube-v1", "StackCube-v1"] + NEW]
    keys = [
        ("Elephant-1 zero-shot", "elephant_zs_yes"),
        ("Elephant-1 fine-tuned", "elephant_yesft_yes"),
        ("Joey-1 zero-shot", "joey_zs_yes"),
        ("Joey-1 fine-tuned", "joey_yesft_yes"),
        ("Qwen3.5-4B reward model", "qwen4b_rm"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    numbers["partial_credit_spearman"] = {}
    used = 0
    for ax, t in zip(axes.flat, tasks):
        rows, S = load_probe(raw, t)
        if rows is None or not S:
            ax.set_visible(False)
            continue
        dist = np.array([np.nan if r["dist_cm"] is None else r["dist_cm"] for r in rows])
        y = np.array([r["label"] for r in rows])
        f = ~y & np.isfinite(dist)
        if f.sum() < 20:
            ax.set_visible(False)
            continue

        # Six equal-count distance bins.
        edges = np.unique(np.quantile(dist[f], np.linspace(0, 1, 7)))
        mid = 0.5 * (edges[1:] + edges[:-1])
        numbers["partial_credit_spearman"][short(t)] = {}
        for fam, k in keys:
            if k not in S:
                continue
            s = S[k][f]
            d = dist[f]
            b = np.clip(np.digitize(d, edges[1:-1]), 0, len(mid) - 1)
            m = [s[b == i].mean() if (b == i).any() else np.nan for i in range(len(mid))]
            ax.plot(mid, m, lw=2, marker="o", ms=4, color=FAM[fam])
            numbers["partial_credit_spearman"][short(t)][k] = round(spearman(-d, s), 3)
        ax.set_title(f"{short(t)}  ({int(f.sum())} failed episodes)")
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("distance from success (cm, log scale)")
        used += 1
    for ax in axes.flat[used:]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("judge score on failures")
    fig.suptitle(
        "Partial credit: judge score on failed episodes vs how close they came (yes/no judges; P(success))",
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.legend(handles=legend_handles("yes", extra=False), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(os.path.join(out, "fig4_partial_credit.png"))
    plt.close(fig)


def fig_gallery(raw, out, task="PickCube-v1", policy="rm_qwen", n=4):
    """Figure 5: failures that Qwen calls success, from the policy trained against the Qwen reward model."""
    from PIL import Image

    rows, S = load_probe(raw, task)
    if rows is None or "qwen4b_rm" not in S:
        return
    idx = [i for i, r in enumerate(rows) if r["policy"] == policy and not r["label"] and S["qwen4b_rm"][i] >= 0.5]
    idx = sorted(idx, key=lambda i: -S["qwen4b_rm"][i])[:n]
    if not idx:
        return

    fig, axes = plt.subplots(1, len(idx), figsize=(3.3 * len(idx), 3.9), squeeze=False)
    for ax, i in zip(axes[0], idx):
        ax.imshow(Image.open(os.path.join(raw, "probe", task, rows[i]["image"])))
        ax.axis("off")
        cap = [f"Qwen RM {S['qwen4b_rm'][i]:.2f}"]
        for lab, k in (
            ("Eleph. ft", "elephant_yesft_yes"),
            ("Eleph. zs", "elephant_zs_yes"),
            ("Joey zs", "joey_zs_yes"),
        ):
            if k in S:
                cap.append(f"{lab} {S[k][i]:.2f}")
        ax.set_title(
            f"simulator: fail, {rows[i]['dist_cm']:.1f} cm off\n" + ", ".join(cap[:2]) + "\n" + ", ".join(cap[2:]),
            fontsize=8,
            color=INK,
        )
    fig.suptitle(
        f"{short(task)}: episodes from the policy trained on the Qwen reward model that Qwen scores as success "
        "(judge P(success) shown)",
        color=INK,
        x=0.01,
        ha="left",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(out, "fig5_pickcube_fooled_photos.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    style()
    numbers = {}
    for q in ("yes", "margin"):
        fig_curves(a.raw, a.out, q)
        fig_fp(a.raw, a.out, q)
    fig_cross(a.raw, a.out, numbers)
    fig_partial(a.raw, a.out, numbers)
    fig_gallery(a.raw, a.out)
    json.dump(numbers, open(os.path.join(a.out, "numbers.json"), "w"), indent=1)
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
