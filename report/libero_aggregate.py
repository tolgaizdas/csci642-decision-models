"""Recompute the LIBERO-Object self-training table (mean over 3 training seeds) from results/.

    python report/libero_aggregate.py
Seed 0 of each filter was evaluated in the first round's folders; seeds 1 and 2 (and all seeds of the top-k filters)
are in seeds_r1/. "Kept (failures)" is how many practice attempts the filter accepted and how many of those failed.
"""
import json
import os
import statistics as st

L = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "run_p4", "results_p4", "libero")
SEED0 = {"base": "eval_mac_bc_k5", "oracle": "oracle/r1/eval_mac_pol", "all": "all/r1/eval",
         "oracle30": "explore_r1/oracle30/eval", "yesno_t0.5": "yesno/r1/eval_mac", "cor_t0.5": "cor/r1/eval_mac",
         "yesno_t0.1": "explore_r1/yesno_t0.1/eval", "cor_t0.1": "explore_r1/cor_t0.1/eval",
         "cor_top3": "seeds_r1/cor_top3_s0/eval", "cor_top5": "seeds_r1/cor_top5_s0/eval"}
KEPT = {"base": None, "oracle": (75, 0), "all": (300, 225), "oracle30": (30, 0), "yesno_t0.5": (26, 5),
        "cor_t0.5": (30, 4), "yesno_t0.1": (40, 14), "cor_t0.1": (49, 8), "cor_top3": (30, 11), "cor_top5": (50, 22)}
NAMES = {"base": "demonstrations only", "all": "all 300 attempts", "yesno_t0.5": "judge yes/no, threshold 0.5",
         "yesno_t0.1": "judge yes/no, threshold 0.1", "cor_t0.5": "judge outcome, threshold 0.5",
         "cor_t0.1": "judge outcome, threshold 0.1", "cor_top3": "judge outcome, best 3 per task",
         "cor_top5": "judge outcome, best 5 per task", "oracle30": "30 true successes", "oracle": "all true successes"}


def success(rel):
    return json.load(open(os.path.join(L, rel, "summary.json")))["success"]


if __name__ == "__main__":
    out = {}
    for k, p0 in SEED0.items():
        v = [success(p0)] + [success(f"seeds_r1/{k}_s{s}/eval") for s in (1, 2)]
        out[k] = {"seeds": v, "mean": st.mean(v), "sd": st.stdev(v), "kept": KEPT[k]}
    gap = out["oracle"]["mean"] - out["all"]["mean"]
    print(f"{'filter':32s} {'kept (failures)':>16s}  seeds                  mean    gap closed vs all")
    for k, r in out.items():
        kept = "-" if r["kept"] is None else f"{r['kept'][0]} ({r['kept'][1]})"
        closed = (r["mean"] - out["all"]["mean"]) / gap
        print(f"{NAMES[k]:32s} {kept:>16s}  {' '.join(f'{x:.3f}' for x in r['seeds'])}  {r['mean']:.3f}  {closed:+.2f}")
