"""Single-decision accuracy and batch-size-1 latency on the evaluation set (no closed loop).

    python offline_eval.py --policy dm:baselabs/elephant-1 --data DATA/eval.jsonl --out OFFLINE/elephant_zs.jsonl
    python offline_eval.py --policy vllm:think:Qwen/Qwen3.5-4B --data DATA/eval.jsonl --n 300 --n_lat 8 --out OFFLINE/qwen4b_think.jsonl

A decision is correct if the chosen option is in the simulator's set of correct options.
Decision models are timed on every call (after 10 warm-up calls). vLLM runs the whole set batched for accuracy and
times the first --n_lat items one at a time; those timings feed the latency model in summarize_offline.py.
Output: first line = summary, then one line per decision.
"""

import argparse
import json
import os
import time

import numpy as np

from policies import VLLMPolicy, make_policy


def item_from_record(rec, obs, root):
    """Turn a dataset record into a policy item for the given observation mode."""
    from PIL import Image

    m = "image" if obs == "image" else "text"
    it = {
        "id": rec["id"],
        "family": rec["family"],
        "kind": rec["kind"],
        "valid": rec["valid"],
        "obs": obs,
        "state": rec[f"state_{m}"],
        "instructions": rec[f"instructions_{m}"],
        "options": rec[f"options_{m}"],
    }

    if obs == "both":
        it["state"] = rec["state_text"].replace(
            "\n\nCoordinates",
            "\n\nCamera image (top-down view from behind the robot; "
            "the robot's left is the image's left): <image:1>\n\nCoordinates",
            1,
        )
    if obs in ("image", "both"):
        it["image"] = Image.open(os.path.join(root, rec["image"])).convert("RGB")
    return it


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--obs", default="image", choices=["image", "text", "both"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=None, help="only the first n decisions (the thinking model is slow)")
    ap.add_argument("--n_lat", type=int, default=40, help="vLLM: decisions timed one at a time")
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    root = os.path.dirname(os.path.abspath(a.data))
    recs = [json.loads(l) for l in open(a.data)][: a.n]
    items = [item_from_record(r, a.obs, root) for r in recs]
    policy = make_policy(a.policy, gpu_util=a.gpu_util)

    t0 = time.time()
    if isinstance(policy, VLLMPolicy):
        res = policy.decide(items)
        timed = policy.decide(items[: a.n_lat], timed=True)
        lat = [r[1] for r in timed]
        res = [(r[0], (lat[i] if i < len(lat) else None), r[2], r[3], r[4]) for i, r in enumerate(res)]
    else:
        policy.decide(items[:10])  # warm-up (CUDA graphs)
        res = policy.decide(items)
        lat = [r[1] for r in res]
    wall = time.time() - t0

    out = []
    for it, r in zip(items, res):
        out.append(
            {
                "id": it["id"],
                "family": it["family"],
                "kind": it["kind"],
                "choice": r[0],
                "correct": r[0] in it["valid"],
                "parse_fail": r[0] is None,
                "latency_s": r[1],
                "ntok": r[3],
                "probs": None if r[2] is None else [float(x) for x in r[2]],
                "valid": it["valid"],
                "text": r[4],
            }
        )

    lat_ok = [l for l in lat if l is not None][3:] or lat  # drop the first 3 timed calls as warm-up
    s = {
        "policy": a.policy,
        "obs": a.obs,
        "n": len(out),
        "acc": float(np.mean([o["correct"] for o in out])),
        "parse_fail": float(np.mean([o["parse_fail"] for o in out])),
        "lat_median_s": float(np.median(lat_ok)),
        "lat_p90_s": float(np.percentile(lat_ok, 90)),
        "mean_out_tokens": float(np.mean([o["ntok"] for o in out])),
        "wall_s": wall,
    }
    by = {}
    for o in out:
        by.setdefault(o["family"], []).append(o["correct"])
    s["by_family"] = {f: float(np.mean(v)) for f, v in sorted(by.items())}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write(json.dumps(s) + "\n")
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(json.dumps(s, indent=1))
