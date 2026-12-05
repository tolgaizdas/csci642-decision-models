"""A judge grades the final photo of every practice attempt (decision-model environment, GPU).

    python judge.py --rollouts PRACTICE_DIR --model baselabs/elephant-1 --out JUDGE_DIR
    python judge.py --rollouts PRACTICE_DIR --model Qwen/Qwen3.5-9B --kind vlm --out JUDGE_DIR   # baseline

The judge sees only the photo, the items in the scene and which item was commanded, never whether the attempt
succeeded. It answers two questions per photo:
  yes/no   "Is the <item> inside the basket?"                              score p_yes = P(yes)
  outcome  "Which item is inside the basket?" (every item + "nothing")     score p_cor = P(commanded item)
The reported result uses the outcome question (p_cor).

Options:
  --kind vlm     a general VLM asked the same questions zero-shot (vlm_judges.ZeroShotVLM)
  --batch N      decision models: N photos per forward pass (batched_decision.py); 0 = one photo per decide() call
  --configured   serve the decision model with the attention its readout.json asks for (block-bidirectional)

Writes scores.jsonl (one line per photo) and metrics.json (how well each score separates successes from failures,
plus timing for loading, warm-up and inference).
"""

import argparse
import json
import os
import time

import numpy as np

from batched_decision import BatchedDecisionJudge, check_attention, load_engine

STATE = "Camera image of a robot workspace on the floor, with grocery items and a wicker basket: <image:1>"
NOTHING = "nothing, the basket is empty"


def nice(o):
    return o.replace("_", " ").replace("bbq", "BBQ")


def auc(y, s):
    """Probability that a random success scores higher than a random failure (ties count half)."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def ask(eng, img, target, scene):
    """Both questions about one photo in one forward pass -> (p_yes, {item or 'none': P(inside the basket)})."""
    from qev.schema import SystemOneRequest

    opts = {nice(o): o for o in scene}
    opts[NOTHING] = "none"
    req = SystemOneRequest.model_validate(
        {
            "state": STATE,
            "questions": {
                "yn": {
                    "type": "choice",
                    "instructions": f"Is the {nice(target)} inside the basket?",
                    "criteria": {"yes": None, "no": None},
                },
                "oc": {
                    "type": "choice",
                    "instructions": "Which item is inside the basket?",
                    "criteria": {k: None for k in opts},
                },
            },
        }
    )
    resp, _ = eng.decide(req, media=[{"type": "image", "image": img}])

    p_yes = float(resp.answers["yn"].probabilities["yes"])
    p_items = {opts[k]: float(v) for k, v in resp.answers["oc"].probabilities.items()}
    return p_yes, p_items


def ask_batched(sc, imgs, items):
    """The same two questions, asked in batches (a general VLM or BatchedDecisionJudge) -> [(p_yes, {item: P})]."""
    reqs, maps = [], []
    for it in items:
        opts = {nice(o): o for o in it["scene"]}
        opts[NOTHING] = "none"
        reqs.append(
            dict(
                state=STATE,
                questions={"yn": ["yes", "no"], "oc": list(opts)},
                instructions={
                    "yn": f"Is the {nice(it['target'])} inside the basket?",
                    "oc": "Which item is inside the basket?",
                },
            )
        )
        maps.append(opts)

    answers = sc.score(imgs, reqs)
    return [(r["yn"]["yes"], {m[k]: v for k, v in r["oc"].items()}) for r, m in zip(answers, maps)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="decision", choices=["decision", "vlm"])
    ap.add_argument(
        "--batch",
        type=int,
        default=0,
        help="photos per forward pass (0: decision models one at a time through decide(); the VLM uses 16)",
    )
    ap.add_argument("--configured", action="store_true", help="decision models: honor the checkpoint's readout.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from PIL import Image

    os.makedirs(a.out, exist_ok=True)
    items = [json.loads(l) for l in open(os.path.join(a.rollouts, "items.jsonl"))]
    t_start = time.perf_counter()
    imgs = [Image.open(os.path.join(a.rollouts, it["image"])).convert("RGB") for it in items]
    t_images = time.perf_counter()

    # Load the judge. Decision models first get a behavioural check of which attention they actually run.
    attention = None
    if a.kind == "vlm":
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ppo", "maniskill"))
        from vlm_judges import ZeroShotVLM

        sc = ZeroShotVLM(a.model, batch=a.batch or 16)

        def run(I, T):
            return ask_batched(sc, I, T)

    else:
        eng = load_engine(a.model, a.configured)
        attention = check_attention(eng, imgs[0])
        if a.configured and attention["attention"] != "block_bidirectional":
            raise SystemExit(f"--configured but the checkpoint did not load block-bidirectional attention: {attention}")
        print("attention check passed:", json.dumps(attention), flush=True)

        if a.batch:
            sc = BatchedDecisionJudge(eng, a.batch)

            def run(I, T):
                return ask_batched(sc, I, T)

        else:

            def run(I, T):
                return [ask(eng, img, it["target"], it["scene"]) for img, it in zip(I, T)]

    t_loaded = time.perf_counter()

    # Warm up on the first batch, then time inference over all photos.
    batch = a.batch or (16 if a.kind == "vlm" else 1)
    import torch

    run(imgs[:batch], items[:batch])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_warm = time.perf_counter()
    answers = run(imgs, items)
    torch.cuda.synchronize()
    t_done = time.perf_counter()

    timing = dict(
        gpu=torch.cuda.get_device_name(0),
        photos=len(items),
        batch=batch,
        read_images_sec=t_images - t_start,
        load_model_sec=t_loaded - t_images,
        warmup_sec=t_warm - t_loaded,
        inference_sec=t_done - t_warm,
        sec_per_photo=(t_done - t_warm) / len(items),
        total_sec=t_done - t_start,
        peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30,
    )
    print("timing:", json.dumps(timing), flush=True)

    S = []
    for it, (py, pd) in zip(items, answers):
        pc = pd.get(it["target"], 0.0)
        S.append(
            dict(
                image=it["image"],
                task=it["task"],
                success=it["success"],
                success_at_end=it.get("success_at_end"),
                p_yes=py,
                p_cor=pc,
                outcome_probs=pd,
            )
        )
    with open(os.path.join(a.out, "scores.jsonl"), "w") as f:
        for s in S:
            f.write(json.dumps(s) + "\n")

    # How well each score separates real successes from failures.
    y = np.array([s["success"] for s in S])
    M = {
        "n": len(S),
        "success_rate": float(y.mean()),
        "model": a.model,
        "kind": a.kind,
        "batch": batch,
        "configured": a.configured,
        "attention": attention,
        "timing": timing,
    }
    for k in ("p_yes", "p_cor"):
        sc = np.array([s[k] for s in S])
        yh = sc >= 0.5
        M[k] = {
            "auc": auc(y, sc),
            "acc_at_0.5": float((yh == y).mean()),
            "false_pos_rate_at_0.5": float(yh[~y].mean()) if (~y).any() else None,
            "false_neg_rate_at_0.5": float((~yh[y]).mean()) if y.any() else None,
        }
    json.dump(M, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(M))


if __name__ == "__main__":
    main()
