"""Check batched decision-model scoring against decide(), and time the judges the same way (GPU).

    python bench_judges.py --rollouts PRACTICE_DIR --out DIR --judge NAME=KIND:MODEL [--judge ...]

KIND is one of
  decision       MMDecisionEngine (judge.py's default)
  decision_cfg   ConfiguredMMDecisionEngine (the checkpoint's readout.json)
  vlm            a general VLM (ZeroShotVLM)

Every judge answers judge.py's two questions on the same photos. Decision models run three ways: decide() (one photo
per call), batched with 1 photo and batched with --batch photos; the VLM runs with 1 and --batch photos. For each way
we report seconds per photo (model loading and warm-up excluded), peak GPU memory, AUC against the simulator's
success, and for decision models how far the batched probabilities are from decide()'s.
Writes DIR/bench.json (with every photo's scores).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ppo", "maniskill"))
from batched_decision import BatchedDecisionJudge, load_engine
from judge import ask, ask_batched, auc


def timed(fn, imgs, items):
    """Run fn on all photos after a warm-up -> (answers, seconds per photo, peak GPU GB)."""
    import torch

    fn(imgs[:16], items[:16])  # warm-up: kernels, graphs and allocator
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    answers = fn(imgs, items)
    torch.cuda.synchronize()
    return answers, (time.perf_counter() - t0) / len(imgs), torch.cuda.max_memory_allocated() / 2**30


def scores(answers, items):
    """(p_yes array, p_cor array) from judge answers."""
    p_yes = np.array([py for py, _ in answers])
    p_cor = np.array([pd.get(it["target"], 0.0) for (_, pd), it in zip(answers, items)])
    return p_yes, p_cor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", action="append", required=True, help="NAME=KIND:MODEL")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    import torch

    items = [json.loads(l) for l in open(os.path.join(a.rollouts, "items.jsonl"))]
    items.sort(key=lambda it: it["image"])
    if a.limit:
        items = items[: a.limit]
    imgs = [Image.open(os.path.join(a.rollouts, it["image"])).convert("RGB") for it in items]
    y = np.array([it["success"] for it in items])

    os.makedirs(a.out, exist_ok=True)
    res = dict(
        n=len(items), gpu=torch.cuda.get_device_name(0), batch=a.batch, images=[it["image"] for it in items], judges={}
    )

    for spec in a.judge:
        name, rest = spec.split("=", 1)
        kind, model = rest.split(":", 1)

        # Time every way of running this judge (each lambda is called right away inside timed()).
        ways = {}
        if kind == "vlm":
            from vlm_judges import ZeroShotVLM

            sc = ZeroShotVLM(model, batch=1)
            for b in (1, a.batch):
                sc.batch = b
                ways[f"batch{b}"] = timed(lambda I, T: ask_batched(sc, I, T), imgs, items)
            del sc
        else:
            eng = load_engine(model, configured=kind == "decision_cfg")
            ways["decide"] = timed(
                lambda I, T: [ask(eng, i, t["target"], t["scene"]) for i, t in zip(I, T)], imgs, items
            )
            for b in (1, a.batch):
                sc = BatchedDecisionJudge(eng, b)
                ways[f"batch{b}"] = timed(lambda I, T: ask_batched(sc, I, T), imgs, items)
            del eng, sc

        # Quality per way, and agreement with decide() for decision models.
        out = dict(kind=kind, model=model, ways={})
        ref = scores(ways["decide"][0], items) if "decide" in ways else None
        for way, (answers, sec, gb) in ways.items():
            py, pc = scores(answers, items)
            d = dict(
                sec_per_photo=sec,
                peak_gb=gb,
                auc_yes=auc(y, py),
                auc_outcome=auc(y, pc),
                p_yes=py.tolist(),
                p_cor=pc.tolist(),
            )
            if ref is not None and way != "decide":
                diff = np.abs(np.concatenate([py - ref[0], pc - ref[1]]))
                flips = ((py >= 0.5) != (ref[0] >= 0.5)).sum() + ((pc >= 0.5) != (ref[1] >= 0.5)).sum()
                d.update(
                    max_diff_from_decide=float(diff.max()),
                    mean_diff_from_decide=float(diff.mean()),
                    verdicts_changed_at_0_5=int(flips),
                )
            out["ways"][way] = d

            line = (
                f"{name:14s} {way:8s} {sec:7.3f} s/photo {gb:5.1f} GB  "
                f"AUC yes/no {d['auc_yes']:.3f}  outcome {d['auc_outcome']:.3f}"
            )
            if "max_diff_from_decide" in d:
                line += f"  max diff from decide() {d['max_diff_from_decide']:.4f}"
            print(line, flush=True)

        res["judges"][name] = out
        json.dump(res, open(os.path.join(a.out, "bench.json"), "w"), indent=1)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
