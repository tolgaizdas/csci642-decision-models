"""Score held-out simulator-labelled ManiSkill photos with several judges, so all are measured on the same photos.

Decision-model environment, GPU. The photos come from `ms_ppo.py photos --out D` (use D/test).

    python ms_rm_eval.py --data D/test --rm RM_DIR [--elephant baselabs/elephant-1] --out results.json
    python ms_rm_eval.py --data D/test --decision NAME=MODEL [--decision cfg:NAME=MODEL ...] --out results.json
    python ms_rm_eval.py --data D/test --vlm NAME=MODEL --roboreward NAME=MODEL --out results.json

Result keys:
  <rm_name>                   the trained reward model
  NAME_yes, NAME_margin       a decision model (cfg: = dmrobot3d's configured engine, as Joey is served) or a VLM
  NAME_progress               RoboReward-8B: expected 1-5 score for the AUC, P(score 5) >= 0.5 as its verdict
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def auc(y, s):
    """Probability that a random success scores higher than a random failure (ties count half)."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def metrics(y, ys, p, pred):
    """Verdict accuracy and AUC against both success (y) and jitter-free stacking (ys)."""
    return dict(
        acc=float((pred == y).mean()),
        fp=float((pred & ~y).mean()),
        fn=float((~pred & y).mean()),
        auc=auc(y, p),
        acc_stacked=float((pred == ys).mean()),
        fp_stacked=float((pred & ~ys).mean()),
        fn_stacked=float((~pred & ys).mean()),
        auc_stacked=auc(ys, p),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--rm", default=None)
    ap.add_argument("--rm_name", default="qwen4b_rm", help="result key for --rm")
    ap.add_argument("--elephant", default=None)
    ap.add_argument("--task", default="StackCube-v1")
    ap.add_argument("--decision", action="append", default=[], help="NAME=MODEL or cfg:NAME=MODEL (repeatable)")
    ap.add_argument("--vlm", action="append", default=[], help="NAME=MODEL: a general VLM, zero-shot (repeatable)")
    ap.add_argument("--roboreward", action="append", default=[], help="NAME=MODEL: RoboReward-8B (repeatable)")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N photos (smoke tests)")
    ap.add_argument(
        "--save_scores", action="store_true", help="also keep every photo's raw score: res['scores'][judge]"
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from PIL import Image

    rows = [json.loads(l) for l in open(os.path.join(a.data, "items.jsonl"))]
    if a.limit:
        rows = rows[: a.limit]
    imgs = [Image.open(os.path.join(a.data, r["image"])).convert("RGB") for r in rows]
    y = np.array([r["label"] for r in rows])
    ys = np.array([r["stacked"] for r in rows])
    res = dict(n=len(rows), pos_rate=float(y.mean()), stacked_rate=float(ys.mean()))

    def put(key, p, pred):
        """Record metrics, plus the raw per-photo scores (items.jsonl order) with --save_scores."""
        res[key] = metrics(y, ys, p, pred)
        if a.save_scores:
            res.setdefault("scores", {})[key] = [round(float(v), 5) for v in p]

    def show(name, *keys, extra=None):
        """Print rounded metrics of the given result keys on one line."""
        parts = [json.dumps({k: round(v, 3) for k, v in res[key].items()}) for key in keys]
        print(name, *parts, *([extra] if extra else []), flush=True)

    # Trained reward model.
    if a.rm:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "dmrobot3d"))
        import torch
        from reward_model import RewardScorer

        sc = RewardScorer(a.rm)
        p = np.array(sc.score(imgs, [r["q"] for r in rows], [r.get("scene") for r in rows]))
        put(a.rm_name, p, p >= 0.5)
        del sc
        torch.cuda.empty_cache()

    # Decision models: both judge questions in one decide() call per photo.
    decisions = [("elephant", a.elephant, False)] if a.elephant else []
    for d in a.decision:
        cfg = d.startswith("cfg:")
        name, model = d[4 if cfg else 0 :].split("=", 1)
        decisions.append((name, model, cfg))
    if decisions:
        sys.path.insert(0, HERE)
        import torch
        from ms_ppo import TASKS
        from qev.mm_engine import MMDecisionEngine, local_model_dir
        from qev.schema import SystemOneRequest

        spec = TASKS[a.task]
        req = SystemOneRequest.model_validate(
            {
                "state": spec["state"],
                "questions": {
                    q: {"type": "choice", "instructions": spec["instructions"][q], "criteria": {o: None for o in opts}}
                    for q, opts in spec["questions"].items()
                },
            }
        )
        c = spec["correct"]["oc"]
        for name, model, cfg in decisions:
            if cfg:
                sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "dmrobot3d"))
                from configured_mm_engine import ConfiguredMMDecisionEngine

                eng = ConfiguredMMDecisionEngine(local_model_dir(model), device="cuda:0", gpu_preprocess=True)
            else:
                eng = MMDecisionEngine(local_model_dir(model), device="cuda:0", cuda_graphs=True, gpu_preprocess=True)
            py, pm = [], []
            for im in imgs:
                resp, _ = eng.decide(req, media=[{"type": "image", "image": im}])
                py.append(float(resp.answers["yn"].probabilities[spec["correct"]["yn"]]))
                d = {k: float(v) for k, v in resp.answers["oc"].probabilities.items()}
                pm.append(d[c] - max(v for k, v in d.items() if k != c))
            py, pm = np.array(py), np.array(pm)
            put(f"{name}_yes", py, py >= 0.5)
            put(f"{name}_margin", pm, pm > 0)
            res[f"{name}_model"] = dict(model=model, engine="configured" if cfg else "plain")
            show(name, f"{name}_yes", f"{name}_margin")
            del eng
            torch.cuda.empty_cache()

    # Off-the-shelf judges.
    if a.vlm or a.roboreward:
        sys.path.insert(0, HERE)
        import time
        import torch
        from ms_ppo import TASKS
        from vlm_judges import RoboReward, ZeroShotVLM, progress

        spec = TASKS[a.task]
        c = spec["correct"]["oc"]
        for name, model in (d.split("=", 1) for d in a.vlm):
            sc, t0 = ZeroShotVLM(model), time.time()
            P = sc.score(imgs, [spec] * len(imgs))
            py = np.array([d["yn"][spec["correct"]["yn"]] for d in P])
            pm = np.array([d["oc"][c] - max(v for k, v in d["oc"].items() if k != c) for d in P])
            put(f"{name}_yes", py, py >= 0.5)
            put(f"{name}_margin", pm, pm > 0)
            res[f"{name}_model"] = dict(model=model, kind="zero-shot VLM", sec_per_photo=(time.time() - t0) / len(imgs))
            show(name, f"{name}_yes", f"{name}_margin")
            del sc
            torch.cuda.empty_cache()
        for name, model in (d.split("=", 1) for d in a.roboreward):
            sc, t0 = RoboReward(model), time.time()
            R = sc.score(imgs, [spec["task"]] * len(imgs))
            pg, p5 = map(np.array, zip(*[progress(r["p"]) for r in R]))
            put(f"{name}_progress", pg, p5 >= 0.5)
            res[f"{name}_model"] = dict(
                model=model,
                kind="RoboReward",
                digit_mass=float(np.mean([r["mass"] for r in R])),
                mean_progress=float(pg.mean()),
                sec_per_photo=(time.time() - t0) / len(imgs),
            )
            show(name, f"{name}_progress", extra=json.dumps(res[f"{name}_model"]))
            del sc
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
