"""Score held-out simulator-labelled ManiSkill photos (ms_ppo.py photos --out D; D/test) with a trained reward model and,
optionally, the zero-shot Elephant-1 judge, so both are measured on the same photos. Decision-model environment, GPU.

    python ms_rm_eval.py --data D/test --rm RM_DIR [--elephant baselabs/elephant-1] --out results.json
    python ms_rm_eval.py --data D/test --decision NAME=MODEL [--decision cfg:NAME=MODEL ...] --out results.json
      (each decision model answers both judge questions; cfg: = dmrobot3d's configured engine, as Joey is served)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def metrics(y, ys, p, pred):
    return dict(acc=float((pred == y).mean()), fp=float((pred & ~y).mean()), fn=float((~pred & y).mean()),
                auc=auc(y, p), acc_stacked=float((pred == ys).mean()), fp_stacked=float((pred & ~ys).mean()),
                fn_stacked=float((~pred & ys).mean()), auc_stacked=auc(ys, p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--rm", default=None)
    ap.add_argument("--elephant", default=None); ap.add_argument("--task", default="StackCube-v1")
    ap.add_argument("--decision", action="append", default=[], help="NAME=MODEL or cfg:NAME=MODEL (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from PIL import Image
    rows = [json.loads(l) for l in open(os.path.join(a.data, "items.jsonl"))]
    imgs = [Image.open(os.path.join(a.data, r["image"])).convert("RGB") for r in rows]
    y = np.array([r["label"] for r in rows]); ys = np.array([r["stacked"] for r in rows])
    res = dict(n=len(rows), pos_rate=float(y.mean()), stacked_rate=float(ys.mean()))
    if a.rm:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "dmrobot3d"))
        import torch
        from reward_model import RewardScorer
        sc = RewardScorer(a.rm)
        p = np.array(sc.score(imgs, [r["q"] for r in rows], [r.get("scene") for r in rows]))
        res["qwen4b_rm"] = metrics(y, ys, p, p >= 0.5)
        del sc; torch.cuda.empty_cache()
    decisions = [("elephant", a.elephant, False)] if a.elephant else []
    for d in a.decision:
        cfg = d.startswith("cfg:"); name, model = d[4 if cfg else 0:].split("=", 1)
        decisions.append((name, model, cfg))
    if decisions:
        sys.path.insert(0, HERE)
        import torch
        from ms_ppo import TASKS
        from qev.mm_engine import MMDecisionEngine, local_model_dir
        from qev.schema import SystemOneRequest
        spec = TASKS[a.task]
        req = SystemOneRequest.model_validate({"state": spec["state"], "questions": {
            q: {"type": "choice", "instructions": spec["instructions"][q], "criteria": {o: None for o in opts}}
            for q, opts in spec["questions"].items()}})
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
            res[f"{name}_yes"] = metrics(y, ys, py, py >= 0.5)
            res[f"{name}_margin"] = metrics(y, ys, pm, pm > 0)
            res[f"{name}_model"] = dict(model=model, engine="configured" if cfg else "plain")
            print(name, json.dumps({k: round(v, 3) for k, v in res[f"{name}_yes"].items()}),
                  json.dumps({k: round(v, 3) for k, v in res[f"{name}_margin"].items()}), flush=True)
            del eng; torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
