"""Decision-model judges for LIBERO-Object rollouts (OneJev venv, GPU).

    python libero_judge.py --rollouts lib/r1/roll --model baselabs/elephant-1 --out lib/r1/judge_elephant
writes  scores.jsonl (per image: P(yes), outcome distribution), filter_yesno.json, filter_cor.json, filter_cormargin.json
(score >= 0.5 accepts) and metrics.json (judge vs the benchmark's own success check).
yes/no:   "Is the alphabet soup inside the basket?"                       reward = P(yes)
outcome:  "Which item is inside the basket?" over the scene's items + "nothing"  reward = P(commanded item)  (COR)
"""
import argparse
import json
import os

import numpy as np

STATE = "Camera image of a robot workspace on the floor, with grocery items and a wicker basket: <image:1>"


def nice(o):
    return o.replace("_", " ").replace("bbq", "BBQ")


def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from PIL import Image
    from qev.mm_engine import MMDecisionEngine, local_model_dir
    from qev.schema import SystemOneRequest
    eng = MMDecisionEngine(local_model_dir(a.model), device="cuda:0", cuda_graphs=True, gpu_preprocess=True)
    os.makedirs(a.out, exist_ok=True)
    items = [json.loads(l) for l in open(os.path.join(a.rollouts, "items.jsonl"))]
    S = []
    for it in items:
        img = Image.open(os.path.join(a.rollouts, it["image"])).convert("RGB")
        objs = [o for o in it["scene"]]
        opts = {nice(o): o for o in objs}; opts["nothing, the basket is empty"] = "none"
        req = SystemOneRequest.model_validate({"state": STATE, "questions": {
            "yn": {"type": "choice", "instructions": f"Is the {nice(it['target'])} inside the basket?", "criteria": {"yes": None, "no": None}},
            "oc": {"type": "choice", "instructions": "Which item is inside the basket?", "criteria": {k: None for k in opts}}}})
        resp, _ = eng.decide(req, media=[{"type": "image", "image": img}])
        py = float(resp.answers["yn"].probabilities["yes"])
        pd = {opts[k]: float(v) for k, v in resp.answers["oc"].probabilities.items()}
        pc = pd.get(it["target"], 0.0); pm = pc - max(v for k, v in pd.items() if k != it["target"])
        S.append(dict(image=it["image"], success=it["success"], task=it["task"], p_yes=py, p_cor=pc, margin=pm, pd=pd))
    with open(os.path.join(a.out, "scores.jsonl"), "w") as f:
        for s in S: f.write(json.dumps(s) + "\n")
    json.dump({s["image"]: s["p_yes"] for s in S}, open(os.path.join(a.out, "filter_yesno.json"), "w"))
    json.dump({s["image"]: s["p_cor"] for s in S}, open(os.path.join(a.out, "filter_cor.json"), "w"))
    json.dump({s["image"]: (s["margin"] + 1) / 2 for s in S}, open(os.path.join(a.out, "filter_cormargin.json"), "w"))
    y = np.array([s["success"] for s in S])
    M = {"n": len(S), "pos_rate": float(y.mean())}
    for k, sc in (("yesno", [s["p_yes"] for s in S]), ("cor", [s["p_cor"] for s in S]), ("cormargin", [(s["margin"] + 1) / 2 for s in S])):
        sc = np.array(sc); yh = sc >= 0.5
        M[k] = {"acc": float((yh == y).mean()), "auc": auc(y, sc), "fp_rate": float(yh[~y].mean()) if (~y).any() else None,
                "fn_rate": float((~yh[y]).mean()) if y.any() else None, "precision": float(y[yh].mean()) if yh.any() else None,
                "accepted": int(yh.sum())}
    json.dump(M, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(M))


if __name__ == "__main__":
    main()
