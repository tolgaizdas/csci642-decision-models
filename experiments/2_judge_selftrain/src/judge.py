"""Elephant-1 grades the final photo of every practice attempt (decision-model environment, GPU).

    python judge.py --rollouts PRACTICE_DIR --model baselabs/elephant-1 --out JUDGE_DIR

Two questions per photo, both answered in one forward pass. The judge sees only the photo, the names of the items in
the scene and which item was commanded; it never sees whether the attempt succeeded.
  yes/no   "Is the <item> inside the basket?"                                 score p_yes = P(yes)
  outcome  "Which item is inside the basket?" over every item + "nothing"     score p_cor = P(commanded item)
The outcome question ("contrastive outcome reward", p_cor) is the one the reported result uses.
Writes scores.jsonl (one line per photo) and metrics.json (how well each score separates real successes from failures).
"""
import argparse
import json
import os

import numpy as np

STATE = "Camera image of a robot workspace on the floor, with grocery items and a wicker basket: <image:1>"
NOTHING = "nothing, the basket is empty"


def nice(o):
    return o.replace("_", " ").replace("bbq", "BBQ")


def auc(y, s):
    """probability that a random success scores higher than a random failure (ties count half)"""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def load_engine(model):
    from qev.mm_engine import MMDecisionEngine, local_model_dir
    return MMDecisionEngine(local_model_dir(model), device="cuda:0", cuda_graphs=True, gpu_preprocess=True)


def ask(eng, img, target, scene):
    """both questions about one photo in one forward pass -> (p_yes, {item or 'none': P(item is inside the basket)})"""
    from qev.schema import SystemOneRequest
    opts = {nice(o): o for o in scene}; opts[NOTHING] = "none"
    req = SystemOneRequest.model_validate({"state": STATE, "questions": {
        "yn": {"type": "choice", "instructions": f"Is the {nice(target)} inside the basket?", "criteria": {"yes": None, "no": None}},
        "oc": {"type": "choice", "instructions": "Which item is inside the basket?", "criteria": {k: None for k in opts}}}})
    resp, _ = eng.decide(req, media=[{"type": "image", "image": img}])
    return float(resp.answers["yn"].probabilities["yes"]), {opts[k]: float(v) for k, v in resp.answers["oc"].probabilities.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from PIL import Image
    eng = load_engine(a.model)
    os.makedirs(a.out, exist_ok=True)
    items = [json.loads(l) for l in open(os.path.join(a.rollouts, "items.jsonl"))]
    S = []
    for it in items:
        img = Image.open(os.path.join(a.rollouts, it["image"])).convert("RGB")
        py, pd = ask(eng, img, it["target"], it["scene"])
        pc = pd.get(it["target"], 0.0)
        S.append(dict(image=it["image"], task=it["task"], success=it["success"], success_at_end=it.get("success_at_end"),
                      p_yes=py, p_cor=pc, outcome_probs=pd))
    with open(os.path.join(a.out, "scores.jsonl"), "w") as f:
        for s in S: f.write(json.dumps(s) + "\n")
    y = np.array([s["success"] for s in S])
    M = {"n": len(S), "success_rate": float(y.mean()), "model": a.model}
    for k in ("p_yes", "p_cor"):
        sc = np.array([s[k] for s in S]); yh = sc >= 0.5
        M[k] = {"auc": auc(y, sc), "acc_at_0.5": float((yh == y).mean()),
                "false_pos_rate_at_0.5": float(yh[~y].mean()) if (~y).any() else None,
                "false_neg_rate_at_0.5": float((~yh[y]).mean()) if y.any() else None}
    json.dump(M, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(M))


if __name__ == "__main__":
    main()
