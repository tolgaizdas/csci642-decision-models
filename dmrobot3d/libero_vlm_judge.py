"""General-VLM judge baseline for LIBERO-Object rollouts (plain transformers, GPU).

Same two questions as libero_judge.py (the decision-model judge), asked the way a general VLM is normally used as a
success detector: a chat prompt, then the probability of the answer token(s) at the first generated position.
    yes/no:  "... Is the alphabet soup inside the basket? Answer with yes or no."      score = P(yes) / (P(yes)+P(no))
    outcome: "... Which item is inside the basket? A. ... G. nothing ... Answer with the letter only."
             score = P(letter of the commanded item), renormalised over the option letters

    python libero_vlm_judge.py --images DIR --items roll/items.jsonl --model Qwen/Qwen3-VL-8B-Instruct --out DIR
"""
import argparse
import json
import os
import string

import numpy as np
import torch

from libero_judge import auc, nice

CTX = "This is a camera image of a robot workspace on the floor, with grocery items and a wicker basket."


def first_ids(tok, words):
    ids = set()
    for w in words:
        for v in (w, " " + w):
            t = tok.encode(v, add_special_tokens=False)
            if t: ids.add(t[0])
    return sorted(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--items", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda:0").eval()
    tok = proc.tokenizer
    YES, NO = first_ids(tok, ["yes", "Yes", "YES"]), first_ids(tok, ["no", "No", "NO"])

    @torch.no_grad()
    def next_logp(img, text):
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}]
        x = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
        return torch.log_softmax(model(**x).logits[0, -1].float(), -1)

    def mass(lp, ids): return float(torch.logsumexp(lp[ids], 0).exp())

    os.makedirs(a.out, exist_ok=True)
    items = [json.loads(l) for l in open(a.items)]
    S = []
    for n, it in enumerate(items):
        img = Image.open(os.path.join(a.images, it["image"])).convert("RGB")
        lp = next_logp(img, f"{CTX} Is the {nice(it['target'])} inside the basket? Answer with yes or no.")
        py, pn = mass(lp, YES), mass(lp, NO)
        opts = list(it["scene"]) + ["none"]
        L = string.ascii_uppercase[:len(opts)]
        q = "\n".join(f"{l}. {nice(o) if o != 'none' else 'nothing, the basket is empty'}" for l, o in zip(L, opts))
        lp2 = next_logp(img, f"{CTX} Which item is inside the basket?\n{q}\nAnswer with the letter only.")
        pl = np.array([mass(lp2, first_ids(tok, [l])) for l in L]); cover = float(pl.sum()); pl = pl / max(cover, 1e-12)
        pd = {o: float(p) for o, p in zip(opts, pl)}
        S.append(dict(image=it["image"], success=it["success"], task=it["task"], p_yes=py / max(py + pn, 1e-12),
                      yn_mass=py + pn, p_cor=pd[it["target"]], letter_mass=cover, pd=pd))
        if n % 50 == 0: print(n, S[-1]["p_yes"], S[-1]["p_cor"], S[-1]["yn_mass"], S[-1]["letter_mass"], flush=True)
    with open(os.path.join(a.out, "scores.jsonl"), "w") as f:
        for s in S: f.write(json.dumps(s) + "\n")
    json.dump({s["image"]: s["p_yes"] for s in S}, open(os.path.join(a.out, "filter_yesno.json"), "w"))
    json.dump({s["image"]: s["p_cor"] for s in S}, open(os.path.join(a.out, "filter_cor.json"), "w"))
    y = np.array([s["success"] for s in S])
    M = {"n": len(S), "pos_rate": float(y.mean()), "model": a.model,
         "mean_yn_mass": float(np.mean([s["yn_mass"] for s in S])), "mean_letter_mass": float(np.mean([s["letter_mass"] for s in S]))}
    for k in ("yesno", "cor"):
        sc = np.array([s["p_yes" if k == "yesno" else "p_cor"] for s in S]); yh = sc >= 0.5
        M[k] = {"acc": float((yh == y).mean()), "auc": auc(y, sc), "precision": float(y[yh].mean()) if yh.any() else None,
                "accepted": int(yh.sum()), "fn_rate": float((~yh[y]).mean())}
    json.dump(M, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(M))


if __name__ == "__main__":
    main()
