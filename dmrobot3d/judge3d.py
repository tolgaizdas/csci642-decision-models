"""Decision models as success judges for the learned controller (reward models for RL).

    python judge3d.py gen  --policies runs_ll/bc40,runs_ll/dagger5,runs_ll/bc20 --seed0 400000 --n 1500 --out judge3d/train
    python judge3d.py gen  ... --seed0 500000 --n 400 --out judge3d/test
    python judge3d.py rows judge3d/train judge3d/train_onejev.jsonl            (OneJev training rows, yes/no choice)
    python judge3d.py eval judge3d/test --judge qev:baselabs/elephant-1 [--mode choice|noul] --out results_judge/elephant.json
Each rollout = the learned controller (stochastic) picking one object and placing it at a commanded destination.
Questions: the commanded destination (label = privileged success) plus one other destination (counterfactual), so the
set has both kinds of yes and no.
"""
import argparse
import json
import os
import random
import sys
from multiprocessing import get_context

import numpy as np
import torch

from ll_rl import JUDGE_STATE, Judge, question, rl_episode


def _gen(args):
    seed, pol = args
    sd = torch.load(os.path.join(pol, "policy.pt"))
    e = rl_episode(seed, sd, stochastic=True, want_img=True)
    rng = random.Random(seed)
    qs = [(e["dest"], e["success"], "commanded")]
    others = [d for d in e["truth"] if d != e["dest"]]
    pos = [d for d in others if e["truth"][d]]
    if pos and rng.random() < 0.5: qs.append((rng.choice(pos), True, "other"))
    elif others: d = rng.choice(others); qs.append((d, e["truth"][d], "other"))
    return dict(seed=seed, policy=os.path.basename(pol), oid=e["oid"], img=e["img"], pick=e["pick"], truth=e["truth"],
                qs=[dict(dest=d, q=question(e["oid"], d), label=bool(l), kind=k) for d, l, k in qs])


def gen(a):
    from PIL import Image
    pols = a.policies.split(",")
    os.makedirs(f"{a.out}/img", exist_ok=True)
    jobs = [(a.seed0 + i, pols[i % len(pols)]) for i in range(a.n)]
    n = 0
    with get_context("spawn").Pool(a.procs) as pool, open(f"{a.out}/items.jsonl", "w") as f:
        for r in pool.imap(_gen, jobs, chunksize=2):
            p = f"img/{r['seed']}.png"
            Image.fromarray(r.pop("img")).save(f"{a.out}/{p}")
            for k, q in enumerate(r.pop("qs")):
                f.write(json.dumps({"id": f"{r['seed']}-{k}", "image": p, **r, **q}) + "\n"); n += 1
    print("judge items", n)


def outcome_rows(a):
    """one 'where is object N now?' row per image: every possible location is an option, the target is spread over the
    true ones (the same options, in the same order, that ll_rl's cor / cor_margin reward asks at PPO time)"""
    from ll_rl import outcome_options, outcome_question
    seen, n = set(), 0
    with open(a.dst, "w") as f:
        for l in open(f"{a.src}/items.jsonl"):
            r = json.loads(l)
            if r["image"] in seen: continue
            seen.add(r["image"])
            if "truth" not in r: raise SystemExit("items.jsonl has no 'truth' field: regenerate it with judge3d.py gen")
            opts = outcome_options(list(r["truth"]))
            true = [o["desc"] for o in opts if r["truth"][o["key"]]]
            if not true: continue
            f.write(json.dumps({"id": f"judge-outcome-{r['seed']}", "task": "skilltable3d_judge_outcome", "source": "skilltable3d",
                                "split": "train", "state": JUDGE_STATE,
                                "question": {"type": "choice", "instructions": outcome_question(r["oid"]),
                                             "criteria": {o["desc"]: None for o in opts}},
                                "target": {d: 1.0 / len(true) for d in true},
                                "media": [{"type": "image", "path": r["image"], "h": 384, "w": 512}]}) + "\n"); n += 1
    print("outcome rows", n)


def rows(a):
    if getattr(a, "kind", "yesno") == "outcome": return outcome_rows(a)
    with open(a.dst, "w") as f:
        for l in open(f"{a.src}/items.jsonl"):
            r = json.loads(l)
            ans = "yes" if r["label"] else "no"
            f.write(json.dumps({"id": "judge-" + r["id"], "task": "skilltable3d_judge", "source": "skilltable3d", "split": "train",
                                "state": JUDGE_STATE,
                                "question": {"type": "choice", "instructions": r["q"], "criteria": {"yes": None, "no": None}},
                                "target": {ans: 1.0}, "media": [{"type": "image", "path": r["image"], "h": 384, "w": 512}]}) + "\n")


def auc(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, float)
    pos, neg = p[y], p[~y]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def mc_options(it):
    from ll_rl import outcome_options
    return outcome_options(list(it["truth"]))


def evaluate(a):
    from PIL import Image
    from tasks3d import oid_num
    from ll_rl import JUDGE_STATE
    J = Judge(a.judge)
    items = [json.loads(l) for l in open(f"{a.data}/items.jsonl")]
    P, cache, PD = [], {}, []
    for it in items:
        img = Image.open(f"{a.data}/{it['image']}").convert("RGB")
        if a.mode == "mc":   # one forward pass over all outcomes per image; reward = P(asked outcome)
            if it["image"] not in cache:
                opts = mc_options(it)
                if a.perm: opts = opts[::-1]   # option-order robustness check
                q = {"state": JUDGE_STATE, "image": img, "options": opts,
                     "instructions": f"Where is object {oid_num(it['oid'])} now? Choose its location."}
                probs = J.be.decide([q])[0][2]
                cache[it["image"]] = {o["key"]: float(p) for o, p in zip(opts, probs)}
            P.append(cache[it["image"]].get(it["dest"], 0.0)); PD.append(cache[it["image"]])
        else:
            P.append(J.p_yes(img, it["q"], a.mode))
    y = np.array([it["label"] for it in items]); p = np.array(P); yh = p >= 0.5
    res = {"judge": a.judge, "mode": a.mode, "n": len(items), "pos_rate": float(y.mean()), "acc": float((yh == y).mean()),
           "bal_acc": float(0.5 * (yh[y].mean() + (~yh[~y]).mean())), "auc": auc(y, p),
           "fp_rate": float(yh[~y].mean()), "fn_rate": float((~yh[y]).mean()), "by_kind": {}}
    for k in ("commanded", "other"):
        m = np.array([it["kind"] == k for it in items])
        res["by_kind"][k] = {"n": int(m.sum()), "acc": float((yh[m] == y[m]).mean()), "auc": auc(y[m], p[m])}
    for k in ("tray", "on", "table"):
        m = np.array([(it["dest"].startswith("on:") and k == "on") or (it["dest"] == "table" and k == "table")
                      or (it["dest"].startswith("r") and k == "tray") for it in items])
        if m.any(): res["by_kind"][k] = {"n": int(m.sum()), "acc": float((yh[m] == y[m]).mean()), "auc": auc(y[m], p[m])}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({**res, "p": P, "pd": PD}, open(a.out, "w"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("--policies", required=True); g.add_argument("--seed0", type=int, required=True)
    g.add_argument("--n", type=int, default=400); g.add_argument("--procs", type=int, default=8); g.add_argument("--out", required=True)
    r = sub.add_parser("rows"); r.add_argument("src"); r.add_argument("dst")
    r.add_argument("--kind", default="yesno", choices=["yesno", "outcome"], help="outcome: 'where is object N now?' rows")
    e = sub.add_parser("eval"); e.add_argument("data"); e.add_argument("--judge", required=True)
    e.add_argument("--mode", default="choice", choices=["choice", "noul", "mc"]); e.add_argument("--out", required=True)
    e.add_argument("--perm", action="store_true", help="mc: reverse the option order")
    a = ap.parse_args()
    {"gen": gen, "rows": rows, "eval": evaluate}[a.cmd](a)
