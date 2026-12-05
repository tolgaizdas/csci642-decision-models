"""Step 0: can Elephant-1 pick the best attempt out of a GRPO-sized group? (offline, decision-model environment)

    python groupwise_offline.py --practice PRACTICE_DIR --scores SCORES_JSONL --out OUT [--pointwise-only]

Groups of G attempts at the same task are drawn from Experiment 2's practice attempts. Two judges are compared on them:
  pointwise  each final photo on its own (Experiment 2's p_cor, read from scores.jsonl; no GPU needed)
             pick = the attempt with the highest p_cor, or "none" if that p_cor is below --point-threshold
  groupwise  all G final photos in one request: "Which attempt put the <item> inside the basket?"
             over {attempt 1..G, none of them}; averaged over --orderings random orderings of the photos
             pick = the option with the highest probability
Neither judge sees whether an attempt succeeded.

Limitation: in real GRPO a group shares one start layout. These attempts come from different layouts of the same task.

Writes groups.jsonl (every group, attempt and score) and metrics.json:
  pick_success     groups with at least one success: share where the pick is a real success ("none" counts as wrong)
  top_success      the same, but always picking the top-scored attempt ("none" not allowed)
  none_correct     groups with no success: share where the judge answers "none"
  within_group_auc groups with both: chance that a success scores above a failure in the same group
  noise_to_signal  mean |advantage| in all-failure groups / the same in mixed groups (advantage = score - group mean;
                   lower is better: how much a judge pushes the policy when there is nothing to learn)
  position_mass    groupwise only: average probability given to each display position (uniform = no position bias)
"""
import argparse
import json
import os
import sys

import numpy as np

NONE = "none of the attempts"


def nice(o):
    return o.replace("_", " ").replace("bbq", "BBQ")


def make_groups(items, G, per_task, rng):
    """per task: per_task groups of G distinct attempts at that task"""
    by_task = {}
    for i, it in enumerate(items): by_task.setdefault(it["task"], []).append(i)
    groups = []
    for t in sorted(by_task):
        idx = by_task[t]
        if len(idx) < G: continue
        for _ in range(per_task): groups.append([int(i) for i in rng.choice(idx, G, replace=False)])
    return groups


def ask_group(eng, imgs, target):
    """all photos in one request -> probabilities over [attempt 1..G (display order), none]"""
    from qev.schema import SystemOneRequest
    state = ("Camera images of a robot workspace on the floor, with grocery items and a wicker basket, each taken at the "
             "end of a different attempt at the same task.\n"
             + "\n".join(f"Attempt {k + 1}: <image:{k + 1}>" for k in range(len(imgs))))
    opts = [f"attempt {k + 1}" for k in range(len(imgs))] + [NONE]
    req = SystemOneRequest.model_validate({"state": state, "questions": {"best": {
        "type": "choice", "instructions": f"Which attempt put the {nice(target)} inside the basket?",
        "criteria": {o: None for o in opts}}}})
    resp, _ = eng.decide(req, media=[{"type": "image", "image": im} for im in imgs])
    p = resp.answers["best"].probabilities
    return np.array([float(p[o]) for o in opts])


def groupwise_scores(eng, imgs, target, orderings, rng):
    """average over random display orderings -> (q per attempt in original order, q_none, mass per display position)"""
    G = len(imgs)
    q, qn, pos = np.zeros(G), 0.0, np.zeros(G)
    for _ in range(orderings):
        perm = rng.permutation(G)               # display position k shows attempt perm[k]
        p = ask_group(eng, [imgs[j] for j in perm], target)
        q[perm] += p[:G]; qn += p[G]; pos += p[:G]
    return q / orderings, qn / orderings, pos / orderings


def summarize(groups, key, none_key):
    """metrics for one judge; key gives per-attempt scores, none_key the group's "none" decision"""
    pick_ok, top_ok, none_ok, aucs, adv_fail, adv_mixed = [], [], [], [], [], []
    for g in groups:
        y, s = np.array(g["success"], bool), np.array(g[key], float)
        pick = None if g[none_key] else int(np.argmax(s))
        if y.any():
            pick_ok.append(pick is not None and bool(y[pick]))
            top_ok.append(bool(y[int(np.argmax(s))]))
        else: none_ok.append(pick is None)
        a = np.abs(s - s.mean()).mean()
        if y.all() or not y.any():
            if not y.any(): adv_fail.append(a)
        else:
            pos, neg = s[y], s[~y]
            aucs.append(float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))
            adv_mixed.append(a)
    m = lambda v: float(np.mean(v)) if v else None
    return {"pick_success": m(pick_ok), "top_success": m(top_ok), "n_groups_with_success": len(pick_ok),
            "none_correct": m(none_ok), "n_groups_all_fail": len(none_ok),
            "within_group_auc": m(aucs), "n_mixed_groups": len(aucs),
            "noise_to_signal": (m(adv_fail) / m(adv_mixed)) if adv_fail and adv_mixed and m(adv_mixed) > 0 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", required=True, help="Experiment 2 practice dir (items.jsonl, img/)")
    ap.add_argument("--scores", required=True, help="Experiment 2 judge scores.jsonl (pointwise p_cor)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="baselabs/elephant-1")
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--groups-per-task", type=int, default=20)
    ap.add_argument("--orderings", type=int, default=2)
    ap.add_argument("--point-threshold", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pointwise-only", action="store_true", help="skip the groupwise judge (no GPU needed)")
    a = ap.parse_args()

    items = [json.loads(l) for l in open(os.path.join(a.practice, "items.jsonl"))]
    pc = {s["image"]: s["p_cor"] for s in map(json.loads, open(a.scores))}
    missing = [it["image"] for it in items if it["image"] not in pc]
    if missing: sys.exit(f"{len(missing)} attempts have no pointwise score, e.g. {missing[:3]}")
    rng = np.random.default_rng(a.seed)
    groups = make_groups(items, a.G, a.groups_per_task, rng)

    eng = None
    if not a.pointwise_only:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "2_judge_selftrain", "src"))
        import judge                            # Experiment 2's engine loader, so both judges run the same model setup
        from PIL import Image
        eng = judge.load_engine(a.model)

    os.makedirs(a.out, exist_ok=True)
    rows, pos_mass = [], []
    for gi, g in enumerate(groups):
        its = [items[i] for i in g]
        target = its[0]["target"]
        r = {"group": gi, "task": its[0]["task"], "target": target, "images": [it["image"] for it in its],
             "success": [bool(it["success"]) for it in its], "p_cor": [pc[it["image"]] for it in its]}
        r["point_none"] = max(r["p_cor"]) < a.point_threshold
        if eng is not None:
            imgs = [Image.open(os.path.join(a.practice, it["image"])).convert("RGB") for it in its]
            q, qn, pos = groupwise_scores(eng, imgs, target, a.orderings, rng)
            r.update(q=[float(v) for v in q], q_none=float(qn), group_none=bool(qn >= q.max()))
            pos_mass.append(pos)
        rows.append(r)
        if (gi + 1) % 20 == 0: print(f"{gi + 1}/{len(groups)} groups", file=sys.stderr)

    with open(os.path.join(a.out, "groups.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    M = {"model": a.model, "G": a.G, "n_groups": len(rows), "orderings": a.orderings, "seed": a.seed,
         "share_groups_with_success": float(np.mean([any(r["success"]) for r in rows])),
         "pointwise": dict(summarize(rows, "p_cor", "point_none"), threshold=a.point_threshold)}
    if eng is not None:
        M["groupwise"] = summarize(rows, "q", "group_none")
        M["groupwise"]["position_mass"] = [float(v) for v in np.mean(pos_mass, axis=0)]
    json.dump(M, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps(M))


if __name__ == "__main__":
    main()
