"""Choosing among generated continuous actions: language-specified placement in SkillTable-3D.

The robot holds an object and must put it down at a spot described in language ("to the left of the red can",
"between the blue ball and the green block", ...). A proposal step samples K candidate spots on the free table,
draws them on the camera image as lettered markers, and a policy picks one letter. Iterative refinement (as in
PIVOT, Nasiriany et al. 2024): later rounds resample candidates around the previous round's choices, weighted by the
policy's probabilities when it has them. Success = the final spot satisfies the relation (geometry, in cm) and does
not collide with another object.

    python pivot3d.py --backend qev:OmniJev/OneJev1.6-4B --n 200 --rounds 3 --k 8 --out results3d/pivot/onejev4b.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
from PIL import ImageDraw

from sim3d import Sim, from_cm, to_cm, SIZE_M
from tasks3d import XC, YC, Obj3, World3, _font, _objs

LET = "ABCDEFGHIJKLMNOP"
REL = ["left", "right", "front", "behind", "between"]


def label(o):
    return f"{o.color} {o.name}"


def make_scene(seed):
    rng = random.Random(seed)
    objs = _objs(rng, rng.randint(4, 6))
    held = Obj3("h", rng.choice(["block", "ball", "can"]), rng.choice(["red", "green", "blue", "yellow", "purple", "orange"]), "medium", "")
    w = World3(objs, [], rng)
    for o in w.objs.values():
        o.x, o.y = w.free_spot(); o.loc = "table"
    rel = rng.choice(REL)
    others = list(w.objs.values())
    if rel == "between":
        pairs = [(a, b) for a in others for b in others if a.oid < b.oid and 16 < math.hypot(a.x - b.x, a.y - b.y) < 40]
        if not pairs: return make_scene(seed + 100000)
        a, b = rng.choice(pairs)
        ref = (a, b)
        instr = f"Put the {label(held)} you are holding down on the table between the {label(a)} and the {label(b)}."
    else:
        a = rng.choice(others); ref = (a,)
        ph = {"left": "to the left of", "right": "to the right of", "front": "in front of (closer to the robot than)",
              "behind": "behind (farther from the robot than)"}[rel]
        instr = f"Put the {label(held)} you are holding down on the table {ph} the {label(a)}."
    specs = [dict(oid=o.oid, shape=o.name, size=o.size, color=o.color, pos=from_cm(o.x, o.y), yaw=rng.uniform(-3, 3)) for o in others]
    sim = Sim(specs, [], rng)
    w.sim = sim
    return dict(w=w, sim=sim, rel=rel, ref=ref, instr=instr, held=held, rng=rng)


def success(sc, x, y):
    w, rel, ref = sc["w"], sc["rel"], sc["ref"]
    if any(math.hypot(x - o.x, y - o.y) < 5.5 for o in w.objs.values()): return False      # collision
    if not (XC[0] <= x <= XC[1] and YC[0] <= y <= YC[1]): return False
    a = ref[0]; dx, dy = x - a.x, y - a.y
    if rel == "left": return dx < -5 and abs(dy) < 8
    if rel == "right": return dx > 5 and abs(dy) < 8
    if rel == "front": return dy < -5 and abs(dx) < 8
    if rel == "behind": return dy > 5 and abs(dx) < 8
    b = ref[1]; mx, my = (a.x + b.x) / 2, (a.y + b.y) / 2
    return math.hypot(x - mx, y - my) < 6.0


def propose(sc, k, centers=None, weights=None, sigma=6.0):
    """K candidate spots: uniform over the free table, or Gaussian around previous choices"""
    rng, w = sc["rng"], sc["w"]
    out, tries = [], 0
    while len(out) < k and tries < 5000:
        tries += 1
        if centers is None:
            x, y = rng.uniform(*XC), rng.uniform(*YC)
        else:
            c = centers[np.searchsorted(np.cumsum(weights), rng.random() * sum(weights))]
            x, y = rng.gauss(c[0], sigma), rng.gauss(c[1], sigma)
        if not (XC[0] <= x <= XC[1] and YC[0] <= y <= YC[1]): continue
        if any(math.hypot(x - o.x, y - o.y) < 6 for o in w.objs.values()): continue
        if any(math.hypot(x - p[0], y - p[1]) < 4.5 for p in out): continue
        out.append((x, y))
    return out


def marked(sc, cands):
    sim = sc["sim"]
    img = __import__("PIL.Image", fromlist=["Image"]).fromarray(sim.render("obs"))
    dr = ImageDraw.Draw(img)
    f = _font(14)
    for i, (x, y) in enumerate(cands):
        X, Y = from_cm(x, y)
        uv = sim.project([X, Y, 0.0])
        if uv is None: continue
        u, v = uv
        dr.ellipse([u - 9, v - 9, u + 9, v + 9], fill=(0, 220, 255), outline=(0, 0, 0), width=2)
        dr.text((u, v + 0.5), LET[i], fill=(0, 0, 0), font=f, anchor="mm")
    return img


def item(sc, cands, rnd, rounds):
    st = (f"Task instruction: {sc['instr']}\n\nCamera image (top-down view from behind the robot; the robot's left is the "
          f"image's left, the robot base is at the bottom edge). The cyan circles with letters are candidate spots where the "
          f"robot could put the object down: <image:1>\n"
          + (f"(Refinement round {rnd + 1} of {rounds}: these candidates were sampled around the best spots of the previous round.)" if rnd else ""))
    return {"state": st, "kind": "place_spot", "instructions": "Which candidate spot best satisfies the task instruction?",
            "options": [{"key": str(i), "desc": f"spot {LET[i]}"} for i in range(len(cands))],
            "image": marked(sc, cands), "valid": [str(i) for i, (x, y) in enumerate(cands) if success(sc, x, y)],
            "closest": str(int(np.argmin([math.hypot(x - target_point(sc)[0], y - target_point(sc)[1]) for x, y in cands])))}


def run_scene(be, sc, rounds, k, use_probs=True):
    cands, lat, hist = propose(sc, k), 0.0, []
    for r in range(rounds):
        it = item(sc, cands, r, rounds)
        out = be.decide([it], timed=True) if hasattr(be, "llm") else be.decide([it])
        ch, l, p, _ = out[0][:4]
        lat += l
        j = int(ch) if ch is not None and ch.isdigit() else 0
        hist.append({"round": r, "n_valid": len(it["valid"]), "choice": j, "ok": str(j) in it["valid"]})
        if r == rounds - 1: break
        if use_probs and p is not None:
            top = np.argsort(-np.asarray(p))[:3]
            centers, weights = [cands[t] for t in top], [float(p[t]) + 1e-3 for t in top]
        else:
            centers, weights = [cands[j]], [1.0]
        cands = propose(sc, k, centers, weights, sigma=6.0 / (r + 1)) or cands
    x, y = cands[j]
    return {"success": success(sc, x, y), "latency_s": lat, "rel": sc["rel"], "rounds": hist, "x": x, "y": y}, it


class RandomPick:
    name = "random"
    def __init__(self, seed=0): self.rng = random.Random(seed)
    def decide(self, items): return [(self.rng.choice(it["options"])["key"], 0.0, None, 0) for it in items]


class OraclePick:
    """picks a valid spot if there is one, else the one closest to the target region (upper bound for the loop)"""
    name = "oracle"
    def decide(self, items): return [(it["valid"][0] if it["valid"] else it["closest"], 0.0, None, 0) for it in items]


def target_point(sc):
    a = sc["ref"][0]
    if sc["rel"] == "between": b = sc["ref"][1]; return (a.x + b.x) / 2, (a.y + b.y) / 2
    return {"left": (a.x - 10, a.y), "right": (a.x + 10, a.y), "front": (a.x, a.y - 10), "behind": (a.x, a.y + 10)}[sc["rel"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=31000)
    ap.add_argument("--save_examples", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.backend == "random": be = RandomPick(a.seed)
    elif a.backend == "oracle": be = OraclePick()
    else:
        from models3d import make_backend
        be = make_backend(a.backend)
    res, t0 = [], time.time()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for i in range(a.n):
        sc = make_scene(a.seed + i)
        r, it = run_scene(be, sc, a.rounds, a.k)
        r["instr"] = sc["instr"]; res.append(r)
        if i < a.save_examples: it["image"].save(a.out.replace(".jsonl", f"_ex{i}.png"))
        if (i + 1) % 25 == 0: print(f"[{time.time() - t0:5.0f}s] {i + 1}: success {np.mean([x['success'] for x in res]):.3f}", flush=True)
    lats = [r["latency_s"] for r in res][2:]
    s = {"backend": a.backend, "n": len(res), "rounds": a.rounds, "k": a.k, "success": float(np.mean([r["success"] for r in res])),
         "round1_pick_ok": float(np.mean([r["rounds"][0]["ok"] for r in res])),
         "round1_any_valid": float(np.mean([r["rounds"][0]["n_valid"] > 0 for r in res])),
         "lat_per_scene_median_s": float(np.median(lats)) if lats else 0.0,
         "by_rel": {k: float(np.mean([r["success"] for r in res if r["rel"] == k])) for k in REL}}
    with open(a.out, "w") as f:
        f.write(json.dumps(s) + "\n")
        for r in res: f.write(json.dumps(r) + "\n")
    print(json.dumps(s, indent=1))
