"""Decision datasets from SkillTable-3D episodes, labelled automatically by the simulator.

An always-correct robot ("oracle") plays each episode, but 25% of its actions are random so the data also shows how to
recover from mistakes. Every step becomes one decision record: the camera image, the state text, the options, and the
set of options that are correct ("valid"), computed by the simulator from the true state.

    python make_dataset.py --out DATA --eval_eps 240 --train_eps 1200 --workers 8

Training episodes use only the 6 training task families (negation and proximity are held out) and seeds 90000+;
evaluation episodes use all 8 families and seeds 50000+. The closed-loop test (closed_loop.py) uses seeds 7000+.
"""

import argparse
import json
import multiprocessing as mp
import os
import random

from episode3d import Cfg3, Episode3, oracle_choice
from tasks3d import FAMILIES3, HELDOUT3, question3

TRAIN_SEED0, EVAL_SEED0 = 90000, 50000


def rollout(args):
    """Play one episode with the noisy oracle; return its decision records (images saved under out/img/)."""
    split, idx, family, seed, max_per_ep, out = args
    rng = random.Random(seed * 7 + 1)
    try:
        ep = Episode3(family, seed, Cfg3(slip_p=0.1, disturb_rate=0.02))
    except Exception as e:  # a scene that cannot be built is skipped (same as the original runs)
        print(f"skip {split}-{idx} ({family}, seed {seed}): {e!r}", flush=True)
        return []

    recs = []
    while ep.result is None:
        it_img = ep.item("image")
        it_txt = {"state": ep.w.describe3(ep.task.instruction, ep.history, "text")}
        q_txt = question3(ep.w, "text")
        rec = {
            "family": family,
            "episode": f"{split}-{idx}",
            "step": ep.steps,
            "kind": it_img["kind"],
            "state_image": it_img["state"],
            "state_text": it_txt["state"],
            "instructions_image": it_img["instructions"],
            "instructions_text": q_txt["instructions"],
            "options_image": it_img["options"],
            "options_text": [{"key": k, "desc": d} for k, d in q_txt["options"]],
            "valid": it_img["valid"],
            "_img": it_img["image"],
        }
        recs.append(rec)

        ep.apply(oracle_choice(it_img, rng, eps=0.25), 0.0)
        if ep.steps > 24:
            break

    if max_per_ep and len(recs) > max_per_ep:
        recs = rng.sample(recs, max_per_ep)

    os.makedirs(f"{out}/img/{split}", exist_ok=True)
    for r in recs:
        p = f"img/{split}/{idx:05d}_{r['step']:02d}.png"
        r.pop("_img").save(f"{out}/{p}")
        r["image"] = p
    return recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval_eps", type=int, default=240)
    ap.add_argument("--train_eps", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    train_fams = [f for f in FAMILIES3 if f not in HELDOUT3]
    jobs = {
        "eval": [("eval", i, FAMILIES3[i % len(FAMILIES3)], EVAL_SEED0 + i, 4, a.out) for i in range(a.eval_eps)],
        "train": [("train", i, train_fams[i % len(train_fams)], TRAIN_SEED0 + i, 5, a.out) for i in range(a.train_eps)],
    }

    with mp.get_context("spawn").Pool(a.workers) as pool:
        for split, js in jobs.items():
            recs = [r for rs in pool.imap(rollout, js, chunksize=4) for r in rs]
            with open(f"{a.out}/{split}.jsonl", "w") as f:
                for i, r in enumerate(recs):
                    r["id"] = f"{split}-{i}"
                    f.write(json.dumps(r) + "\n")
            print(split, len(recs), "decisions", flush=True)
