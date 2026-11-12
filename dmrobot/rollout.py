"""Episode runner (latency-aware) and decision-dataset generation for SkillTable."""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass

from env import FAMILIES, HELDOUT_FAMILIES, current_question, dest_phrase, make_task, valid_answers


@dataclass
class Cfg:
    slip_p: float = 0.1          # grasp failure probability
    disturb_rate: float = 0.0    # person-moves-an-object events per simulated second
    realtime: bool = False       # if True, simulated time advances while the policy is thinking
    latency_scale: float = 1.0   # multiply measured latency (e.g. to emulate slower onboard hardware)
    max_steps_mult: float = 2.5
    time_limit: float = 1e9      # simulated seconds


def advance(w, task, dt, cfg, rng, log):
    """Advance simulated time by dt, firing Poisson disturbances."""
    if cfg.disturb_rate <= 0:
        w.t += dt; return
    t_end = w.t + dt
    while True:
        gap = rng.expovariate(cfg.disturb_rate)
        if w.t + gap > t_end:
            w.t = t_end; return
        w.t += gap
        moved = w.disturb()
        if moved: log.append(("disturb", round(w.t, 2), moved))


def item_for(w, task, history):
    q = current_question(w, task)
    return {"state": w.describe(task.instruction, history), "kind": q["kind"], "instructions": q["instructions"],
            "options": [{"key": k, "desc": d} for k, d in q["options"]], "valid": valid_answers(w, task)}


def run_episode(task, policy, cfg: Cfg, rng: random.Random, record=None):
    """policy(item) -> (choice_key, latency_seconds, info). Returns a result dict."""
    w = task.w
    history, log = [], []
    max_steps = int(cfg.max_steps_mult * task.optimal_steps()) + 4
    steps = n_correct = 0
    think_time = 0.0
    while steps < max_steps and w.t < cfg.time_limit:
        item = item_for(w, task, history)
        seen = {oid: (o.x, o.y) for oid, o in w.objs.items()}
        choice, lat, info = policy(item)
        steps += 1
        ok = choice in item["valid"]
        n_correct += ok
        if record is not None: record.append({**item, "family": task.family})
        lat_sim = lat * cfg.latency_scale
        think_time += lat_sim
        if cfg.realtime:
            advance(w, task, lat_sim, cfg, rng, log)
        keys = [o["key"] for o in item["options"]]
        if choice not in keys: choice = keys[-1] if item["kind"] == "place" else "done"
        if item["kind"] == "pick":
            if choice == "done":
                return dict(success=task.satisfied(), steps=steps, acc=n_correct / steps, sim_time=w.t, think_time=think_time,
                            ended="done", disturbances=len([l for l in log if l[0] == "disturb"]))
            if w.held:  # a disturbance cannot make us hold something; keep for safety
                continue
            _, dt = w.do_pick(choice, seen_xy=seen[choice], slip_p=cfg.slip_p)
            history.append(f"pick the {w.objs[choice].label()}")
        else:
            if not w.held:
                continue
            _, dt = w.do_place(choice)
            history.append(f"place it {dest_phrase(w, choice)}")
        advance(w, task, dt, cfg, rng, log)
    return dict(success=False, steps=steps, acc=n_correct / max(steps, 1), sim_time=w.t, think_time=think_time,
                ended="timeout" if w.t >= cfg.time_limit else "step_limit", disturbances=len([l for l in log if l[0] == "disturb"]))


# ----------------------------------------------------------------------------------------------- simple policies
def oracle_policy(rng, eps=0.0):
    def pol(item):
        keys = [o["key"] for o in item["options"]]
        if rng.random() < eps:
            k = rng.choice([k for k in keys if k != "done"] or keys)
        else:
            v = [k for k in item["valid"] if k in keys]
            k = rng.choice(v) if v else keys[-1]
        return k, 0.0, {}
    return pol


def random_policy(rng):
    def pol(item):
        return rng.choice([o["key"] for o in item["options"]]), 0.0, {}
    return pol


# ----------------------------------------------------------------------------------------------- dataset
def gen_dataset(n_episodes, seed, families, item_split="train", eps=0.25, disturb_rate=0.02, max_per_ep=None):
    rng = random.Random(seed)
    out = []
    for e in range(n_episodes):
        fam = families[e % len(families)]
        task, _ = make_task(fam, rng, item_split)
        rec = []
        cfg = Cfg(slip_p=0.1, disturb_rate=disturb_rate, realtime=False)
        run_episode(task, oracle_policy(rng, eps), cfg, rng, record=rec)
        if max_per_ep and len(rec) > max_per_ep:
            rec = rng.sample(rec, max_per_ep)
        for r in rec:
            r["episode"] = f"{seed}-{e}"
        out += rec
    return out


if __name__ == "__main__":
    import argparse, collections
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    import os
    os.makedirs(args.out, exist_ok=True)
    train_fams = [f for f in FAMILIES if f not in HELDOUT_FAMILIES]
    splits = {
        # eval set: all families, train-vocabulary objects + held-out objects mixed
        "eval": gen_dataset(270, 1000, FAMILIES, item_split="all", max_per_ep=4),
        # fine-tuning pool: train families + train objects only
        "train": gen_dataset(1500, 7, train_fams, item_split="train", max_per_ep=6),
    }
    for k, v in splits.items():
        with open(f"{args.out}/{k}.jsonl", "w") as f:
            for i, r in enumerate(v):
                r["id"] = f"{k}-{i}"; f.write(json.dumps(r) + "\n")
        c = collections.Counter((r["family"], r["kind"]) for r in v)
        print(k, len(v), dict(collections.Counter(r["family"] for r in v)))
        print("  kinds", dict(collections.Counter(r["kind"] for r in v)), "done-items", sum(r["valid"] == ["done"] for r in v),
              "avg options", round(sum(len(r["options"]) for r in v) / len(v), 1),
              "avg valid", round(sum(len(r["valid"]) for r in v) / len(v), 2))
