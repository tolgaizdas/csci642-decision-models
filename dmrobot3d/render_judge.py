"""Videos of the decision-model judge (phase 3), re-rendered on a laptop from logged seeds.

    python render_judge.py examples --items JUDGE_TEST/items.jsonl --zs el_yesno.json --ft eljudge_yesno.json \
        --policies RUN_LL_DIR --seeds 500003,500017 --out videos/judge
        one learned-controller attempt per seed, then an end card: the judge's camera view, each question asked about
        it, the simulator's answer, and P(yes) from the zero-shot and the fine-tuned Elephant-1 judge (logged scores)
    python render_judge.py scan --a RUN_LL/bc40 --b PPO_DIR --n 40         success of two controllers on eval seeds
    python render_judge.py ppo --a RUN_LL/bc40 --b PPO_DIR --seeds S1,S2 --out videos/ppo
        the same scene with the starting controller and with the controller after PPO on the judge's reward
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

import ll_rl
import ll_train
from closed_loop3d import save_video
from tasks3d import _font, build_sim, make_task3, FAMILIES3, oid_num, rid_letter

import random

CUR = {}
W, H = 640, 480
_SCENE = ll_rl.scene   # the non-video scene builder


def _scene_video(seed):
    rng = random.Random(seed)
    task = make_task3(FAMILIES3[seed % len(FAMILIES3)], rng)
    sim = build_sim(task, rng, video=True)
    CUR["sim"] = sim
    sim.overlay = lambda fr, s: _caption(fr, s)
    return task.w, sim, rng


def _caption(frame, sim):
    img = Image.fromarray(frame); dr = ImageDraw.Draw(img, "RGBA"); f = _font(15)
    dr.rectangle([0, 0, W, 54], fill=(0, 0, 0, 150))
    dr.text((10, 6), f"{CUR.get('title', '')}  |  t = {sim.t:4.1f} s", fill=(255, 255, 255), font=f)
    dr.text((10, 28), CUR.get("goal", ""), fill=(230, 230, 230), font=f)
    return np.asarray(img)


def dest_text(oid, d):
    if d.startswith("on:"): return f"stack object {oid_num(oid)} on object {oid_num(d[3:])}"
    if d == "table": return f"put object {oid_num(oid)} on the table"
    return f"put object {oid_num(oid)} in tray {rid_letter(d)}"


def run(seed, pol_path, title, stochastic):
    sd = torch.load(os.path.join(pol_path, "policy.pt"))
    CUR["title"] = title
    ll_rl.scene = _scene_video
    e = ll_rl.rl_episode(seed, sd, stochastic=stochastic, want_img=True)
    return e, CUR["sim"].frames


def card(last, judge_img, rows, secs=5.0, fps=25):
    """end card: dimmed last frame, judge's view inset, one row per question"""
    base = Image.fromarray(last).convert("RGB")
    base = Image.blend(base, Image.new("RGB", base.size, (0, 0, 0)), 0.55)
    dr = ImageDraw.Draw(base, "RGBA"); f, fb = _font(14), _font(16)
    jv = Image.fromarray(judge_img).resize((256, 192))
    base.paste(jv, (W - 256 - 12, 64)); dr.rectangle([W - 268, 64 - 1, W - 12, 64 + 192], outline=(255, 255, 255))
    dr.text((W - 262, 64 + 196), "what the judge sees", fill=(220, 220, 220), font=f)
    dr.text((12, 66), "Judge questions about the final image", fill=(255, 255, 255), font=fb)
    y = 96
    for q, truth, zs, ft in rows:
        dr.text((12, y), q if len(q) < 44 else q[:41] + "...", fill=(255, 255, 255), font=f); y += 20
        dr.text((12, y), f"Simulator: {'YES' if truth else 'NO'}", fill=(200, 200, 200), font=f); y += 20
        for name, p in (("zero-shot", zs), ("fine-tuned", ft)):
            ok = (p >= 0.5) == truth
            col = (120, 230, 120) if ok else (255, 120, 120)
            dr.text((12, y), f"{name:>10}: P(yes) = {p:.2f}  {'right' if ok else 'WRONG'}", fill=col, font=f); y += 20
        y += 10
    fr = np.asarray(base)
    return [fr] * int(secs * fps)


def examples(a):
    items = [json.loads(l) for l in open(a.items)]
    zs, ft = json.load(open(a.zs))["p"], json.load(open(a.ft))["p"]
    by = {}
    for it, p0, p1 in zip(items, zs, ft): by.setdefault(it["seed"], []).append((it, p0, p1))
    os.makedirs(a.out, exist_ok=True)
    for s in [int(x) for x in a.seeds.split(",")]:
        rows = by[s]; it0 = rows[0][0]
        CUR["goal"] = "Commanded: " + dest_text(it0["oid"], it0["dest"])
        e, frames = run(s, os.path.join(a.policies, it0["policy"]), "Learned arm controller (behaviour cloning)", True)
        match = e["truth"] == it0["truth"]
        print(s, it0["policy"], "replay matches log:", match, "success:", e["success"])
        if not match: continue
        frames = frames + card(frames[-1], e["img"], [(it["q"], it["label"], p0, p1) for it, p0, p1 in rows])
        save_video(frames, os.path.join(a.out, f"judge_{s}.mp4"))


def scan(a):
    ll_rl.scene = _SCENE
    sa, sb = torch.load(os.path.join(a.a, "policy.pt")), torch.load(os.path.join(a.b, "policy.pt"))
    for i in range(a.n):
        s = ll_train.EVAL_SEED0 + i
        ra, rb = ll_rl.rl_episode(s, sa, stochastic=False), ll_rl.rl_episode(s, sb, stochastic=False)
        print(s, int(ra["success"]), int(rb["success"]), flush=True)


def ppo(a):
    os.makedirs(a.out, exist_ok=True)
    for s in [int(x) for x in a.seeds.split(",")]:
        for tag, pol, title in (("before", a.a, "Before RL: behaviour cloning (40 demos)"),
                                ("after", a.b, a.after_title)):
            ll_rl.scene = _SCENE   # dry run without video to learn which object/destination this seed commands
            e0 = ll_rl.rl_episode(s, torch.load(os.path.join(pol, "policy.pt")), stochastic=False)
            CUR["goal"] = "Commanded: " + dest_text(e0["oid"], e0["dest"])
            e, frames = run(s, pol, title, False)
            res = "SUCCESS" if e["success"] else "FAILED"
            last = Image.fromarray(frames[-1]); dr = ImageDraw.Draw(last, "RGBA")
            dr.rectangle([0, H - 30, W, H], fill=(0, 0, 0, 160))
            dr.text((10, H - 24), res, fill=(120, 230, 120) if e["success"] else (255, 120, 120), font=_font(15))
            frames = frames + [np.asarray(last)] * 50
            save_video(frames, os.path.join(a.out, f"{tag}_{s}.mp4"))
            print(s, tag, res, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("examples"); x.add_argument("--items", required=True); x.add_argument("--zs", required=True)
    x.add_argument("--ft", required=True); x.add_argument("--policies", required=True); x.add_argument("--seeds", required=True)
    x.add_argument("--out", required=True)
    y = sub.add_parser("scan"); y.add_argument("--a", required=True); y.add_argument("--b", required=True); y.add_argument("--n", type=int, default=40)
    z = sub.add_parser("ppo"); z.add_argument("--a", required=True); z.add_argument("--b", required=True); z.add_argument("--seeds", required=True)
    z.add_argument("--out", required=True)
    z.add_argument("--after_title", default="After PPO, reward = zero-shot Elephant-1 judge")
    a = ap.parse_args()
    {"examples": examples, "scan": scan, "ppo": ppo}[a.cmd](a)
