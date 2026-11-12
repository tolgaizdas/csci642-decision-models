"""RoboRewardBench (2,831 human-verified real-robot episodes, OXE + RoboArena; scores 1-5) with decision models as
zero-shot reward models, against the purpose-trained RoboReward 4B/8B (Qwen3-VL) and the Qwen3-VL base.

    python roboreward_eval.py frames --root RR/test --out rr/frames            decode 8 frames per video (+ grid image)
    python roboreward_eval.py dm  --frames rr/frames --model baselabs/elephant-1 --out rr/elephant.jsonl [--limit N]
    python roboreward_eval.py vlm --frames rr/frames --model teetone/RoboReward-8B --out rr/rr8b.jsonl
    python roboreward_eval.py contrast --frames rr/frames --model baselabs/elephant-1 --out rr/elephant_contrast.jsonl
    python roboreward_eval.py score rr/*.jsonl
DM rubric scoring: one forward pass, a distribution over the five rubric levels -> argmax score and expected score.
DM contrastive scoring (same video, several instructions from counterfactual relabeling): "Which instruction did the
robot accomplish?" over the group's instructions -> P(instruction); compared with rubric scores on within-group pairs.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import time

import numpy as np

RUBRIC = [
    ("1", "No Success: Final state shows no goal-relevant change for the command."),
    ("2", "Minimal Progress: Final state shows a small but insufficient change toward the goal."),
    ("3", "Partial Completion: The final state shows good progress toward the goal but violates more than one requirement or a major requirement."),
    ("4", "Near Completion: Final state is correct in region and intent but misses a single minor requirement."),
    ("5", "Perfect Completion: Final state satisfies all requirements."),
]
RR_PROMPT = ("Given the task, assign a discrete progress score reward (1,2,3,4,5) for the robot in the video in the format: ANSWER: <score>\n"
             "Rubric for end-of-episode progress (judge only the final state without time limits):\n"
             + "\n".join(f"{k} - {v}" for k, v in RUBRIC) + "\n\nTask: {task}")
DM_STATE = ("A robot episode recorded by a camera. Eight frames in time order (left to right, then top to bottom): <image:1>\n"
            "Final frame of the episode: <image:2>")
DM_STATE_1 = "A robot episode recorded by a camera. Eight frames in time order (left to right, then top to bottom); the last frame is the final state: <image:1>"


def base_key(fn):
    """the source episode: strip a clip suffix (_attempt_k_score_s) or a relabel suffix (_k) after the episode index"""
    f = fn[:-4]
    return re.sub(r"(index_\d+)(_attempt_\d+_score_\d+|_\d+)?$", r"\1", f)


def video_key(fn):   # relabels (_1, _2) share the base video; clipped attempts are different videos
    f = fn[:-4]
    return f if "_attempt_" in f else base_key(fn)


# ------------------------------------------------------------------------------------------------ frames
def _frames_one(args):
    root, fn, out, n = args
    import av
    from PIL import Image
    dst = os.path.join(out, fn[:-4])
    if os.path.exists(dst + "_grid.jpg"): return fn, True
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        c = av.open(os.path.join(root, fn))
        F = [f.to_image() for f in c.decode(video=0)]
    except Exception as e:
        return fn, False
    if not F: return fn, False
    idx = np.unique(np.linspace(0, len(F) - 1, n).round().astype(int))
    sel = [F[i].convert("RGB") for i in idx]
    w, h = sel[0].size; s = 320 / w
    tw, th = 320, int(h * s)
    grid = Image.new("RGB", (tw * 4, th * 2))
    for k, im in enumerate(sel[:8]): grid.paste(im.resize((tw, th)), ((k % 4) * tw, (k // 4) * th))
    grid.save(dst + "_grid.jpg", quality=90)
    last = sel[-1]; s2 = 640 / max(last.size)
    last.resize((int(last.size[0] * s2), int(last.size[1] * s2))).save(dst + "_last.jpg", quality=92)
    for k, im in enumerate(sel): im.resize((tw * 2, th * 2)).save(dst + f"_f{k}.jpg", quality=88)   # frames for video models
    return fn, True


def frames(a):
    from multiprocessing import Pool
    meta = [json.loads(l) for l in open(os.path.join(a.root, "metadata.jsonl"))]
    jobs = [(a.root, m["file_name"], a.out, 8) for m in meta]
    ok = 0
    with Pool(a.procs) as p:
        for fn, good in p.imap_unordered(_frames_one, jobs, chunksize=4): ok += good
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"))
    print("frames ok", ok, "of", len(meta))


def load_meta(fr, limit=0, seed=0):
    meta = json.load(open(os.path.join(fr, "meta.json")))
    if limit:
        rng = np.random.default_rng(seed); meta = [meta[i] for i in sorted(rng.choice(len(meta), limit, replace=False))]
    return meta


# ------------------------------------------------------------------------------------------------ decision models
class DM:
    def __init__(self, model, two_images=True):
        from qev.mm_engine import MMDecisionEngine, local_model_dir
        self.eng = MMDecisionEngine(local_model_dir(model), device="cuda:0", cuda_graphs=True, gpu_preprocess=True)
        self.two = two_images

    def ask(self, fr, fn, question):
        from PIL import Image
        from qev.schema import SystemOneRequest
        b = os.path.join(fr, fn[:-4])
        media = [{"type": "image", "image": Image.open(b + "_grid.jpg").convert("RGB")}]
        if self.two: media.append({"type": "image", "image": Image.open(b + "_last.jpg").convert("RGB")})
        req = SystemOneRequest.model_validate({"state": DM_STATE if self.two else DM_STATE_1, "questions": {"q": question}})
        resp, _ = self.eng.decide(req, media=media)
        return resp.answers["q"]


def dm(a):
    meta = load_meta(a.frames, a.limit)
    J = DM(a.model, two_images=not a.one_image)
    with open(a.out, "w") as f:
        t0 = time.time()
        for i, m in enumerate(meta):
            q = {"type": "choice", "instructions": f"Task given to the robot: \"{m['task']}\"\nAssign the end-of-episode progress score "
                 "(judge only the final state).", "criteria": {f"{k} - {v}": None for k, v in RUBRIC}}
            ans = J.ask(a.frames, m["file_name"], q)
            p = np.array([ans.probabilities[f"{k} - {v}"] for k, v in RUBRIC]); p = p / p.sum()
            f.write(json.dumps({"file_name": m["file_name"], "reward": m["reward"], "p": p.round(5).tolist(),
                                "pred": int(p.argmax()) + 1, "ev": float((p * np.arange(1, 6)).sum())}) + "\n")
            if i % 200 == 0: print(i, f"{time.time() - t0:.0f}s", flush=True)


def contrast(a):
    """same video, several instructions (counterfactual relabels): choose which instruction the robot accomplished"""
    meta = load_meta(a.frames)
    G = collections.defaultdict(list)
    for m in meta: G[video_key(m["file_name"])].append(m)
    groups = [v for v in G.values() if len(v) > 1 and len({m["task"] for m in v}) > 1]
    J = DM(a.model, two_images=not a.one_image)
    with open(a.out, "w") as f:
        for v in groups:
            tasks = sorted({m["task"] for m in v})
            q = {"type": "choice", "instructions": "Which of these instructions did the robot carry out in this episode? "
                 "Judge the final state.", "criteria": {t: None for t in tasks}}
            ans = J.ask(a.frames, v[0]["file_name"], q)
            for m in v:
                f.write(json.dumps({"file_name": m["file_name"], "reward": m["reward"], "group": video_key(m["file_name"]),
                                    "p_task": float(ans.probabilities[m["task"]]), "n_opts": len(tasks)}) + "\n")
    print("groups", len(groups))


# ------------------------------------------------------------------------------------------------ Qwen3-VL video models
def vlm(a):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForImageTextToText
    meta = load_meta(a.frames, a.limit)
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda:0").eval()
    digit_ids = [proc.tokenizer.encode(str(k), add_special_tokens=False)[0] for k in range(1, 6)]
    with open(a.out, "w") as f:
        t0 = time.time()
        for i, m in enumerate(meta):
            b = os.path.join(a.frames, m["file_name"][:-4])
            fr = [Image.open(b + f"_f{k}.jpg").convert("RGB") for k in range(8) if os.path.exists(b + f"_f{k}.jpg")]
            msgs = [{"role": "user", "content": [{"type": "video", "video": fr}, {"type": "text", "text": RR_PROMPT.replace("{task}", m["task"])}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "ANSWER: "
            inp = proc(text=[text], videos=[fr], return_tensors="pt", do_sample_frames=False).to("cuda:0")
            with torch.no_grad():
                lg = model(**inp).logits[0, -1].float()
            p = torch.softmax(lg[digit_ids], 0).cpu().numpy()
            f.write(json.dumps({"file_name": m["file_name"], "reward": m["reward"], "p": p.round(5).tolist(),
                                "pred": int(p.argmax()) + 1, "ev": float((p * np.arange(1, 6)).sum())}) + "\n")
            if i % 200 == 0: print(i, f"{time.time() - t0:.0f}s", flush=True)


def load_video(path, fps_out=2.0, max_frames=64):
    """decode at ~fps_out frames per second (last frame always included), Qwen3-VL timing metadata"""
    import av
    from transformers.video_utils import VideoMetadata
    c = av.open(path); st = c.streams.video[0]; fps = float(st.average_rate or 30)
    F = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    n = len(F); step = max(1, int(round(fps / fps_out)))
    idx = list(range(0, n, step))
    if idx[-1] != n - 1: idx.append(n - 1)
    idx = idx[-max_frames:]
    return np.stack([F[i] for i in idx]), VideoMetadata(total_num_frames=n, fps=fps, frames_indices=idx, duration=n / fps)


def vlm2(a):
    """official-style RoboReward inference: the whole video at 2 fps, the model generates 'ANSWER: <score>'"""
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    meta = load_meta(a.frames, a.limit)
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda:0").eval()
    digit_ids = [proc.tokenizer.encode(str(k), add_special_tokens=False)[0] for k in range(1, 6)]
    bad = 0
    with open(a.out, "w") as f:
        t0 = time.time()
        for i, m in enumerate(meta):
            vid, vm = load_video(os.path.join(a.root, m["file_name"]), a.fps)
            msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": RR_PROMPT.replace("{task}", m["task"])}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[text], videos=[vid], video_metadata=[vm], do_sample_frames=False, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=24, do_sample=False, output_scores=True, return_dict_in_generate=True)
            gen = out.sequences[0, inp["input_ids"].shape[1]:].tolist()
            txt = proc.tokenizer.decode(gen, skip_special_tokens=True)
            mm = re.search(r"ANSWER:\s*([1-5])", txt) or re.search(r"([1-5])", txt)
            p = np.full(5, 0.2)
            if mm:
                pos = [j for j, t in enumerate(gen) if t in digit_ids]
                if pos:
                    p = torch.softmax(out.scores[pos[-1] if "ANSWER" not in txt else pos[0]][0, digit_ids].float(), 0).cpu().numpy()
                pred = int(mm.group(1))
            else:
                bad += 1; pred = 3
            f.write(json.dumps({"file_name": m["file_name"], "reward": m["reward"], "p": np.round(p, 5).tolist(), "pred": pred,
                                "ev": float((p * np.arange(1, 6)).sum()), "text": txt[:60], "frames": len(vm.frames_indices)}) + "\n")
            if i % 200 == 0: print(i, f"{time.time() - t0:.0f}s", repr(txt[:40]), flush=True)
    print("unparsed", bad)


# ------------------------------------------------------------------------------------------------ scoring
def auc(y, s):
    y, s = np.asarray(y, bool), np.asarray(s, float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def pair_acc(R, score_key, key=None):
    key = key or base_key
    G = collections.defaultdict(list)
    for r in R: G[key(r["file_name"])].append(r)
    c = n = 0
    for v in G.values():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if v[i]["reward"] == v[j]["reward"]: continue
                d = (v[i][score_key] - v[j][score_key]) * (v[i]["reward"] - v[j]["reward"])
                c += 1.0 if d > 0 else 0.5 if d == 0 else 0.0; n += 1
    return c / max(n, 1), n


def score(a):
    out = {}
    for p in a.files:
        R = [json.loads(l) for l in open(p)]
        y = np.array([r["reward"] for r in R])
        name = os.path.basename(p)[:-6]
        if "p_task" in R[0]:
            out[name] = {"n": len(R), "pair_acc_same_video": pair_acc(R, "p_task", video_key)}
            continue
        pr, ev = np.array([r["pred"] for r in R]), np.array([r["ev"] for r in R])
        sub = lambda m: {"n": int(m.sum()), "mae": float(np.abs(pr[m] - y[m]).mean()), "mae_ev": float(np.abs(ev[m] - y[m]).mean())}
        ra = np.array([r["file_name"].startswith("robo_arena") for r in R])
        out[name] = {"n": len(R), "mae": float(np.abs(pr - y).mean()), "mae_ev": float(np.abs(ev - y).mean()),
                     "exact": float((pr == y).mean()), "auc_success": auc(y == 5, ev), "pair_acc": pair_acc(R, "ev"),
                     "pair_acc_same_video": pair_acc(R, "ev", video_key),
                     "oxe": sub(~ra), "robo_arena": sub(ra)}
    print(json.dumps(out, indent=1))
    if a.out: json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    x = sub.add_parser("frames"); x.add_argument("--root", required=True); x.add_argument("--out", required=True); x.add_argument("--procs", type=int, default=10)
    for nm in ("dm", "vlm", "vlm2", "contrast"):
        y = sub.add_parser(nm); y.add_argument("--frames", required=True); y.add_argument("--model", required=True)
        y.add_argument("--out", required=True); y.add_argument("--limit", type=int, default=0); y.add_argument("--one_image", action="store_true")
        y.add_argument("--root", default="/content/data/roboreward/test"); y.add_argument("--fps", type=float, default=2.0)
    s = sub.add_parser("score"); s.add_argument("files", nargs="+"); s.add_argument("--out", default="")
    a = ap.parse_args()
    {"frames": frames, "dm": dm, "vlm": vlm, "vlm2": vlm2, "contrast": contrast, "score": score}[a.cmd](a)
