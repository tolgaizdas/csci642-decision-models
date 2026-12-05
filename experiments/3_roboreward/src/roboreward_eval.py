"""RoboRewardBench: does Elephant-1, with no training, tell robot success from failure as well as RoboReward-8B,
a model trained for exactly that? 2,831 real-robot videos (OXE + RoboArena), each rated 1-5 by humans.

    python roboreward_eval.py frames     --root RR/test --out FRAMES
    python roboreward_eval.py elephant   --frames FRAMES --model baselabs/elephant-1 --out elephant.jsonl
    python roboreward_eval.py roboreward --frames FRAMES --root RR/test --model teetone/RoboReward-8B --out roboreward8b.jsonl
    python roboreward_eval.py score      elephant.jsonl roboreward8b.jsonl --frames FRAMES --out RESULTS

Elephant-1 sees a 4x2 grid of 8 frames plus the final frame, and the official 1-5 scoring guide as five options; one
forward pass gives a probability per score. RoboReward-8B gets the full video at 2 frames/s with its official prompt
and writes "ANSWER: <score>"; its probabilities come from the score token. Both are turned into an expected score.
"Success" = a human score of 5. Scoring runs resume where they stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

RUBRIC = [
    ("1", "No Success: Final state shows no goal-relevant change for the command."),
    ("2", "Minimal Progress: Final state shows a small but insufficient change toward the goal."),
    (
        "3",
        "Partial Completion: The final state shows good progress toward the goal but violates more than one "
        "requirement or a major requirement.",
    ),
    ("4", "Near Completion: Final state is correct in region and intent but misses a single minor requirement."),
    ("5", "Perfect Completion: Final state satisfies all requirements."),
]

RR_PROMPT = (
    "Given the task, assign a discrete progress score reward (1,2,3,4,5) for the robot in the video in the format: "
    "ANSWER: <score>\n"
    "Rubric for end-of-episode progress (judge only the final state without time limits):\n"
    + "\n".join(f"{k} - {v}" for k, v in RUBRIC)
    + "\n\nTask: {task}"
)

DM_STATE = (
    "A robot episode recorded by a camera. Eight frames in time order (left to right, then top to bottom): <image:1>\n"
    "Final frame of the episode: <image:2>"
)


# --- Frames ---


def _frames_one(args):
    """Write <video>_grid.jpg (n frames in a 4x2 grid) and <video>_last.jpg for one video."""
    root, fn, out, n = args
    import av
    from PIL import Image

    dst = os.path.join(out, fn[:-4])
    if os.path.exists(dst + "_grid.jpg") and os.path.exists(dst + "_last.jpg"):
        return fn, True
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    try:
        with av.open(os.path.join(root, fn)) as c:
            F = [f.to_image() for f in c.decode(video=0)]
    except Exception:
        return fn, False
    if not F:
        return fn, False

    idx = np.unique(np.linspace(0, len(F) - 1, n).round().astype(int))  # evenly spaced, first and last included
    sel = [F[i].convert("RGB") for i in idx]

    # Grid of frames, each 320 px wide.
    w, h = sel[0].size
    s = 320 / w
    tw, th = 320, int(h * s)
    grid = Image.new("RGB", (tw * 4, th * 2))
    for k, im in enumerate(sel[:8]):
        grid.paste(im.resize((tw, th)), ((k % 4) * tw, (k // 4) * th))
    grid.save(dst + "_grid.jpg", quality=90)

    # Final frame, longest side 640 px.
    last = sel[-1]
    s2 = 640 / max(last.size)
    last.resize((int(last.size[0] * s2), int(last.size[1] * s2))).save(dst + "_last.jpg", quality=92)
    return fn, True


def frames(a):
    from multiprocessing import Pool

    meta = [json.loads(l) for l in open(os.path.join(a.root, "metadata.jsonl"))]
    os.makedirs(a.out, exist_ok=True)

    jobs = [(a.root, m["file_name"], a.out, 8) for m in meta]
    bad = []
    with Pool(a.procs) as p:
        for fn, good in p.imap_unordered(_frames_one, jobs, chunksize=4):
            if not good:
                bad.append(fn)

    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"))
    json.dump(sorted(bad), open(os.path.join(a.out, "frames_failed.json"), "w"), indent=1)
    print(f"frames ok {len(meta) - len(bad)} of {len(meta)}" + (f"; failed: {bad[:5]}" if bad else ""))


def load_meta(fr, limit=0, seed=0):
    """Benchmark metadata saved by `frames`; with limit, a fixed random subset."""
    meta = json.load(open(os.path.join(fr, "meta.json")))
    if limit:
        rng = np.random.default_rng(seed)
        meta = [meta[i] for i in sorted(rng.choice(len(meta), limit, replace=False))]
    return meta


def _done(path):
    """File names already scored in an output file (for resuming)."""
    if not os.path.exists(path):
        return set()
    return {json.loads(l)["file_name"] for l in open(path) if l.strip()}


# --- Elephant-1 ---


def elephant(a):
    """Score every video with Elephant-1: one forward pass over the frame grid + last frame, five rubric options."""
    from PIL import Image
    from qev.mm_engine import MMDecisionEngine, local_model_dir
    from qev.schema import SystemOneRequest

    meta = load_meta(a.frames, a.limit)
    done = _done(a.out)
    todo = [m for m in meta if m["file_name"] not in done]
    print(f"{len(done)} already scored, {len(todo)} to go", flush=True)

    eng = MMDecisionEngine(local_model_dir(a.model), device="cuda:0", cuda_graphs=True, gpu_preprocess=True)
    crit = {f"{k} - {v}": None for k, v in RUBRIC}
    t0, skipped = time.time(), 0

    with open(a.out, "a") as f:
        for i, m in enumerate(todo):
            b = os.path.join(a.frames, m["file_name"][:-4])
            if not (os.path.exists(b + "_grid.jpg") and os.path.exists(b + "_last.jpg")):
                skipped += 1
                continue

            media = [
                {"type": "image", "image": Image.open(b + "_grid.jpg").convert("RGB")},
                {"type": "image", "image": Image.open(b + "_last.jpg").convert("RGB")},
            ]
            q = {
                "type": "choice",
                "instructions": f'Task given to the robot: "{m["task"]}"\nAssign the end-of-episode progress score '
                "(judge only the final state).",
                "criteria": crit,
            }
            req = SystemOneRequest.model_validate({"state": DM_STATE, "questions": {"q": q}})
            resp, _ = eng.decide(req, media=media)

            ans = resp.answers["q"]
            p = np.array([ans.probabilities[f"{k} - {v}"] for k, v in RUBRIC])
            p = p / p.sum()
            row = {
                "file_name": m["file_name"],
                "reward": m["reward"],
                "p": p.round(5).tolist(),
                "parsed": True,
                "pred": int(p.argmax()) + 1,
                "ev": float((p * np.arange(1, 6)).sum()),
            }
            f.write(json.dumps(row) + "\n")

            if i % 200 == 0:
                print(i, f"{time.time() - t0:.0f}s", flush=True)
    print(f"done; {skipped} videos skipped because their frames are missing")


# --- RoboReward-8B ---


def load_video(path, fps_out=2.0, max_frames=64):
    """Decode at about fps_out frames per second (last frame always included), with Qwen3-VL timing metadata."""
    import av
    from transformers.video_utils import VideoMetadata

    with av.open(path) as c:
        st = c.streams.video[0]
        fps = float(st.average_rate or 30)
        F = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]

    n = len(F)
    step = max(1, int(round(fps / fps_out)))
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    idx = idx[-max_frames:]
    meta = VideoMetadata(total_num_frames=n, fps=fps, frames_indices=idx, duration=n / fps)
    return np.stack([F[i] for i in idx]), meta


def roboreward(a):
    """The official RoboReward inference: the whole video at 2 fps; the model generates 'ANSWER: <score>'."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    meta = load_meta(a.frames, a.limit)
    done = _done(a.out)
    todo = [m for m in meta if m["file_name"] not in done]
    print(f"{len(done)} already scored, {len(todo)} to go", flush=True)

    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda:0").eval()
    digit_ids = [proc.tokenizer.encode(str(k), add_special_tokens=False)[0] for k in range(1, 6)]
    t0, bad = time.time(), 0

    with open(a.out, "a") as f:
        for i, m in enumerate(todo):
            vid, vm = load_video(os.path.join(a.root, m["file_name"]), a.fps)
            prompt = RR_PROMPT.replace("{task}", m["task"])
            msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
            text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = proc(text=[text], videos=[vid], video_metadata=[vm], do_sample_frames=False, return_tensors="pt")
            inp = inp.to("cuda:0")

            with torch.no_grad():
                out = model.generate(
                    **inp, max_new_tokens=24, do_sample=False, output_scores=True, return_dict_in_generate=True
                )

            gen = out.sequences[0, inp["input_ids"].shape[1] :].tolist()
            txt = proc.tokenizer.decode(gen, skip_special_tokens=True)
            mm = re.search(r"ANSWER:\s*([1-5])", txt) or re.search(r"([1-5])", txt)

            p = np.full(5, 0.2)
            if mm:
                # Probabilities over 1-5 at the score token.
                pos = [j for j, t in enumerate(gen) if t in digit_ids]
                if pos:
                    score_pos = pos[-1] if "ANSWER" not in txt else pos[0]
                    p = torch.softmax(out.scores[score_pos][0, digit_ids].float(), 0).cpu().numpy()
                pred = int(mm.group(1))
            else:
                # Unreadable answer: neutral score 3, counted in the summary as a parse failure.
                bad += 1
                pred = 3

            row = {
                "file_name": m["file_name"],
                "reward": m["reward"],
                "p": np.round(p, 5).tolist(),
                "pred": pred,
                "parsed": bool(mm),
                "ev": float((p * np.arange(1, 6)).sum()),
                "text": txt[:60],
                "frames": len(vm.frames_indices),
            }
            f.write(json.dumps(row) + "\n")

            if i % 200 == 0:
                print(i, f"{time.time() - t0:.0f}s", repr(txt[:40]), flush=True)
    print(f"done; {bad} answers could not be parsed")


# --- Scoring ---


def rankdata(a):
    """Average ranks (1-based); ties share their mean rank."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    _, inv, counts = np.unique(a[order], return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    start = end - counts
    r = np.empty(len(a))
    r[order] = ((start + end + 1) / 2)[inv]
    return r


def auc(y, s):
    """Probability that a random success scores higher than a random failure (ties count half)."""
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(R, success_min):
    """Success AUC and score errors for a list of scored videos."""
    y = np.array([r["reward"] for r in R])
    pr = np.array([r["pred"] for r in R])
    ev = np.array([r["ev"] for r in R])
    ra = np.array([r["file_name"].startswith("robo_arena") for r in R])

    return {
        "n": len(R),
        "auc_success": auc(y >= success_min, ev),
        "mae": float(np.abs(pr - y).mean()),
        "mae_expected": float(np.abs(ev - y).mean()),
        "exact": float((pr == y).mean()),
        "mae_oxe": float(np.abs(pr[~ra] - y[~ra]).mean()) if (~ra).any() else None,
        "mae_roboarena": float(np.abs(pr[ra] - y[ra]).mean()) if ra.any() else None,
    }


def score(a):
    """Compare the scored files on the videos they all scored, with paired bootstrap intervals."""
    expected = {m["file_name"] for m in load_meta(a.frames)} if a.frames else None

    models = {}
    for p in a.files:
        rows = {}
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                rows[r["file_name"]] = r
        models[os.path.basename(p)[:-6]] = rows

    common = sorted(set.intersection(*[set(r) for r in models.values()]))
    S = {
        "success_definition": f"human score >= {a.success_min}",
        "expected_videos": len(expected) if expected else None,
        "common_videos": len(common),
        "models": {},
        "differences": {},
    }

    for name, rows in models.items():
        R = list(rows.values())
        S["models"][name] = {
            "scored": len(R),
            "parse_failures": int(sum(not r.get("parsed", True) for r in R)),
            "missing": len(expected - set(rows)) if expected else None,
            "all_scored": metrics(R, a.success_min),
            "common_set": metrics([rows[f] for f in common], a.success_min),
        }

    # Paired bootstrap over the common videos: the first file vs each other file.
    names = list(models)
    if len(names) >= 2:
        rng = np.random.default_rng(0)
        y = np.array([models[names[0]][f]["reward"] for f in common])
        E = {n: np.array([models[n][f]["ev"] for f in common]) for n in names}
        P = {n: np.array([models[n][f]["pred"] for f in common]) for n in names}
        idx = [rng.integers(0, len(common), len(common)) for _ in range(a.boot)]
        for b in names[1:]:
            A = names[0]
            d_auc = [auc(y[i] >= a.success_min, E[A][i]) - auc(y[i] >= a.success_min, E[b][i]) for i in idx]
            d_mae = [np.abs(P[A][i] - y[i]).mean() - np.abs(P[b][i] - y[i]).mean() for i in idx]
            S["differences"][f"{A} - {b}"] = {
                "auc_success": {
                    "diff": auc(y >= a.success_min, E[A]) - auc(y >= a.success_min, E[b]),
                    "ci95": [float(np.percentile(d_auc, 2.5)), float(np.percentile(d_auc, 97.5))],
                },
                "mae": {
                    "diff": float(np.abs(P[A] - y).mean() - np.abs(P[b] - y).mean()),
                    "ci95": [float(np.percentile(d_mae, 2.5)), float(np.percentile(d_mae, 97.5))],
                },
            }

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
        md = render(S)
        open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write(md)
        print(md)
    else:
        print(json.dumps(S, indent=1))


def fmt(v):
    return "-" if v is None else f"{v:.3f}"


def render(S):
    """The summary as Markdown."""
    L = [
        "# RoboRewardBench: results",
        "",
        f"Success = {S['success_definition']}. Metrics below are on the {S['common_videos']} videos every model scored"
        + (f" (benchmark size {S['expected_videos']})." if S["expected_videos"] else "."),
        "",
        "| Model | Scored | Missing | Unparsed answers | Success AUC (higher better) | MAE (lower better) "
        "| MAE, expected score | Exact | MAE OXE | MAE RoboArena |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n, d in S["models"].items():
        c = d["common_set"]
        missing = d["missing"] if d["missing"] is not None else "-"
        L.append(
            f"| {n} | {d['scored']} | {missing} | {d['parse_failures']} | {fmt(c['auc_success'])} | "
            f"{fmt(c['mae'])} | {fmt(c['mae_expected'])} | {fmt(c['exact'])} | {fmt(c['mae_oxe'])} | "
            f"{fmt(c['mae_roboarena'])} |"
        )

    if S["differences"]:
        L += [
            "",
            "## Differences (paired bootstrap over the same videos, 95% interval)",
            "",
            "| Comparison | AUC difference | 95% interval | MAE difference | 95% interval |",
            "|---|---|---|---|---|",
        ]
        for k, d in S["differences"].items():
            da, dm = d["auc_success"], d["mae"]
            L.append(
                f"| {k} | {da['diff']:+.3f} | {da['ci95'][0]:+.3f} to {da['ci95'][1]:+.3f} | "
                f"{dm['diff']:+.3f} | {dm['ci95'][0]:+.3f} to {dm['ci95'][1]:+.3f} |"
            )
        L += [
            "",
            "An AUC interval that contains 0 means the two models separate success from failure equally well, within noise.",
        ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    x = sub.add_parser("frames")
    x.add_argument("--root", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--procs", type=int, default=os.cpu_count() or 8)

    for nm in ("elephant", "roboreward"):
        y = sub.add_parser(nm)
        y.add_argument("--frames", required=True)
        y.add_argument("--model", required=True)
        y.add_argument("--out", required=True)
        y.add_argument("--limit", type=int, default=0, help="score a random subset (testing)")
        if nm == "roboreward":
            y.add_argument("--root", required=True, help="RoboRewardBench test folder (the videos)")
            y.add_argument("--fps", type=float, default=2.0)

    s = sub.add_parser("score")
    s.add_argument("files", nargs="+", help="first file = the model compared against the others")
    s.add_argument("--frames", default="", help="frames dir (its meta.json gives the full benchmark list)")
    s.add_argument("--success_min", type=int, default=5)
    s.add_argument("--boot", type=int, default=2000)
    s.add_argument("--out", default="")

    a = ap.parse_args()
    {"frames": frames, "elephant": elephant, "roboreward": roboreward, "score": score}[a.cmd](a)
