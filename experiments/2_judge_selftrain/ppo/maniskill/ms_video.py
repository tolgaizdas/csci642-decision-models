"""Side-by-side rollout videos of trained ms_ppo.py policies (needs a GPU: physx_cuda simulation + SAPIEN rendering).

    python ms_video.py --task PickCube-v1 --rows 4 --out OUT.mp4 \
        --run "Start policy=RAW/PickCube-v1/init" --run "Ground truth=RAW/PickCube-v1/runs/priv/s0" ...

Each --run is LABEL=DIR (holding policy.pt) or LABEL=FILE.pt. Columns are policies, rows are layouts. Every policy
plays the same --rows layouts with deterministic actions through ms_ppo.episode() itself, so the ending and the
success check are exactly those of the PPO evaluation. Frames come from the judge's camera, so the last frame of each
tile is the judge's photo.

Column headers give the policy's success over the 500 evaluation episodes; each tile's border turns green or red with
the simulator's verdict once the episode ends. Also writes OUT.png (the final frames as a still grid) and OUT.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ms_ppo  # noqa: E402

GREEN, RED, GREY = (40, 170, 60), (210, 50, 40), (120, 120, 120)


def overall_success(d):
    """Simulator success over the evaluation episodes (log.json's last curve point, or a start policy's eval.json)."""
    lj, ej, sj = os.path.join(d, "log.json"), os.path.join(d, "eval.json"), os.path.join(d, "..", "start.json")
    if os.path.exists(lj):
        return json.load(open(lj))["curve"][-1]["success"]
    # run_univ.sh start policies: start.json holds the real start policy's number (init/eval.json is the released
    # checkpoint's even when init/ was replaced by dense PPO).
    if os.path.basename(os.path.normpath(d)) == "init" and os.path.exists(sj):
        return json.load(open(sj))["success"]
    if os.path.exists(ej):
        return json.load(open(ej))["success"]
    return None


def run_policy(env, path, seed, horizon, tile):
    """Play one policy on the layouts, recording every frame -> (frames [T, N, tile, tile, 3], success [N], horizon)."""
    import cv2
    import gymnasium as gym
    import torch

    class Rec(gym.Wrapper):
        """Records a resized frame of every env after reset and every step."""

        def _grab(self):
            im = self.env.render()
            im = (im.cpu().numpy() if hasattr(im, "cpu") else np.asarray(im)).astype(np.uint8)
            self.frames.append(np.stack([cv2.resize(x, (tile, tile), interpolation=cv2.INTER_AREA) for x in im]))

        def reset(self, **kw):
            out = self.env.reset(**kw)
            self.frames = []
            self._grab()
            return out

        def step(self, a):
            out = self.env.step(a)
            self._grab()
            return out

    ck = torch.load(path, map_location="cpu")
    mu, sd = ck["mu"].cuda(), ck["sd"].cuda()
    pi = ms_ppo.make_policy(len(ck["mu"]), ck["pi"]["6.weight"].shape[0], arch=ck.get("arch", "relu")).cuda()
    pi.load_state_dict(ck["pi"])
    pi.eval()
    rec = Rec(env)
    out = ms_ppo.episode(rec, pi, mu, sd, seed, horizon)
    succ = out[2].cpu().numpy().astype(bool)
    return np.stack(rec.frames), succ, horizon


def text(img, s, org, scale=0.5, color=(255, 255, 255), thick=1):
    """Outlined text."""
    import cv2

    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def compose(results, labels, overall, t, horizon, tile, title, hold_done):
    """One video frame: title bar, column headers, then rows x columns tiles (frame t, clamped to each episode's end)."""
    import cv2

    def put(s, org, scale, color):
        cv2.putText(canvas, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    # Layout: border b around each tile, header height hh, title height th.
    rows, cols, b, hh, th = results[0][0].shape[1], len(results), 4, 52, 30
    W, H = cols * (tile + 2 * b), th + hh + rows * (tile + 2 * b)
    W += W % 2
    H += H % 2
    canvas = np.full((H, W, 3), 255, np.uint8)

    # Title bar.
    cv2.rectangle(canvas, (0, 0), (W, th), (35, 35, 35), -1)
    T = results[0][0].shape[0]
    phase = "policy acting" if t <= horizon else "release / settle  (last frame = judge's photo)"
    put(f"{title}  |  step {min(t, T - 1)}  |  {phase}", (8, 20), 0.55, (255, 255, 255))

    # One column per policy.
    for c, ((frames, succ, _), lab, ov) in enumerate(zip(results, labels, overall)):
        x0 = c * (tile + 2 * b)
        put(lab, (x0 + 6, th + 20), 0.5, (20, 20, 20))
        if ov is not None:
            put(f"sim success {100 * ov:.1f}%", (x0 + 6, th + 42), 0.45, (90, 90, 90))

        f = frames[min(t, len(frames) - 1)]
        done = t >= len(frames) - 1 and hold_done
        for r in range(rows):
            y0 = th + hh + r * (tile + 2 * b)
            col = (GREEN if succ[r] else RED) if done else GREY
            cv2.rectangle(canvas, (x0, y0), (x0 + tile + 2 * b - 1, y0 + tile + 2 * b - 1), col, -1)
            canvas[y0 + b : y0 + b + tile, x0 + b : x0 + b + tile] = f[r]
            if done:
                text(canvas, "success" if succ[r] else "fail", (x0 + b + 6, y0 + b + 20), 0.55, col, 2)
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=sorted(ms_ppo.TASKS))
    ap.add_argument("--run", action="append", required=True, help="LABEL=DIR_or_policy.pt (repeat; one column each)")
    ap.add_argument("--rows", type=int, default=4, help="layouts (parallel envs) per policy")
    ap.add_argument("--seed", type=int, default=ms_ppo.EVAL_SEED)
    ap.add_argument("--tile", type=int, default=224)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--hold", type=float, default=2.5, help="seconds to hold the final frame")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import imageio.v2 as imageio

    # Play every policy on the same layouts.
    horizon = ms_ppo.TASKS[a.task]["horizon"]
    env = ms_ppo.make_env(a.task, a.rows)
    labels, overall, results = [], [], []
    for spec in a.run:
        lab, path = spec.split("=", 1)
        d = path if os.path.isdir(path) else os.path.dirname(path)
        pt = os.path.join(path, "policy.pt") if os.path.isdir(path) else path
        res = run_policy(env, pt, a.seed, horizon, a.tile)
        labels.append(lab)
        overall.append(overall_success(d))
        results.append(res)
        layouts = res[1].astype(int).tolist()
        print(f"{lab:28s} overall {overall[-1]}  these layouts {layouts}  frames {len(res[0])}", flush=True)
    env.close()

    # Video, then hold the last frame.
    T = max(len(r[0]) for r in results)
    title = a.title or a.task
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    w = imageio.get_writer(
        a.out, fps=a.fps, codec="libx264", quality=8, macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"]
    )
    for t in range(T):
        w.append_data(compose(results, labels, overall, t, horizon, a.tile, title, hold_done=(t == T - 1)))
    last = compose(results, labels, overall, T - 1, horizon, a.tile, title, hold_done=True)
    for _ in range(int(a.hold * a.fps)):
        w.append_data(last)
    w.close()

    # Still grid and metadata.
    base = os.path.splitext(a.out)[0]
    imageio.imwrite(base + ".png", last)
    columns = [
        dict(label=l, overall_success=o, layouts_success=r[1].astype(int).tolist())
        for l, o, r in zip(labels, overall, results)
    ]
    meta = dict(task=a.task, seed=a.seed, rows=a.rows, columns=columns)
    json.dump(meta, open(base + ".json", "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
