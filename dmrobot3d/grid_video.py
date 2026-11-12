"""Tile several episode videos into one grid, synced on simulated time; finished clips freeze on their last frame.

    python grid_video.py out.mp4 a.mp4 b.mp4 ... [--cols 3] [--w 480] [--speed 2]
"""
import argparse
import math
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("clips", nargs="+")
ap.add_argument("--cols", type=int, default=3); ap.add_argument("--w", type=int, default=480)
ap.add_argument("--speed", type=float, default=2.0)
a = ap.parse_args()


def dur(p):
    o = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p], capture_output=True, text=True)
    return float(o.stdout.strip())


D = [dur(c) for c in a.clips]
T, n, h = max(D), len(a.clips), a.w * 3 // 4
rows = math.ceil(n / a.cols)
f = "".join(f"[{i}:v]tpad=stop_mode=clone:stop_duration={T - d + 1.5:.2f},scale={a.w}:{h},setpts=PTS/{a.speed}[v{i}];"
            for i, d in enumerate(D))
for i in range(n, rows * a.cols):  # blank cells
    f += f"color=c=black:s={a.w}x{h}:d={T / a.speed + 1:.2f}[v{i}];"
lay = "|".join(f"{(i % a.cols) * a.w}_{(i // a.cols) * h}" for i in range(rows * a.cols))
f += "".join(f"[v{i}]" for i in range(rows * a.cols)) + f"xstack=inputs={rows * a.cols}:layout={lay}:shortest=0[v]"
cmd = ["ffmpeg", "-loglevel", "error", "-y"] + sum([["-i", c] for c in a.clips], []) + \
      ["-filter_complex", f, "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", a.out]
subprocess.run(cmd, check=True)
print("wrote", a.out, f"({(T + 1.5) / a.speed:.0f}s)")
