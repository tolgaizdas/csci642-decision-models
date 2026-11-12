"""Side-by-side comparison video: same episode seed, two policies, synced on simulated time.

    python compose_video.py left.mp4 right.mp4 out.mp4 [--title "..."]
The shorter clip freezes on its last frame (its final SUCCESS / FAILED caption) until the longer one ends.
"""
import argparse
import subprocess

ap = argparse.ArgumentParser()
ap.add_argument("left"); ap.add_argument("right"); ap.add_argument("out")
ap.add_argument("--speed", type=float, default=2.0, help="playback speed-up")
ap.add_argument("--ffmpeg", default="ffmpeg")
a = ap.parse_args()


def dur(p):
    o = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p], capture_output=True, text=True)
    return float(o.stdout.strip())


L, R = dur(a.left), dur(a.right)
T = max(L, R)
f = (f"[0:v]tpad=stop_mode=clone:stop_duration={T - L + 0.5:.2f},setpts=PTS/{a.speed}[l];"
     f"[1:v]tpad=stop_mode=clone:stop_duration={T - R + 0.5:.2f},setpts=PTS/{a.speed}[r];"
     f"[l][r]hstack=inputs=2,pad=iw+12:ih:6:0:color=black[v]")
subprocess.run([a.ffmpeg, "-loglevel", "error", "-y", "-i", a.left, "-i", a.right, "-filter_complex", f, "-map", "[v]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", a.out], check=True)
print("wrote", a.out, f"({T / a.speed:.0f}s)")
