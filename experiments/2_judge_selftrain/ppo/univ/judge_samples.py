"""Short judge samples: one probe photo with every judge's verdict, the bars filling in over 6 s, no title (1280x624).

Same style as judges_StackCube_clip_notitle.mp4.

    python judge_samples.py --raw work/maniskill_univ --out_dir results/maniskill_univ/videos/judge_samples

Photos and scores are the probe set's (run_univ.sh probe, with UNIV_PROBE_BASELINES=1). Picked by judge_video.py's rules:
  fooled  simulator failure off by at least MIN_DIST cm (stacking: not a real stack), the Qwen reward model says
          success, both fine-tuned decision models say failure; up to --per_task per task, distinct policies,
          largest distance first
  missed  (TwoRobotStackCube) simulator success that the reward model rejects and both fine-tuned decision models
          accept; most confident rejection first
samples.json lists every sample with its scores and how many photos fit each rule (and its reverse) per task.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge_video as jv  # noqa: E402

TASKS = [
    "StackCube-v1",
    "PickCube-v1",
    "PullCube-v1",
    "PokeCube-v1",
    "PushCube-v1",
    "PlaceSphere-v1",
    "TwoRobotStackCube-v1",
]
CROP = 96  # rows above the photo: the title area (empty here) -> 720 - 96 = 624
DONE = {("StackCube-v1", "img/ft_elephant_yes_17.png")}  # already cut from judges.mp4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--per_task", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument(
        "--only", default="", help="TASK:img/NAME.png,... render just these photos (no rule, no contact sheet)"
    )
    ap.add_argument("--baselines", default="", help="comma-separated baseline judge keys to show (default: all scored)")
    ap.add_argument("--tight", action="store_true", help="notes under the judges, frame cropped just below the photo")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    from PIL import Image

    os.makedirs(a.out_dir, exist_ok=True)
    if a.baselines:
        keep = set(a.baselines.split(","))
        jv.JUDGES[:] = [j for j in jv.JUDGES if j[2] != "Baselines" or j[0] in keep]

    # Pick the photos: listed with --only, or by the rules in the module docstring.
    picks, counts = [], {}
    if a.only:
        for spec in a.only.split(","):
            t, img = spec.split(":", 1)
            p = jv.Probe(a.raw, t)
            picks.append((p, next(k for k, r in enumerate(p.rows) if r["image"] == img), "only"))
    for t in [] if a.only else TASKS:
        p = jv.Probe(a.raw, t)
        vf = p.visible_fail()
        fooled = vf & p.v[jv.RM] & p.ft_all(False)
        rev = vf & ~p.v[jv.RM] & p.ft_all(True)
        counts[t] = dict(fooled=int(fooled.sum()), fooled_reverse=int(rev.sum()))
        # One spare candidate, in case a pick was already cut (DONE).
        cand = jv.pick(p, fooled, key=lambda i: -p.dist[i], n=a.per_task + 1)
        idx = [i for i in cand if (t, p.rows[i]["image"]) not in DONE][: a.per_task]
        picks += [(p, i, "fooled") for i in idx]
        if t == "TwoRobotStackCube-v1":
            missed = p.y & ~p.v[jv.RM] & p.ft_all(True)
            mrev = p.y & p.v[jv.RM] & p.ft_all(False)
            counts[t].update(missed=int(missed.sum()), missed_reverse=int(mrev.sum()))
            picks += [(p, i, "missed") for i in jv.pick(p, missed, key=lambda i: p.S[jv.RM][i], n=a.per_task)]

    # Render each pick: an MP4 plus a PNG of its last frame.
    log, sheet = [], []
    n = int(a.seconds * jv.FPS)
    for p, i, kind in picks:
        r = p.rows[i]
        name = f"{jv.TASK_NAME[p.task]}_{os.path.basename(r['image'])[:-4]}{a.suffix}"
        bottom = CROP + 14 + 560 + 14 if a.tight else jv.H  # title area (empty) + gap + photo + margin

        w = jv.video_writer(os.path.join(a.out_dir, name + ".mp4"))
        for f in range(n):
            progress = min(1.0, f / (1.2 * jv.FPS))
            frame = jv.example_frame(p, i, "", "", progress, notes_below=a.tight)
            fr = np.asarray(frame)[CROP:bottom]
            w.append_data(fr)
        w.close()
        Image.fromarray(fr).save(os.path.join(a.out_dir, name + ".png"))
        sheet.append(fr)
        log.append(
            dict(
                file=name + ".mp4",
                task=p.task,
                kind=kind,
                image=r["image"],
                policy=r["policy"],
                label=r["label"],
                dist_cm=r.get("dist_cm"),
                scores={k: float(p.S[k][i]) for k in p.S},
            )
        )
        print("wrote", name, kind, f"{r.get('dist_cm')} cm", flush=True)

    if a.only:
        json.dump(log, open(os.path.join(a.out_dir, f"samples{a.suffix}.json"), "w"), indent=1)
        return
    json.dump(dict(counts=counts, samples=log), open(os.path.join(a.out_dir, "samples.json"), "w"), indent=1)

    # Contact sheet of the final frames, 3 per row at half size.
    th = [np.asarray(Image.fromarray(s).resize((640, 312))) for s in sheet]
    while len(th) % 3:
        th.append(np.full_like(th[0], 255))
    rows = [np.concatenate(th[k : k + 3], axis=1) for k in range(0, len(th), 3)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(os.path.join(a.out_dir, "_contact_sheet.png"))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
