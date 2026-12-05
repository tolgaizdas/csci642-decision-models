"""OneJev SFT rows for fine-tuning a decision-model judge on ManiSkill photos (the reward model's labelled photos).

    python ms_sft_rows.py DATA_DIR/train --kind yes|outcome --out rows.jsonl

  yes      the yes/no question of the judge_yes reward; target = ManiSkill's official success (the reward model's label)
  outcome  the outcome question of the judge_margin reward; target = the success answer when the outcome is achieved
           (the jitter-free 'stacked' flag), otherwise the task's fail_oc answer
State text, question and options are the same as in ms_ppo.TASKS.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms_ppo import TASKS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--kind", required=True, choices=["yes", "outcome"])
    ap.add_argument("--task", default="StackCube-v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="", help="prepended to image paths (pooled multi-task rows share a media root)")
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()

    spec = TASKS[a.task]
    q = "yn" if a.kind == "yes" else "oc"
    opts = spec["questions"][q]
    n = pos = 0
    with open(a.out, "a" if a.append else "w") as f:
        for line in open(os.path.join(a.data, "items.jsonl")):
            r = json.loads(line)
            if a.kind == "yes":
                ans = "yes" if r["label"] else "no"
            else:
                ans = spec["correct"]["oc"] if r["stacked"] else spec["fail_oc"]
            assert ans in opts

            row = {
                "id": f"ms-{a.task}-{a.kind}-{os.path.basename(r['image'])}",
                "task": f"maniskill_{a.task}_{a.kind}",
                "source": "maniskill",
                "split": "train",
                "state": spec["state"],
                "question": {
                    "type": "choice",
                    "instructions": spec["instructions"][q],
                    "criteria": {o: None for o in opts},
                },
                "target": {ans: 1.0},
                "media": [{"type": "image", "path": a.prefix + r["image"], "h": 448, "w": 448}],
            }
            f.write(json.dumps(row) + "\n")
            n += 1
            pos += ans in ("yes", spec["correct"]["oc"])
    print(f"{n} {a.kind} rows, {pos} with the success answer -> {a.out}")


if __name__ == "__main__":
    main()
