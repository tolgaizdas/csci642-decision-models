"""Long-lived Elephant-1 judge for LIBERO PPO (decision-model environment, GPU).

libero_ppo.py runs in the LIBERO environment (Python 3.10) and cannot import OneJev, so it starts this process and
talks to it over a pipe, one JSON line per request:
    request   {"items": [{"image": "/abs/path.png", "target": "ketchup", "scene": ["alphabet_soup", ...]}, ...]}
    reply     {"p_yes": [...], "p_cor": [...], "p_margin": [...]}
(p_margin = P(commanded item) - the largest other option's probability, as ll_rl.py's cor_margin.)
The questions are exactly judge.py's (shared via judge.ask). Everything else this process prints goes to stderr.
"""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    proto = os.fdopen(os.dup(1), "w", buffering=1)   # the protocol channel
    os.dup2(2, 1)                                     # library prints go to stderr, not into the protocol
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))   # Experiment 2's judge.py
    from PIL import Image
    import judge
    eng = judge.load_engine(a.model)
    proto.write(json.dumps({"ready": a.model}) + "\n")
    for line in sys.stdin:
        req = json.loads(line)
        py, pc, pm = [], [], []
        for it in req["items"]:
            y, pd = judge.ask(eng, Image.open(it["image"]).convert("RGB"), it["target"], it["scene"])
            c = pd.get(it["target"], 0.0)
            py.append(y); pc.append(c)
            pm.append(c - max([v for k, v in pd.items() if k != it["target"]] or [0.0]))
        proto.write(json.dumps({"p_yes": py, "p_cor": pc, "p_margin": pm}) + "\n")


if __name__ == "__main__":
    main()
