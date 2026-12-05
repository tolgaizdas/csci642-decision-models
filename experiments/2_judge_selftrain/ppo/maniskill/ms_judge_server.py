"""Long-lived judge for ManiSkill PPO (decision-model environment, GPU).

The client sends the scene description and questions with every photo, so one server works for any ManiSkill task.
One JSON line per request:
    request   {"items": [{"image": "/abs/path.png", "state": "Camera image of ...: <image:1>",
                          "questions": {"yn": ["yes", "no"], ...}, "instructions": {"yn": "Is ...?", ...}}, ...]}
    reply     {"probs": [{"yn": {"yes": 0.9, "no": 0.1}, ...}, ...]}
All questions about one photo are answered in one forward pass. Everything else this process prints goes to stderr.

Other judges, same request:
  --rm DIR           a trained reward model (dmrobot3d/reward_model.py); reply {"probs": [{"rm": P(success)}, ...]}
  --kind vlm         a general VLM asked the same questions zero-shot; reply as for a decision model
  --kind roboreward  RoboReward-8B; reply {"probs": [{"rr": [P(1)..P(5)]}, ...]}
"""

import argparse
import json
import os
import sys

DMROBOT3D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "dmrobot3d")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rm", default=None, help="reward-model dir: serve it instead of the decision model")
    ap.add_argument(
        "--configured",
        action="store_true",
        help="dmrobot3d's ConfiguredMMDecisionEngine (honors the "
        "checkpoint's readout.json; how Joey-1 and fine-tuned Joey are served) instead of the plain engine",
    )
    ap.add_argument(
        "--kind",
        default="decision",
        choices=["decision", "vlm", "roboreward"],
        help="vlm: --model is a general VLM asked the same questions zero-shot (reply like a decision model); "
        'roboreward: --model is RoboReward-8B, reply {"rr": [P(1)..P(5)]} per photo (vlm_judges.py)',
    )
    a = ap.parse_args()

    proto = os.fdopen(os.dup(1), "w", buffering=1)  # the protocol channel
    os.dup2(2, 1)  # library prints go to stderr, not into the protocol
    from PIL import Image

    # General VLM or RoboReward.
    if a.kind != "decision":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from vlm_judges import RoboReward, ZeroShotVLM

        sc = ZeroShotVLM(a.model) if a.kind == "vlm" else RoboReward(a.model)
        proto.write(json.dumps({"ready": a.model}) + "\n")
        for line in sys.stdin:
            items = json.loads(line)["items"]
            imgs = [Image.open(it["image"]).convert("RGB") for it in items]
            if a.kind == "vlm":
                out = sc.score(imgs, items)
            else:
                out = [{"rr": r["p"]} for r in sc.score(imgs, [it["task"] for it in items])]
            proto.write(json.dumps({"probs": out}) + "\n")
        return

    # Trained reward model.
    if a.rm:
        sys.path.insert(0, DMROBOT3D)
        from reward_model import RewardScorer

        scorer = RewardScorer(a.rm)
        proto.write(json.dumps({"ready": a.rm}) + "\n")
        for line in sys.stdin:
            items = json.loads(line)["items"]
            p = scorer.score(
                [Image.open(it["image"]).convert("RGB") for it in items],
                [it["instructions"]["yn"] for it in items],
                [it["state"] for it in items],
            )
            proto.write(json.dumps({"probs": [{"rm": x} for x in p]}) + "\n")
        return

    # Decision model.
    from qev.mm_engine import MMDecisionEngine, local_model_dir
    from qev.schema import SystemOneRequest

    if a.configured:
        sys.path.insert(0, DMROBOT3D)
        from configured_mm_engine import ConfiguredMMDecisionEngine

        eng = ConfiguredMMDecisionEngine(local_model_dir(a.model), device="cuda:0", gpu_preprocess=True)
    else:
        eng = MMDecisionEngine(local_model_dir(a.model), device="cuda:0", cuda_graphs=True, gpu_preprocess=True)

    proto.write(json.dumps({"ready": a.model}) + "\n")
    for line in sys.stdin:
        out = []
        for it in json.loads(line)["items"]:
            req = SystemOneRequest.model_validate(
                {
                    "state": it["state"],
                    "questions": {
                        q: {
                            "type": "choice",
                            "instructions": it["instructions"][q],
                            "criteria": {o: None for o in opts},
                        }
                        for q, opts in it["questions"].items()
                    },
                }
            )
            img = Image.open(it["image"]).convert("RGB")
            resp, _ = eng.decide(req, media=[{"type": "image", "image": img}])
            out.append({q: {k: float(v) for k, v in resp.answers[q].probabilities.items()} for q in it["questions"]})
        proto.write(json.dumps({"probs": out}) + "\n")


if __name__ == "__main__":
    main()
