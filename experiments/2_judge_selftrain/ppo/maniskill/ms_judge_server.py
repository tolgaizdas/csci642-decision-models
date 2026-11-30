"""Long-lived Elephant-1 judge for ManiSkill PPO (decision-model environment, GPU).

Generic: the client sends the scene description and the multiple-choice questions with every photo, so the same
server serves any ManiSkill task. One JSON line per request:
    request   {"items": [{"image": "/abs/path.png", "state": "Camera image of ...: <image:1>",
                          "questions": {"yn": ["yes", "no"], ...}, "instructions": {"yn": "Is ...?", ...}}, ...]}
    reply     {"probs": [{"yn": {"yes": 0.9, "no": 0.1}, ...}, ...]}
All questions about one photo are answered in one forward pass. Everything else this process prints goes to stderr.

With --rm DIR it serves a trained reward model (dmrobot3d/reward_model.py: Qwen3.5-4B + scalar head) instead:
same request, reply {"probs": [{"rm": P(success)}, ...]} for each photo's yes/no question ("yn").
"""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rm", default=None, help="reward-model dir: serve it instead of the decision model")
    ap.add_argument("--configured", action="store_true", help="dmrobot3d's ConfiguredMMDecisionEngine (honors the "
                    "checkpoint's readout.json; how Joey-1 and fine-tuned Joey are served) instead of the plain engine")
    a = ap.parse_args()
    proto = os.fdopen(os.dup(1), "w", buffering=1)   # the protocol channel
    os.dup2(2, 1)                                     # library prints go to stderr, not into the protocol
    from PIL import Image
    if a.rm:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "dmrobot3d"))
        from reward_model import RewardScorer
        scorer = RewardScorer(a.rm)
        proto.write(json.dumps({"ready": a.rm}) + "\n")
        for line in sys.stdin:
            items = json.loads(line)["items"]
            p = scorer.score([Image.open(it["image"]).convert("RGB") for it in items], [it["instructions"]["yn"] for it in items],
                             [it["state"] for it in items])
            proto.write(json.dumps({"probs": [{"rm": x} for x in p]}) + "\n")
        return
    from qev.mm_engine import MMDecisionEngine, local_model_dir
    from qev.schema import SystemOneRequest
    if a.configured:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "dmrobot3d"))
        from configured_mm_engine import ConfiguredMMDecisionEngine
        eng = ConfiguredMMDecisionEngine(local_model_dir(a.model), device="cuda:0", gpu_preprocess=True)
    else:
        eng = MMDecisionEngine(local_model_dir(a.model), device="cuda:0", cuda_graphs=True, gpu_preprocess=True)
    proto.write(json.dumps({"ready": a.model}) + "\n")
    for line in sys.stdin:
        out = []
        for it in json.loads(line)["items"]:
            req = SystemOneRequest.model_validate({"state": it["state"], "questions": {
                q: {"type": "choice", "instructions": it["instructions"][q], "criteria": {o: None for o in opts}}
                for q, opts in it["questions"].items()}})
            resp, _ = eng.decide(req, media=[{"type": "image", "image": Image.open(it["image"]).convert("RGB")}])
            out.append({q: {k: float(v) for k, v in resp.answers[q].probabilities.items()} for q in it["questions"]})
        proto.write(json.dumps({"probs": out}) + "\n")


if __name__ == "__main__":
    main()
