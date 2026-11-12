"""OneJev / joey-style decision models via the OneJev `qev` engine (one forward pass, letter-slot readout)."""
import argparse, json, os, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="OmniJev/OneJev1.6-4B")
ap.add_argument("--data", default="data/eval.jsonl")
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--cuda_graphs", type=int, default=1)
ap.add_argument("--out", required=True)
args = ap.parse_args()
from qev.engine import DecisionEngine
from qev.schema import SystemOneRequest
from common import kev_request, load
items = load(args.data, args.n)
eng = DecisionEngine(args.model, device="cuda:0", cuda_graphs=bool(args.cuda_graphs))
print("loaded", eng.info, flush=True)
def ask(it):
    t = time.time(); resp, _ = eng.decide(SystemOneRequest.model_validate(kev_request(it))); return resp, time.time() - t
for it in items[:20]: ask(it)
recs = []
for it in items:
    resp, wall = ask(it)
    a = resp.answers["next"]
    p = [a.probabilities[o["desc"]] for o in it["options"]]
    j = int(np.argmax(p)); choice = it["options"][j]["key"]
    recs.append({"id": it["id"], "family": it["family"], "kind": it["kind"], "choice": choice, "probs": p,
                 "correct": choice in it["valid"], "latency_s": wall, "ntok": 0})
lat = [r["latency_s"] for r in recs]
s = {"model": args.model, "mode": "qev", "n": len(recs), "acc": float(np.mean([r["correct"] for r in recs])), "parse_fail": 0.0,
     "lat_median_s": float(np.median(lat)), "lat_p90_s": float(np.percentile(lat, 90)), "mean_out_tokens": 0}
by = {}
for r in recs: by.setdefault(r["family"], []).append(r["correct"])
s["by_family"] = {f: float(np.mean(v)) for f, v in sorted(by.items())}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    f.write(json.dumps(s) + "\n")
    for r in recs: f.write(json.dumps(r) + "\n")
print(json.dumps(s, indent=1))
