"""Kev decision model (pointer head + LoRA on Qwen3.5) evaluated on the robot decision set, in-process, batch size 1."""
import argparse, json, os, sys, time
import numpy as np
from dataclasses import replace

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="jaredpalmer/kev-4b")
ap.add_argument("--data", default="data/eval.jsonl")
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--out", required=True)
args = ap.parse_args()

import torch
from kev.checkpoint import Checkpoint, LoadOptions, fused_available
from kev.serve import Server
from kev.api import SystemOneRequest
from common import kev_request, load

items = load(args.data, args.n)
ck = Checkpoint(args.run)
opts = LoadOptions.from_env()
opts = replace(opts, backend=opts.backend or "auto", dtype=opts.dtype or torch.bfloat16,
               cuda_graphs=True if opts.cuda_graphs is None else opts.cuda_graphs,
               fused=fused_available() if opts.fused is None else opts.fused)
tok, model = ck.load("cuda", opts)
srv = Server(ck, tok, model, "cuda")
print("loaded", args.run, "fused", opts.fused, "temperature", model.head.temperature)

def ask(it):
    req = SystemOneRequest.model_validate(kev_request(it))
    t = time.time(); body = srv.answer(req); wall = time.time() - t
    return body, wall

for it in items[:20]: ask(it)  # warm-up (CUDA graph capture)
srv.wait_idle()
for it in items[:20]: ask(it)

recs = []
for it in items:
    body, wall = ask(it)
    a = body["answers"]["next"]
    descs = [o["desc"] for o in it["options"]]
    p = [a["probabilities"][d] for d in descs]
    j = int(np.argmax(p)); choice = it["options"][j]["key"]
    recs.append({"id": it["id"], "family": it["family"], "kind": it["kind"], "choice": choice, "probs": p,
                 "correct": choice in it["valid"], "latency_s": wall, "model_ms": body["latency_ms"], "ntok": 0})

lat = [r["latency_s"] for r in recs]
summary = {"model": args.run, "mode": "kev", "n": len(recs), "acc": float(np.mean([r["correct"] for r in recs])), "parse_fail": 0.0,
           "lat_median_s": float(np.median(lat)), "lat_p90_s": float(np.percentile(lat, 90)),
           "model_ms_median": float(np.median([r["model_ms"] for r in recs])), "mean_out_tokens": 0}
by = {}
for r in recs: by.setdefault(r["family"], []).append(r["correct"])
summary["by_family"] = {f: float(np.mean(v)) for f, v in sorted(by.items())}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    f.write(json.dumps(summary) + "\n")
    for r in recs: f.write(json.dumps(r) + "\n")
print(json.dumps(summary, indent=1))
srv.close()
