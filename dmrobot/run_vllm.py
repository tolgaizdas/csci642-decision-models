"""Generative-LLM and letter-readout ("zero-shot decision model") baselines with vLLM.

modes:
  letter : one forward pass, probabilities = softmax over the option-letter logits (decision-model readout)
  gen    : greedy generation without thinking, parse the letter
  think  : thinking mode (chain of thought), parse 'Answer: X'
Accuracy is computed on the full set with batched inference; latency on the first --n_lat items one request at a time
(batch size 1, as a robot would query it).
"""
import argparse, json, math, os, time
import numpy as np
from vllm import LLM, SamplingParams
from common import LETTERS, load, messages, parse_letter

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--mode", choices=["letter", "gen", "think"], required=True)
ap.add_argument("--data", default="data/eval.jsonl")
ap.add_argument("--n", type=int, default=None)
ap.add_argument("--n_lat", type=int, default=60)
ap.add_argument("--max_think", type=int, default=4096)
ap.add_argument("--out", required=True)
ap.add_argument("--gpu_util", type=float, default=0.85)
ap.add_argument("--max_model_len", type=int, default=8192)
ap.add_argument("--quantization", default=None)
ap.add_argument("--max_num_seqs", type=int, default=256)
args = ap.parse_args()

items = load(args.data, args.n)
llm = LLM(args.model, gpu_memory_utilization=args.gpu_util, max_model_len=args.max_model_len, seed=0,
          quantization=args.quantization, enable_prefix_caching=False,
          max_num_seqs=args.max_num_seqs)
tok = llm.get_tokenizer()
think = args.mode == "think"
ctk = {"enable_thinking": think}
if args.mode == "letter":
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
elif args.mode == "gen":
    sp = SamplingParams(max_tokens=12, temperature=0.0)
else:
    sp = SamplingParams(max_tokens=args.max_think, temperature=0.6, top_p=0.95, top_k=20, seed=0)

letter_ids = {}
for i, L in enumerate(LETTERS):
    for s in (L, " " + L):
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1: letter_ids.setdefault(ids[0], i)


def decode(out, k):
    o = out.outputs[0]
    if args.mode == "letter":
        lp = np.full(k, -1e9)
        for tid, l in o.logprobs[0].items():
            j = letter_ids.get(tid)
            if j is not None and j < k: lp[j] = max(lp[j], l.logprob)
        mass = float(np.exp(lp[lp > -1e8]).sum())
        p = np.exp(lp - lp.max()); p /= p.sum()
        return int(p.argmax()), p.tolist(), {"letter_mass": mass, "ntok": 1}
    j = parse_letter(o.text, k)
    return j, None, {"ntok": len(o.token_ids), "text": o.text[-300:]}


msgs = [messages(it, think) for it in items]
t0 = time.time()
outs = llm.chat(msgs, sp, chat_template_kwargs=ctk, use_tqdm=True)
batch_time = time.time() - t0
recs = []
for it, out in zip(items, outs):
    k = len(it["options"])
    j, p, info = decode(out, k)
    choice = it["options"][j]["key"] if j is not None else None
    recs.append({"id": it["id"], "family": it["family"], "kind": it["kind"], "choice": choice, "probs": p,
                 "correct": choice in it["valid"], "parse_fail": j is None, **info})

# sequential latency (batch size 1)
lat = []
for it in items[: args.n_lat]:
    t = time.time(); o = llm.chat([messages(it, think)], sp, chat_template_kwargs=ctk, use_tqdm=False); lat.append(time.time() - t)
for r, l in zip(recs, lat): r["latency_s"] = l

acc = float(np.mean([r["correct"] for r in recs]))
summary = {"model": args.model, "mode": args.mode, "n": len(recs), "acc": acc,
           "parse_fail": float(np.mean([r["parse_fail"] for r in recs])),
           "lat_median_s": float(np.median(lat[5:] if len(lat) > 10 else lat)), "lat_p90_s": float(np.percentile(lat[5:] if len(lat) > 10 else lat, 90)),
           "mean_out_tokens": float(np.mean([r["ntok"] for r in recs])), "batch_time_s": batch_time}
by = {}
for r in recs: by.setdefault(r["family"], []).append(r["correct"])
summary["by_family"] = {f: float(np.mean(v)) for f, v in sorted(by.items())}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "w") as f:
    f.write(json.dumps(summary) + "\n")
    for r in recs: f.write(json.dumps(r) + "\n")
print(json.dumps(summary, indent=1))
