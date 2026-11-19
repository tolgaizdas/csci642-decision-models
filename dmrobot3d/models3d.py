"""Policies for SkillTable-3D decisions. Every backend: decide(items) -> [(choice_key, latency_s, probs|None, n_out_tokens)].

  qev:<model>            OneJev-family decision model through the OneJev engine (images + text, one forward pass);
                         also serves elephant-1 / mammoth-1 (same engine) and LoRA adapters fine-tuned with OneJev's trainer
  vllm:<mode>:<model>    generative VLM (Qwen3.5) via vLLM: letter (1-token readout) | gen (short answer) | think (CoT)
  kev:<run>              Kev text decision model (text observations only)

Offline evaluation (E1-style) on a decision dataset:
    python models3d.py --backend qev:OmniJev/OneJev1.6-4B --obs image --data data3d/eval.jsonl --out results3d/e1/onejev4b_img.jsonl
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "dmrobot"))
from common import LETTERS, parse_letter  # noqa: E402

SYSTEM = ("You are the high-level decision module of a robot arm working on a tabletop. A low-level controller executes "
          "pick and place primitives. Given the camera image or scene description and the task instruction, choose the "
          "single best next action.")


# ----------------------------------------------------------------------------------------------- items
def item_from_record(rec, obs, root):
    from PIL import Image
    m = "image" if obs in ("image",) else "text"
    it = {"id": rec["id"], "family": rec["family"], "kind": rec["kind"], "valid": rec["valid"], "obs": obs,
          "state": rec[f"state_{m}"], "instructions": rec[f"instructions_{m}"], "options": rec[f"options_{m}"]}
    if obs == "both":
        it["state"] = rec["state_text"].replace("\n\nCoordinates", "\n\nCamera image (top-down view from behind the robot; "
                                                "the robot's left is the image's left): <image:1>\n\nCoordinates", 1)
    if obs in ("image", "both"):
        it["image"] = Image.open(os.path.join(root, rec["image"])).convert("RGB")
    return it


def data_uri(img):
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------------------------------------- OneJev engine
class QEV:
    def __init__(self, model, adapter=None, quantize=None, cuda_graphs=True, configured=False):
        import torch
        from qev.mm_engine import MMDecisionEngine, local_model_dir
        if configured:
            from configured_mm_engine import ConfiguredMMDecisionEngine
            MMDecisionEngine = ConfiguredMMDecisionEngine
        path = local_model_dir(model)
        if adapter:   # merge a LoRA adapter from OneJev's trainer into a local copy of the base weights
            path = merge_adapter(path, adapter)
        kw = {"head_dtype": os.environ["QEV_HEAD_DTYPE"]} if os.environ.get("QEV_HEAD_DTYPE") else {}   # e.g. bfloat16 on a 24 GB GPU
        self.eng = MMDecisionEngine(path, device="cuda:0", cuda_graphs=cuda_graphs, quantize=quantize, gpu_preprocess=True, **kw)
        self.name = model + (f"+{adapter}" if adapter else "")

    def request(self, it, extra_questions=None):
        from qev.schema import SystemOneRequest
        qs = {"next": {"type": "choice", "instructions": it["instructions"], "criteria": {o["desc"]: None for o in it["options"]}}}
        if extra_questions: qs.update(extra_questions)
        return SystemOneRequest.model_validate({"state": it["state"], "questions": qs})

    def ask(self, it, extra_questions=None):
        media = [{"type": "image", "image": it["image"]}] if "image" in it else []
        t = time.perf_counter()
        resp, meta = self.eng.decide(self.request(it, extra_questions), media=media)
        return resp, time.perf_counter() - t

    def decide(self, items):
        out = []
        for it in items:
            resp, lat = self.ask(it)
            a = resp.answers["next"]
            p = np.array([a.probabilities[o["desc"]] for o in it["options"]])
            out.append((it["options"][int(p.argmax())]["key"], lat, p, 0))
        return out

    def noul(self, it, text):
        """P(yes) for a yes/no question about the item's observation"""
        from qev.schema import SystemOneRequest
        media = [{"type": "image", "image": it["image"]}] if "image" in it else []
        req = SystemOneRequest.model_validate({"state": it["state"], "questions": {"q": {"type": "noul", "instructions": text}}})
        t = time.perf_counter()
        resp, _ = self.eng.decide(req, media=media)
        return float(resp.answers["q"].noul), time.perf_counter() - t


def merge_adapter(base_dir, adapter_dir):
    out = adapter_dir.rstrip("/") + "-merged"
    if os.path.exists(os.path.join(out, "config.json")): return out
    import shutil, torch, transformers
    from peft import PeftModel
    model = transformers.AutoModelForImageTextToText.from_pretrained(base_dir, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    model.save_pretrained(out, safe_serialization=True)
    for f in os.listdir(base_dir):
        if f.endswith((".json", ".jinja", ".txt", ".model")) and not f.startswith(("model", "config.json")) and not os.path.exists(os.path.join(out, f)):
            shutil.copy(os.path.join(base_dir, f), out)
    return out


# ----------------------------------------------------------------------------------------------- vLLM VLM
def letter_prompt(it, think):
    opts = "\n".join(f"{LETTERS[i]}. {o['desc']}" for i, o in enumerate(it["options"]))
    tail = ("Think it through, then end your reply with a final line of the form 'Answer: <letter>'." if think
            else "Reply with the letter of the best option only.")
    state = it["state"].replace("<image:1>", "(the image above)")
    return f"{state}\n\nQuestion: {it['instructions']}\nOptions:\n{opts}\n\n{tail}"


def vlm_messages(it, think):
    content = []
    if "image" in it: content.append({"type": "image_url", "image_url": {"url": data_uri(it["image"])}})
    content.append({"type": "text", "text": letter_prompt(it, think)})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


class VLLM:
    def __init__(self, model, mode, max_think=4096, gpu_util=0.85, max_model_len=8192, max_num_seqs=64, quantization=None, lat=None):
        from vllm import LLM, SamplingParams
        self.mode, self.lat, self.name = mode, lat, f"{model}:{mode}"
        self.llm = LLM(model, gpu_memory_utilization=gpu_util, max_model_len=max_model_len, seed=0, quantization=quantization,
                       max_num_seqs=max_num_seqs, limit_mm_per_prompt={"image": 1}, enable_prefix_caching=False)
        tok = self.llm.get_tokenizer()
        self.letter_ids = {}
        for i, L in enumerate(LETTERS):
            for s in (L, " " + L):
                ids = tok.encode(s, add_special_tokens=False)
                if len(ids) == 1: self.letter_ids.setdefault(ids[0], i)
        if mode == "letter": self.sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        elif mode == "gen": self.sp = SamplingParams(max_tokens=12, temperature=0.0)
        else: self.sp = SamplingParams(max_tokens=max_think, temperature=0.6, top_p=0.95, top_k=20, seed=0)

    def _letters(self, lp_dict, k):
        lp = np.full(k, -1e9)
        for tid, l in lp_dict.items():
            j = self.letter_ids.get(tid)
            if j is not None and j < k: lp[j] = max(lp[j], l.logprob)
        p = np.exp(lp - lp.max()); p /= p.sum()
        return p

    def generate(self, items):
        think = self.mode == "think"
        return self.llm.chat([vlm_messages(it, think) for it in items], self.sp,
                             chat_template_kwargs={"enable_thinking": think}, use_tqdm=False)

    def decide(self, items, timed=False):
        """timed=True: one request at a time, wall-clock latency (batch size 1); else batched, latency from self.lat"""
        if timed:
            outs, lats = [], []
            for it in items:
                t = time.perf_counter(); outs += self.generate([it]); lats.append(time.perf_counter() - t)
        else:
            outs, lats = self.generate(items), None
        res = []
        for i, (it, out) in enumerate(zip(items, outs)):
            o, k = out.outputs[0], len(it["options"])
            if self.mode == "letter":
                p = self._letters(o.logprobs[0], k); j = int(p.argmax()); n = 1
            else:
                j, p, n = parse_letter(o.text, k), None, len(o.token_ids)
            key = it["options"][j]["key"] if j is not None else None
            lat = lats[i] if lats else (self.lat["a"] + self.lat.get("b", 0.0) * n if self.lat else 0.0)
            res.append([key, lat, p, n, o.text[-400:] if self.mode != "letter" else ""])
        # budget forcing: a thought that hit the token cap is closed and the answer letter is read in one more pass
        miss = [i for i, r in enumerate(res) if r[0] is None]
        if miss and self.mode == "think":
            from vllm import SamplingParams
            # reuse the exact prompt vLLM rendered (image placeholder included), append the truncated thought + forced answer
            prompts = [{"prompt": outs[i].prompt + outs[i].outputs[0].text + "\n</think>\n\nAnswer: ",
                        **({"multi_modal_data": {"image": items[i]["image"]}} if "image" in items[i] else {})} for i in miss]
            try:
                forced = self.llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False)
                for i, fo in zip(miss, forced):
                    p = self._letters(fo.outputs[0].logprobs[0], len(items[i]["options"]))
                    res[i][0] = items[i]["options"][int(p.argmax())]["key"]
                    res[i][4] = "[forced] " + res[i][4]
            except Exception as e:   # fallback: the last option letter the thought mentioned (else the first option)
                import re
                print("budget forcing failed:", repr(e)[:300], flush=True)
                for i in miss:
                    k = len(items[i]["options"])
                    ls = [LETTERS.index(c) for c in re.findall(r"\b([A-P])\b", outs[i].outputs[0].text) if LETTERS.index(c) < k]
                    res[i][0] = items[i]["options"][ls[-1] if ls else 0]["key"]
                    res[i][4] = "[fallback] " + res[i][4]
        return [tuple(r[:4]) + (r[4],) for r in res]


# ----------------------------------------------------------------------------------------------- Kev (text)
class Kev:
    def __init__(self, run):
        from dataclasses import replace
        import torch
        from kev.checkpoint import Checkpoint, LoadOptions, fused_available
        from kev.serve import Server
        ck = Checkpoint(run)
        opts = LoadOptions.from_env()
        opts = replace(opts, backend=opts.backend or "auto", dtype=opts.dtype or torch.bfloat16,
                       cuda_graphs=True if opts.cuda_graphs is None else opts.cuda_graphs,
                       fused=fused_available() if opts.fused is None else opts.fused)
        tok, model = ck.load("cuda", opts)
        self.srv = Server(ck, tok, model, "cuda")
        self.name = run

    def decide(self, items):
        from kev.api import SystemOneRequest
        out = []
        for it in items:
            req = SystemOneRequest.model_validate({"state": it["state"], "questions": {"next": {
                "type": "choice", "instructions": it["instructions"], "criteria": {o["desc"]: None for o in it["options"]}}}})
            t = time.perf_counter(); body = self.srv.answer(req); lat = time.perf_counter() - t
            a = body["answers"]["next"]
            p = np.array([a["probabilities"][o["desc"]] for o in it["options"]])
            out.append((it["options"][int(p.argmax())]["key"], lat, p, 0))
        return out


def make_backend(spec, **kw):
    kind, _, rest = spec.partition(":")
    if kind == "qev":
        model, _, adapter = rest.partition("@")
        return QEV(model, adapter or None, quantize=kw.get("quantize"))
    if kind == "vllm":
        mode, _, model = rest.partition(":")
        return VLLM(model, mode, gpu_util=kw.get("gpu_util", 0.85), max_num_seqs=kw.get("max_num_seqs", 64),
                    quantization=kw.get("quantization"), lat=kw.get("lat"))
    if kind == "kev":
        return Kev(rest)
    raise ValueError(spec)


# ----------------------------------------------------------------------------------------------- offline eval
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--obs", default="image", choices=["image", "text", "both"])
    ap.add_argument("--data", default="data3d/eval.jsonl")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--n_lat", type=int, default=40, help="vllm: items timed one at a time")
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--max_num_seqs", type=int, default=64)
    ap.add_argument("--quantize", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = os.path.dirname(os.path.abspath(a.data))
    recs = [json.loads(l) for l in open(a.data)][: a.n]
    items = [item_from_record(r, a.obs, root) for r in recs]
    be = make_backend(a.backend, gpu_util=a.gpu_util, max_num_seqs=a.max_num_seqs, quantize=a.quantize)
    t0 = time.time()
    if isinstance(be, VLLM):
        res = be.decide(items)
        timed = be.decide(items[: a.n_lat], timed=True)
        lat = [r[1] for r in timed]
        res = [(r[0], (lat[i] if i < len(lat) else None), r[2], r[3], r[4]) for i, r in enumerate(res)]
    else:
        be.decide(items[:10])   # warm-up (CUDA graphs)
        res = be.decide(items)
        lat = [r[1] for r in res]
    wall = time.time() - t0
    out = []
    for it, r in zip(items, res):
        out.append({"id": it["id"], "family": it["family"], "kind": it["kind"], "choice": r[0], "correct": r[0] in it["valid"],
                    "parse_fail": r[0] is None, "latency_s": r[1], "ntok": r[3],
                    "probs": None if r[2] is None else [float(x) for x in r[2]],
                    "valid": it["valid"], "text": r[4] if len(r) > 4 else ""})
    lat_ok = [l for l in lat if l is not None][3:] or lat
    s = {"backend": a.backend, "obs": a.obs, "n": len(out), "acc": float(np.mean([o["correct"] for o in out])),
         "parse_fail": float(np.mean([o["parse_fail"] for o in out])), "lat_median_s": float(np.median(lat_ok)),
         "lat_p90_s": float(np.percentile(lat_ok, 90)), "mean_out_tokens": float(np.mean([o["ntok"] for o in out])), "wall_s": wall}
    by = {}
    for o in out: by.setdefault(o["family"], []).append(o["correct"])
    s["by_family"] = {f: float(np.mean(v)) for f, v in sorted(by.items())}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        f.write(json.dumps(s) + "\n")
        for o in out: f.write(json.dumps(o) + "\n")
    print(json.dumps(s, indent=1))
