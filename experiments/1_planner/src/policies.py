"""Policies that choose the robot's next step.

Every policy has decide(items) -> [(choice_key, latency_s, probs or None, n_tokens, text)].

  oracle                 always picks a correct option (the simulator knows the answer); upper bound
  random                 picks a random option; lower bound
  dm:<model or dir>      decision model through the OneJev engine: one forward pass gives a probability for every
                         option, the robot takes the most likely one. Works for baselabs/elephant-1 and for a merged
                         fine-tuned copy (a local directory).
  vllm:think:<model>     generative VLM (e.g. Qwen/Qwen3.5-4B) via vLLM: it writes its reasoning, then "Answer: <letter>"
  vllm:letter:<model>    the same VLM answering with a single letter, no reasoning

Latency: decision models are timed per call (batch size 1). vLLM runs batched for speed, so each answer is charged
the batch-size-1 latency fitted offline: a + b * generated_tokens (see summarize_offline.py).
"""

from __future__ import annotations

import base64
import io
import random
import re
import time

import numpy as np

LETTERS = "ABCDEFGHIJKLMNOP"
SYSTEM = (
    "You are the high-level decision module of a robot arm working on a tabletop. A low-level controller executes "
    "pick and place primitives. Given the camera image or scene description and the task instruction, choose the "
    "single best next action."
)


# --- Reference policies ---


class Oracle:
    name = "oracle"

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def decide(self, items):
        from episode3d import oracle_choice

        return [(oracle_choice(it, self.rng), 0.0, None, 0, "") for it in items]


class RandomPolicy:
    name = "random"

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def decide(self, items):
        return [(self.rng.choice(it["options"])["key"], 0.0, None, 0, "") for it in items]


# --- Decision model ---


class DecisionModel:
    def __init__(self, model):
        from qev.mm_engine import MMDecisionEngine, local_model_dir

        self.eng = MMDecisionEngine(local_model_dir(model), device="cuda:0", cuda_graphs=True, gpu_preprocess=True)
        self.name = model

    def decide(self, items):
        from qev.schema import SystemOneRequest

        out = []
        for it in items:
            req = SystemOneRequest.model_validate(
                {
                    "state": it["state"],
                    "questions": {
                        "next": {
                            "type": "choice",
                            "instructions": it["instructions"],
                            "criteria": {o["desc"]: None for o in it["options"]},
                        }
                    },
                }
            )
            media = [{"type": "image", "image": it["image"]}] if "image" in it else []

            t = time.perf_counter()
            resp, _ = self.eng.decide(req, media=media)
            lat = time.perf_counter() - t

            a = resp.answers["next"]
            p = np.array([a.probabilities[o["desc"]] for o in it["options"]])
            out.append((it["options"][int(p.argmax())]["key"], lat, p, 0, ""))
        return out


# --- Generative VLM ---


def data_uri(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def letter_prompt(it, think):
    opts = "\n".join(f"{LETTERS[i]}. {o['desc']}" for i, o in enumerate(it["options"]))
    tail = (
        "Think it through, then end your reply with a final line of the form 'Answer: <letter>'."
        if think
        else "Reply with the letter of the best option only."
    )
    state = it["state"].replace("<image:1>", "(the image above)")
    return f"{state}\n\nQuestion: {it['instructions']}\nOptions:\n{opts}\n\n{tail}"


def parse_letter(text, k):
    """Index of the answer letter in a generated reply, or None."""
    text = text.split("</think>")[-1]
    m = re.findall(r"Answer\s*[:\-]?\s*\**\s*([A-P])\b", text)
    if m:
        c = m[-1]
    else:
        m = re.findall(r"\b([A-P])\b", text.strip()[:20])
        c = m[0] if m else None
    if c is None or LETTERS.index(c) >= k:
        return None
    return LETTERS.index(c)


class VLLMPolicy:
    def __init__(self, model, mode, max_think=4096, gpu_util=0.85, max_model_len=8192, max_num_seqs=64, lat=None):
        from vllm import LLM, SamplingParams

        assert mode in ("letter", "think"), mode
        self.mode, self.lat, self.name = mode, lat, f"{model}:{mode}"
        self.llm = LLM(
            model,
            gpu_memory_utilization=gpu_util,
            max_model_len=max_model_len,
            seed=0,
            max_num_seqs=max_num_seqs,
            limit_mm_per_prompt={"image": 1},
            enable_prefix_caching=False,
        )

        # Token ids of "A", " A", ... -> option index, to read letter probabilities from logprobs.
        tok = self.llm.get_tokenizer()
        self.letter_ids = {}
        for i, L in enumerate(LETTERS):
            for s in (L, " " + L):
                ids = tok.encode(s, add_special_tokens=False)
                if len(ids) == 1:
                    self.letter_ids.setdefault(ids[0], i)

        if mode == "letter":
            self.sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        else:
            self.sp = SamplingParams(max_tokens=max_think, temperature=0.6, top_p=0.95, top_k=20, seed=0)

    def _letters(self, lp_dict, k):
        """Softmax over the first k option letters from a top-logprobs dict."""
        lp = np.full(k, -1e9)
        for tid, l in lp_dict.items():
            j = self.letter_ids.get(tid)
            if j is not None and j < k:
                lp[j] = max(lp[j], l.logprob)
        p = np.exp(lp - lp.max())
        p /= p.sum()
        return p

    def _messages(self, it):
        content = []
        if "image" in it:
            content.append({"type": "image_url", "image_url": {"url": data_uri(it["image"])}})
        content.append({"type": "text", "text": letter_prompt(it, self.mode == "think")})
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]

    def generate(self, items):
        return self.llm.chat(
            [self._messages(it) for it in items],
            self.sp,
            chat_template_kwargs={"enable_thinking": self.mode == "think"},
            use_tqdm=False,
        )

    def decide(self, items, timed=False):
        """Choose an option per item.

        timed=True sends one request at a time and measures wall-clock latency; otherwise requests are batched and
        latency comes from the fitted model self.lat.
        """
        if timed:
            outs, lats = [], []
            for it in items:
                t = time.perf_counter()
                outs += self.generate([it])
                lats.append(time.perf_counter() - t)
        else:
            outs, lats = self.generate(items), None

        res = []
        for i, (it, out) in enumerate(zip(items, outs)):
            o, k = out.outputs[0], len(it["options"])
            if self.mode == "letter":
                p = self._letters(o.logprobs[0], k)
                j = int(p.argmax())
                n = 1
            else:
                j, p, n = parse_letter(o.text, k), None, len(o.token_ids)
            key = it["options"][j]["key"] if j is not None else None
            lat = lats[i] if lats else (self.lat["a"] + self.lat.get("b", 0.0) * n if self.lat else 0.0)
            res.append([key, lat, p, n, o.text[-400:] if self.mode != "letter" else ""])

        # Budget forcing: a thought that hit the token cap is closed and the answer letter is read in one more pass.
        miss = [i for i, r in enumerate(res) if r[0] is None]
        if miss and self.mode == "think":
            from vllm import SamplingParams

            prompts = [
                {
                    "prompt": outs[i].prompt + outs[i].outputs[0].text + "\n</think>\n\nAnswer: ",
                    **({"multi_modal_data": {"image": items[i]["image"]}} if "image" in items[i] else {}),
                }
                for i in miss
            ]
            try:
                forced = self.llm.generate(
                    prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=20), use_tqdm=False
                )
                for i, fo in zip(miss, forced):
                    p = self._letters(fo.outputs[0].logprobs[0], len(items[i]["options"]))
                    res[i][0] = items[i]["options"][int(p.argmax())]["key"]
                    res[i][4] = "[forced] " + res[i][4]
            except Exception as e:
                # Fallback: the last option letter the thought mentioned, else the first option.
                print("budget forcing failed:", repr(e)[:300], flush=True)
                for i in miss:
                    k = len(items[i]["options"])
                    ls = [
                        LETTERS.index(c)
                        for c in re.findall(r"\b([A-P])\b", outs[i].outputs[0].text)
                        if LETTERS.index(c) < k
                    ]
                    res[i][0] = items[i]["options"][ls[-1] if ls else 0]["key"]
                    res[i][4] = "[fallback] " + res[i][4]
        return [tuple(r) for r in res]


# --- Factory ---


def make_policy(spec, seed=0, lat=None, gpu_util=0.85, max_num_seqs=64):
    if spec == "oracle":
        return Oracle(seed)
    if spec == "random":
        return RandomPolicy(seed)
    kind, _, rest = spec.partition(":")
    if kind == "dm":
        return DecisionModel(rest)
    if kind == "vllm":
        mode, _, model = rest.partition(":")
        return VLLMPolicy(model, mode, gpu_util=gpu_util, max_num_seqs=max_num_seqs, lat=lat)
    raise ValueError(
        f"unknown policy {spec!r} (use oracle | random | dm:<model> | vllm:think:<model> | vllm:letter:<model>)"
    )
