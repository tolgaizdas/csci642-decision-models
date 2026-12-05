"""Off-the-shelf VLM judges for the ManiSkill PPO baselines (decision-model environment, GPU).

Neither is trained on any ManiSkill task. Both score a batch of final photos per forward pass.

ZeroShotVLM
    A general VLM (e.g. Qwen3.5-4B, or a copy fine-tuned with finetune_qwen_judge.py) asked the decision models' two
    questions. Yes/no: P(yes) vs P(no) from the first answer token ("yes"/"Yes" and "no"/"No" pooled). Outcome: the
    options are listed as A, B, C, ... and P(option) comes from the letter token. Both are renormalized over the
    options, like the decision models' probabilities.

RoboReward
    RoboReward-8B (Qwen3-VL) with its official 1-5 progress prompt (3_roboreward/src/roboreward_eval.py). It is
    trained on videos; here it gets the final photo as a still 1-second clip (the photo twice at 2 fps). The answer is
    teacher-forced to "ANSWER: " and the 1-5 probabilities are read at the next token. "mass" is how much of the
    next-token distribution falls on the digits 1-5 (near 1 means the forced format matches the model's own).
"""

import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LETTERS = "ABCDEFGH"


def scene_text(state):
    """The decision models' scene description without the image placeholder."""
    return re.sub(r"\s*<image:\d+>", "", state).strip().rstrip(":").strip() + "."


def question_text(state, instructions, opts):
    """The prompt text for one question, and whether its answer tokens are yes/no words or option letters."""
    head = f"{scene_text(state)}\n{instructions}"
    if sorted(opts) == ["no", "yes"]:
        return f"{head} Answer yes or no.", "yn"
    lines = "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(opts))
    return f"{head}\n{lines}\nAnswer with the letter of the correct option only.", "letters"


def _load(model, device):
    """Processor (left padding) and model in bf16."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model)
    proc.tokenizer.padding_side = "left"  # the next-token logits of every row are then at position -1
    m = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map=device).eval()
    return proc, m


def _ids(tok, words):
    """First-token ids of the given words."""
    return sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})


class ZeroShotVLM:
    """A general VLM answering the judge questions zero-shot (see the module docstring)."""

    def __init__(self, model, device="cuda:0", batch=16):
        self.proc, self.model = _load(model, device)
        self.device, self.batch = device, batch
        tok = self.proc.tokenizer
        self.yn_ids = {"yes": _ids(tok, ["yes", "Yes"]), "no": _ids(tok, ["no", "No"])}
        self.letter_ids = [_ids(tok, [L]) for L in LETTERS]

    def _prompt(self, text):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    @torch.no_grad()
    def _option_probs(self, imgs, texts, cands):
        """Next-token probability of each candidate group (a list of token ids), renormalized over the groups."""
        out = []
        for i in range(0, len(imgs), self.batch):
            prompts = [self._prompt(t) for t in texts[i : i + self.batch]]
            enc = self.proc(text=prompts, images=list(imgs[i : i + self.batch]), padding=True, return_tensors="pt")
            enc = enc.to(self.device)
            lp = torch.log_softmax(self.model(**enc).logits[:, -1].float(), -1)
            for row, cand in zip(lp, cands[i : i + self.batch]):
                s = torch.stack([torch.logsumexp(row[ids], 0) for ids in cand])
                out.append(torch.softmax(s, 0).cpu().numpy())
        return out

    def score(self, imgs, items):
        """items: dicts with state, questions {yn: [yes, no], oc: [...]}, instructions -> [{yn: {..}, oc: {..}}]."""
        res = [dict() for _ in items]
        for q in items[0]["questions"]:
            texts, cands = [], []
            for it in items:
                opts = it["questions"][q]
                text, kind = question_text(it["state"], it["instructions"][q], opts)
                texts.append(text)
                cands.append([self.yn_ids[o] for o in opts] if kind == "yn" else self.letter_ids[: len(opts)])
            for r, it, p in zip(res, items, self._option_probs(imgs, texts, cands)):
                r[q] = {o: float(x) for o, x in zip(it["questions"][q], p)}
        return res


class RoboReward:
    """RoboReward-8B scoring single final photos (see the module docstring)."""

    def __init__(self, model, device="cuda:0", batch=8):
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "3_roboreward", "src"))
        from roboreward_eval import RR_PROMPT

        self.prompt = RR_PROMPT
        self.proc, self.model = _load(model, device)
        self.device, self.batch = device, batch
        self.digits = [self.proc.tokenizer.encode(str(k), add_special_tokens=False)[0] for k in range(1, 6)]

    @torch.no_grad()
    def score(self, imgs, tasks):
        """[{"p": [P(1)..P(5)], "mass": float}] for each (final photo, task instruction)."""
        from transformers.video_utils import VideoMetadata

        out = []
        for i in range(0, len(imgs), self.batch):
            texts, vids, metas = [], [], []
            for im, task in zip(imgs[i : i + self.batch], tasks[i : i + self.batch]):
                prompt = self.prompt.replace("{task}", task)
                msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
                text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                texts.append(text + "ANSWER: ")

                # The photo as a 1-second clip at 2 fps.
                a = np.asarray(im.convert("RGB"))
                vids.append(np.stack([a, a]))
                metas.append(VideoMetadata(total_num_frames=2, fps=2.0, frames_indices=[0, 1], duration=1.0))

            enc = self.proc(
                text=texts, videos=vids, video_metadata=metas, do_sample_frames=False, padding=True, return_tensors="pt"
            )
            enc = enc.to(self.device)
            full = torch.softmax(self.model(**enc).logits[:, -1].float(), -1)[:, self.digits]
            for row in full:
                m = float(row.sum())
                out.append(dict(p=(row / row.sum()).cpu().numpy().tolist(), mass=m))
        return out


def progress(p):
    """RoboReward's expected 1-5 score rescaled to [0, 1] (the PPO reward), and P(score 5) (its success verdict)."""
    p = np.asarray(p, float)
    return float((p * np.arange(1, 6)).sum() - 1) / 4, float(p[4])
