"""Ordinary-VLM reward model: the baseline for the fine-tuned Elephant-1 judge in PPO (phase 3, B').

Qwen3.5-4B with its language-model head removed and replaced by a scalar reward head: a linear layer on the hidden
state of the last prompt token, trained with binary cross-entropy on the simulator's success labels. Reward = sigmoid
of the head's output. Everything else matches the fine-tuned Elephant-1 judge (colab/p3b_judge.sh):
  - data: the same 3,000 yes/no questions on 1,500 end-state images (judge3d/train), same image and question text
  - LoRA r 32 / alpha 64 on every linear layer of the language model, vision tower frozen
  - lr 1e-4, 150 steps of 16 rows, 4 warm-up steps then cosine decay (the new head uses lr 1e-3)

    python reward_model.py demos --out runs_rm/bc40                       BC-40's 40 expert demos (for PPO's BC term)
    python reward_model.py check judge3d/train ../results/run_p3/judge3d/train   regenerated data == logged data?
    python reward_model.py train --data judge3d/train --out runs_rm/qwen4b_rm      (GPU)
    python judge3d.py eval judge3d/test --judge rm:runs_rm/qwen4b_rm --out results_rm/judge_test.json
    python ll_rl.py --init runs_rm/bc40 --reward judge --judge rm:runs_rm/qwen4b_rm ...   PPO with this reward
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch


def prompt_text(q, state=None):
    """state: the judge's scene text ending in ': <image:1>' (default: SkillTable's ll_rl.JUDGE_STATE)"""
    if state is None:
        from ll_rl import JUDGE_STATE   # the judge's state text; the image goes in the message itself
        state = JUDGE_STATE
    return state.replace(": <image:1>", " (shown above).") + f"\n\nQuestion: {q}\nAnswer yes or no."


def chat_prompt(proc, q, state=None):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text(q, state)}]}]
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def lora_targets(backbone):
    """every Linear layer of the language model (not the vision tower)"""
    skip = ("visual", "vision", "mtp")
    return sorted(n for n, m in backbone.named_modules() if isinstance(m, torch.nn.Linear) and not any(s in n for s in skip))


def load_backbone(base, device):
    """the multimodal backbone (vision tower + language model) without the LM head"""
    from transformers import AutoModelForImageTextToText
    full = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, device_map=device)
    backbone = full.model
    del full   # drops the LM head; the backbone keeps its own parameters
    return backbone


def reward_logits(backbone, head, enc):
    h = backbone(**enc).last_hidden_state
    m = enc["attention_mask"]
    last = (m * torch.arange(m.shape[1], device=m.device)).argmax(1)   # last real token of each row (right padding)
    return head(h[torch.arange(len(last), device=h.device), last].float()).squeeze(-1)


def load_rows(d):
    rows = []
    for line in open(os.path.join(d, "items.jsonl")):
        r = json.loads(line)
        rows.append({"image": os.path.join(d, r["image"]), "q": r["q"], "label": float(r["label"]),
                     "scene": r.get("scene")})   # per-row scene text (multi-task data); else --state / SkillTable's
    return rows


# ------------------------------------------------------------------------------------------- training
def train(a):
    import transformers
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from transformers import AutoProcessor
    transformers.logging.set_verbosity_error()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rows = load_rows(a.data)
    print(f"{len(rows)} training rows, {sum(r['label'] for r in rows):.0f} positive", flush=True)
    proc = AutoProcessor.from_pretrained(a.base)
    proc.tokenizer.padding_side = "right"
    ex = chat_prompt(proc, rows[0]["q"], rows[0]["scene"] or a.state)
    if "</think>" not in ex[-40:]: raise SystemExit("chat template ignored enable_thinking=False")
    print("prompt ends with:", repr(ex[-90:]), flush=True)

    backbone = load_backbone(a.base, a.device)
    backbone.config.use_cache = False
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.enable_input_require_grads()
    targets = lora_targets(backbone)
    backbone = get_peft_model(backbone, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, target_modules=targets))
    for p in backbone.parameters():
        if p.requires_grad: p.data = p.data.float()   # LoRA weights in fp32, frozen base in bf16
    hidden = backbone.config.text_config.hidden_size if hasattr(backbone.config, "text_config") else backbone.config.hidden_size
    head = torch.nn.Linear(hidden, 1).to(a.device)
    torch.nn.init.zeros_(head.weight); torch.nn.init.zeros_(head.bias)   # starts at P = 0.5 for every input
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    print(f"LoRA on {len(targets)} linear layers, {sum(p.numel() for p in lora_params) / 1e6:.1f}M trainable "
          f"+ reward head {hidden}->1", flush=True)

    opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr}, {"params": head.parameters(), "lr": a.head_lr}], weight_decay=0.0)
    warm = a.warmup
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm))))
    accum = max(1, a.rows_per_step // a.micro_batch)
    order, pos, rng = [], 0, random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    backbone.train(); t0 = time.time()
    for step in range(a.steps):
        tot_loss = tot_acc = 0.0; n = 0
        for _ in range(accum):
            if pos + a.micro_batch > len(order):   # reshuffle every epoch
                order, pos = list(range(len(rows))), 0; rng.shuffle(order)
            batch = [rows[i] for i in order[pos:pos + a.micro_batch]]; pos += a.micro_batch
            enc = proc(text=[chat_prompt(proc, r["q"], r["scene"] or a.state) for r in batch],
                       images=[Image.open(r["image"]).convert("RGB") for r in batch], padding=True, return_tensors="pt").to(a.device)
            y = torch.tensor([r["label"] for r in batch], device=a.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = reward_logits(backbone, head, enc)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y)
            (loss / accum).backward()
            tot_loss += loss.item() / accum; tot_acc += float(((z > 0).float() == y).sum()); n += len(batch)
        torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        rec = {"step": step + 1, "loss": tot_loss, "batch_acc": tot_acc / n, "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        log.write(json.dumps(rec) + "\n"); log.flush()
        if (step + 1) % 10 == 0 or step == 0:
            print(f"step {step + 1}/{a.steps} loss {tot_loss:.4f} batch_acc {rec['batch_acc']:.3f} {rec['sec']:.0f}s", flush=True)
    backbone.save_pretrained(os.path.join(a.out, "adapter"))
    torch.save(head.state_dict(), os.path.join(a.out, "head.pt"))
    json.dump({"base": a.base, "hidden": hidden, "train_rows": len(rows), **{k: v for k, v in vars(a).items() if k != "func"}},
              open(os.path.join(a.out, "rm_config.json"), "w"), indent=1)
    print(f"saved {a.out} ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------------------------------- inference
class RewardScorer:
    """P(success) = sigmoid(reward head) for (image, yes/no question) pairs; used by ll_rl.Judge for --judge rm:<dir>"""

    def __init__(self, d, device="cuda:0", batch=16):
        import transformers
        from peft import PeftModel
        from transformers import AutoProcessor
        transformers.logging.set_verbosity_error()
        cfg = json.load(open(os.path.join(d, "rm_config.json")))
        self.proc = AutoProcessor.from_pretrained(cfg["base"]); self.proc.tokenizer.padding_side = "right"
        bb = load_backbone(cfg["base"], device)
        self.backbone = PeftModel.from_pretrained(bb, os.path.join(d, "adapter")).merge_and_unload().eval()
        self.head = torch.nn.Linear(cfg["hidden"], 1).to(device)
        self.head.load_state_dict(torch.load(os.path.join(d, "head.pt"), map_location=device))
        self.device, self.batch, self.state = device, batch, cfg.get("state")

    @torch.no_grad()
    def score(self, imgs, qs, scenes=None):
        """scenes: per-image scene text (multi-task); default the training config's --state"""
        scenes = scenes or [self.state] * len(qs)
        out = []
        for i in range(0, len(imgs), self.batch):
            enc = self.proc(text=[chat_prompt(self.proc, q, sc or self.state)
                                  for q, sc in zip(qs[i:i + self.batch], scenes[i:i + self.batch])], images=list(imgs[i:i + self.batch]),
                            padding=True, return_tensors="pt").to(self.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out += torch.sigmoid(reward_logits(self.backbone, self.head, enc)).tolist()
        return [float(p) for p in out]


# ------------------------------------------------------------------------------------------- data helpers
def demos(a):
    """BC-40's training data (expert episodes on scene seeds 0..39), which PPO's BC term reads from <init>/demos.npz"""
    import ll_train as T
    D = T.flat(T.Runner(a.procs).run(list(range(a.n)), record=True))
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, "demos.npz"), obs=np.array([o for o, _ in D], np.float32),
                        act=np.array([x for _, x in D], np.float32))
    print(f"demos: {a.n} episodes, {len(D)} samples (BC-40's log: 1478)")
    if a.expect and len(D) != a.expect: raise SystemExit(f"expected {a.expect} samples, got {len(D)}")


def check(a):
    """regenerated judge data must match the logged items (same scenes, outcomes, questions and labels)"""
    keys = ("id", "seed", "policy", "oid", "pick", "dest", "q", "label", "kind", "truth")
    A = [json.loads(l) for l in open(os.path.join(a.new, "items.jsonl"))]
    B = [json.loads(l) for l in open(os.path.join(a.logged, "items.jsonl"))]
    # the logged items predate the "truth" field, so only fields present in both are compared
    bad = [(x["id"], k) for x, y in zip(A, B) for k in keys if k in y and x.get(k) != y.get(k)]
    print(f"{a.new}: {len(A)} items vs {len(B)} logged, {len(bad)} field mismatches", bad[:5])
    if len(A) != len(B) or bad: raise SystemExit("regenerated judge data differs from the logged data")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.set_defaults(func=train)
    t.add_argument("--base", default="Qwen/Qwen3.5-4B"); t.add_argument("--data", required=True); t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--steps", type=int, default=150)
    t.add_argument("--rows_per_step", type=int, default=16); t.add_argument("--micro_batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-4); t.add_argument("--head_lr", type=float, default=1e-3)
    t.add_argument("--warmup", type=int, default=4); t.add_argument("--lora_r", type=int, default=32)
    t.add_argument("--lora_alpha", type=int, default=64); t.add_argument("--device", default="cuda:0")
    t.add_argument("--state", default=None, help="scene text ending in ': <image:1>' (default: SkillTable's ll_rl.JUDGE_STATE)")
    d = sub.add_parser("demos"); d.set_defaults(func=demos)
    d.add_argument("--out", required=True); d.add_argument("--n", type=int, default=40); d.add_argument("--procs", type=int, default=8)
    d.add_argument("--expect", type=int, default=1478)
    c = sub.add_parser("check"); c.set_defaults(func=check); c.add_argument("new"); c.add_argument("logged")
    a = ap.parse_args()
    a.func(a)
