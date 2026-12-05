"""LoRA fine-tune of an ordinary (generative) VLM on the same decisions Elephant-1 is fine-tuned on.

    python finetune_vlm.py --base Qwen/Qwen3.5-9B --data DATA/train.jsonl --seed 0 --out RUNS/qwen9b_ft_s0

Elephant-1 is fine-tuned and the reasoning baseline is not. This trains the model Elephant-1 is built on
(Qwen3.5-9B) with the same data and budget, so the comparison is "decision model vs ordinary model" rather than
"fine-tuned vs not fine-tuned".

Matched to Elephant-1's fine-tune (02_finetune.sh): same rows and target (probability spread evenly over the correct
options), LoRA r 32 / alpha 64 on the language model (vision tower frozen), lr 1e-4 with 3% warm-up, 250 steps of 16
rows, gradient clipping 1.0.

The prompt is exactly what the vLLM letter policy sends at test time, so the next token is the answer letter. The loss
is cross-entropy between that token's distribution and the uniform target over the correct letters. The merged model
is saved with its processor, so vLLM can serve it directly.
"""

import argparse
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
from PIL import Image

from policies import LETTERS, SYSTEM, letter_prompt


def load_rows(path):
    """Training rows with image observations; rows without a correct option are dropped."""
    root = os.path.dirname(os.path.abspath(path))
    rows = []
    for line in open(path):
        r = json.loads(line)
        opts = r["options_image"]
        valid = [i for i, o in enumerate(opts) if o["key"] in r["valid"]]
        if not valid:
            continue
        rows.append(
            {
                "state": r["state_image"],
                "instructions": r["instructions_image"],
                "options": opts,
                "valid": valid,
                "image": os.path.join(root, r["image"]),
            }
        )
    return rows


def chat(row):
    """The messages VLLMPolicy builds (image, then text), with an image placeholder the processor fills."""
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": letter_prompt(row, think=False)}]},
    ]


def letter_token_ids(tok):
    ids = []
    for L in LETTERS:
        t = tok.encode(L, add_special_tokens=False)
        if len(t) != 1:
            raise SystemExit(f"letter {L!r} is not a single token for this tokenizer")
        ids.append(t[0])
    return ids


def lora_targets(model):
    """Every Linear layer of the language model (not the vision tower or the output head)."""
    skip = ("visual", "vision", "lm_head", "mtp")
    return sorted(
        n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not any(s in n for s in skip)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--data", required=True, help="make_dataset.py train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--rows_per_step", type=int, default=16)
    ap.add_argument("--micro_batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no_merge", action="store_true", help="testing: skip merging/saving the full model")
    a = ap.parse_args()

    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    transformers.logging.set_verbosity_error()  # silences a per-call processor-kwargs notice

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    rows = load_rows(a.data)
    print(f"{len(rows)} training rows", flush=True)
    proc = AutoProcessor.from_pretrained(a.base)
    letter_ids = torch.tensor(letter_token_ids(proc.tokenizer))

    def prompt(r):
        return proc.apply_chat_template(chat(r), tokenize=False, add_generation_prompt=True, enable_thinking=False)

    # The test-time prompt (vLLM, thinking off) ends with an empty think block; make sure training matches it.
    example = prompt(rows[0])
    if "enable_thinking" in (proc.chat_template or "") and "</think>" not in example[-40:]:
        raise SystemExit(
            "the chat template ignored enable_thinking=False; the training prompt would not match test time"
        )
    print("prompt ends with:", repr(example[-60:]), flush=True)

    # Model with LoRA adapters: frozen base in bf16, LoRA weights in fp32.
    dtype = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=dtype, device_map=a.device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = lora_targets(model)
    model = get_peft_model(
        model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, target_modules=targets)
    )
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoRA on {len(targets)} linear layers, {n_train / 1e6:.1f}M trainable parameters", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    warm = max(1, int(a.warmup_frac * a.steps))

    def lr_factor(s):  # linear warm-up, then cosine decay
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    accum = max(1, a.rows_per_step // a.micro_batch)
    order, pos = [], 0
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    model.train()
    t0 = time.time()

    for step in range(a.steps):
        tot_loss, tot_acc, n_rows = 0.0, 0.0, 0
        for _ in range(accum):
            if pos + a.micro_batch > len(order):  # reshuffle every epoch
                order, pos = list(range(len(rows))), 0
                rng.shuffle(order)
            batch = [rows[i] for i in order[pos : pos + a.micro_batch]]
            pos += a.micro_batch

            texts = [prompt(r) for r in batch]
            imgs = [Image.open(r["image"]).convert("RGB") for r in batch]
            enc = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to(a.device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=a.device.startswith("cuda")):
                logits = model(**enc).logits

            # The logits at each row's last real token are the distribution of the answer letter.
            m = enc["attention_mask"]
            last = (m * torch.arange(m.shape[1], device=m.device)).argmax(1)
            lp = torch.log_softmax(logits[torch.arange(len(batch)), last].float(), -1)

            loss = 0.0
            for b, r in enumerate(batch):
                ids = letter_ids[r["valid"]].to(lp.device)
                loss = loss - lp[b, ids].mean()  # cross-entropy with the uniform target over the correct letters
                k = len(r["options"])
                tot_acc += float(int(lp[b, letter_ids[:k].to(lp.device)].argmax()) in r["valid"])
            loss = loss / len(batch)

            (loss / accum).backward()
            tot_loss += loss.detach().item() / accum
            n_rows += len(batch)

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        rec = {
            "step": step + 1,
            "loss": tot_loss,
            "batch_acc": tot_acc / n_rows,
            "lr": sched.get_last_lr()[0],
            "sec": time.time() - t0,
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (step + 1) % 10 == 0 or step == 0:
            acc, sec = rec["batch_acc"], rec["sec"]
            print(f"step {step + 1}/{a.steps} loss {tot_loss:.4f} batch_acc {acc:.3f} {sec:.0f}s", flush=True)

    if a.no_merge:
        return

    # Merge LoRA into the base and save a standalone model vLLM can load.
    merged = os.path.join(a.out, "merged")
    model = model.merge_and_unload()
    model = model.to(dtype)
    model.config.use_cache = True
    model.save_pretrained(merged, safe_serialization=True)
    proc.save_pretrained(merged)

    # Copy the base model's small config files that are still missing (chat template, generation config, ...).
    from huggingface_hub import snapshot_download

    base_dir = a.base if os.path.isdir(a.base) else snapshot_download(a.base)
    for f in os.listdir(base_dir):
        if (
            f.endswith((".json", ".jinja", ".txt", ".model"))
            and not f.startswith("model")
            and not os.path.exists(os.path.join(merged, f))
        ):
            shutil.copy(os.path.join(base_dir, f), merged)
    print("saved", merged, flush=True)


if __name__ == "__main__":
    main()
