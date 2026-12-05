"""Fine-tune an ordinary VLM (Qwen3.5-4B) as a judge on the rows the decision models are fine-tuned on.

    python finetune_qwen_judge.py --base Qwen/Qwen3.5-4B --rows POOLED/rows_yes.jsonl --media-root POOLED --out DIR

Decision-model environment, GPU. The rows come from `run_univ.sh pool` (rows_yes.jsonl or rows_outcome.jsonl).

Trains on exactly what vlm_judges.ZeroShotVLM asks at PPO time: the same prompt (image first, thinking off), with the
answer read from the next token and renormalized over the options. The loss is cross-entropy between that distribution
and the row's target. Matched to the decision-model fine-tunes: LoRA r 32 / alpha 64 on the language model (vision
tower frozen), lr 1e-4 with 3% warm-up and cosine decay, 300 steps of 16 rows. The merged model is saved with its
processor in DIR/merged, which ZeroShotVLM loads directly.
"""

import argparse
import json
import math
import os
import random
import time

import torch
from PIL import Image

from vlm_judges import LETTERS, _ids, question_text


def load_rows(path, media_root):
    """OneJev SFT rows -> prompt text, answer kind, options, target distribution and image path."""
    rows = []
    for line in open(path):
        r = json.loads(line)
        opts = list(r["question"]["criteria"])
        text, kind = question_text(r["state"], r["question"]["instructions"], opts)
        rows.append(
            dict(
                text=text,
                kind=kind,
                opts=opts,
                target=[float(r["target"].get(o, 0.0)) for o in opts],
                image=os.path.join(media_root, r["media"][0]["path"]),
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--media-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--rows_per_step", type=int, default=16)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--lora_r", type=int, default=32)
    ap.add_argument("--lora_alpha", type=int, default=64)
    a = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rows = load_rows(a.rows, a.media_root)

    # Processor and the answer tokens ZeroShotVLM reads.
    proc = AutoProcessor.from_pretrained(a.base)
    proc.tokenizer.padding_side = "left"
    tok = proc.tokenizer
    yn = {"yes": _ids(tok, ["yes", "Yes"]), "no": _ids(tok, ["no", "No"])}
    letters = [_ids(tok, [L]) for L in LETTERS]

    # LoRA on every Linear layer of the language model.
    model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16, device_map="cuda:0")
    skip = ("visual", "vision", "mtp", "lm_head")
    targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not any(k in n for k in skip)]
    lora = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, target_modules=targets)
    model = get_peft_model(model, lora)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    warm = max(1, int(a.warmup_frac * a.steps))

    def lr_factor(s):  # linear warm-up, then cosine decay
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, a.steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    accum = max(1, a.rows_per_step // a.micro_batch)
    order, pos, t0 = list(range(len(rows))), len(rows), time.time()
    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    model.train()

    for step in range(a.steps):
        tot, acc, n = 0.0, 0, 0
        for _ in range(accum):
            if pos + a.micro_batch > len(order):
                random.shuffle(order)
                pos = 0
            batch = [rows[i] for i in order[pos : pos + a.micro_batch]]
            pos += a.micro_batch

            texts = []
            for r in batch:
                msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["text"]}]}]
                texts.append(
                    proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                )
            imgs = [Image.open(r["image"]).convert("RGB") for r in batch]
            enc = proc(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda:0")

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                lp = torch.log_softmax(model(**enc).logits[:, -1].float(), -1)

            # Cross-entropy between the renormalized answer distribution and the row's target.
            loss = 0.0
            for row, r in zip(lp, batch):
                groups = [yn[o] for o in r["opts"]] if r["kind"] == "yn" else letters[: len(r["opts"])]
                s = torch.log_softmax(torch.stack([torch.logsumexp(row[g], 0) for g in groups]), 0)
                tgt = torch.tensor(r["target"], device=s.device)
                loss = loss - (tgt * s).sum() / len(batch)
                acc += int(int(s.argmax()) == int(tgt.argmax()))
                n += 1

            (loss / accum).backward()
            tot += float(loss) / accum

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        rec = dict(step=step + 1, loss=tot, batch_acc=acc / n, lr=sched.get_last_lr()[0], sec=time.time() - t0)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (step + 1) % 25 == 0 or step == 0:
            print(f"step {step + 1}/{a.steps} loss {tot:.4f} batch_acc {acc / n:.3f} {rec['sec']:.0f}s", flush=True)

    model = model.merge_and_unload()
    model.save_pretrained(os.path.join(a.out, "merged"))
    proc.save_pretrained(os.path.join(a.out, "merged"))
    json.dump(dict(vars(a), rows_n=len(rows)), open(os.path.join(a.out, "finetune_config.json"), "w"), indent=1)
    print("done:", os.path.join(a.out, "merged"), flush=True)


if __name__ == "__main__":
    main()
