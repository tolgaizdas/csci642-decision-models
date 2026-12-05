"""Step 2: supervised warm start of MiniVLA on K LIBERO-Object demos per task (MiniVLA environment, 1 GPU).

    python sft_minivla.py --repo OPENVLA_MINI_DIR --ckpt BASE_RUN/checkpoints/step-*.pt --data SFT/k5.npz \
        --stats SFT/dataset_statistics.json --tasks SFT/episodes.json --out RUN_DIR [--epochs 10 --save-epochs 5 10]

Starts from the LIBERO-90 MiniVLA checkpoint and fine-tunes all weights (vision, projector, LLM) with MiniVLA's own
recipe where it applies to one GPU: next-token loss on the 7 action tokens (+ stop token), AdamW, constant lr 2e-5,
no weight decay, grad-norm clip 1.0, bf16 autocast over fp32 weights, gradient checkpointing, no image augmentation.
Examples are built with openvla-mini's RLDSBatchTransform and PaddedCollatorForActionPrediction, so the prompt and the
action tokens are exactly what MiniVLA trains on.

The checkpoint is loaded in its inference layout (the empty LLM is filled from the checkpoint), which avoids loading
the base Qwen weights and flash-attn; gradients and gradient checkpointing are then switched on.

RUN_DIR gets the layout openvla-mini's `load_vla` reads: config.json, dataset_statistics.json (key
`libero_object_no_noops`) and checkpoints/step-XXXXXX-epoch-XX-loss=X.XXXX.pt; plus train_log.jsonl.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np

NAME = "libero_object_no_noops"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--tasks", required=True, help="episodes.json from prepare_sft.py (task instructions)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--save-epochs", type=float, nargs="+", default=[5, 10])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--freeze-vision", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    sys.path.insert(0, a.repo)
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from prismatic.models.load import load_vla
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    from prismatic.vla.datasets.datasets import RLDSBatchTransform

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)
    stats = json.load(open(a.stats))
    tasks = json.load(open(a.tasks))["tasks"]

    vla = load_vla(a.ckpt, hf_token=None, load_for_training=False)
    vla.norm_stats = stats
    vla.requires_grad_(True)
    if a.freeze_vision: vla.vision_backbone.requires_grad_(False)
    llm = vla.llm_backbone.llm
    llm.config.use_cache = False
    llm.enable_input_require_grads()
    llm.gradient_checkpointing_enable()
    vla.to("cuda:0").train()

    transform = RLDSBatchTransform(vla.action_tokenizer, vla.llm_backbone.tokenizer,
                                   vla.vision_backbone.get_image_transform(), vla.llm_backbone.prompt_builder_fn,
                                   predict_stop_token=True)
    tok = vla.llm_backbone.tokenizer
    collator = PaddedCollatorForActionPrediction(tok.model_max_length, tok.pad_token_id, padding_side="right")

    class Frames(Dataset):
        def __init__(self, path):
            d = np.load(path)
            self.images, self.actions, self.task = d["images"], d["actions"], d["task"]

        def __len__(self):
            return len(self.actions)

        def __getitem__(self, i):
            return transform({"dataset_name": NAME, "action": self.actions[i][None],
                              "task": {"language_instruction": tasks[int(self.task[i])].encode()},
                              "observation": {"image_primary": self.images[i][None]}})

    data = Frames(a.data)
    loader = DataLoader(data, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                        collate_fn=collator, persistent_workers=True)
    steps_per_epoch = len(loader)
    total = int(math.ceil(a.epochs * steps_per_epoch))
    save_at = {int(round(e * steps_per_epoch)): e for e in a.save_epochs}
    params = [p for p in vla.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    n_patches = vla.vision_backbone.num_patches
    begin = getattr(vla.action_tokenizer, "action_token_begin_idx", None)
    print(f"{len(data)} frames, {steps_per_epoch} steps/epoch, {total} steps; "
          f"{sum(p.numel() for p in params) / 1e9:.2f}B trainable; save at {sorted(save_at)}", flush=True)

    base_dir = os.path.dirname(os.path.dirname(a.ckpt))
    cfg = json.load(open(os.path.join(base_dir, "config.json")))
    cfg["vla"]["data_mix"] = NAME
    cfg["sft"] = dict(base_checkpoint=a.ckpt, data=a.data, epochs=a.epochs, batch=a.batch, lr=a.lr,
                      freeze_vision=a.freeze_vision, seed=a.seed, frames=len(data))
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    shutil.copy(a.stats, os.path.join(a.out, "dataset_statistics.json"))
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")

    step, t0, run_loss, run_acc = 0, time.time(), [], []
    while step < total:
        for batch in loader:
            pv = batch["pixel_values"]
            pv = {k: v.to("cuda:0") for k, v in pv.items()} if isinstance(pv, dict) else pv.to("cuda:0")
            ids, am, lab = batch["input_ids"].to("cuda:0"), batch["attention_mask"].to("cuda:0"), batch["labels"].to("cuda:0")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = vla(input_ids=ids, attention_mask=am, pixel_values=pv, labels=lab)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            with torch.no_grad():   # action-token accuracy, as openvla-mini's training loop computes it
                pred = out.logits[:, n_patches:-1].argmax(dim=2)
                gt = lab[:, 1:]
                m = gt > begin if begin is not None else gt != -100
                run_acc.append(((pred == gt) & m).sum().item() / max(m.sum().item(), 1))
            run_loss.append(out.loss.item())
            if step % 25 == 0 or step == total:
                r = dict(step=step, epoch=round(step / steps_per_epoch, 2), loss=float(np.mean(run_loss)),
                         action_acc=float(np.mean(run_acc)), sec=round(time.time() - t0, 1),
                         gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
                log.write(json.dumps(r) + "\n"); log.flush(); print(json.dumps(r), flush=True)
                run_loss, run_acc = [], []
            if step in save_at:
                sd = {k: {n: p.detach().cpu() for n, p in getattr(vla, k).state_dict().items()}
                      for k in ("vision_backbone", "projector", "llm_backbone")}
                p = os.path.join(a.out, "checkpoints",
                                 f"step-{step:06d}-epoch-{int(round(save_at[step])):02d}-loss={out.loss.item():.4f}.pt")
                torch.save({"model": sd}, p)
                print(f"saved {p}", flush=True)
            if step >= total: break


if __name__ == "__main__":
    main()
