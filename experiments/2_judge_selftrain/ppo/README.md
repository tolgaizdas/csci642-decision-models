# SkillTable-3D PPO with a success judge

This is the original judge-reward PPO experiment, added alongside Experiment 2's LIBERO filtered behavior cloning.
It directly reuses `dmrobot3d/ll_train.py`, `ll_rl.py`, and their simulator/model dependencies. The checkpoint-saving
and optional `QEV_HEAD_DTYPE` support are brought over from `main` (commit `41bf2ef`).

The **robot controller** is trained; Elephant-1 stays fixed and supplies a terminal reward from the final camera
image. This does not fine-tune Elephant-1 itself. The scene, controller, and success check are SkillTable-3D's,
so these numbers should be reported separately from LIBERO's results.

The original algorithm is unchanged: Gaussian actor + critic, PPO clip 0.2, GAE gamma 0.99 / lambda 0.95,
5 update epochs, 512-step minibatches, 2 iterations of critic warmup, and a demo-BC penalty weighted by
`0.5 * 0.97**iteration`. All runs start from the same controller cloned from 40 expert episodes.

From the repository root:

```bash
bash experiments/2_judge_selftrain/ppo/skilltable3d/setup.sh
bash experiments/2_judge_selftrain/ppo/skilltable3d/run_all.sh
```

On CARC, after setup, submit the standalone GPU job with:

```bash
bash experiments/2_judge_selftrain/ppo/skilltable3d/submit.sh
```

It requests one RTX A6000, 10 CPUs and 12 hours. Set `ACCOUNT` / `PARTITION` or pass additional `sbatch` flags as
arguments. This only submits PPO; `slurm/submit_all.sh 2` continues to submit the LIBERO pipeline.

Setup reuses the decision-model environment and Panda assets from Experiment 1, if available. It does not require
LIBERO. Judge inference needs a GPU; BC and simulator-reward PPO can run on CPU. Defaults match `colab/p3_ppo.sh`:
60 iterations, 128 episodes each, evaluation every 10 iterations on the same 200 held-out scenes, 10 workers.
PPO seeds are 0, 1, 2. Each run evaluates its BC initialization too.

The three steps can be run separately:

```bash
bash experiments/2_judge_selftrain/ppo/skilltable3d/01_base.sh
PPO_REWARDS=priv bash experiments/2_judge_selftrain/ppo/skilltable3d/02_train.sh
PPO_REWARDS=judge bash experiments/2_judge_selftrain/ppo/skilltable3d/02_train.sh
bash experiments/2_judge_selftrain/ppo/skilltable3d/03_report.sh
```

`judge` is Elephant-1's P(yes) to the success question. `priv` is the simulator's 0/1 success check. Optional
`judge01`, `cor`, and `cor_margin` reproduce the existing alternative rewards; `none` only evaluates the BC init.
Override settings by exporting the `PPO_*` variables in `skilltable3d/config.sh`.

To use an existing **fine-tuned SkillTable success judge**, supply its merged model path and a distinct tag:

```bash
PPO_REWARDS=judge PPO_JUDGE=qev:/absolute/path/to/el_judge/merged PPO_JUDGE_TAG=elephant_ft \
  bash experiments/2_judge_selftrain/ppo/skilltable3d/02_train.sh
```

The old judge-fine-tuning recipe is in `dmrobot3d/colab/p3_judge.sh`; it is not run by this launcher. A planner LoRA
checkpoint is not the success-judge checkpoint. On a 24 GB GPU, the original re-run used
`QEV_HEAD_DTYPE=bfloat16` to fit the judge.

Large outputs go under `experiments/work/selftrain_ppo/`: `bc40/`, `runs/<reward>_<judge-tag>/s<seed>/`, and `logs/`.
`priv` and `none` omit the judge tag. Every evaluation saves `policy_it<N>.pt`; the final policy is `policy.pt`.
`log.json` records arguments, learning curves, and judge agreement with simulator labels. `ppo/skilltable3d/03_report.sh` writes
`results/ppo/{runs.json,summary.json,summary.md}` with initial/final success and gains across completed seeds.
The final iteration is evaluated even when it is not divisible by the evaluation interval.

Completed runs are skipped. Interrupted runs restart from BC; optimizer-state resumption is not implemented.
Use a fresh `PPO_RAW` directory when changing budgets or the initialization, and a distinct `PPO_JUDGE_TAG` for a
different judge. The report rejects mixed settings within one method. The LIBERO `run_all.sh` and existing SLURM
submission chain keep running only the LIBERO experiment; launch this PPO path explicitly.

## Smaller judges: Joey-1 and Qwen3.5-2B

[Joey-1](https://huggingface.co/baselabs/joey-1) is the 2B decision-model sibling of Elephant-1, based on
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B). The smaller-model workflow compares:

- `joey_zs`: fixed, zero-shot Joey-1; reward is its yes/no decision probability.
- `qwen2b_rm`: Qwen3.5-2B with the same trained scalar reward head and LoRA recipe as the existing Qwen3.5-4B
  baseline: the same 3,000 training questions, 150 steps × 16 rows, r=32, alpha=64, and frozen vision tower.

These are different judge-training regimes, recorded explicitly in the names; the PPO recipe is matched.
Both use the saved BC-40 initialization and demos from `dmrobot3d/data3d/rm_baseline/bc40`, 50 PPO iterations,
128 episodes per iteration, evaluation every 10 iterations on the same 200 held-out scenes, seeds 0/1/2,
12 simulation workers, BC weight 0.5, and policy learning rate 1e-4. Defaults are in `small_judges/small_config.sh`.

```bash
# Existing decision-model environment + MuJoCo/Panda assets must be installed (ppo/skilltable3d/setup.sh).
# Preview the submissions, then submit one GPU job per model and a dependent CPU report.
bash experiments/2_judge_selftrain/ppo/small_judges/submit_small.sh --dry-run
bash experiments/2_judge_selftrain/ppo/small_judges/submit_small.sh

# Or run directly on an allocated GPU:
bash experiments/2_judge_selftrain/ppo/small_judges/run_small.sh joey
bash experiments/2_judge_selftrain/ppo/small_judges/run_small.sh qwen
bash experiments/2_judge_selftrain/ppo/small_judges/run_small.sh report
```

The Qwen job trains its reward model before PPO; both jobs first evaluate their judge on the same 800 held-out
questions. These labels are for diagnostics, not judge training or PPO reward. Weights download through the
existing Hugging Face setup when first needed. The three jobs are recorded in
`experiments/work/selftrain_ppo_small/logs/submissions.txt`.

Large outputs are in `experiments/work/selftrain_ppo_small/`, with reward models under `models/`, judge diagnostics
under `judge_eval/`, and controller checkpoints under `runs/judge_<tag>/s<seed>/`. The combined report goes to
`results/ppo_small/`. Override `JOEY`, `QWEN_SMALL`, `QWEN_SMALL_TAG`, `SMALL_INIT`, `JUDGE_TRAIN`, `JUDGE_TEST`,
or the usual `PPO_*` settings; use a fresh model tag/directory for different Qwen sizes or training settings.
`SMALL_MODELS=joey` or `SMALL_MODELS=qwen` submits just that model.

To train a task-specific Joey judge and run its matched PPO comparison:

```bash
SMALL_MODELS=joey_ft bash experiments/2_judge_selftrain/ppo/small_judges/submit_small.sh
```

This submits one RTX A6000 job that converts the same 3,000 training questions to OneJev rows, fine-tunes Joey with
LoRA (150 steps, 16 rows/step, lr 1e-4, r=32, alpha=64, seed 0), evaluates the judge on the 800 held-out questions,
then runs the usual 50-iteration yes/no-reward PPO comparison with seeds 0/1/2. A dependent CPU job updates the
combined report. The vision tower stays frozen, and Joey's block-bidirectional attention and slot-LM readout are
preserved during training and inference. No test labels are used for fine-tuning or calibration.
Fine-tuning keeps OneJev's original CE + Brier objective; Qwen's scalar-head baseline uses binary cross-entropy.

The new controller outputs are under `runs/judge_joey_ft/`; existing zero-shot Joey and Qwen runs are retained.
The merged judge and its training record are in `models/joey_ft/`. Completed fine-tuning is reused only when the
model, data hash, steps and seed match. Override `JOEY_FT_DIR`, `JOEY_FT_STEPS`, and `JOEY_FT_SEED` as needed.

Joey uses `qev_cfg:`: the new multimodal path honors the checkpoint's block-attention settings, optional trained
readout head, and calibration. The pinned runtime's old `qev:` image path does not load those settings. Whole-prompt
inference is used for `qev_cfg:` so the two attention blocks are preserved; its CUDA-graph and prefix-fork shortcuts
are disabled. The historical `qev:` path is unchanged.

## Mammoth-1 with outcome-margin reward

`mammoth/mammoth_config.sh` selects `qev_cfg:baselabs/mammoth-1` with `cor_margin`: the model answers where the object ended
up, and terminal reward is P(commanded destination) minus the largest competing outcome probability. Negative
rewards are preserved. Mammoth stays fixed; PPO updates the robot controller.

```bash
bash experiments/2_judge_selftrain/ppo/mammoth/submit_mammoth.sh --dry-run
bash experiments/2_judge_selftrain/ppo/mammoth/submit_mammoth.sh
```

This reuses the saved BC-40 checkpoint, 50 iterations × 128 episodes, seeds 0/1/2, 12 simulation workers, and the same
200 held-out evaluation scenes every 10 iterations. All three seeds run sequentially in one GPU job, followed by
the report. Mammoth runs in BF16 without quantization; the job requests `gpu:a100:1`, 16 CPUs, 128 GB host memory, and 12 hours
on the same `nlp_hiprio` partition as the other experiment launchers. This matches `slurm/p1_finetune.sbatch`, whose
run logs show 80 GB A100 allocations. No GPU feature constraint is imposed, because the general Discovery feature
name need not be available in this partition. The job checks GPU memory before training and refuses cards smaller
than the required capacity. Override `PARTITION` if needed. The model weights download on first use.
The 48 GB RTX A6000 / RTX 6000 Ada cannot hold the unquantized 27B BF16 weights (roughly 54 GB before runtime
overhead); using one would require a separate quantized or offloaded judge configuration.

Outputs go to `experiments/work/selftrain_ppo_mammoth/runs/cor_margin_mammoth_zs/s<seed>/`; the report goes to
`results/ppo_mammoth/`. The job ID is recorded in `experiments/work/selftrain_ppo_mammoth/logs/submissions.txt`.
To run directly inside an allocated 80 GB GPU job, use `ppo/mammoth/run_mammoth.sh`.
