# Open-weight decision models in robotics

CSCI 642 group project: Tolga Izdas, Jerry Li, Maksim Siniukov.

A **decision model** is a vision-language model that takes an image, an instruction and a list of options, and returns
a probability for each option in one forward pass (no text generation). We tested open-weight decision models, mainly
[Elephant-1](https://huggingface.co/baselabs/elephant-1) (9B), in two roles:

1. **Planner:** choose the robot's next step ("pick up object 3", "put it in tray A").
2. **Judge:** look at the final camera image and say whether the robot succeeded.

Everything runs on open models, with no paid APIs.

## Results

| Experiment | Baseline | Decision model |
|---|---|---|
| Planner, objects moved mid-task (3D tabletop, 48 episodes) | Qwen3.5-4B thinking: 13%, ~400 s thinking per episode | Elephant-1 + LoRA: **71%**, 0.8 s per episode |
| Planner, static world | Qwen3.5-4B thinking: 69% | Elephant-1 + LoRA: **73%** |
| Judge picks practice attempts to retrain on (LIBERO-Object, 3 seeds) | Retrain on all attempts: 48.6% | Retrain on the judge's top 3 per task: **59.9%** |
| Success detection on 2,831 real-robot videos (RoboRewardBench) | RoboReward-8B: AUC 0.867 | Elephant-1, no training: AUC **0.865** |

What didn't work: a single global judge threshold made self-training worse (per-task top-k is needed), and asking
"which outcome happened?" instead of yes/no only helped on LIBERO.

Full write-ups (self-contained HTML, open in a browser):
[phase 2: planner](report/skilltable3d/index.html) and
[phases 3–4: judges, LIBERO, RoboRewardBench](report/phase34/index.html).
The raw numbers behind them are in [results/](results/README.md).

## Layout

```
dmrobot/      Phase 1: 2D tabletop simulator and text-only experiments
dmrobot3d/    Phases 2-4: 3D MuJoCo simulator, planner, judges, LIBERO and RoboRewardBench code
  colab/      the job scripts we ran (one setup script + one script per experiment)
report/       report pages
results/      raw results, with an index
```

Datasets, model weights and the Panda robot model are not in the repo; the setup scripts download them.

## Running

The scripts in `dmrobot3d/colab/` expect the code at `/content/dmrobot3d` on a Colab runtime. Elephant-1 needs a
pinned OneJev build, which the setup scripts install.

**Planner:**

```bash
bash colab/setup3d.sh         # environments, Panda model, datasets, models
bash colab/e7_elephant_ft.sh  # fine-tune Elephant-1 (~12 min), then evaluate
bash colab/e5_closed.sh       # baselines
```

**Judge for self-training** (after `bash colab/setup_p4b.sh`):

```bash
# start policy from 5 demos per task, then 300 practice attempts
python libero_bc.py extract --hdf5_dir data/libero/libero_object --out lib/demos.npz
python libero_bc.py train   --demos lib/demos.npz --k 5 --out lib/bc_k5
python libero_bc.py rollout --policy lib/bc_k5 --mode explore --n 30 --seed0 100000 --noise 0.1 --out lib/r1/roll

# judge the attempts and keep the best 3 per task
PYTHONPATH=/content/OneJev_e python libero_judge.py --rollouts lib/r1/roll --model baselabs/elephant-1 --out lib/r1/judge
python topk_filter.py lib/r1/judge/scores.jsonl p_cor 3 lib/r1/judge/filter_cor_top3.json

# retrain on them and evaluate (we ran seeds 0, 1, 2; --filter all is the baseline)
python libero_bc.py retrain --demos lib/demos.npz --k 5 --add lib/r1/roll \
  --filter lib/r1/judge/filter_cor_top3.json --thresh 0.5 --seed 0 --out lib/cor_top3_s0/pol
python libero_bc.py rollout --policy lib/cor_top3_s0/pol --mode eval --out lib/cor_top3_s0/eval
```

**RoboRewardBench:**

```bash
bash colab/setup_p4b.sh   # test split and models
bash colab/p4_rr.sh       # frames, Elephant-1 scores, baselines
python roboreward_eval.py vlm2 --frames /content/rr_frames --model teetone/RoboReward-8B \
  --out results_p4/rr/roboreward-8b-video.jsonl   # the baseline needs video input, not still frames
python roboreward_eval.py score results_p4/rr/*.jsonl
```
