# Open-weight decision models in robotics

CSCI 642 group project: Tolga Izdas, Jerry Li, Maksim Siniukov.

A **decision model** is a vision-language model that takes an image, an instruction and a list of options, and returns
a probability for each option in one forward pass (no text generation). We tested open-weight decision models, mainly
[Elephant-1](https://huggingface.co/baselabs/elephant-1) (9B), in two roles:

1. **Planner:** choose the robot's next step ("pick up object 3", "put it in tray A").
2. **Judge:** look at the final camera image and say whether the robot succeeded.

Everything runs on open models, with no paid APIs.

## Results

<<<<<<< HEAD
| Experiment | Baseline | Decision model |
=======
| Result | Baseline | With decision model | Where |
|---|---|---|---|
| **Planner in a changing world**: 3D Franka tabletop, objects moved mid-task, 48 episodes | Qwen3.5-4B with thinking: 13% success, about 400 s of thinking per episode (16 episodes) | Elephant-1 + 12-min LoRA: **71%** success, **0.8 s** deciding per episode | `dmrobot3d/`, phase 2 |
| Planner, static world | Qwen3.5-4B thinking: 69% | Elephant-1 LoRA: **73%** | phase 2 |
| **Judge for self-training**: LIBERO-Object, 500 test episodes, mean of 3 seeds | Retrain on all 300 practice attempts: 48.6% | Retrain on Elephant-1's best 3 attempts per task: **59.9%** (+11.3 pts, +23%) | `dmrobot3d/libero_*`, phase 4 |
| Zero-shot success detection: RoboRewardBench, 2,831 real-robot videos | RoboReward-8B (trained for this): AUC 0.867 | Elephant-1, no training: AUC **0.865** | `dmrobot3d/roboreward_eval.py` |

**Negative and mixed results (also in the reports):**
- Asking "which outcome happened?" instead of yes/no only helped on LIBERO, not in our simulator.
- Judge filtering with a single global threshold made self-training worse. It only works with a per-task top-k rule.
- A learned arm controller cost about 10 points against the scripted one.
- DAgger on the planner added about 6 points, within noise.

**Report pages** (open in a browser from this repo; they're self-contained HTML):
- [report/skilltable3d/index.html](report/skilltable3d/index.html): phase 2, 3D simulator and planner results.
- [report/phase34/index.html](report/phase34/index.html): phases 3–4, learned controller, judges, LIBERO and RoboRewardBench, scored against our pre-registered criteria.

The criteria themselves are in `dmrobot3d/PLAN_phase3.md` and `dmrobot3d/PLAN_phase4.md`.

**Re-running the three main results:** see [experiments/](experiments/README.md). It has one folder per result, runs on
any Linux machine without Colab, and adds the controls and statistics the original runs were missing (a random-choice
control for the judge, matched episode counts, a zero-shot Elephant-1 baseline, several seeds, and confidence intervals).

## Repository layout

```
dmrobot/          Phase 1: SkillTable, a 2D skill-level tabletop simulator (env.py) + text decision-model experiments
dmrobot3d/        Phases 2-4
  sim3d.py, tasks3d.py, episode3d.py   SkillTable-3D: MuJoCo + Franka Panda, 8 task families, camera with numbered labels
  gen3d.py, to_onejev3d.py             auto-labelled decision dataset -> OneJev fine-tuning rows
  models3d.py                          all policy backends (decision models, vLLM VLMs, Kev); offline evaluation
  closed_loop3d.py                     closed-loop episodes, static or dynamic world, optional videos
  pivot3d.py, cascade3d.py             candidate-spot selection; low-confidence escalation to a thinking VLM
  ll.py, ll_train.py, ll_rl.py         learned low-level controller: BC, DAgger, PPO (reward from simulator or judge)
  judge3d.py                           decision models as success judges in SkillTable-3D
  libero_bc.py                         LIBERO-Object: BC policy, rollouts, replay, judge-filtered retraining
  libero_judge.py                      Elephant-1 / OneJev judge for LIBERO final images
  libero_vlm_judge.py                  general-VLM judge baseline (Qwen3-VL via transformers); written, not yet run
  topk_filter.py                       keep the top-k judged attempts per task
  roboreward_eval.py                   RoboRewardBench: decision models vs RoboReward-4B/8B and Qwen3-VL
  replay3d.py, compose_video.py, grid_video.py   re-render logged episodes as videos (works on a laptop)
  report_data*.py                      collect results into JSON for the report pages
  colab/                               the exact job scripts we ran on Colab (setup + one script per experiment)
report/           report pages (HTML) with videos and images; make_ppo_figure.py, libero_aggregate.py redraw report results
results/          raw results behind every report number, with an index (results/README.md)
```

**Not in the repo:** downloaded datasets (`data_ext/`), model weights (including our LoRA adapters), rendered images and videos of every episode, and the MuJoCo Menagerie Panda model. The setup scripts download the datasets, weights and Panda model. The result logs, scores and summaries are in `results/`.

## Compute

We used Colab Pro. Rates are what Colab showed us in Nov 2026.

| Runtime | Units/hour | Used for |
>>>>>>> ac3a0835f1b94da2da1792c9cb15d59d9c20ce31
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
