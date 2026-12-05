# Open-weight decision models in robotics

CSCI 642 group project: Tolga Izdas, Jerry Li, Maksim Siniukov.

A **decision model** is a vision-language model used in a specific way. It gets an image, an instruction and a list of options. It returns a probability for each option in one forward pass, with no text generation. We tested open-weight decision models (mainly [Elephant-1](https://huggingface.co/baselabs/elephant-1), 9B, and the OneJev family) in two roles:

1. **Planner:** choose the robot's next step ("pick up object 3", "put it in tray A").
2. **Judge:** look at the final camera image and say whether the robot succeeded. This is used to pick which practice attempts the robot learns from.

Everything runs on open models. No paid APIs.

## Main results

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
|---|---|---|
| A100 80 GB, High-RAM | 8.88 | fine-tuning Elephant-1 / OneJev (about 12 min each), big batched runs |
| L4 24 GB | 1.94 | inference only: judging, RoboRewardBench scoring |
| CPU, High-RAM (8 vCPU, 51 GB) | 0.26 | LIBERO simulation: rollouts, retraining the small BC policy, evaluation (about 15 min per retrain + 500-episode eval) |

**Check Runtime → View resources before and during long runs.**
- The A100 is easy to overspend on.
- Simulation-only work doesn't need a GPU; use the CPU runtime for it.
- LIBERO evaluation with 10 processes also runs on a laptop, but it pins every core and drains a battery fast.

## Running on Colab

The scripts in `dmrobot3d/colab/` assume the code lives at `/content/dmrobot3d` and `/content/dmrobot`, with virtual environments at `/content/kv` (OneJev/Kev + MuJoCo), `/content/vv` (vLLM) and `/content/lb` (LIBERO). Older scripts start by unpacking a `bundle*.tgz`; with the repo you can skip that step:

```bash
# in a Colab cell (prefix with !), or a Colab terminal
git clone https://github.com/tolgaizdas/csci642-decision-models.git /content/repo   # private repo: use a GitHub token
ln -s /content/repo/dmrobot3d /content/dmrobot3d
ln -s /content/repo/dmrobot /content/dmrobot
```

Then fetch the Panda robot model (MuJoCo Menagerie) and run a setup script, followed by the experiment scripts:

```bash
git clone -q --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git /content/menagerie
git -C /content/menagerie sparse-checkout set franka_emika_panda
mkdir -p /content/dmrobot3d/assets && cp -r /content/menagerie/franka_emika_panda /content/dmrobot3d/assets/panda
bash /content/dmrobot3d/colab/setup_v4.sh   # kv venv + Elephant-1's pinned OneJev + SkillTable-3D datasets
```

**Long jobs:** start them with `nohup bash script.sh > log 2>&1 &` so a dropped browser tab doesn't kill them. `colab/runner5.py` is the small loop we used: it runs any `cmd_*.sh` uploaded to `/content`, prints logs, and releases the runtime after 30 idle minutes.

**Elephant-1 needs a pinned OneJev:** commit `81ce62f` plus the `serve.patch` from its Hugging Face page, put in front of the normal OneJev via `PYTHONPATH=/content/OneJev_e`. The setup scripts do this.

## Reproducing the results

### 1. Decision model as planner (SkillTable-3D, phase 2)

All of these run on Colab:

```bash
cd /content/dmrobot3d
bash colab/setup3d.sh             # kv + vLLM venvs, Panda model, datasets, model downloads (setup_v4.sh: kv only, sturdier installs)
bash colab/e3_offline.sh          # single-decision accuracy + latency for every model (923 decisions)
bash colab/e7_elephant_ft.sh      # LoRA fine-tune Elephant-1 (250 steps, about 12 min on A100), offline + closed-loop eval
bash colab/e5_closed.sh           # closed-loop baselines: oracle, random, OneJev-4B, Qwen3.5-4B letter / thinking
python analyze3d.py results3d/e1  # summary table + latency models
```

**How the pieces fit:**
- **Dataset:** `gen3d.py` runs a scripted expert with 25% random actions over 1,200 training and 240 evaluation episodes. Every step becomes a decision, labelled with the set of correct options.
- **Fine-tuning:** `to_onejev3d.py` turns those decisions into OneJev rows, with the target spread uniformly over the correct options.
- **Two worlds:** *static* has no disturbances and doesn't charge thinking time. *Dynamic* (`--realtime 1 --disturb 0.05`) moves objects while the model thinks, and the robot acts on the image it decided from.
- **Videos:** `closed_loop3d.py --video_eps 0,2,5` records episodes. Or replay a logged run on a laptop with `replay3d.py`.

### 2. Decision model as judge for robot self-training (LIBERO-Object, phase 4)

Setup on a CPU runtime: run `colab/setup_p4b.sh`, or copy its LIBERO venv section for a laptop. Use Python 3.10 with robosuite 1.4.0, mujoco 3.2.3 and the CPU build of torch. Then:

```bash
export LIBERO_CONFIG_PATH=$PWD/libero_cfg PYTHONPATH=/path/to/LIBERO MPLBACKEND=Agg
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa      # CPU runtime (apt install libosmesa6); use egl on a GPU runtime
echo n | python -c "import libero.libero"             # first import asks an interactive question

python libero_bc.py extract --hdf5_dir data/libero/libero_object --out lib/demos.npz     # 50 human demos x 10 tasks
python libero_bc.py train   --demos lib/demos.npz --k 5 --out lib/bc_k5                  # start policy: 5 demos per task
python libero_bc.py rollout --policy lib/bc_k5 --mode eval --out lib/bc_k5/eval          # about 44-49% success
python libero_bc.py rollout --policy lib/bc_k5 --mode explore --n 30 --seed0 100000 --noise 0.1 --out lib/r1/roll   # 300 practice attempts
```

Judge the 300 final images (GPU, OneJev venv), then keep the best 3 per task:

```bash
PYTHONPATH=/content/OneJev_e python libero_judge.py --rollouts lib/r1/roll --model baselabs/elephant-1 --out lib/r1/judge
python topk_filter.py lib/r1/judge/scores.jsonl p_cor 3 lib/r1/judge/filter_cor_top3.json
```

Retrain and evaluate. We ran seeds 0, 1 and 2:

```bash
python libero_bc.py retrain --demos lib/demos.npz --k 5 --add lib/r1/roll --filter lib/r1/judge/filter_cor_top3.json --thresh 0.5 --seed 0 --out lib/cor_top3_s0/pol
python libero_bc.py rollout --policy lib/cor_top3_s0/pol --mode eval --out lib/cor_top3_s0/eval
```

**Baselines:** use `--filter all` to keep every attempt, `--filter oracle` to keep only true successes, or any other `filter_*.json`. `colab/p4_libero.sh` runs the earlier multi-round version with global thresholds (oracle and no-filter rounds 1–3).

**Practical notes:**
- Images from a saved run can be re-rendered from the saved actions with `libero_bc.py replay --roll lib/r1/roll --out DIR`. It reproduced the recorded outcomes exactly in our check.
- Each retrain + 500-episode evaluation takes about 15 minutes on the 8-vCPU CPU runtime.
- Training seed noise is about ±4 points, so compare means over 3 seeds.

### 3. Zero-shot success detection (RoboRewardBench)

```bash
bash colab/setup_p4b.sh   # downloads the RoboReward test split (CC-BY-4.0) and the RoboReward / Qwen3-VL models
bash colab/p4_rr.sh       # frames, Elephant-1 / OneJev scoring, baselines, summary.json
python roboreward_eval.py vlm2 --frames /content/rr_frames --model teetone/RoboReward-8B --out results_p4/rr/roboreward-8b-video.jsonl   # official 2-fps video input
python roboreward_eval.py score results_p4/rr/*.jsonl
```

The baselines need the **video** input: the same RoboReward-8B model scores MAE 1.20 on 8 still frames and 0.62 on 2-fps video. Elephant-1 sees an 8-frame grid plus the last frame.

### 4. Earlier phases

- **Phase 1 (2D SkillTable, text):** `dmrobot/setup_kev.sh`, `setup_vllm.sh`, `e1.sh` (offline), `e2.sh` and `final.sh` (closed loop). Fine-tuned Kev-4B reached 0.88 decision accuracy at 30 ms, against 0.91 for a 27B thinking model at 21.5 s.
- **Phase 3 (learned controller and DAgger):**
  - `ll_train.py` trains the controller on a CPU in minutes.
  - On Colab: `colab/p3_hl.sh` runs DAgger for the planner, `colab/p3_stack.sh` runs the fully learned stack, and `colab/p3_judge.sh` fine-tunes the judge.
  - `ll_rl.py --reward priv|judge|cor` is the PPO code. The PPO comparison was never run.

## Gotchas we hit

- **LIBERO imports:**
  - Set `LIBERO_CONFIG_PATH`, put the LIBERO checkout on `PYTHONPATH`, and pipe `echo n |` into the first import.
  - Patch `torch.load(..., weights_only=False)` in `libero/libero/benchmark/__init__.py`.
  - On Colab, set `MPLBACKEND=Agg`.
- **vLLM:** scripts without a main guard need `VLLM_ENABLE_V1_MULTIPROCESSING=0`.
- **Kev:** needs `triton==3.7.1` with `flash-linear-attention==0.5.2`.
- **One GPU, several jobs:** serialize GPU jobs with `flock /content/gpu.lock ...`.
- **Rendering on Colab:** MuJoCo rendering on Colab CPUs is software rendering, so make videos locally from logged episodes with `replay3d.py`.
- **Simultaneous sessions:** Colab Pro refused a second runtime ("Too many sessions"), so plan one runtime at a time.

## Open next steps

1. **General-VLM judge baseline:** does Qwen3-VL-8B picking the best 3 per task do as well as Elephant-1?
   - `colab/p5_vlm_judge_l4.sh` re-renders the 300 images and scores them on an L4 (about 30 min, about 1 unit).
   - `colab/p5_judge_retrain_cpu.sh` retrains with each judge's filter on the CPU runtime.
2. **Multi-round self-training with the judge:** the oracle filter kept improving over rounds (63% → 76% → 83%).
3. **Decision model trains itself:** fine-tune the planner on its own judged-successful episodes (STaR/ReST-style), so no expert labels are needed.
4. **A second camera view for the judge:** most missed successes had the object hidden inside the basket.
