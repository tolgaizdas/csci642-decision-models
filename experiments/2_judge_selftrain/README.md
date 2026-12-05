# Experiment 2: Elephant-1 as a judge for robot self-training

The original **SkillTable-3D judge-reward PPO experiment** is also available in [ppo/](ppo/README.md).
It trains the robot controller using a fixed judge's reward and has separate scripts, outputs, and reports.
The LIBERO filtered-BC experiment below keeps its existing workflow.

## Layout

Seven pipelines live here. **A** (the LIBERO filtered-BC experiment this README describes) stays at the top level;
**B-G** are PPO experiments, one folder each under [ppo/](ppo/). Inside a folder, `*_config.sh` holds the settings,
`run_*.sh` does the work (inside an allocation), and `submit_*.sh` sends it to SLURM (`--dry-run` prints the
commands). The `.sbatch` wrappers they call are in `../slurm/p2_*.sbatch`.

```
2_judge_selftrain/
  setup.sh config.sh 01_*.sh ... 06_*.sh run_all.sh    A: LIBERO filtered BC
  src/        libero_bc.py judge.py filters.py aggregate.py          (A's code)
  ppo/
    skilltable3d/   B: SkillTable-3D judge-reward PPO; its config.sh is also the base for C and D
    small_judges/   C: Joey-1 zero-shot / fine-tuned, Qwen3.5-2B reward model
    mammoth/        D: Mammoth-1 with the outcome-margin reward
    elephant_cor/   D: Elephant-1 with the outcome-margin reward, zero-shot / fine-tuned
    libero_ppo/     E: LIBERO-Object PPO (A's controller), with libero_ppo.py, judge_server.py
    maniskill/      F: ManiSkill3 StackCube PPO, with ms_ppo.py, ms_judge_server.py, ms_rm_eval.py, ms_sft_rows.py
    univ/           G: one judge across ManiSkill tasks, with univ_report.py, univ_transfer_report.py
    shared/         ppo_report.py (B-F reports), finetune_joey.py (C, F, G)
  third_party/maniskill_ppo/ppo.py                          ManiSkill's own PPO baseline, used by G
  tests/  results/
```

| # | Sub-experiment | Folder | Large outputs (`$WORK/`) | Report (`results/`) |
|---|---|---|---|---|
| A | **LIBERO filtered BC**: the judge picks which practice attempts to keep | top level | `selftrain/` | `summary.md`, `runs.json`, `summary.json`, `p1/` |
| B | **SkillTable-3D judge-reward PPO**: Elephant-1 zero-shot vs. simulator reward | `ppo/skilltable3d/` | `selftrain_ppo/` | `ppo/` |
| C | **Smaller judges** on SkillTable-3D | `ppo/small_judges/` | `selftrain_ppo_small/` | `ppo_small/` |
| D | **Outcome-margin judges** on SkillTable-3D | `ppo/mammoth/`, `ppo/elephant_cor/` | `selftrain_ppo_mammoth/`, `selftrain_ppo_elephant_cor/` | `ppo_mammoth/`, `ppo_elephant_cor/` |
| E | **LIBERO-Object PPO**: A's controller, judge reward vs. simulator reward | `ppo/libero_ppo/` | `selftrain_ppo_libero/` | `ppo_libero/` |
| F | **ManiSkill3 PPO** (StackCube): judge, fine-tuned judge and reward-model baselines | `ppo/maniskill/` (`submit_maniskill.sh`, `_baselines.sh`, `_judges.sh`, `_more.sh`) | `selftrain_ppo_maniskill/` | `ppo_maniskill/`, `ppo_maniskill_long/` |
| G | **Universal judge across ManiSkill tasks**, with held-out and transfer variants | `ppo/univ/` | `maniskill_univ/` | `maniskill_univ/` |

Notes:

- **Dependencies between folders.** A never reads from `ppo/`. B's `config.sh` is sourced by C and D. E reads A's
  `RAW/base` policy and `RAW/demos.npz` and imports A's `src/libero_bc.py` and `src/judge.py`. G sources F's config and
  runs F's Python code.
- **Where each is documented.** A: this file. B, C, D: [ppo/README.md](ppo/README.md). E, F, G: the header comment of
  `ppo/libero_ppo/run_libero.sh`, `ppo/maniskill/run_maniskill.sh` and `ppo/univ/run_univ.sh` (usage and variants).
- **Tests** (`tests/`): `test_ppo_report.py` (the shared B-F report), `test_small_ppo.py` (C and D launchers),
  `test_finetune_joey.py`, `test_configured_mm.py`. Run with `python -m unittest discover -s tests`.
- **Paths are load-bearing.** `../slurm/*.sbatch` and the tests refer to scripts by path (for example
  `2_judge_selftrain/ppo/small_judges/run_small.sh`), and each config writes its report to a fixed `results/` folder.
  Moving a script means updating those too.

## What it tests

A robot practices, Elephant-1 grades the result of each practice attempt, and the robot learns only from the
attempts the judge picks. Does this beat learning from everything? And is the gain due to the judge, or just to
keeping a few attempts per task?

## Method in short

- **Benchmark.** LIBERO-Object: 10 tasks of the form "pick up the X and put it in the basket", with 50 human demos per
  task.
- **The robot's controller is not Elephant-1.** It is a small network (3 layers of 512) that gets 32 numbers (hand,
  object and basket positions; no camera) and outputs arm movements. It learns by copying demonstrations.
- **Steps:**
  1. Train on 5 human demos per task. This is the starting policy, at about 44-49% success.
  2. Practice: 30 attempts per task (300 in total) with random noise added to the movements. About 25% succeed. One
     photo of the end of each attempt is saved.
  3. Elephant-1 looks at each photo and answers "Which item is inside the basket?". The score is its probability for
     the commanded item. It never sees whether the attempt really succeeded.
  4. A **rule** decides which attempts to keep (see below).
  5. Retrain from scratch on the 5 demos per task plus the kept attempts.
  6. Evaluate on LIBERO's official 50 start layouts per task (500 episodes).

## Rules compared

All rules choose from the same 300 attempts.

| Rule | What it keeps |
|---|---|
| `judge_top{k}` | Elephant-1's k best attempts per task (**the method**) |
| `random_top{k}` | k random attempts per task, no judge (**the control**) |
| `oracle_top{k}` | up to k real successes per task (a perfect judge under the same rule) |
| `all` | every attempt (no judge) |
| `oracle` | every real success |
| `judge_t0.5` | every attempt the judge scores at least 0.5 (the pre-registered rule, which hurt) |

The k values are 1, 3 and 5. They are fixed in `config.sh` before running, and all of them are reported.

## Run

```bash
bash setup.sh            # LIBERO env + demos; on a GPU machine also the judge env (SKIP_DM=1 on CPU-only machines)
bash run_all.sh          # or the numbered steps
```

| Step | Hardware | Time (approx.) |
|---|---|---|
| `01_base_policy.sh` | CPU | 20 min |
| `02_practice.sh` | CPU | 10 min per practice seed |
| `03_judge.sh` | GPU | a few minutes |
| `04_filters.sh` | CPU | seconds |
| `05_retrain_eval.sh` | CPU | ~15 min per run on 8 cores. Default: 10 rules × 3 training seeds = 30 runs ≈ 7.5 h |
| `06_report.sh` | CPU | seconds |

Steps 1-2 and 4-6 run well on a cheap CPU machine (Colab's CPU runtime is 0.26 units/hour). The judge (step 3) needs a
GPU. You can copy `work/selftrain/p*/practice` to a GPU machine, run step 3 there, and copy `p*/judge` back.

For a cheaper first pass: `RULES="all oracle judge_top3 random_top3 oracle_top3"`, which is 15 runs (~4 h).

## Output

- `results/summary.md`: every rule's mean ± sd under both success definitions, the attempts kept, the share of the
  "keep everything → all real successes" gap that each rule closes, and the paired comparisons with 95% intervals.
- `results/runs.json`: every individual run.
- `results/p*/`: practice success rate, judge metrics (AUC), and what each rule kept.

## What changed from the original run, and why

| Problem we found | Fix |
|---|---|
| No control, so we couldn't tell whether the judge or the per-task rule caused the gain | `random_top{k}` (same rule, no judge) and `oracle_top{k}` (same rule, perfect judge) |
| Top-3 was chosen after the threshold rule failed | k = 1, 3, 5 fixed in advance, all reported; the threshold rule stays in as the pre-registered baseline |
| Seeds varied only training, not the practice attempts | `PRACTICE_SEEDS="1 2 3"` repeats practice and judging too. The default `1` reproduces the original 300 attempts, and the report warns that its spread is too small |
| Success was checked after the arm released and lifted, which is more lenient than LIBERO | every attempt records both: `success` (the original definition) and `success_at_end` (standard LIBERO). Both are reported |
| The top-3 numbers and commands existed only in the README | scripted end to end; every run's numbers go to `results/runs.json` |

## What the results can and cannot support

- **"The judge helps"** needs `judge_top3 vs random_top3` to say "A better". If it says "no clear difference", the
  gain comes from keeping a few attempts per task, not from the judge.
- **"80% of a perfect judge"** should be computed against `oracle_top3`, the same rule with a perfect judge, as well as
  against `oracle`.
- With 3 training seeds the paired test can only detect large differences, about 8 points or more. Use more seeds or
  practice seeds before claiming a small one.
- **Absolute numbers.** Compare them with published LIBERO numbers only under `success_at_end`. Our controller is
  state-based, not vision-based.
