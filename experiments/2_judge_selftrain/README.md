# Experiment 2: Elephant-1 as a judge for robot self-training

The original **SkillTable-3D judge-reward PPO experiment** is also available in [ppo/](ppo/README.md).
It trains the robot controller using a fixed judge's reward and has separate scripts, outputs, and reports.
The LIBERO filtered-BC experiment below keeps its existing workflow.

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
