# Experiment 4: Elephant-1 as the reward in GRPO for a small VLA

A vision-language-action (VLA) policy, MiniVLA (about 1B parameters), learns LIBERO-Object with GRPO. The reward does
not come from the simulator. It comes from Elephant-1 looking at the final camera image of each attempt. The question
is how much say the judge should get when GRPO decides which attempts in a group to reinforce.

This continues [Experiment 2](../2_judge_selftrain/): same benchmark, same judge question ("Which item is inside the
basket?"), same evaluation, but an online policy-gradient method on a camera-based policy instead of filtered
copying (A) or PPO (E) on a 32-number state controller.

## Status

| Step | What | State |
|---|---|---|
| 0 | Offline check of the groupwise judge on Experiment 2's practice attempts | **implemented**, not yet run |
| 1 | Setup: MiniVLA environment next to LIBERO, LIBERO-Object demos in MiniVLA's data format | not started |
| 2 | Supervised warm start of MiniVLA on 2 / 5 / 10 demos per task; keep the one at 30-60% success | not started |
| 3 | GRPO loop with the simulator's reward (checks the pipeline end to end) | not started |
| 4 | GRPO with each judge arm below, 3 seeds each | not started |
| 5 | Report | not started |

## GRPO in short

For every chosen (task, start layout): run G = 8 attempts with sampled actions, score each final frame, and set each
attempt's advantage to its score minus the group's mean score. Only the mean is subtracted (as in Dr. GRPO), because
dividing by the group's spread would blow up the judge's noise in groups where it scores all attempts about the same.
Groups where all scores are equal are dropped and replaced. The policy loss is PPO's clipped loss on MiniVLA's action
tokens; there is no value network.

## Arms: how much say the judge gets

| Arm | Score of attempt i | Question |
|---|---|---|
| `point` | Elephant-1's p_cor for that attempt's final frame alone | Does judge-reward GRPO work at all? |
| `group` | Elephant-1 sees all G frames: "Which attempt put the X inside the basket?" over {attempt 1..G, none}. Score = G x P(attempt i) | Does seeing the whole group help? |
| `winner` | +1 for the attempt the groupwise judge picks, -1/(G-1) for the rest, 0 for all if it picks "none" | An online version of Experiment 2's `judge_top1` |
| `sim` | LIBERO's own success check | Upper bound |
| `shuffled` | `point` scores shuffled within each group | Control: is the gain from the judge's signal, or from more updates? |
| `sft` | no RL | Starting point |

The "none" option matters: without it the judge must name a winner among 8 failures, and GRPO would reinforce a
random failure. Display order is shuffled and averaged over 2 orderings because the judge may favor some positions.

## Step 0: offline groupwise check

Before any training, test the groupwise question on the 300 practice attempts Experiment 2 already has (30 per task,
about 15% successes, each with a known outcome and a pointwise p_cor). Groups of 8 attempts at the same task are drawn
at random, and both judges answer on each group.

```bash
bash 00_offline_groupwise.sh                     # GPU (or: sbatch via ../slurm/p4_offline.sbatch)
POINTWISE_ONLY=1 bash 00_offline_groupwise.sh    # pointwise numbers only, no GPU
```

Reported in `results/step0_G8/metrics.json` for each judge:

| Metric | Meaning |
|---|---|
| `pick_success` | groups with at least one success: share where the judge's pick really succeeded ("none" counts as wrong) |
| `top_success` | the same, but always taking the top-scored attempt ("none" not allowed) |
| `none_correct` | groups with no success: share where the judge says "none" |
| `within_group_auc` | groups with both: chance that a success scores above a failure in the same group |
| `noise_to_signal` | how much advantage the judge hands out in all-failure groups, relative to mixed groups (lower is better) |
| `position_mass` | groupwise only: probability per display position (should be about uniform) |

If `group` does not beat `point` here, the `group` and `winner` arms are dropped from step 4.

One difference from real GRPO: these attempts come from different start layouts of the same task, while a GRPO group
shares one layout.

## Files

```
config.sh                  every setting; override by exporting first
00_offline_groupwise.sh    step 0
src/groupwise_offline.py   step 0's code (pointwise scores are read from Experiment 2; the engine loader is reused
                           from ../2_judge_selftrain/src/judge.py)
results/                   small summaries (kept in git)
../slurm/p4_offline.sbatch step 0 as a SLURM job (rtxa6000, 2 h limit)
```

Large outputs go to `$WORK/judge_grpo/`.

## Rough costs

| Step | Hardware | Time (estimates, not measured) |
|---|---|---|
| 0 | 1 GPU | minutes (200 groups x 2 orderings = 400 judge calls of 8 images each) |
| 2 | 1 A100 per demo count | 15-45 min of training plus 30-60 min to evaluate 500 episodes |
| 3-4 | 1 GPU for MiniVLA, 1 for the judge, CPUs for LIBERO | not estimated yet; time a short run first |
