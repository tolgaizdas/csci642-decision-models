# Self-training timing: Elephant-1 judge with block-bidirectional attention (practice seed 1)

Rerun on 2026-12-03. Only judging, filtering, retraining and evaluation were rerun; the 300 practice attempts are the
original ones. Results are in `../summary.md` (rules `elephant_bidir_*`).

## Time per stage

| Stage | Hardware | Time | Note |
|---|---|---|---|
| Practice: 300 attempts | 16 CPUs (EPYC 7763) | 152.5 s | from the original run (2026-11-14) |
| Judge: load model | RTX A6000 | 14.5 s | |
| Judge: warm-up | RTX A6000 | 2.3 s | |
| Judge: **inference**, 300 photos x 2 questions, 16 per batch | RTX A6000 | **44.0 s** (0.147 s/photo) | includes image preprocessing |
| Judge: total, including reading the images (1.9 s) | RTX A6000 | 62.7 s | peak GPU memory 20.4 GB |
| Filtering (keep-lists) | CPU | not timed | a few seconds |
| Retrain one policy | 8 CPUs (Xeon) | 82-97 s | |
| Evaluate one policy, 500 episodes | 8 CPUs (Xeon) | 569-1637 s | measurement only, not part of self-training |

One self-training round for one rule and one training seed (practice + judge + retrain, without evaluation) is about
**5.2 minutes**: judging is about 20% of it, and judge inference alone about 14%. The practice and retraining stages
ran on different CPUs, so treat the sum as approximate.

For comparison, Qwen3.5-9B on the same photos, GPU type and batch size: inference 42.3 s (0.141 s/photo), total
60.9 s, peak 20.7 GB. Each judge was timed in a single run.

## Retraining and evaluation per run (seconds, training seeds 0 / 1 / 2)

| Rule | Retrain | Evaluate |
|---|---|---|
| elephant_bidir_top1 | 96 / 94 / 96 | 980 / 893 / 984 |
| elephant_bidir_top3 | 97 / 94 / 96 | 1154 / 867 / 1117 |
| elephant_bidir_top5 | 95 / 94 / 93 | 1102 / 1144 / 961 |
| elephant_bidir_t0.5 | 84 / 82 / 82 | 1637 / 1597 / 569 |

All 12 runs: 18.4 minutes of retraining and 3.6 hours of evaluation. As a 4-task SLURM array (job 7336631) they
finished in 68 minutes of wall-clock time.

## Warning: results depend on the CPU type used for retraining

`elephant_bidir_top1` and the older `judge_top1` keep the same 10 attempts, yet score 59.7% and 52.7%. The older run
retrained on an AMD EPYC node, the new one on an Intel Xeon node. Retraining `judge_top1` seed 0 again on a Xeon node
gives exactly the new weights (maximum difference 0.0). Re-evaluating the saved EPYC-trained policy on Xeon gave the
same success on a 150-episode subset (46.7%; 140 of 150 episodes had the same outcome). The gap therefore arises in
training.

| CPU type | Rules in `../summary.md` retrained on it |
|---|---|
| Intel Xeon (Ice Lake) | elephant_bidir_*, random_top1, random_top3, judge_top5, judge_t0.5, qwen9b_top1 |
| AMD EPYC 7763 | all, oracle, oracle_top3, random_top5, judge_top1, judge_top3, qwen9b_top3, qwen9b_top5, qwen9b_t0.5 |

Comparisons across the two groups can be off by several points (7 points in the one identical-input case). Pin the CPU
type (for example `--constraint`) when retraining rules that will be compared.
