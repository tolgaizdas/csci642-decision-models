# Experiment 2: ManiSkill3 StackCube-v1 judge-reward PPO

Simulator-checked success on 500 fixed StackCube layouts (ManiSkill's official success check after release + lift). Numbers are percentages; sd is across PPO seeds sharing one BC initialization.

| Reward | Seeds | BC init | Final success (mean ± sd) | Gain (points) | Final stacked (mean ± sd) |
|---|---|---|---|---|---|
| dense | 3 | 15.0 | 33.3 ± 3.7 | +18.3 | 39.8 ± 2.8 |
| judge_margin | 3 | 15.0 | 31.9 ± 5.1 | +16.9 | 40.3 ± 5.2 |
| judge_yes | 3 | 15.0 | 31.4 ± 6.4 | +16.4 | 39.0 ± 6.8 |
| priv | 3 | 15.0 | 34.6 ± 0.6 | +19.6 | 40.5 ± 1.3 |
| rm | 3 | 15.0 | 35.9 ± 3.4 | +20.9 | 41.6 ± 3.1 |
| rm_n50 | 3 | 15.0 | 27.6 ± 13.2 | +12.6 | 31.6 ± 12.9 |

Judge-reward runs use model scores for training; simulator checks supply evaluation and diagnostics. Different methods may have different configured budgets; inspect summary.json before comparing them.
