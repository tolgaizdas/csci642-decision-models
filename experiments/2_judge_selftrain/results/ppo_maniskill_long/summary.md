# Experiment 2: ManiSkill3 StackCube-v1 judge-reward PPO

Simulator-checked success on 500 fixed StackCube layouts (ManiSkill's official success check after release + lift). Numbers are percentages; sd is across PPO seeds sharing one BC initialization.

| Reward | Seeds | BC init | Final success (mean ± sd) | Gain (points) | Final stacked (mean ± sd) |
|---|---|---|---|---|---|
| dense | 3 | 15.0 | 63.7 ± 6.3 | +48.7 | 76.3 ± 5.6 |
| judge_margin | 3 | 15.0 | 66.5 ± 6.4 | +51.5 | 75.7 ± 2.0 |
| judge_yes | 3 | 15.0 | 61.4 ± 5.9 | +46.4 | 70.8 ± 6.2 |
| priv | 3 | 15.0 | 64.1 ± 3.8 | +49.1 | 72.7 ± 2.8 |
| rm | 3 | 15.0 | 71.7 ± 5.4 | +56.7 | 78.4 ± 4.5 |
| rm_n50 | 3 | 15.0 | 55.5 ± 12.9 | +40.5 | 64.7 ± 12.2 |

Judge-reward runs use model scores for training; simulator checks supply evaluation and diagnostics. Different methods may have different configured budgets; inspect summary.json before comparing them.
