# Experiment 2: LIBERO-Object judge-reward PPO

Simulator-checked success on LIBERO's official 50 start layouts x 10 tasks (the 500 episodes of the filtered-BC results). Numbers are percentages; sd is across PPO seeds sharing one BC initialization.

| Reward | Seeds | BC init | Final success (mean ± sd) | Gain (points) |
|---|---|---|---|---|
| judge_margin | 3 | 45.2 | 29.9 ± 3.1 | -15.3 |
| judge_yes | 3 | 45.2 | 42.9 ± 6.1 | -2.3 |
| priv | 3 | 45.2 | 79.7 ± 2.5 | +34.5 |

Judge-reward runs use model scores for training; simulator checks supply evaluation and diagnostics. Different methods may have different configured budgets; inspect summary.json before comparing them.
