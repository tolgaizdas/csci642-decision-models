# Experiment 2: SkillTable-3D judge-reward PPO

Simulator-checked success on the fixed held-out scene seeds starting at 900000. Numbers are percentages; sd is across PPO seeds sharing one BC initialization.

| Reward | Seeds | BC init | Final success (mean ± sd) | Gain (points) |
|---|---|---|---|---|
| judge_joey_ft | 3 | 72.5 | 88.3 ± 0.6 | +15.8 |
| judge_joey_zs | 3 | 72.5 | 70.3 ± 7.3 | -2.2 |
| judge_qwen2b_rm | 3 | 72.5 | 88.5 ± 1.0 | +16.0 |

Judge-reward runs use model scores for training; simulator checks supply evaluation and diagnostics. These SkillTable-3D results are separate from the LIBERO filtered-BC results. Different methods may have different configured budgets; inspect summary.json before comparing them.
