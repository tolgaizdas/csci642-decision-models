# Experiment 2: SkillTable-3D judge-reward PPO

Simulator-checked success on the fixed held-out scene seeds starting at 900000. Numbers are percentages; sd is across PPO seeds sharing one BC initialization.

| Reward | Seeds | BC init | Final success (mean ± sd) | Gain (points) |
|---|---|---|---|---|
| cor_margin_mammoth_zs | 3 | 73.0 | 85.8 ± 2.9 | +12.8 |

Judge-reward runs use model scores for training; simulator checks supply evaluation and diagnostics. These SkillTable-3D results are separate from the LIBERO filtered-BC results. Different methods may have different configured budgets; inspect summary.json before comparing them.
