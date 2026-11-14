# Judge videos (phase 3)

Re-rendered on a laptop from logged seeds with `dmrobot3d/render_judge.py`. Every replay reproduced the logged outcome.

## `judge_examples.mp4` (65 s)

Six attempts by the learned arm controller, each told to put one object somewhere. After each attempt, an end card shows:
- the image the judge sees;
- the question(s) asked about it;
- the simulator's true answer;
- P(yes) from the zero-shot and the fine-tuned Elephant-1 judge. These are the logged scores from the 800-question judge test set, not re-run.

| # | Seed | Attempt | What to notice |
|---|---|---|---|
| 1 | 500000 | success | both judges right |
| 2 | 500001 | failure | both judges right |
| 3 | 500030 | failure: object 5 left on the table next to block 1 | zero-shot says "stacked" (0.60, false positive); fine-tuned says 0.00 |
| 4 | 500069 | failure | zero-shot false positive, fine-tuned right |
| 5 | 500028 | success | zero-shot false negative, fine-tuned right |
| 6 | 500037 | success | a case the fine-tuned judge also gets wrong (shown for honesty) |

## `ppo_judge_before_after.mp4` (48 s)

The same scene with the starting controller (left: behaviour cloning on 40 demos) and the controller after PPO whose only reward was the **zero-shot** Elephant-1 judge's P(yes) (right). Five held-out scenes:
- four scenes where RL fixed a failure (900004, 900021, 900022, 900026);
- one scene where it broke a success (900012).

Over the first 30 held-out scenes the two controllers succeed 73% and 83% (logged over 200 scenes: 72.5% → 82%).

## `ppo_finetuned_judge_before_after.mp4` (48 s)

Same layout, but the right side was trained with the **fine-tuned** Elephant-1 judge as the only reward. This is a re-run on a Colab L4 (2026-11-13), because the original run's controller was not saved. The judge's output layer was kept in bf16 to fit the 22 GB GPU.

Success over 200 held-out scenes by PPO iteration:

| Iteration | 0 | 10 | 20 | 30 | 40 | 50 |
|---|---|---|---|---|---|---|
| Success | 72.5% | 80.5% | 85.5% | 86.5% | 89% | **90%** |

The original run reached 89.5%. During training the judge agreed with the simulator on 96.7% of episodes, with 0.75% false positives.

The five scenes shown (900004, 900006, 900021, 900026, 900028) are all the scenes among the first 30 held-out ones where the outcome changed. All five went from failure to success, and none of the 30 went the other way (73% → 90%).

Checkpoints from every evaluation are in `colab_results/run_p3/results_p3/ll/ppo_judge_ft_l4/` (not in the repo).
