# Universal judges across ManiSkill3 tasks (one PPO seed)

## Start policies

| Task | Start policy | Success at the end of the episode | Usable |
|---|---|---|---|
| PushCube | released checkpoint | 33.6% | yes |
| PullCube | dense-reward PPO from the released checkpoint, iteration 300 | 10.2% | yes |
| PokeCube | dense-reward PPO from the released checkpoint, iteration 300 | 19.2% | yes |
| LiftPegUpright | released checkpoint | 42.4% | yes |
| PushT | dense-reward PPO from the released checkpoint, iteration 40 | 0.4% | **no** |
| StackCube | released checkpoint | 15.0% | yes |

## Held-out judge accuracy (balanced photos: about 45% successes per task)

Accuracy = the judge's verdict (score >= 0.5, or margin > 0) agrees with ManiSkill's success check.

| Judge | PushCube | PullCube | PokeCube | LiftPegUpright | PushT | StackCube | Mean |
|---|---|---|---|---|---|---|---|
| qwen4b_rm | 97.0 | 99.5 | 95.0 | 95.5 | 97.5 | 96.0 | 96.7 |
| elephant_zs_yes | 91.5 | 88.5 | 89.5 | 91.5 | 15.3 | 96.5 | 78.8 |
| elephant_zs_margin | 88.5 | 82.0 | 86.5 | 94.0 | 51.7 | 96.5 | 83.2 |
| joey_zs_yes | 83.5 | 90.0 | 58.5 | 85.0 | 79.7 | 95.0 | 81.9 |
| joey_zs_margin | 69.0 | 63.5 | 55.0 | 91.5 | 89.8 | 95.5 | 77.4 |
| elephant_yesft_yes | 95.5 | 100.0 | 97.0 | 94.0 | 100.0 | 96.5 | 97.2 |
| elephant_yesft_margin | 96.0 | 100.0 | 96.5 | 92.5 | 99.2 | 96.5 | 96.8 |
| elephant_outcomeft_yes | 95.0 | 100.0 | 97.5 | 96.5 | 52.5 | 96.5 | 89.7 |
| elephant_outcomeft_margin | 96.0 | 100.0 | 97.5 | 96.0 | 94.1 | 96.5 | 96.7 |
| joey_yesft_yes | 97.0 | 98.5 | 95.0 | 95.0 | 97.5 | 96.5 | 96.6 |
| joey_yesft_margin | 95.5 | 96.5 | 94.0 | 94.0 | 94.9 | 95.5 | 95.1 |
| joey_outcomeft_yes | 97.5 | 97.0 | 96.0 | 94.5 | 93.2 | 96.0 | 95.7 |
| joey_outcomeft_margin | 97.0 | 99.0 | 95.5 | 96.0 | 94.1 | 96.5 | 96.3 |
| mlp_rm | 81.0 | 84.0 | 90.5 | 97.0 | 92.4 | 93.5 | 89.7 |

## PPO: simulator-checked success at the end of training (one seed, 500 evaluation episodes)

| Reward | PushCube | PullCube | PokeCube | LiftPegUpright | PushT | StackCube | Mean gain |
|---|---|---|---|---|---|---|---|
| start policy | 33.6 | 10.2 | 19.2 | 42.4 | 0.4 | 15.0 | |
| ground truth (simulator, 0/1) | 40.8 | 14.2 | 80.8 | 95.6 | 0.0 | 53.4 | +27.7 |
| ManiSkill dense shaped reward | 46.2 | 15.6 | 17.8 | 82.4 | 0.0 | 52.2 | +15.9 |
| Elephant-1 zero-shot, yes/no | 41.8 | 11.8 | 88.4 | 92.4 | 0.0 | 51.6 | +27.9 |
| Elephant-1 zero-shot, margin | 49.2 | 12.8 | 75.8 | 95.0 | 0.0 | 46.8 | +26.8 |
| Joey-1 zero-shot, yes/no | 44.0 | 14.2 | 33.8 | 95.6 | 0.0 | 37.4 | +17.7 |
| Joey-1 zero-shot, margin | 38.8 | 12.8 | 12.8 | 97.2 | 0.0 | 51.0 | +15.6 |
| Qwen3.5-4B reward model (pooled labels) | 43.4 | 16.6 | 72.6 | 91.4 | 0.0 | 42.0 | +24.5 |
| state MLP reward model (pooled labels, privileged state) | 41.6 | 11.4 | 59.2 | 94.0 | 0.0 | 49.2 | +22.8 |
| Elephant-1 fine-tuned (pooled), yes/no | 40.8 | 10.2 | 70.8 | 95.0 | 2.0 | 44.0 | +24.0 |
| Elephant-1 fine-tuned (pooled), margin | 45.4 | 12.2 | 80.6 | 94.2 | 0.0 | 39.0 | +25.4 |
| Joey-1 fine-tuned (pooled), yes/no | 43.2 | 18.2 | 81.2 | 96.2 | 1.2 | 37.8 | +26.5 |
| Joey-1 fine-tuned (pooled), margin | 40.8 | 15.0 | 82.2 | 92.8 | 0.0 | 49.8 | +27.0 |
