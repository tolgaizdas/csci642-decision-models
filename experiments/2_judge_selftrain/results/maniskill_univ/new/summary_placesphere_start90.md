# Universal judges across ManiSkill3 tasks (one PPO seed)

## Start policies

| Task | Start policy | Success at the end of the episode | Usable |
|---|---|---|---|
| PickCube | released checkpoint | 58.2% | yes |
| PlaceSphere | from-scratch ManiSkill PPO, ckpt_176.pt | 89.8% | yes |
| RollBall | dense-reward PPO from the released checkpoint, iteration 90 | 0.6% | **no** |

## Held-out judge accuracy (balanced photos: about 45% successes per task)

Accuracy = the judge's verdict (score >= 0.5, or margin > 0) agrees with ManiSkill's success check.

| Judge | PickCube | PlaceSphere | RollBall | Mean |
|---|---|---|---|---|
| qwen4b_rm | 89.5 | 98.0 | 87.5 | 91.7 |
| elephant_zs_yes | 64.0 | 58.0 | 78.8 | 66.9 |
| elephant_zs_margin | 53.5 | 58.5 | 50.6 | 54.2 |
| joey_zs_yes | 52.5 | 54.5 | 84.4 | 63.8 |
| joey_zs_margin | 55.0 | 55.0 | 74.4 | 61.5 |
| elephant_yesft_yes | 79.0 | 98.0 | 87.5 | 88.2 |
| elephant_yesft_margin | 75.0 | 97.0 | 90.6 | 87.5 |
| elephant_outcomeft_yes | 59.5 | 98.0 | 88.1 | 81.9 |
| elephant_outcomeft_margin | 56.5 | 98.0 | 88.1 | 80.9 |
| joey_yesft_yes | 84.0 | 81.0 | 87.5 | 84.2 |
| joey_yesft_margin | 61.0 | 54.5 | 86.9 | 67.5 |
| joey_outcomeft_yes | 84.0 | 69.5 | 88.1 | 80.5 |
| joey_outcomeft_margin | 61.5 | 58.0 | 87.5 | 69.0 |

## PPO: simulator-checked success at the end of training (one seed, 500 evaluation episodes)

| Reward | PickCube | PlaceSphere | RollBall | Mean gain |
|---|---|---|---|---|
| start policy | 58.2 | 89.8 | 0.6 | |
| ground truth (simulator, 0/1) | 93.8 | 92.8 |  | +19.3 |
| ManiSkill dense shaped reward | 19.6 | 98.4 |  | -15.0 |
| Elephant-1 zero-shot, yes/no | 69.2 | 67.6 |  | -5.6 |
| Elephant-1 zero-shot, margin | 50.8 | 1.4 |  | -47.9 |
| Joey-1 zero-shot, yes/no | 0.2 | 69.8 |  | -39.0 |
| Joey-1 zero-shot, margin | 60.4 | 0.6 |  | -43.5 |
| Qwen3.5-4B reward model (pooled labels) | 37.6 | 97.8 |  | -6.3 |
| Elephant-1 fine-tuned (pooled), yes/no | 86.6 | 99.2 |  | +18.9 |
| Elephant-1 fine-tuned (pooled), margin | 22.6 | 98.2 |  | -13.6 |
| Joey-1 fine-tuned (pooled), yes/no | 55.0 | 91.2 |  | -0.9 |
| Joey-1 fine-tuned (pooled), margin | 89.8 | 97.2 |  | +19.5 |
