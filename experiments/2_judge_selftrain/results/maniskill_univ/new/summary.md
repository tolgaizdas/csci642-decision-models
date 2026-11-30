# Universal judges across ManiSkill3 tasks (one PPO seed)

## Start policies

| Task | Start policy | Success at the end of the episode | Usable |
|---|---|---|---|
| PickCube | released checkpoint | 58.2% | yes |
| PlaceSphere | released checkpoint | 86.4% | yes |
| RollBall | dense-reward PPO from the released checkpoint, iteration 90 | 0.6% | **no** |

## Held-out judge accuracy (balanced photos: about 45% successes per task)

Accuracy = the judge's verdict (score >= 0.5, or margin > 0) agrees with ManiSkill's success check.

| Judge | PickCube | PlaceSphere | RollBall | Mean |
|---|---|---|---|---|
| qwen4b_rm | 89.5 | 49.5 | 87.5 | 75.5 |
| elephant_zs_yes | 64.0 | 55.0 | 78.8 | 65.9 |
| elephant_zs_margin | 53.5 | 53.5 | 50.6 | 52.5 |
| joey_zs_yes | 52.5 | 55.0 | 84.4 | 64.0 |
| joey_zs_margin | 55.0 | 55.0 | 74.4 | 61.5 |
| elephant_yesft_yes | 79.0 | 49.5 | 87.5 | 72.0 |
| elephant_yesft_margin | 75.0 | 49.0 | 90.6 | 71.5 |
| elephant_outcomeft_yes | 59.5 | 49.5 | 88.1 | 65.7 |
| elephant_outcomeft_margin | 56.5 | 49.5 | 88.1 | 64.7 |
| joey_yesft_yes | 84.0 | 52.5 | 87.5 | 74.7 |
| joey_yesft_margin | 61.0 | 55.5 | 86.9 | 67.8 |
| joey_outcomeft_yes | 84.0 | 59.0 | 88.1 | 77.0 |
| joey_outcomeft_margin | 61.5 | 53.5 | 87.5 | 67.5 |

## PPO: simulator-checked success at the end of training (one seed, 500 evaluation episodes)

| Reward | PickCube | PlaceSphere | RollBall | Mean gain |
|---|---|---|---|---|
| start policy | 58.2 | 86.4 | 0.6 | |
| ground truth (simulator, 0/1) | 93.8 |  |  | +35.6 |
| ManiSkill dense shaped reward | 19.6 |  |  | -38.6 |
| Elephant-1 zero-shot, yes/no | 69.2 |  |  | +11.0 |
| Elephant-1 zero-shot, margin | 50.8 |  |  | -7.4 |
| Joey-1 zero-shot, yes/no | 0.2 |  |  | -58.0 |
| Joey-1 zero-shot, margin | 60.4 |  |  | +2.2 |
| Qwen3.5-4B reward model (pooled labels) | 37.6 |  |  | -20.6 |
| Elephant-1 fine-tuned (pooled), yes/no | 86.6 |  |  | +28.4 |
| Elephant-1 fine-tuned (pooled), margin | 22.6 |  |  | -35.6 |
| Joey-1 fine-tuned (pooled), yes/no | 55.0 |  |  | -3.2 |
| Joey-1 fine-tuned (pooled), margin | 89.8 |  |  | +31.6 |
