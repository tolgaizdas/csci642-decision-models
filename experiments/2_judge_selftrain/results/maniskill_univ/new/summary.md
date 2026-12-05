# Universal judges across ManiSkill3 tasks (one PPO seed)

## Start policies

| Task | Start policy | Success at the end of the episode | Usable |
|---|---|---|---|
| PickCube | released checkpoint | 58.2% | yes |
| PlaceSphere | from-scratch ManiSkill PPO, ckpt_26.pt (below the 10% bar on purpose: the next saved checkpoint is ~90%) | 8.2% | yes |
| TwoRobotStackCube | released checkpoint | 56.4% | yes |
| RollBall | dense-reward PPO from the released checkpoint, iteration 90 | 0.6% | **no** |

## Held-out judge accuracy (balanced photos: about 45% successes per task)

Accuracy = the judge's verdict (score >= 0.5, or margin > 0) agrees with ManiSkill's success check.

| Judge | PickCube | PlaceSphere | TwoRobotStackCube | RollBall | Mean |
|---|---|---|---|---|---|
| qwen4b_rm | 89.5 | 98.0 | 80.0 | 87.5 | 88.8 |
| elephant_zs_yes | 64.0 | 58.0 | 83.5 | 78.8 | 71.1 |
| elephant_zs_margin | 53.5 | 58.5 | 80.5 | 50.6 | 60.8 |
| joey_zs_yes | 52.5 | 54.5 | 81.5 | 84.4 | 68.2 |
| joey_zs_margin | 55.0 | 55.0 | 79.0 | 74.4 | 65.8 |
| elephant_yesft_yes | 79.0 | 98.0 | 80.5 | 87.5 | 86.2 |
| elephant_yesft_margin | 75.0 | 97.0 | 82.5 | 90.6 | 86.3 |
| elephant_outcomeft_yes | 59.5 | 98.0 | 80.0 | 88.1 | 81.4 |
| elephant_outcomeft_margin | 56.5 | 98.0 | 81.5 | 88.1 | 81.0 |
| joey_yesft_yes | 84.0 | 81.0 | 84.0 | 87.5 | 84.1 |
| joey_yesft_margin | 61.0 | 54.5 | 78.0 | 86.9 | 70.1 |
| joey_outcomeft_yes | 84.0 | 69.5 | 85.0 | 88.1 | 81.7 |
| joey_outcomeft_margin | 61.5 | 58.0 | 87.0 | 87.5 | 73.5 |
| qwen_zs_yes | 55.5 | 55.0 | 82.0 | 75.0 | 66.9 |
| qwen_zs_margin | 76.0 | 55.5 | 80.0 | 74.4 | 71.5 |
| roboreward_progress | 55.0 | 55.0 | 55.0 | 68.8 | 58.4 |
| qwen9b_rm | 91.0 | 98.0 | 82.0 | 87.5 | 89.6 |

## PPO: simulator-checked success at the end of training (one seed, 500 evaluation episodes)

| Reward | PickCube | PlaceSphere | TwoRobotStackCube | RollBall | Mean gain |
|---|---|---|---|---|---|
| start policy | 58.2 | 8.2 | 56.4 | 0.6 | |
| ground truth (simulator, 0/1) | 93.8 | 99.6 | 70.8 |  | +47.1 |
| ManiSkill dense shaped reward | 19.6 | 0.0 | 82.4 |  | -6.9 |
| Elephant-1 zero-shot, yes/no | 69.2 |  | 85.2 |  | +19.9 |
| Elephant-1 zero-shot, margin | 50.8 |  | 81.8 |  | +9.0 |
| Joey-1 zero-shot, yes/no | 0.2 | 25.2 | 88.0 |  | -3.1 |
| Joey-1 zero-shot, margin | 60.4 | 0.0 | 83.6 |  | +7.1 |
| Qwen3.5-4B reward model (pooled labels) | 37.6 | 46.4 | 80.2 |  | +13.8 |
| Qwen3.5-9B reward model (pooled labels) | 39.2 | 42.2 |  |  | +7.5 |
| Elephant-1 fine-tuned (pooled), yes/no | 86.6 |  | 71.4 |  | +21.7 |
| Elephant-1 fine-tuned (pooled), margin | 22.6 | 42.6 | 77.4 |  | +6.6 |
| Joey-1 fine-tuned (pooled), yes/no | 55.0 | 39.4 | 77.8 |  | +16.5 |
| Joey-1 fine-tuned (pooled), margin | 89.8 | 5.4 | 53.8 |  | +8.7 |
| Qwen3.5-4B zero-shot (general VLM), yes/no | 89.6 | 48.4 | 74.0 |  | +29.7 |
| Qwen3.5-4B zero-shot (general VLM), margin | 85.2 | 0.0 | 76.8 |  | +13.1 |
| RoboReward-8B zero-shot, progress score | 51.6 | 0.0 | 40.8 |  | -10.1 |
