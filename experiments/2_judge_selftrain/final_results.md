# Judge-reward PPO: final results

**Question:** can a vision-language judge replace the simulator's success check as the reward for reinforcement learning? The judge looks at a photo of the end of each episode and says whether the task succeeded. The robot policy is trained with PPO on that reward. The judge never sees the simulator's success label.

Every number below is **success measured by the simulator**, in percent. The judge only supplies the training reward.

## Summary

1. **On the 6 tasks the judges were trained on, a judge reward is about as good as the true reward.**
   - Zero-shot Elephant-1 with the yes/no reward averaged +27.9 points, and the true 0/1 reward averaged +27.7.
   - Fine-tuned Joey-1, the Qwen reward model and fine-tuned Elephant-1 followed at +24 to +27.
   - All judges beat ManiSkill's hand-written shaped reward (+15.9), except zero-shot Joey-1 (+15.6 to +17.7), which roughly tied with it.
2. **Fine-tuning made the judges much more accurate on photos but did not make them better rewards.** On held-out photos, accuracy went from 77–83% to 96–97%, but PPO did not improve. Zero-shot Elephant-1 gives partial credit to near-misses, and that seems to help PPO about as much as being right more often.
3. **On new tasks, all judges were much less accurate, and several were exploited by the policy (reward hacking).**
   - Fine-tuned judges fell from about 96% accuracy to 57–98% depending on the task.
   - On PickCube, PPO found poses the judge calls "success" but the simulator does not. Success fell from 58% to 0.2% (zero-shot Joey-1 yes/no), 22.6% (fine-tuned Elephant-1 margin) and 37.6% (Qwen reward model). Late in training, 57–78% of the training episodes were judge false positives.
   - **Held-out photo accuracy does not predict PPO results.** On PickCube the Qwen reward model was the most accurate judge (89.5%) and one of the worst rewards.
4. **The most reliable rewards on new tasks** were fine-tuned Elephant-1 yes/no and fine-tuned Joey-1 margin on PickCube. On TwoRobotStackCube it was the zero-shot judges, which beat the true reward there.
   - No judge is safe on every task.
   - Every judge reward was below the true reward on at least one new task, often by 50 or more points.
5. **Earlier single-task experiments agree.**
   - On StackCube (3 seeds), the judge rewards were within noise of the true reward.
   - On LIBERO, zero-shot Elephant-1 failed (−2 and −15 points against +34.5 for the true reward), because the camera hides the objects in the basket.
   - On SkillTable-3D, fine-tuned judges gained about 16 points from a 72.5% start, and zero-shot Joey-1 did not help.

All ManiSkill multi-task results (sections 1–2) use **one PPO seed**. Differences of a few points are within noise. Only the large effects (reward hacking, collapses) should be read as real.

## Rewards compared

| Name | What the PPO reward is |
|---|---|
| ground truth | The simulator's 0/1 success check: the reference |
| dense | ManiSkill's hand-written shaped reward (distances, grasp, etc.) |
| Elephant-1 / Joey-1, **yes/no** | The judge's P("yes") to the task's success question for the final photo |
| Elephant-1 / Joey-1, **margin** | For "where is the object?" with several answers: P(correct answer) minus the largest other answer's probability, in [−1, 1] |
| **zero-shot** | The released judge, with no training on these tasks |
| **fine-tuned** | LoRA fine-tune (r 32, α 64, 300 steps × 16 rows) on 3,000 labelled photos pooled from the 6 training tasks (500 per task, about 45% successes). The yes/no rewards use a model fine-tuned on the yes/no question; the margin rewards use one fine-tuned on the outcome question. |
| Qwen reward model | Qwen3.5-4B trained as a success classifier on the same 3,000 photos |
| state MLP | A small network on the simulator's internal state (object poses, not a photo) plus a task one-hot, trained on the same labels. A privileged baseline that cannot be used on new tasks. |

## PPO setup (sections 1–2)

- ManiSkill3 3.0.1 on the GPU simulator.
- The policy observes the simulator state. The judge sees one 448×448 photo taken after the episode ends: the gripper releases and the arm lifts and waits (task-specific).
- PPO: 200 iterations × 256 episodes, one seed (0), lr 3e-5, target KL 0.05, policy std 0.05.
- Every 20 iterations: 500 evaluation episodes scored by the simulator.
- **Start policy:** ManiSkill's released PPO checkpoint when it succeeds at least 10% of the time. Otherwise a policy pretrained on the dense reward, or trained from scratch with ManiSkill's own PPO.

---

## 1. The 6 training tasks

The judges and reward models were fine-tuned on photos from these tasks. The PPO runs use new episodes.

### Start policies

| Task | Start policy | Start success |
|---|---|---|
| PushCube | released checkpoint | 33.6 |
| PullCube | dense-reward pretraining, iteration 300 | 10.2 |
| PokeCube | dense-reward pretraining, iteration 300 | 19.2 |
| LiftPegUpright | released checkpoint | 42.4 |
| PushT | dense-reward pretraining, iteration 40 | 0.4 (**unusable**: nothing to learn from) |
| StackCube | released checkpoint | 15.0 |

### Final success after PPO

| Reward | PushCube | PullCube | PokeCube | LiftPegUpright | PushT | StackCube | **Mean gain** | Held-out photo accuracy |
|---|---|---|---|---|---|---|---|---|
| start policy | 33.6 | 10.2 | 19.2 | 42.4 | 0.4 | 15.0 | | |
| ground truth | 40.8 | 14.2 | 80.8 | 95.6 | 0.0 | 53.4 | **+27.7** | (100) |
| dense | 46.2 | 15.6 | 17.8 | 82.4 | 0.0 | 52.2 | +15.9 | |
| Elephant-1 zero-shot, yes/no | 41.8 | 11.8 | 88.4 | 92.4 | 0.0 | 51.6 | **+27.9** | 78.8 |
| Elephant-1 zero-shot, margin | 49.2 | 12.8 | 75.8 | 95.0 | 0.0 | 46.8 | +26.8 | 83.2 |
| Joey-1 zero-shot, yes/no | 44.0 | 14.2 | 33.8 | 95.6 | 0.0 | 37.4 | +17.7 | 81.9 |
| Joey-1 zero-shot, margin | 38.8 | 12.8 | 12.8 | 97.2 | 0.0 | 51.0 | +15.6 | 77.4 |
| Qwen3.5-4B reward model | 43.4 | 16.6 | 72.6 | 91.4 | 0.0 | 42.0 | +24.5 | 96.7 |
| state MLP (privileged) | 41.6 | 11.4 | 59.2 | 94.0 | 0.0 | 49.2 | +22.8 | 89.7 |
| Elephant-1 fine-tuned, yes/no | 40.8 | 10.2 | 70.8 | 95.0 | 2.0 | 44.0 | +24.0 | 97.2 |
| Elephant-1 fine-tuned, margin | 45.4 | 12.2 | 80.6 | 94.2 | 0.0 | 39.0 | +25.4 | 96.7 |
| Joey-1 fine-tuned, yes/no | 43.2 | 18.2 | 81.2 | 96.2 | 1.2 | 37.8 | +26.5 | 96.6 |
| Joey-1 fine-tuned, margin | 40.8 | 15.0 | 82.2 | 92.8 | 0.0 | 49.8 | +27.0 | 96.3 |

- **Mean gain** is the change from the start policy, averaged over all 6 tasks, PushT included.
- **Held-out photo accuracy** is measured on 200 balanced, unseen photos per task and averaged over the 6 tasks. A judge is counted as saying "success" when P(yes) ≥ 0.5 or the margin is > 0.

Most of the spread comes from PokeCube and StackCube. On PushCube, PullCube and LiftPegUpright every reward ends within a few points of the others.

---

## 2. New tasks: judges used as-is, with no retraining

None of these tasks were in any judge's or reward model's training data. The state MLP is left out because it only accepts the 6 training tasks' states.

### Start policies

| Task | Start policy | Start success | Notes |
|---|---|---|---|
| PickCube | released checkpoint | 58.2 | Ending is "hold still" (holding the cube at the goal is the success) |
| PlaceSphere | ManiSkill's own PPO trained from scratch, checkpoint 26 | 8.2 | Deliberately below the 10% bar: the next saved checkpoint was already 90%. A second run from 89.8% is below. |
| TwoRobotStackCube | released checkpoint | 56.4 | Two arms in the photo, which no judge had seen |
| RollBall | dense-reward pretraining | 0.6 | **Unusable**: almost no successes, and the arm blocks the camera's view of the target. No PPO runs. |

**PlaceSphere labels:** ManiSkill's own success check requires the ball to be motionless. Physics jitter made it fail balls resting in the bin (101 of the first 110 "failures"). Here success is "ball in the bin and not grasped".

### Judge accuracy on held-out photos from the new tasks

Each task has 200 balanced photos. The judges are the ones used as rewards.

| Judge | PickCube | PlaceSphere | TwoRobotStackCube | RollBall | On the 6 training tasks |
|---|---|---|---|---|---|
| Qwen3.5-4B reward model | 89.5 | 98.0 | 80.0 | 87.5 | 96.7 |
| Elephant-1 zero-shot, yes/no | 64.0 | 58.0 | 83.5 | 78.8 | 78.8 |
| Elephant-1 zero-shot, margin | 53.5 | 58.5 | 80.5 | 50.6 | 83.2 |
| Joey-1 zero-shot, yes/no | 52.5 | 54.5 | 81.5 | 84.4 | 81.9 |
| Joey-1 zero-shot, margin | 55.0 | 55.0 | 79.0 | 74.4 | 77.4 |
| Elephant-1 fine-tuned, yes/no | 79.0 | 98.0 | 80.5 | 87.5 | 97.2 |
| Elephant-1 fine-tuned, margin | 56.5 | 98.0 | 81.5 | 88.1 | 96.7 |
| Joey-1 fine-tuned, yes/no | 84.0 | 81.0 | 84.0 | 87.5 | 96.6 |
| Joey-1 fine-tuned, margin | 61.5 | 58.0 | 87.0 | 87.5 | 96.3 |

The fine-tuned judges drop from about 96% to 57–98%, depending on the task. Zero-shot judges are near chance (50%) on PickCube and PlaceSphere.

### Final success after PPO (best evaluation during training in brackets)

| Reward | PickCube | PlaceSphere | TwoRobotStackCube | Mean gain, PickCube + TwoRobot |
|---|---|---|---|---|
| start policy | 58.2 | 8.2 | 56.4 | |
| ground truth | 93.8 (93.8) | 99.6 (100) | 70.8 (72.0) | +25.0 |
| dense | 19.6 (78.6) | 0.0 (8.2) | 82.4 (83.0) | −6.3 |
| Elephant-1 zero-shot, yes/no | 69.2 (71.4) | not run* | 85.2 (85.2) | +19.9 |
| Elephant-1 zero-shot, margin | 50.8 (58.2) | not run* | 81.8 (81.8) | +9.0 |
| Joey-1 zero-shot, yes/no | **0.2** (64.8) | 25.2 (33.4) | **88.0** (88.0) | −13.2 |
| Joey-1 zero-shot, margin | 60.4 (62.8) | 0.0 (8.2) | 83.6 (83.6) | +14.7 |
| Qwen3.5-4B reward model | 37.6 (70.6) | 46.4 (46.6) | 80.2 (80.2) | +1.6 |
| Elephant-1 fine-tuned, yes/no | 86.6 (87.4) | not run* | 71.4 (71.4) | **+21.7** |
| Elephant-1 fine-tuned, margin | 22.6 (67.4) | 42.6 (44.6) | 77.4 (78.8) | −7.3 |
| Joey-1 fine-tuned, yes/no | 55.0 (71.6) | 39.4 (42.4) | 77.8 (77.8) | +9.1 |
| Joey-1 fine-tuned, margin | **89.8** (89.8) | 5.4 (24.4) | 53.8 (56.4) | +14.5 |

\* These three PlaceSphere runs crashed early (iteration 0–20) on 2026-12-01 at 03:14. The shared /project2 filesystem returned `OSError: [Errno 5] Input/output error` while they saved photos. This was a storage fault, not a code bug. They can be resubmitted as they are.

The mean gain uses only PickCube and TwoRobotStackCube, because every reward has results on both.

**What happened on each task:**

- **PickCube: reward hacking.** Several runs peaked around 65–79% and then fell. Below are the training episodes in the last 20 iterations that the judge called success but the simulator did not, as a share of all episodes:

  | Reward | Judge false positives | Final success |
  |---|---|---|
  | Joey-1 zero-shot, yes/no | 78% | 0.2% |
  | Qwen reward model | 59% | 37.6% |
  | Elephant-1 fine-tuned, margin | 57% | 22.6% |
  | Elephant-1 fine-tuned, yes/no (the run that worked) | 6% | 86.6% |

  The dense reward also collapsed after a 78.6% peak.
- **PlaceSphere, from 8.2%:**
  - Only the true reward solved it (99.6%).
  - The best judge rewards reached 39–46%: Qwen reward model, fine-tuned Elephant-1 margin, fine-tuned Joey-1 yes/no.
  - Zero-shot Joey-1 margin and the dense reward drove success to 0.
- **TwoRobotStackCube:**
  - Most rewards gained 20–30 points.
  - The zero-shot judges (82–88%) beat the true 0/1 reward (70.8%), probably because they give partial credit to near-stacks, which the sparse true reward does not.
  - Fine-tuned Joey-1 margin was the only reward that did not improve.

### PlaceSphere from a strong start (89.8%, from-scratch checkpoint 176)

This was the first PlaceSphere run. It was replaced because 89.8% left almost no room to improve. It is kept for the record:

| Reward | Final success |
|---|---|
| ground truth | 92.8 |
| dense | 98.4 |
| Elephant-1 zero-shot, yes/no / margin | 67.6 / **1.4** |
| Joey-1 zero-shot, yes/no / margin | 69.8 / **0.6** |
| Qwen reward model | 97.8 |
| Elephant-1 fine-tuned, yes/no / margin | 99.2 / 98.2 |
| Joey-1 fine-tuned, yes/no / margin | 91.2 / 97.2 |

The fine-tuned judges and the Qwen reward model (97–98% accurate on PlaceSphere photos) kept or improved a strong policy. The zero-shot margin rewards destroyed it.

---

## 3. Earlier single-task experiments (3 PPO seeds each, mean ± sd)

### ManiSkill StackCube (start 15.0%; zero-shot Elephant-1; reward model is Qwen3.5-4B on 1,500 StackCube photos)

| Reward | 100 iterations | 400 iterations |
|---|---|---|
| ground truth | 34.6 ± 0.6 | 64.1 ± 3.8 |
| dense | 33.3 ± 3.7 | 63.7 ± 6.3 |
| Elephant-1 zero-shot, yes/no | 31.4 ± 6.4 | 61.4 ± 5.9 |
| Elephant-1 zero-shot, margin | 31.9 ± 5.1 | 66.5 ± 6.4 |
| Qwen reward model, 1,500 labels | 35.9 ± 3.4 | **71.7 ± 5.4** |
| Qwen reward model, 50 labels | 27.6 ± 13.2 | 55.5 ± 12.9 |

All rewards are within noise of each other, except the 50-label reward model, which is worse and much more variable.

### LIBERO-Object (start 45.2%; zero-shot Elephant-1)

| Reward | Final success | Gain |
|---|---|---|
| ground truth | 79.7 ± 2.5 | +34.5 |
| Elephant-1 zero-shot, yes/no | 42.9 ± 6.1 | −2.3 |
| Elephant-1 zero-shot, margin | 29.9 ± 3.1 | −15.3 |

The LIBERO camera is low, so short objects inside the wicker basket are hidden. Elephant-1 misses them (0% recall for cans and boxes), so the judge reward cannot teach the task.

### SkillTable-3D (start 72.5%; 73.0% for the Mammoth run)

| Reward | Final success | Gain |
|---|---|---|
| Elephant-1 fine-tuned (outcome), margin | 89.2 ± 0.8 | +16.7 |
| Qwen3.5-2B reward model | 88.5 ± 1.0 | +16.0 |
| Joey-1 fine-tuned | 88.3 ± 0.6 | +15.8 |
| Mammoth-1 zero-shot, margin | 85.8 ± 2.9 | +12.8 |
| Elephant-1 zero-shot, margin | 80.8 ± 2.9 | +8.3 |
| Joey-1 zero-shot | 70.3 ± 7.3 | −2.2 |

Fine-tuning helps here: fine-tuned Elephant-1 gained twice as much as zero-shot Elephant-1, and fine-tuned Joey-1 went from −2 to +16.

The original SkillTable-3D comparison (zero-shot Elephant-1 P(yes) against the ground-truth reward, `ppo/skilltable3d/`) has **no saved report**. Neither `results/ppo/` nor `work/selftrain_ppo/` exists, so it is not included.

---

## 4. Speed: decision-model judges vs the Qwen reward model

Taken from the PPO run logs (`log.json`, the training clock for each iteration). Every run used one RTX A6000 and a 256-episode batch.
- **Per iteration:** median time per iteration, which skips the iterations that include the 500-episode evaluation. Then the median over the tasks, with the range across tasks in brackets.
- **Extra time per photo:** the time per iteration above the ground-truth run, divided by 256 photos. This includes rendering the 448×448 photo and saving it, which the ground-truth, dense and MLP runs skip, plus scoring it.
- **Totals:** a full 200-iteration run includes the 11 evaluations. SLURM wall time adds about 1 minute of model loading on top of these numbers.

The table uses all 102 PPO runs that reached iteration 200, across the 9 tasks.

| Reward | Runs | Seconds per iteration | Extra time per photo | Full run (200 it) | vs ground truth | vs Qwen RM |
|---|---|---|---|---|---|---|
| ground truth | 9 | 3.7 (3.1–6.9) | — | 0.21 h | 1× | |
| dense | 9 | 3.7 (3.1–7.4) | — | 0.21 h | 1× | |
| state MLP | 6 | 3.9 (3.2–6.8) | ~1 ms | 0.23 h | 1.1× | |
| **Qwen3.5-4B reward model** (VLM classifier) | 9 | **19.5** (17.9–24.0) | **62 ms** | **1.13 h** | 5.3× | 1× |
| Joey-1 zero-shot, yes/no | 9 | 41.0 (36.9–46.2) | 146 ms | 2.29 h | 11× | 2.1× |
| Joey-1 zero-shot, margin | 9 | 41.8 (39.2–43.6) | 149 ms | 2.43 h | 11× | 2.1× |
| Joey-1 fine-tuned, yes/no | 9 | 41.2 (37.8–49.7) | 147 ms | 2.34 h | 11× | 2.1× |
| Joey-1 fine-tuned, margin | 9 | 42.2 (37.4–45.3) | 151 ms | 2.36 h | 11× | 2.2× |
| Elephant-1 zero-shot, yes/no | 8 | 46.8 (45.2–53.5) | 169 ms | 2.64 h | 13× | 2.4× |
| Elephant-1 zero-shot, margin | 8 | 46.5 (44.3–53.5) | 167 ms | 2.60 h | 13× | 2.4× |
| Elephant-1 fine-tuned, yes/no | 8 | 62.7 (60.1–67.8) | 231 ms | 3.50 h | 17× | 3.2× |
| Elephant-1 fine-tuned, margin | 9 | 62.2 (60.5–67.8) | 229 ms | 3.51 h | 17× | 3.2× |

- **The Qwen reward model is about 2–3× faster than the decision models.** The Qwen reward model's 62 ms per photo is an upper bound on rendering plus saving, so the scoring step alone is an even bigger share of the decision models' time.
- **The gap comes from how we serve the models, not from the models themselves.** This matters before reading it as a property of the models. The code is in `ppo/maniskill/ms_judge_server.py`.
  - **Batching.** The Qwen reward model scores 16 photos per forward pass, so it makes 16 calls per iteration. The decision-model server calls `eng.decide` once per photo, which is 256 calls with batch size 1.
  - **Number of questions.** The decision models answer both the yes/no question and the 3–4-option outcome question for every photo, even though each PPO run uses only one of the two. The Qwen reward model sees one question and outputs one number.
  - **Size is not the cause.** Joey-1 (5.1 GB of weights) is smaller than Qwen3.5-4B, yet it is still 2× slower. Elephant-1 is larger (18 GB).

  Batching the decision-model calls and asking only the question the reward uses should close most of this gap. Not tested.
- **Fine-tuned Elephant-1 is about 35% slower than zero-shot Elephant-1.** The fine-tuned checkpoints are served through the configured OneJev engine (`--judge_configured`), while zero-shot Elephant-1 uses the default one. Joey-1 uses the configured engine in both cases, and its zero-shot and fine-tuned speeds are equal.
- **The answer format makes no difference.** Yes/no and margin rewards run at the same speed, because both come from one scoring pass over the same photo.
- **TwoRobotStackCube and StackCube are the slowest tasks** for every reward, including ground truth. Their simulation is slower, which is not a judge cost.
- **The failed PlaceSphere run was much slower.** The fine-tuned Elephant-1 yes/no PlaceSphere run that hit the storage I/O error had slowed to about 420 s per iteration before it crashed. It is not included above.

---

## Caveats

- **One seed** for sections 1–2. Run-to-run spread on StackCube with 3 seeds was about 4–6 points sd.
- **Short training:** 200 iterations. Some curves (TwoRobotStackCube, PlaceSphere ground truth) were still rising.
- **Missing runs:**
  - 3 PlaceSphere runs failed on filesystem I/O errors (marked *above).
  - PushT and RollBall have unusable start policies, so they add nothing to the comparison.
- **Final success can hide collapses:** the best-during-training numbers are given in brackets. On PickCube, many rewards would have looked fine if training had stopped at iteration 100.
- **Not a test on unseen tasks for the judges' training:** sections 1–3 test the judges on new *episodes* of tasks they were trained on. Only section 2 tests tasks the judges were never trained on.

## Where the data is

| What | Path (relative to `experiments/`) |
|---|---|
| 6-task report | `2_judge_selftrain/results/maniskill_univ/summary.md`, `summary.json`, `heldout_<task>.json` |
| New-task report | `2_judge_selftrain/results/maniskill_univ/new/summary.md`, `summary.json`, `heldout_<task>.json` |
| PlaceSphere from 89.8% | `2_judge_selftrain/results/maniskill_univ/new/summary_placesphere_start90.md` |
| Single-task reports | `2_judge_selftrain/results/ppo_maniskill/`, `ppo_maniskill_long/`, `ppo_libero/`, `ppo_small/`, `ppo_mammoth/`, `ppo_elephant_cor/` |
| Raw runs (learning curves, judge accuracy during training, checkpoints) | `work/maniskill_univ/<task>/runs/<reward>/s0/log.json` |
| Code | `2_judge_selftrain/ppo/univ/` (driver `run_univ.sh`, settings `univ_config.sh`), `2_judge_selftrain/ppo/maniskill/ms_ppo.py` |
