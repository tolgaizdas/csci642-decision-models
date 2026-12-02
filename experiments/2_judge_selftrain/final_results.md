# Decision models for robot learning: final results

Three sets of results:

1. **Judge results.** Can a decision model, looking at a photo of the end of an episode, replace the simulator's success check as the reward for training a robot with PPO? Do judges fine-tuned on some ManiSkill3 tasks still work on tasks they never saw?
2. **Self-improvement.** Can the judge pick which of the robot's own practice attempts it should learn from (LIBERO)?
3. **The decision model as the action policy.** Can a decision model choose the robot's next step itself?

## Summary

**1. Judge results**

- **Fine-tuning makes the judges more accurate on photos:** from 75–92% to about 97% on the training tasks.
- **On the training tasks, a judge reward is as good as the simulator's own reward.**
  - Zero-shot Elephant-1 (yes/no) gained +33.4 points, against +33.2 for the ground truth.
  - The fine-tuned judges and the Qwen reward model gained +28 to +32.
  - Fine-tuning did not improve PPO, even though it improved photo accuracy.
- **On new tasks, the judges are less accurate and the results vary by task.**
  - **PickCube:** some judges were fooled by the robot (reward hacking), and success fell. Fine-tuned Elephant-1 (yes/no) and fine-tuned Joey-1 (margin) were not fooled, and came close to the ground truth (87–90% vs 94%).
  - **TwoRobotStackCube:** every judge helped, and the zero-shot judges beat the ground truth.
  - **PlaceSphere:** judges helped somewhat (up to 46%), far below the ground truth (99.6%).
- **Photo accuracy does not predict PPO results.** On PickCube the most accurate judge (Qwen) was among the worst rewards. What matters is whether the robot can learn to fool the judge.
- All PPO results use **one training run per reward and task**, so differences of a few points are noise. Only large effects (collapses, clear gaps) should be read as real.

**2. Self-improvement**

- Retraining the robot on the 3 practice attempts per task that zero-shot Elephant-1 scores highest raised success from 45.2% to 53.8%.
- Keeping 3 random attempts gave 37.2%, and keeping all attempts gave 35.7%.
- A perfect judge would reach 61.3%. Elephant-1 closes about 75% of the gap between keeping everything and a perfect judge.

**3. The decision model as the action policy**

- Fine-tuned Elephant-1 completes 69–71% of episodes, against 52% (static world) and 10% (dynamic world) for a reasoning Qwen3.5-4B.
- A fine-tuned Qwen3.5-9B trained the same way does just as well. The gain comes from fine-tuning on the task data, not from the decision-model design.

---

## 1. Judge results

### Setup

**Judges** (each looks at the final photo and gives a score):

| Judge | What |
|---|---|
| Elephant-1 / Joey-1 **zero-shot** | Released decision models, no training |
| Elephant-1 / Joey-1 **fine-tuned** | LoRA (r 32, α 64, 300 steps × 16 examples) on 2,784 labelled photos pooled from the 6 training tasks, about 45% successes |
| Qwen3.5-4B reward model | Qwen3.5-4B plus a success-probability output layer, trained on the same photos |
| state MLP | Small network on the simulator's object positions (not a photo), same labels. A privileged reference. |

**Two ways to ask the judge**, each a separate PPO reward:
- **yes/no:** P("yes") to "Is the blue cube inside the target?".
- **margin:** for "Where is the blue cube?" with fixed options, P(correct option) minus the largest wrong one.

**References:**
- **ground truth:** the simulator's 0/1 success check.
- **dense:** ManiSkill's hand-written shaped reward. Our PPO settings are tuned for improving an existing policy, not for this reward, so it is not a fair test of the dense reward itself.

**PPO:**
- ManiSkill3 GPU simulator; the policy reads the simulator state.
- 200 iterations × 256 episodes, starting from a pretrained policy.
- Success is checked by the simulator on 500 test episodes.

**Tasks:**
- **Training tasks:** PushCube, PullCube, PokeCube, LiftPegUpright, StackCube.
  - PushT was also in the judges' training photos, but its start policy succeeded 0.4% of the time, so no reward could improve it. It is left out of the tables.
- **New tasks:** PickCube, PlaceSphere, TwoRobotStackCube.
  - RollBall was dropped: 0.6% start, and the arm blocks the camera.

### 1.1 Judge accuracy on the training tasks

Accuracy (%) on 200 unseen labelled photos per task. **Ranking (AUC)** is how often a random success photo scores higher than a random failure photo. It is closer to what PPO uses.

| Judge | PushCube | PullCube | PokeCube | LiftPegUpright | StackCube | **Mean accuracy** | Mean ranking (AUC) |
|---|---|---|---|---|---|---|---|
| Elephant-1 zero-shot, yes/no | 91.5 | 88.5 | 89.5 | 91.5 | 96.5 | **91.5** | 97.6 |
| Elephant-1 zero-shot, margin | 88.5 | 82.0 | 86.5 | 94.0 | 96.5 | **89.5** | 94.9 |
| Joey-1 zero-shot, yes/no | 83.5 | 90.0 | 58.5 | 85.0 | 95.0 | **82.4** | 92.0 |
| Joey-1 zero-shot, margin | 69.0 | 63.5 | 55.0 | 91.5 | 95.5 | **74.9** | 90.3 |
| Elephant-1 fine-tuned, yes/no | 95.5 | 100.0 | 97.0 | 94.0 | 96.5 | **96.6** | 99.3 |
| Elephant-1 fine-tuned, margin | 96.0 | 100.0 | 97.5 | 96.0 | 96.5 | **97.2** | 99.3 |
| Joey-1 fine-tuned, yes/no | 97.0 | 98.5 | 95.0 | 95.0 | 96.5 | **96.4** | 99.5 |
| Joey-1 fine-tuned, margin | 97.0 | 99.0 | 95.5 | 96.0 | 96.5 | **96.8** | 99.2 |
| Qwen3.5-4B reward model | 97.0 | 99.5 | 95.0 | 95.5 | 96.0 | **96.6** | 98.9 |
| state MLP (privileged) | 81.0 | 84.0 | 90.5 | 97.0 | 93.5 | **89.2** | 94.3 |

### 1.2 PPO success on the training tasks

Simulator-checked success (%) after PPO. **Mean gain** is the change from the start policy, averaged over the 5 tasks.

| Reward | PushCube | PullCube | PokeCube | LiftPegUpright | StackCube | **Mean gain** |
|---|---|---|---|---|---|---|
| *start policy* | 33.6 | 10.2 | 19.2 | 42.4 | 15.0 | |
| ground truth | 40.8 | 14.2 | 80.8 | 95.6 | 53.4 | **+33.2** |
| dense | 46.2 | 15.6 | 17.8 | 82.4 | 52.2 | +19.1 |
| Elephant-1 zero-shot, yes/no | 41.8 | 11.8 | 88.4 | 92.4 | 51.6 | **+33.4** |
| Elephant-1 zero-shot, margin | 49.2 | 12.8 | 75.8 | 95.0 | 46.8 | +32.2 |
| Joey-1 zero-shot, yes/no | 44.0 | 14.2 | 33.8 | 95.6 | 37.4 | +21.2 |
| Joey-1 zero-shot, margin | 38.8 | 12.8 | 12.8 | 97.2 | 51.0 | +18.8 |
| Elephant-1 fine-tuned, yes/no | 40.8 | 10.2 | 70.8 | 95.0 | 44.0 | +28.4 |
| Elephant-1 fine-tuned, margin | 45.4 | 12.2 | 80.6 | 94.2 | 39.0 | +30.5 |
| Joey-1 fine-tuned, yes/no | 43.2 | 18.2 | 81.2 | 96.2 | 37.8 | +31.6 |
| Joey-1 fine-tuned, margin | 40.8 | 15.0 | 82.2 | 92.8 | 49.8 | +32.4 |
| Qwen3.5-4B reward model | 43.4 | 16.6 | 72.6 | 91.4 | 42.0 | +29.4 |
| state MLP (privileged) | 41.6 | 11.4 | 59.2 | 94.0 | 49.2 | +27.3 |

- **Zero-shot Elephant-1, the fine-tuned judges and the ground truth are tied** (+28 to +33 with one seed).
- **Zero-shot Joey-1 is the one weak judge,** matching its weaker photo scores, especially on PokeCube.
- **Past roughly 95% ranking quality, extra photo accuracy no longer helps PPO.** PPO averages over 256 episodes, so a few mislabels barely change what it learns.

### 1.3 Judge accuracy on the new tasks (no retraining)

| Judge | PickCube | PlaceSphere | TwoRobotStackCube | **Mean** | Mean on training tasks |
|---|---|---|---|---|---|
| Elephant-1 zero-shot, yes/no | 64.0 | 58.0 | 83.5 | **68.5** | 91.5 |
| Elephant-1 zero-shot, margin | 53.5 | 58.5 | 80.5 | **64.2** | 89.5 |
| Joey-1 zero-shot, yes/no | 52.5 | 54.5 | 81.5 | **62.8** | 82.4 |
| Joey-1 zero-shot, margin | 55.0 | 55.0 | 79.0 | **63.0** | 74.9 |
| Elephant-1 fine-tuned, yes/no | 79.0 | 98.0 | 80.5 | **85.8** | 96.6 |
| Elephant-1 fine-tuned, margin | 56.5 | 98.0 | 81.5 | **78.7** | 97.2 |
| Joey-1 fine-tuned, yes/no | 84.0 | 81.0 | 84.0 | **83.0** | 96.4 |
| Joey-1 fine-tuned, margin | 61.5 | 58.0 | 87.0 | **68.8** | 96.8 |
| Qwen3.5-4B reward model | 89.5 | 98.0 | 80.0 | **89.2** | 96.6 |

Every judge is less accurate on new tasks. The zero-shot judges are near coin-flip (50%) on PickCube and PlaceSphere.

### 1.4 PPO success on the new tasks

Final success (%), with the best success during training in brackets. A big gap between the two means training improved and then collapsed.

| Reward | PickCube | PlaceSphere | TwoRobotStackCube |
|---|---|---|---|
| *start policy* | 58.2 | 8.2 | 56.4 |
| ground truth | **93.8** (93.8) | **99.6** (100) | 70.8 (72.0) |
| dense | 19.6 (78.6) | 0.0 (8.2) | 82.4 (83.0) |
| Elephant-1 zero-shot, yes/no | 69.2 (71.4) | crashed* | 85.2 (85.2) |
| Elephant-1 zero-shot, margin | 50.8 (58.2) | crashed* | 81.8 (81.8) |
| Joey-1 zero-shot, yes/no | 0.2 (64.8) | 25.2 (33.4) | **88.0** (88.0) |
| Joey-1 zero-shot, margin | 60.4 (62.8) | 0.0 (8.2) | 83.6 (83.6) |
| Elephant-1 fine-tuned, yes/no | 86.6 (87.4) | crashed* | 71.4 (71.4) |
| Elephant-1 fine-tuned, margin | 22.6 (67.4) | 42.6 (44.6) | 77.4 (78.8) |
| Joey-1 fine-tuned, yes/no | 55.0 (71.6) | 39.4 (42.4) | 77.8 (77.8) |
| Joey-1 fine-tuned, margin | 89.8 (89.8) | 5.4 (24.4) | 53.8 (56.4) |
| Qwen3.5-4B reward model | 37.6 (70.6) | 46.4 (46.6) | 80.2 (80.2) |

\* These three runs died when the shared storage failed (I/O error) and still need to be rerun.

**PickCube: reward hacking.** Several judges let the robot learn poses that look like success in the photo but are not.

| Reward | Training episodes the judge wrongly called success (last 20 iterations) | Final success |
|---|---|---|
| Joey-1 zero-shot, yes/no | 78% | 0.2% |
| Qwen reward model | 59% | 37.6% |
| Elephant-1 fine-tuned, margin | 57% | 22.6% |
| Elephant-1 fine-tuned, yes/no | 6% | 86.6% |

Elephant-1 fine-tuned (yes/no) was not fooled, and it kept improving the robot.

**The other two tasks:**
- **PlaceSphere:** only the ground truth solved it. The best judges reached 39–46%.
- **TwoRobotStackCube:** most rewards gained 20–30 points. The zero-shot judges (82–88%) beat the ground truth (70.8%), probably because they give partial credit to near-stacks.

---

## 2. Self-improvement: the judge picks which practice attempts to learn from

From the LIBERO filtered-copying experiment (this folder's top level; see [README.md](README.md)).

**Setup:**
- **Robot:** a small network (3 layers of 512) that reads 32 numbers (hand, object and basket positions) and learns by copying examples.
- **Tasks:** 10 LIBERO-Object tasks, each "pick up the X and put it in the basket".
- **Steps:**
  1. **Start:** train on 5 human demos per task, giving 45.2% success.
  2. **Practice:** 30 attempts per task (300 total) with added noise. 15.3% of them succeed.
  3. **Judge:** zero-shot Elephant-1 looks at the final photo of each attempt and scores "Which item is inside the basket?". It never sees the real outcome.
  4. **Select:** a rule picks which attempts to keep.
  5. **Retrain:** retrain from scratch on the 5 demos plus the kept attempts.
  6. **Test:** 500 episodes on LIBERO's official start layouts.
- 3 training seeds per rule.

| Rule (what is kept, per task) | Success (mean ± sd) | Attempts kept | ... of which real failures |
|---|---|---|---|
| *start policy (demos only)* | 45.2% | — | — |
| up to 3 real successes (perfect judge) | 61.3% ± 3.9 | 28 | 0 |
| every real success (perfect judge) | 59.7% ± 2.4 | 46 | 0 |
| **judge's top 3** | **53.8% ± 2.4** | 30 | 10 |
| judge's top 1 | 52.7% ± 1.6 | 10 | 3 |
| judge's top 5 | 47.7% ± 1.0 | 50 | 21 |
| every attempt the judge scores ≥ 0.5 | 42.0% ± 1.3 | 22 | 6 |
| 1 random attempt | 41.7% ± 10.2 | 10 | 8 |
| 3 random attempts | 37.2% ± 6.7 | 30 | 25 |
| 5 random attempts | 36.1% ± 9.6 | 50 | 43 |
| every attempt (no judge) | 35.7% ± 3.7 | 300 | 254 |

**Paired comparisons** (same practice attempts and training seed, 95% intervals):
- **judge's top 3 vs 3 random:** +16.6 points (+5.0 to +28.2). The judge clearly helps.
- **judge's top k vs every attempt:** +12 to +18 points for k = 1, 3 and 5, all clearly better.
- **judge's top 1 vs 1 random, and top 5 vs 5 random:** about +11 points, but the intervals include 0 because random selection varies a lot between seeds.
- **perfect judge vs judge, top 3:** +7.5 points (+3.7 to +11.2). There is still room for a better judge.

**Takeaways:**
- **Picking a few top-scored attempts works; thresholding does not.** A fixed cutoff (≥ 0.5) kept only 22 attempts, and fell below the start policy.
- **Why ranking works:** the judge rarely calls a failure a success. Only about 2% of failed attempts scored ≥ 0.5. So its top-ranked attempts are mostly real successes, even though it misses most successes (65–78% false negatives).
- **What it measures:** ranking quality (AUC) was 0.90 with the "which item is in the basket" question, but only 0.59 with a plain yes/no question, so how the question is asked matters.
- **Caveat:** there was only one set of practice attempts, so the ± covers training-seed noise only.

---

## 3. The decision model as the action policy

From the planner experiment ([`1_planner/`](../1_planner/README.md)).

**Setup:**
- A simulated Panda arm sorts objects into trays.
- At each step the policy sees the camera image, the instruction and a short list of options ("pick up object 3", "put it in tray A", "done"), and picks one. Scripted code moves the arm, so this measures decisions, not motor control.
- 48 test episodes per policy in two worlds:
  - **static:** nothing moves while the model decides;
  - **dynamic:** a simulated person moves objects during the episode.
- Success means the policy said "done" and the simulator confirmed the goal.
- Fine-tuned models: LoRA on 1,200 simulated episodes, 3 fine-tuning seeds each.

| Policy | Static world | Dynamic world | Single-decision accuracy |
|---|---|---|---|
| oracle (always correct) | 100% | 100% | — |
| **Elephant-1 fine-tuned** (3 seeds) | **71%** (67–77) | **69%** (62–73) | 83% |
| Qwen3.5-9B fine-tuned, same data (3 seeds) | 75% (75–75) | 71% (65–75) | 83% |
| Elephant-1 zero-shot | 46% | 25% | 67% |
| Qwen3.5-9B zero-shot | 29% | 23% | 61% |
| Qwen3.5-4B with reasoning (thinking mode) | 52% | 10% | 71% |
| random | 4% | 8% | — |

- **Fine-tuning makes Elephant-1 a good planner.**
  - It rises from 46% to 71% (static) and from 25% to 69% (dynamic).
  - It beats the reasoning model clearly in the dynamic world (69% vs 10%), and in the static world on 1 of 3 seeds by the paired test.
- **The decision-model design is not what makes it work.**
  - Fine-tuned Qwen3.5-9B, which is the model Elephant-1 is built on, trained on the same data, ties it in both worlds (no significant difference on any seed).
  - The gain comes from fine-tuning on task data.
- **Zero-shot, Elephant-1 is better than its base model in the static world** (46% vs 29%, paired p = 0.04). In the dynamic world they tie.

---

## Caveats

**1. Judge results**
- **One PPO run per reward and task** (sections 1.2 and 1.4). On StackCube, 3 runs differed by about 4–6 points.
- **Short PPO training** (200 iterations). Some curves were still rising.
- **Missing results:**
  - three PlaceSphere runs crashed on a storage failure;
  - PushT and RollBall had unusable start policies.

**2. Self-improvement**
- One set of practice attempts, so the spread is training-seed noise only.
- Practice success was 15.3%, below the ~25% the design expected.

**3. The decision model as the action policy**
- 48 episodes per world, so 95% intervals are about ±13 points.

## Where the data is

| What | Path (relative to `experiments/`) |
|---|---|
| Training-task report | `2_judge_selftrain/results/maniskill_univ/summary.md`, `heldout_<task>.json` |
| New-task report | `2_judge_selftrain/results/maniskill_univ/new/summary.md`, `heldout_<task>.json` |
| PPO runs (learning curves, judge errors during training) | `work/maniskill_univ/<task>/runs/<reward>/s0/log.json` |
| Self-improvement results | `2_judge_selftrain/results/summary.md`, `results/p1/judge_metrics.json` |
| Planner results | `1_planner/results/summary.md` |
| Code | `2_judge_selftrain/ppo/univ/run_univ.sh`, `univ_config.sh`; `2_judge_selftrain/ppo/maniskill/ms_ppo.py` |
