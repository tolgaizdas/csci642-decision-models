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
  - The fine-tuned judges and the Qwen reward models gained +28 to +32.
  - Fine-tuning did not improve PPO, even though it improved photo accuracy.
- **On new tasks, the judges are less accurate and the results vary by task.**
  - **PickCube:** several rewards collapsed. The policy drifted into near-misses (cube about 3 cm from the goal) that look like success in the photo, and every judge accepts them. Fine-tuned Elephant-1 (yes/no), fine-tuned Joey-1 (margin) and zero-shot Qwen3.5-4B (yes/no) did not drift there, and came close to the ground truth (87–90% vs 94%).
  - **TwoRobotStackCube:** every judge helped, and the zero-shot judges beat the ground truth.
  - **PlaceSphere:** judges helped somewhat (up to 46%), far below the ground truth (99.6%).
- **Photo accuracy does not predict PPO results.** On PickCube the most accurate judges (the Qwen reward models) were among the worst rewards. What matters is whether training drifts into cases the judge gets wrong.
- **Baselines:**
  - **A general VLM used zero-shot (Qwen3.5-4B) did about as well as zero-shot Elephant-1:** +31.8 vs +33.4 on the training tasks, and it was the best judge on PickCube (89.6%).
  - **A bigger trained reward model (Qwen3.5-9B) was no better than the 4B one,** on photos or in PPO.
  - **RoboReward-8B,** a robot reward model trained on real-robot videos, did not work on these simulated photos (−9.1).
- All PPO results use **one training run per reward and task**, so differences of a few points are noise. Only large effects (collapses, clear gaps) should be read as real.

**2. Self-improvement**

- Retraining the robot on the 3 practice attempts per task that zero-shot Elephant-1 scores highest raised success from 45.2% to 53.8%.
- Keeping 3 random attempts gave 37.2%, and keeping all attempts gave 35.7%.
- A perfect judge would reach 61.3%. Elephant-1 closes about 75% of the gap between keeping everything and a perfect judge.
- **Baseline:** Qwen3.5-9B, the model Elephant-1 is built on, used zero-shot as the judge, did as well: 55.1% with its top 3 (a tie with Elephant-1's 53.8%).
- **Caveat:** retraining gives different results on AMD and Intel nodes, and the rules were retrained on a mix of both. Comparisons across the two can be off by several points; see section 2.

**3. The decision model as the action policy**

- Fine-tuned Elephant-1 completes 69–71% of episodes, against 52% (static world) and 10% (dynamic world) for a reasoning Qwen3.5-4B.
- A fine-tuned Qwen3.5-9B trained the same way does just as well. The gain comes from fine-tuning on the task data, not from the decision-model design.
- **Caveat:** these results predate a camera fix: in "place" decisions the arm blocked the view of the held object. A rerun is pending.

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

**Baselines** (other ways to get a reward from the same photo):

| Baseline | What |
|---|---|
| Qwen3.5-9B reward model | The same as the Qwen3.5-4B reward model, with Qwen3.5-9B (the model Elephant-1 is built on). Same photos, steps and LoRA settings. |
| Qwen3.5-4B zero-shot | A general vision-language model with no training, asked the same yes/no and "where is it?" questions as the decision models |
| RoboReward-8B | An off-the-shelf robot reward model (built on Qwen3-VL-8B, trained on real-robot videos), with its official 1–5 progress prompt and no training. The reward is its expected score, scaled to 0–1. It gets the same final photo as every other judge, although it was trained on whole videos. |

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
| *Baselines* | | | | | | | |
| Qwen3.5-9B reward model | 96.0 | 99.5 | 97.0 | 97.0 | 96.5 | **97.2** | 99.0 |
| Qwen3.5-4B zero-shot, yes/no | 81.0 | 75.0 | 79.5 | 92.0 | 95.5 | **84.6** | 96.5 |
| Qwen3.5-4B zero-shot, margin | 85.0 | 82.0 | 76.0 | 93.5 | 95.5 | **86.4** | 92.7 |
| RoboReward-8B | 55.0 | 55.0 | 55.0 | 55.0 | 55.0 | **55.0** | 58.8 |

RoboReward-8B scores almost every photo as 1 ("no progress"), so its 55% is what calling everything a failure gets.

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
| *Baselines* | | | | | | |
| Qwen3.5-9B reward model | 40.6 | 15.0 | 73.8 | 95.6 | 44.4 | +30.1 |
| Qwen3.5-4B zero-shot, yes/no | 38.4 | 11.0 | 87.0 | 93.4 | 47.8 | +31.8 |
| Qwen3.5-4B zero-shot, margin | 40.6 | 14.8 | 85.0 | 93.0 | 36.6 | +30.2 |
| RoboReward-8B | 19.2 | 7.6 | 30.2 | 2.6 | 13.6 | −9.1 |

- **Zero-shot Elephant-1, the fine-tuned judges and the ground truth are tied** (+28 to +33 with one seed).
- **Zero-shot Joey-1 is the one weak judge,** matching its weaker photo scores, especially on PokeCube.
- **The baselines:** zero-shot Qwen3.5-4B and the Qwen3.5-9B reward model land in the same tie (+30 to +32). RoboReward-8B's reward is close to 0 for everything, so PPO had nothing to learn from and drifted downward.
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
| *Baselines* | | | | | |
| Qwen3.5-9B reward model | 91.0 | 98.0 | 82.0 | **90.3** | 97.2 |
| Qwen3.5-4B zero-shot, yes/no | 55.5 | 55.0 | 82.0 | **64.2** | 84.6 |
| Qwen3.5-4B zero-shot, margin | 76.0 | 55.5 | 80.0 | **70.5** | 86.4 |
| RoboReward-8B | 55.0 | 55.0 | 55.0 | **55.0** | 55.0 |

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
| *Baselines* | | | |
| Qwen3.5-9B reward model | 39.2 (60.8) | 42.2 (46.2) | 84.2 (84.2) |
| Qwen3.5-4B zero-shot, yes/no | **89.6** (89.6) | 48.4 (48.4) | 74.0 (74.0) |
| Qwen3.5-4B zero-shot, margin | 85.2 (85.2) | 0.0 (8.2) | 76.8 (76.8) |
| RoboReward-8B | 51.6 (65.8) | 0.0 (10.2) | 40.8 (56.4) |

\* These three runs died when the shared storage failed (I/O error) and still need to be rerun.

**PickCube: near-misses that look like success.** Several rewards improved the robot and then collapsed. During training, the judges increasingly called failed episodes successes:

| Reward | Training episodes the judge wrongly called success (last 20 iterations) | Final success |
|---|---|---|
| Joey-1 zero-shot, yes/no | 78% | 0.2% |
| Qwen3.5-4B reward model | 59% | 37.6% |
| Elephant-1 fine-tuned, margin | 57% | 22.6% |
| Elephant-1 fine-tuned, yes/no | 6% | 86.6% |

To see why, each final policy was run again and its episodes were scored by every judge.
- **The accepted failures are near-misses.** The cube is about 2.7–3 cm from the goal, just outside PickCube's 2.5 cm success radius. In the photo it looks like it is at the goal.
- **Every judge accepts them,** fine-tuned Elephant-1 included (0.88–0.96 on those photos).
- **So the rewards that held up were not harder to fool.** Fine-tuned Elephant-1 (yes/no), fine-tuned Joey-1 (margin) and zero-shot Qwen3.5-4B are the runs that did not drift into this zone. With one run per reward, which runs drift there may be partly chance.

**The other two tasks:**
- **PlaceSphere:** only the ground truth solved it. The best judges reached 39–48%.
- **TwoRobotStackCube:** most rewards gained 15–30 points. The zero-shot decision models (82–88%) and the Qwen3.5-9B reward model (84.2%) beat the ground truth (70.8%). The reason is unclear: every judge gives near-misses some credit, not only these, so partial credit alone does not explain it.

---

## 2. Self-improvement: the judge picks which practice attempts to learn from

From the LIBERO filtered-copying experiment (this folder's top level; see [README.md](README.md)).

**Setup:**
- **Robot:** a small network (3 layers of 512) that reads 32 numbers (hand, object and basket positions) and learns by copying examples.
- **Tasks:** 10 LIBERO-Object tasks, each "pick up the X and put it in the basket".
- **Steps:**
  1. **Start:** train on 5 human demos per task, giving 45.2% success.
  2. **Practice:** 30 attempts per task (300 total) with added noise. 15.3% of them succeed.
  3. **Judge:** zero-shot Elephant-1 looks at the final photo of each attempt and scores "Which item is inside the basket?". It never sees the real outcome. **Baseline:** Qwen3.5-9B, the model Elephant-1 is built on, scores the same photos zero-shot with the same questions.
  4. **Select:** a rule picks which attempts to keep.
  5. **Retrain:** retrain from scratch on the 5 demos plus the kept attempts.
  6. **Test:** 500 episodes on LIBERO's official start layouts.
- 3 training seeds per rule.

| Rule (what is kept, per task) | Success (mean ± sd) | Attempts kept | ... of which real failures | Retrained on |
|---|---|---|---|---|
| *start policy (demos only)* | 45.2% | — | — | |
| up to 3 real successes (perfect judge) | 61.3% ± 3.9 | 28 | 0 | AMD |
| every real success (perfect judge) | 59.7% ± 2.4 | 46 | 0 | AMD |
| **Elephant-1's top 3** | **53.8% ± 2.4** | 30 | 10 | AMD |
| Elephant-1's top 1 | 52.7% ± 1.6 | 10 | 3 | AMD |
| Elephant-1's top 5 | 47.7% ± 1.0 | 50 | 21 | Intel |
| every attempt Elephant-1 scores ≥ 0.5 | 42.0% ± 1.3 | 22 | 6 | Intel |
| *Baseline: Qwen3.5-9B's top 3* | 55.1% ± 5.3 | 30 | 10 | AMD |
| *Baseline: Qwen3.5-9B's top 1* | 51.0% ± 5.9 | 10 | 3 | Intel |
| *Baseline: Qwen3.5-9B's top 5* | 47.3% ± 2.5 | 50 | 21 | AMD |
| *Baseline: every attempt Qwen3.5-9B scores ≥ 0.5* | 50.2% ± 5.7 | 19 | 6 | AMD |
| 1 random attempt | 41.7% ± 10.2 | 10 | 8 | Intel |
| 3 random attempts | 37.2% ± 6.7 | 30 | 25 | Intel |
| 5 random attempts | 36.1% ± 9.6 | 50 | 43 | AMD |
| every attempt (no judge) | 35.7% ± 3.7 | 300 | 254 | AMD |

**Retrained on:** retraining the same policy on the same data and seed gives different weights on AMD EPYC and Intel Xeon nodes. In the one case with identical inputs, the result differed by 7 points. Compare rules within the same CPU type; across types, differences of several points may be the CPU.

**Paired comparisons** (same practice attempts and training seed, 95% intervals):
- **Same CPU type (clean):**
  - **Elephant-1's top 3 vs Qwen3.5-9B's top 3:** −1.3 points (−14.2 to +11.7). A tie.
  - **Elephant-1's top 1 and top 3 vs every attempt:** +17.1 (+3.8 to +30.3) and +18.1 (+10.9 to +25.3). Clearly better.
  - **Perfect judge vs Elephant-1, top 3:** +7.5 (+3.7 to +11.2). There is still room for a better judge.
- **Different CPU types (read with care):**
  - **Elephant-1's top 3 vs 3 random:** +16.6 (+5.0 to +28.2).
  - **Qwen3.5-9B's top 3 vs 3 random:** +17.9 (+4.9 to +30.8).
  - These gaps are much larger than the 7-point CPU effect, so the judges very likely help, but the exact size is uncertain.

**Takeaways:**
- **A general VLM picks attempts as well as the decision model.** Qwen3.5-9B used the same way tied Elephant-1, and ranked successes above failures just as well (ranking quality, AUC, 0.91 vs 0.90). As in the planner experiment, the decision-model design adds nothing over its base model here.
- **Picking a few top-scored attempts works; a fixed cutoff is less reliable.** Elephant-1's cutoff (≥ 0.5) kept 22 attempts and fell below the start policy (42.0%). Qwen3.5-9B's cutoff did better (50.2%), but the two were retrained on different CPU types.
- **Why ranking works:** the judge rarely calls a failure a success. Only about 2% of failed attempts scored ≥ 0.5. So its top-ranked attempts are mostly real successes, even though it misses most successes (65–78% false negatives).
- **What it measures:** ranking quality (AUC) was 0.90 with the "which item is in the basket" question, but only 0.59 with a plain yes/no question, so how the question is asked matters.
- **Caveat:** there was only one set of practice attempts, so the ± covers training-seed noise only.

---

## 3. The decision model as the action policy

From the planner experiment ([`1_planner/`](../1_planner/README.md)).

**These results predate a fix.** In "place" decisions the robot arm blocked the camera's view, so the held object was not visible in the image. The fix is in `1_planner/src`, but the data, fine-tunes and evaluation have not been rerun yet, so the numbers below may change.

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
- **RoboReward-8B was trained on whole real-robot videos** but gets the same single final photo as the other judges here. Showing it a start-to-end clip instead did not help (it still scored clear successes as 1), so the likely cause is that it does not transfer to simulated scenes. A full-episode video was not tested.
- **Short PPO training** (200 iterations). Some curves were still rising.
- **Missing results:**
  - three PlaceSphere runs crashed on a storage failure;
  - PushT and RollBall had unusable start policies.

**2. Self-improvement**
- **Retraining depends on the CPU type** (AMD vs Intel), and the rules were retrained on a mix of both (table in section 2). Details: `results/p1/timing.md`.
- One set of practice attempts, so the spread is training-seed noise only.
- Practice success was 15.3%, below the ~25% the design expected.

**3. The decision model as the action policy**
- **The results predate the camera fix** for "place" decisions; a rerun is pending.
- 48 episodes per world, so 95% intervals are about ±13 points.

## Where the data is

| What | Path (relative to `experiments/`) |
|---|---|
| Training-task report | `2_judge_selftrain/results/maniskill_univ/summary.md`, `heldout_<task>.json` |
| New-task report | `2_judge_selftrain/results/maniskill_univ/new/summary.md`, `heldout_<task>.json` |
| PPO runs (learning curves, judge errors during training) | `work/maniskill_univ/<task>/runs/<reward>/s0/log.json` |
| Self-improvement results | `2_judge_selftrain/results/summary.md`, `results/p1/judge_metrics.json`, `results/p1/judge_qwen9b_metrics.json`, `results/p1/timing.md` |
| Planner results | `1_planner/results/summary.md` |
| Code | `2_judge_selftrain/ppo/univ/run_univ.sh`, `univ_config.sh`; `2_judge_selftrain/ppo/maniskill/ms_ppo.py` |
