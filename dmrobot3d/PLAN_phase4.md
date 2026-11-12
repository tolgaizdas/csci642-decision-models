# Phase 4: Contrastive Outcome Reward (COR) + existing datasets

Written 2026-11-11 (19:15 PT) before any phase-4 result. Replaces `PLAN_phase4_draft.md`.

## Idea

Phase 3 used a decision model (DM) as an RL reward by asking a yes/no question about the final camera image
("Is object 3 inside tray A?", reward = P(yes)). Prior VLM-as-reward work (VLM-RM, RL-VLM-F, RoboReward) scores one
outcome at a time; the known failure is false positives that a policy can exploit.

**COR** asks instead where things ended up, as one choice over mutually exclusive outcomes, and rewards the probability
of the commanded one:

- SkillTable-3D: "Where is object 3 now?" over {inside tray A, inside tray B, on top of object 5, on the table}.
- LIBERO-Object: "Which item is inside the basket?" over {each item in the scene, nothing}.
- RoboReward (real robots): "Which of these instructions did the robot carry out?" over the instructions attached to
  the same video by the benchmark's counterfactual relabeling.

Variants: COR (reward = P(commanded)), COR-margin (P(commanded) - max other; accept iff the commanded outcome is the
argmax). The claim to test: a DM's calibrated distribution over alternatives gives a reward that a policy can game
less than an independent yes/no, so it gives fewer false positives at the same recall, less filter contamination and
better downstream policies. Nothing is trained for COR; it is a change of the question.

## Experiments and pre-registered criteria

| # | Setting | Comparison | Pass criterion |
|---|---|---|---|
| E4.1 | SkillTable-3D judge test (800 Qs, phase-3 test set) | yes/no vs COR vs COR with reversed option order; zero-shot Elephant-1, OneJev-4B, fine-tuned judge | COR FP rate <= yes/no FP rate at matched TPR (0.9) and AUC within 0.01 or better, for zero-shot Elephant-1 |
| E4.2 | SkillTable-3D PPO (BC40 init, 60 its, 3 seeds each) | reward = privileged / yes/no P(yes) / COR / COR-margin (zero-shot Elephant-1) | COR (or COR-margin) mean success over evals at it 40/50/60 and seeds >= yes/no + 3 points |
| E4.3 | LIBERO-Object (official demos, benchmark success check, 500 eval episodes on the official init states) | judge-filtered self-improvement, 3 rounds: oracle filter / no filter / yes/no / COR / COR-margin | best DM filter closes >= 50% of the gap between no filter and the oracle filter after round 3; COR contamination < yes/no contamination |
| E4.4 | RoboRewardBench (2,831 human-verified real-robot episodes) | zero-shot DMs (rubric choice) vs RoboReward-8B/4B and Qwen3-VL-8B base, same 8 frames | report MAE honestly (expected: purpose-trained RoboReward-8B is best); DM contrastive instruction choice beats DM rubric scoring on same-video pairwise accuracy |

Negative results are reported as such. If COR does not beat yes/no in E4.1, E4.2/E4.3 still run (they test the
reward/filter end to end) but the write-up states that the judge-level hypothesis failed.

## Setup details

- LIBERO-Object: 10 tasks, 50 human demos each (`yifengzhu-hf/LIBERO-datasets`), robosuite 1.4 / MuJoCo 3.2.3.
  Controller = state-based MLP BC (eef pose, gripper, target-object pose and basket position, target one-hot) trained
  on the first k demos per task (k picked so the start policy is in the 30-60% range); self-improvement rollouts use
  random scene resets (not the eval init states) with action noise 0.1; each round retrains from scratch on the demos
  plus all rollouts accepted so far in that filter's lineage. Judge sees one 448x448 agentview image after the episode.
- RoboRewardBench: 8 frames per video (uniform, last frame included). DMs see a 2x4 frame grid plus the final frame;
  Qwen3-VL models get the same 8 frames as a video with the official RoboReward prompt; score distribution from the
  next-token logits after "ANSWER: ". Metrics: MAE (argmax score), MAE of the expected score, success AUC (score 5),
  within-group pairwise accuracy.
- Compute: two Colab A100 runtimes in parallel; phase-3 leftovers on one, phase 4 on the other.
