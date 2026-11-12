# Phase 4 (draft): an algorithmic contribution + existing datasets

Status: draft written while phase 3 runs; to be finalized with phase-3 numbers and agreed with the team before spending Colab units.

## Why

Phase 3 shows a decision model (DM) can replace the hand-written success check as the RL reward (PPO on the learned
controller: 72.5% -> 87.5% peak with Elephant-1 zero-shot P(yes) as the only reward). Prior work already uses VLMs as
rewards (VLM-RM, RL-VLM-F, RoboReward) and as success filters for self-training (FBC, Seed2Scale), and reports that
**false positives** drive reward hacking (SOLE-R1, Demo2Reward, RoboRef). Our lever: a DM answers a *discrete choice in one
calibrated forward pass*, which a yes/no VLM judge or CLIP similarity cannot exploit.

## Candidate algorithm: Contrastive Outcome Reward (COR)

Instead of "Is the goal satisfied? yes/no", ask the DM to choose among **mutually exclusive outcomes** of the episode
(e.g. "Where is the bowl now? on the plate / on the stove / in the drawer / still on the table / in the gripper").
Reward = P(commanded outcome). Variants:
- **COR-margin**: P(commanded) - max P(other outcome) (a confident-alternative penalty).
- **COR-consistency**: average over K paraphrased option sets / option orders; penalize disagreement (risk-averse reward,
  a test-time analogue of RoboRef's asymmetric loss, no extra training).
Hypothesis: fewer false positives than yes/no judging at equal recall -> less reward hacking -> better RL / filtered BC.

Cheap first test (already queued in phase 3): same 400 rollouts, yes/no vs multiple-choice scoring (AUC, FP rate).

## Where it is evaluated

1. **SkillTable-3D (ours)**: PPO on the learned controller with yes/no vs COR rewards (3 seeds each; true success).
2. **LIBERO (existing benchmark + human demos, Apache-2.0)**: BDDL goals give the outcome sets for free and the true
   success check for evaluation. Pipeline = filtered BC / self-improvement of a LIBERO policy (BC from the official demos,
   or a released LIBERO VLA if one reproduces) where the filter is: true success (upper bound), yes/no DM judge, COR.
   Metric: final policy success; contamination rate of the filtered set.
3. **RoboReward (existing real-robot benchmark, 2,800 OXE/RoboArena episodes, open 4B/8B reward models)**: zero-shot
   judging accuracy of DMs (yes/no vs COR) against the purpose-built RoboReward models, on real images.

## Second candidate (if COR is weak): label-free self-improvement of the DM policy

Expert iteration where the DM judges its own closed-loop episodes and only self-judged successes (with an outcome
consistency check) are added to its training set. Baselines: oracle-filtered (upper bound), unfiltered, DAgger.

## Risks

- LIBERO stack (robosuite 1.4, MuJoCo 3.2.3) needs its own env; released LIBERO VLA checkpoints reportedly reproduce poorly,
  so plan for BC policies trained from the official demos.
- Colab budget: phase 3 ends near 30 units; phase 4 needs an agreed cap (suggest <= 30).
