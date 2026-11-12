# Phase 3: learned robot policies with decision models inside the training loop

Written 2026-11-11 before the Colab runs. Phase 2 (decision model picks a skill, scripted controller moves) is in `METHOD.md`.

## What changes

The scripted pick/place motion is replaced by a **learned closed-loop controller** (`ll.py`): a 2x256 MLP that
outputs fingertip velocity + gripper command at 10 Hz from proprioception and object/goal positions (privileged
object state, as in most sim RL). Grasping keeps the phase-2 weld assist and 10% slip. Training uses standard
methods (`ll_train.py`, `ll_rl.py`): behavioral cloning, DAgger, PPO (actor-critic) with a DAPG-style BC term.

## Where the decision models go

| # | Method | Decision model role | Compared against |
|---|---|---|---|
| A | BC / DAgger for the controller | none (scripted expert); baseline infrastructure | expert |
| B | PPO fine-tuning of the controller | **reward model / judge**: P(yes) to "Is object 3 inside tray A?" on the final camera image | privileged reward; no RL |
| B' | Judge fine-tuned on simulator-labelled yes/no images | **learned reward model** (RLHF-style RM trained from sim labels) | zero-shot judge |
| C | DAgger for the high-level policy | **the policy being trained** (Elephant-1 LoRA): on-policy states from its own closed loop, oracle relabels | continued fine-tuning on the original data, same steps |
| D | Full learned stack | Elephant-1 chooses skills, the learned controller executes | phase-2 scripted controller |

## Pre-registered criteria

- A: BC with enough demos reaches >= 85% pick+place success (held-out scenes, n=200); DAgger beats BC at equal demos.
- B: PPO with the zero-shot judge's reward closes >= 50% of the gap that PPO with privileged reward closes over the BC
  init (same seeds, n=200 eval). Report judge accuracy, AUC and false-positive rate on its own rollouts.
- B': a judge counts as usable if balanced accuracy >= 0.90 on held-out rollouts.
- C: DAgger raises closed-loop success over the control by >= 5 points in at least one world (n=144 each; Wilson CIs).
- D: the full learned stack stays within 10 points of the scripted stack in both worlds.

Budget: <= 30 Colab units for phase 3 (A100 ~ 6.7 units/h); local Mac for everything that needs no GPU.
