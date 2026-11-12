# SkillTable-3D, phase 2: how the decision models were used

Results page: https://claude.ai/artifact/E65mTj3KD33z6vS6boCEmx (private). Raw results: `../colab_results/run3d/`.

## Control stack (phase 2)

```
camera image + instruction + gripper state + option list
        -> decision model picks ONE option ("pick object 3", "place in tray A", "done")
        -> scripted skill controller (sim3d.Sim.pick / place: IK + fixed motion, weld-assisted grasp, 10% slip)
        -> MuJoCo physics -> new image -> repeat
```

- No learned motor policy: arm motion is hand-written (`sim3d.py`).
- The decision model is a task-level policy over two discrete skills (SayCan-style).
- The simulator, not the model, provides labels: from the true state it computes which options are correct
  (`tasks3d.valid3`). Used for scoring, for the 5,663 LoRA training rows (`gen3d.py`, `to_onejev3d.py`)
  and for the always-correct baseline.

## Other roles tested

| Role | Model output | Options come from |
|---|---|---|
| Policy (main) | next skill + target | simulator option list |
| Done-check (verifier) | yes / no "task finished?" | fixed |
| Candidate selection (`pivot3d.py`) | best of 10 drawn placement spots | random sampler |
| Cascade (System 1 -> 2) | escalate when confidence is low | same as policy |

## Headline numbers

- Single decisions from pixels: Elephant-1 LoRA 0.842 @ 82 ms; Qwen3.5-9B thinking 0.710 @ 57 s.
- Closed loop: Elephant-1 LoRA 0.729 static / 0.708 dynamic; Qwen3.5-4B thinking 0.688 / 0.125.
- Replays: `../colab_results/run3d/replays/` (95/96 outcomes reproduce locally).
