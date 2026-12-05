# Experiment 1: Elephant-1 as the robot's planner

## What it tests

Can a decision model choose a robot's next step as well as a reasoning VLM, and much faster? Does that still hold
when the world changes while the model thinks?

## Method in short

- **World.** A simulated Franka Panda arm and a table with objects and colored trays (MuJoCo). The camera image
  labels each object with a number and each tray with a letter.
- **Tasks.** There are 8 kinds, e.g. "put every object into the tray of the same color".
- **Decisions.** At each step the policy sees the image, the instruction and a short list of options ("pick up object
  3", "put it in tray A", "done"), and picks one.
  - Hand-written code moves the arm, so this measures decisions, not motor control.
  - A grasp slips 10% of the time.
- **Training data.** An always-correct robot with 25% random actions plays 1,200 episodes, and the simulator labels
  every step's correct options. Negation and proximity tasks are left out of training.
- **Fine-tuning.** LoRA on Elephant-1, 250 steps, about 12 minutes on an A100.
- **Test.** 48 new episodes per policy (6 per task kind), in two worlds:
  - **static:** nothing moves, and thinking is free;
  - **dynamic:** a simulated person moves an object about every 20 s, the clock runs while the model thinks, and the
    robot acts on the image it decided from.
- **Success.** The policy says "done" *and* the simulator confirms the goal is met.

## Policies compared

| Name | What |
|---|---|
| `elephant_ft_s<seed>` | Elephant-1 fine-tuned; one run per fine-tuning seed (seed 0 = the original run) |
| `elephant_zs` | Elephant-1 with no fine-tuning |
| `qwen9b_ft_s<seed>` | Qwen3.5-9B fine-tuned with the same data, LoRA settings, steps and seeds as Elephant-1; answers with one letter |
| `qwen9b_zs` | Qwen3.5-9B with no fine-tuning, answering with one letter |
| `qwen4b_think` | Qwen3.5-4B, writes its reasoning then answers (up to 4,096 thinking tokens) |
| `oracle`, `random` | always correct / random choice (upper and lower bounds) |

Elephant-1 is built on Qwen3.5-9B. The four Elephant / Qwen-9B rows form a 2×2 table: {decision model, ordinary
model} × {zero-shot, fine-tuned}, at the same size and with the same training. If fine-tuned Elephant-1 beats
fine-tuned Qwen-9B, the decision-model design matters. If they tie, the gain comes from fine-tuning on our data.

**How Qwen is fine-tuned** ([src/finetune_vlm.py](src/finetune_vlm.py)). OneJev's trainer only trains decision
models, so Qwen has its own script, matched to Elephant-1's run:
- same training rows and the same target, with probability spread evenly over every correct option;
- LoRA r 32 / alpha 64 on the language model, vision tower frozen;
- lr 1e-4, 250 steps of 16 rows.

The training prompt is exactly what the vLLM letter mode sends at test time (thinking off), and the loss is on the
answer-letter token. Our data has no reasoning text, so Qwen is fine-tuned and tested in letter mode. Its thinking mode
stays the zero-shot 4B baseline. To fine-tune the 4B model instead, set
`QWEN_FT_BASE=Qwen/Qwen3.5-4B QWEN_FT_TAG=qwen4b`.

## Run

```bash
bash setup.sh       # environments, Panda model, model weights
bash run_all.sh     # or the numbered steps one by one
```

| Step | Hardware | Time (approx.) |
|---|---|---|
| `01_make_data.sh` | CPU | 30 min on 8 cores |
| `02_finetune.sh` | A100 80 GB | Elephant-1: 12 min per seed. Qwen-9B: not yet measured, probably 30-60 min per seed. 3 seeds each |
| `03_offline_eval.sh` | GPU | 1-2 h (mostly Qwen thinking; the letter-mode runs are fast) |
| `04_closed_loop.sh` | GPU | several hours: Qwen thinking at 48 episodes per world is the slow part |
| `05_stats.sh` | CPU | seconds |

To save time, set `N_THINK=16`, as in the original run, or `FT_SEEDS=0`.

`finetune_vlm.py` was tested on CPU with a tiny random Qwen2-VL model, not yet with Qwen3.5-9B. On the tiny model:
- the prompt matches the test-time prompt;
- the answer position is correct with padding;
- the loss falls and 4 rows can be memorized;
- the merged model is saved with its chat template.

On the first real run, check `logs/finetune_qwen9b_ft_s0.log`: the loss should fall and `batch_acc` should rise
within the first ~50 steps.

## Output

- `results/summary.md`: success rates with 95% intervals, the seed spread, paired tests and speed ratios.
- `results/closed/`: every episode.
- `results/offline_summary.json`: accuracy and latency on single decisions.
- `results/finetune_seconds.txt`: measured fine-tuning time per seed.

## What changed from the original run, and why

| Problem we found | Fix |
|---|---|
| Qwen thinking ran only 16 episodes, against 48 for everyone else | `N_THINK=48` by default, on the same scenes as the other policies |
| Only fine-tuned Elephant-1 vs zero-shot Qwen, so fine-tuning and model design were mixed up | adds `elephant_zs` (Elephant-1, no fine-tuning) and Qwen3.5-9B zero-shot and fine-tuned with the same data and budget (`qwen9b_zs`, `qwen9b_ft_s<seed>`) |
| The competitor (4B) was smaller than Elephant-1 (9B) | the fine-tuned comparison uses Qwen3.5-9B, Elephant-1's own base model |
| One fine-tuning seed | `FT_SEEDS="0 1 2"`; the summary reports each seed and the spread |
| The static result (73% vs 69%) was called a win with no test | `stats.py` runs a paired test on the shared episodes and calls a difference "better" only at p < 0.05 |
| The "400× faster" figure was a per-decision ratio presented as if per episode | the summary reports both ratios, each labelled |

## What the results can and cannot support

- **The speed claim.** Elephant-1 answers in one forward pass. The summary gives the ratio per decision and per
  episode.
- **The moving-world claim** holds if `elephant_ft vs qwen4b_think` in the dynamic world says "A better".
- **The static world.** Call it a win only if the paired test says so. Otherwise call it "about the same".
- **"Better than a reasoning model"** comes from fine-tuning if `elephant_ft vs elephant_zs` is "A better" and
  `elephant_zs vs qwen4b_think` is not.
- **"Decision models are better planners than ordinary models"** needs `elephant_ft_s<n> vs qwen9b_ft_s<n>` to be
  "A better" across seeds. If it says "no clear difference", say instead that fine-tuning an open model on
  auto-labelled data gives a fast, accurate planner, and that the decision-model format is about as good as a fine-tuned
  ordinary model answering with one letter.
- **What this doesn't cover:** motor control, since the arm motion is scripted.
