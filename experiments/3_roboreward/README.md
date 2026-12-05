# Experiment 3: Judging real-robot videos with no training (RoboRewardBench)

## What it tests

With no training at all, does Elephant-1 tell real-robot success from failure as well as RoboReward-8B, a model
trained for exactly this?

## Method in short

- **Data.** The RoboRewardBench test split: 2,831 videos of real robots (OXE and RoboArena). Each video comes with
  its task instruction and a human score from 1 to 5.
- **Elephant-1** (no training) sees 8 evenly spaced frames tiled in a 4×2 grid, plus the final frame. It gets the
  official 1-5 scoring guide as five options and returns a probability for each, which becomes an expected score.
- **RoboReward-8B** gets the real video at 2 frames/s with its official prompt and writes "ANSWER: <score>". The
  probabilities at the score token give its expected score. This is the model's strongest setup; our earlier run
  reproduced its published accuracy.
- **Measures:**
  - *Success AUC*: success means a human score of 5. AUC is the chance that a random successful video gets a higher
    score than a random failed one (0.5 = coin flip, 1 = perfect).
  - *MAE*: how far the predicted 1-5 score is from the human score.

## Run

```bash
bash setup.sh       # decision-model env, benchmark videos, model weights
bash run_all.sh     # or the numbered steps
```

| Step | Hardware | Time (approx.) |
|---|---|---|
| `01_frames.sh` | CPU | 10 min |
| `02_score_elephant.sh` | GPU (L4) | ~30 min |
| `03_score_roboreward.sh` | GPU (L4) | a few hours |
| `04_report.sh` | CPU | 1 min |

Both scoring steps resume where they stopped.

## Output

- `results/summary.md`: coverage, unreadable answers, AUC and MAE on the videos both models scored, and paired
  bootstrap 95% intervals for the differences.
- `results/scores/*.jsonl`: every video's score from each model, kept so the numbers can be checked later.

## What changed from the original run, and why

| Problem we found | Fix |
|---|---|
| The repo didn't record whether both models scored all 2,831 videos | the report lists scored and missing videos per model, and compares models on the common set only |
| A baseline answer that couldn't be read silently became a neutral 3 | each answer records `parsed`; the report counts the failures |
| "A tie" (0.865 vs 0.867) had no interval | paired bootstrap 95% interval for the AUC and MAE differences |
| The RoboReward-8B video run had no script (only a README command) | `03_score_roboreward.sh` |
| A missing frame crashed the Elephant-1 run | missing frames are skipped and counted; runs resume |

## What the results can and cannot support

- **"Separates success from failure about as well as RoboReward-8B"** holds if the AUC difference interval contains 0
  or is very small.
- **Also report that RoboReward-8B is better at exact 1-5 scores (MAE).** In our earlier run its MAE was 0.62,
  against 0.90 for Elephant-1.
- **The inputs differ.** Elephant-1 sees 9 still images and RoboReward-8B sees the full video, which favors
  RoboReward-8B.
