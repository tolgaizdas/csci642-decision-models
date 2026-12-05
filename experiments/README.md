# Experiments

Clean, Colab-free versions of the three experiments behind our main results. Each folder runs on any Linux machine.

| Folder | Question | Hardware |
|---|---|---|
| [1_planner](1_planner/) | Can a fine-tuned decision model (Elephant-1) choose a robot's next step as well as a reasoning VLM, and much faster? | 1 GPU (A100 80 GB for fine-tuning) |
| [2_judge_selftrain](2_judge_selftrain/) | Can Elephant-1, used as a judge, pick which practice attempts a robot should learn from? | CPU for the robot, 1 GPU for the judge |
| [3_roboreward](3_roboreward/) | With no training, does Elephant-1 tell robot success from failure as well as a model trained for it? | 1 GPU (L4 is enough) |

Every folder has the same shape:

```
setup.sh          one-time install and downloads
config.sh         every setting in one place (paths, seeds, sizes); override any of them with an environment variable
01_*.sh, 02_*.sh  the steps, in order; each skips work that is already done, so you can re-run after an interruption
run_all.sh        all steps in order
src/              the Python code
results/          small result files and the summary table (kept in git)
```

Large files (environments, datasets, model runs, photos) go to `experiments/work/`, which git ignores. Move it with
`export WORK=/big/disk/dm` before running anything.

## Requirements

- Linux x86_64, `git`, `curl`, and [uv](https://docs.astral.sh/uv/) (`pip install uv`).
- For GPU steps: an NVIDIA GPU with a CUDA 12.x driver.
- For rendering on a machine without a GPU: `apt install libosmesa6`. The scripts pick `egl` or `osmesa` automatically.

[common/setup_dm_env.sh](common/setup_dm_env.sh) builds the decision-model environment that all three experiments
share. It contains OneJev at commit `81ce62f` with Elephant-1's `serve.patch`, torch 2.8 and transformers 5.17. Each
experiment's `setup.sh` calls it.

## Where the code came from

The code is the code we ran, reorganized. Simulator, task, policy and training logic is copied unchanged. The
reorganization removes `/content` paths, Colab bundles, GPU locks and the `sys.path` link into `dmrobot/`.

| New | Original |
|---|---|
| `1_planner/src/{sim3d,tasks3d,episode3d}.py` | `dmrobot3d/` same names |
| `1_planner/src/goals.py` | the parts of `dmrobot/env.py` the 3D tasks use |
| `1_planner/src/make_dataset.py`, `to_onejev.py` | `dmrobot3d/gen3d.py`, `to_onejev3d.py` |
| `1_planner/src/policies.py`, `offline_eval.py` | `dmrobot3d/models3d.py` (Kev backend removed) |
| `1_planner/src/closed_loop.py` | `dmrobot3d/closed_loop3d.py` (cascade, done-check, learned controller, DAgger removed) |
| `1_planner/src/summarize_offline.py` | `dmrobot3d/analyze3d.py` |
| `2_judge_selftrain/src/libero_bc.py` | `dmrobot3d/libero_bc.py` |
| `2_judge_selftrain/src/judge.py` | `dmrobot3d/libero_judge.py` |
| `2_judge_selftrain/src/filters.py` | `dmrobot3d/topk_filter.py`, extended with the control rules |
| `3_roboreward/src/roboreward_eval.py` | `dmrobot3d/roboreward_eval.py` (`frames`, `dm`, `vlm2`, `score`) |
| `1_planner/src/finetune_vlm.py` | new: fine-tunes Qwen3.5-9B with the same data and budget as Elephant-1 |
| `*/src/stats.py`, `aggregate.py` | new: intervals and tests for each claim |

### What was checked, and what was not

We checked the new code against the original on a laptop (CPU, MuJoCo 4.0.1):

- **Closed loop.** Same seeds give identical per-episode results: always-correct and random policies, both worlds,
  and a slow (30 s per decision) policy in the moving world.
- **Dataset generation.** Same checksums, identical images and fine-tuning rows.
- **Self-training.** Judge top-3 selection is identical to `topk_filter.py`, and retrained weights are bit-identical to
  the original `retrain`.
- **RoboReward scoring.** Frame grids are byte-identical, and AUC and MAE match the original scorer.
- **Qwen fine-tuning.** Tested with a tiny random Qwen2-VL model on CPU: the prompt matches test time, the answer
  position is correct with padding, the loss falls, and the merged model saves. Not yet run on Qwen3.5-9B.

Not run here, because they need a GPU, the models or LIBERO:
- the decision-model and vLLM environments,
- fine-tuning,
- any model inference,
- LIBERO rollouts.

The decision-model environment is rebuilt from the package list of the Colab runs. The one difference is that it no
longer installs the Kev project around OneJev. If an import fails, the last line of `setup_dm_env.sh` reports it.
The vLLM version was not pinned in the original runs (`VLLM_SPEC` in `1_planner/config.sh`).
