# SkillTable-3D PPO with a success judge

This is the original judge-reward PPO experiment, added alongside Experiment 2's LIBERO filtered behavior cloning.
It directly reuses `dmrobot3d/ll_train.py`, `ll_rl.py`, and their simulator/model dependencies. The checkpoint-saving
and optional `QEV_HEAD_DTYPE` support are brought over from `main` (commit `41bf2ef`).

The **robot controller** is trained; Elephant-1 stays fixed and supplies a terminal reward from the final camera
image. This does not fine-tune Elephant-1 itself. The scene, controller, and success check are SkillTable-3D's,
so these numbers should be reported separately from LIBERO's results.

The original algorithm is unchanged: Gaussian actor + critic, PPO clip 0.2, GAE gamma 0.99 / lambda 0.95,
5 update epochs, 512-step minibatches, 2 iterations of critic warmup, and a demo-BC penalty weighted by
`0.5 * 0.97**iteration`. All runs start from the same controller cloned from 40 expert episodes.

From the repository root:

```bash
bash experiments/2_judge_selftrain/ppo/setup.sh
bash experiments/2_judge_selftrain/ppo/run_all.sh
```

On CARC, after setup, submit the standalone GPU job with:

```bash
bash experiments/2_judge_selftrain/ppo/submit.sh
```

It requests one RTX A6000, 10 CPUs and 12 hours. Set `ACCOUNT` / `PARTITION` or pass additional `sbatch` flags as
arguments. This only submits PPO; `slurm/submit_all.sh 2` continues to submit the LIBERO pipeline.

Setup reuses the decision-model environment and Panda assets from Experiment 1, if available. It does not require
LIBERO. Judge inference needs a GPU; BC and simulator-reward PPO can run on CPU. Defaults match `colab/p3_ppo.sh`:
60 iterations, 128 episodes each, evaluation every 10 iterations on the same 200 held-out scenes, 10 workers.
PPO seeds are 0, 1, 2. Each run evaluates its BC initialization too.

The three steps can be run separately:

```bash
bash experiments/2_judge_selftrain/ppo/01_base.sh
PPO_REWARDS=priv bash experiments/2_judge_selftrain/ppo/02_train.sh
PPO_REWARDS=judge bash experiments/2_judge_selftrain/ppo/02_train.sh
bash experiments/2_judge_selftrain/ppo/03_report.sh
```

`judge` is Elephant-1's P(yes) to the success question. `priv` is the simulator's 0/1 success check. Optional
`judge01`, `cor`, and `cor_margin` reproduce the existing alternative rewards; `none` only evaluates the BC init.
Override settings by exporting the `PPO_*` variables in `config.sh`.

To use an existing **fine-tuned SkillTable success judge**, supply its merged model path and a distinct tag:

```bash
PPO_REWARDS=judge PPO_JUDGE=qev:/absolute/path/to/el_judge/merged PPO_JUDGE_TAG=elephant_ft \
  bash experiments/2_judge_selftrain/ppo/02_train.sh
```

The old judge-fine-tuning recipe is in `dmrobot3d/colab/p3_judge.sh`; it is not run by this launcher. A planner LoRA
checkpoint is not the success-judge checkpoint. On a 24 GB GPU, the original re-run used
`QEV_HEAD_DTYPE=bfloat16` to fit the judge.

Large outputs go under `experiments/work/selftrain_ppo/`: `bc40/`, `runs/<reward>_<judge-tag>/s<seed>/`, and `logs/`.
`priv` and `none` omit the judge tag. Every evaluation saves `policy_it<N>.pt`; the final policy is `policy.pt`.
`log.json` records arguments, learning curves, and judge agreement with simulator labels. `ppo/03_report.sh` writes
`results/ppo/{runs.json,summary.json,summary.md}` with initial/final success and gains across completed seeds.
The final iteration is evaluated even when it is not divisible by the evaluation interval.

Completed runs are skipped. Interrupted runs restart from BC; optimizer-state resumption is not implemented.
Use a fresh `PPO_RAW` directory when changing budgets or the initialization, and a distinct `PPO_JUDGE_TAG` for a
different judge. The report rejects mixed settings within one method. The LIBERO `run_all.sh` and existing SLURM
submission chain keep running only the LIBERO experiment; launch this PPO path explicitly.
