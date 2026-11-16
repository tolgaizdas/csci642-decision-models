# Results

Raw results behind every number in the milestone report. Folder names follow the Colab runs they came from. Trained LoRA adapters are not included (270–350 MB each). The learned-controller checkpoints (`*.pt`, 288 KB each) are included because the judge videos replay them.

| Folder | What it holds |
|---|---|
| `dmrobot/` | 2D SkillTable, first run: offline accuracy on 600 decisions, closed-loop episodes |
| `run2/` | 2D SkillTable, second run: adds Qwen3.6-27B, closed-loop thinking baseline, cascade |
| `run3d/` | SkillTable-3D planner: offline accuracy (`e1`), closed loop (`e2`), candidate-spot selection (`pivot`), cascade |
| `run_ll/` | learned low-level controller: behaviour cloning (`bc*`), PPO with the simulator's reward (`ppo_priv128`) |
| `run_p3/` | judge phase: judge test set, judge accuracy, PPO with judge rewards, learned controller under the planner |
| `run_p4/` | judge question variants, Elephant-1 DAgger and training variants, LIBERO-Object, RoboRewardBench |
| `runs/`, `run*/runs/` | training metrics and LoRA configs of the fine-tuned models (no weights) |

`run_p3/data_p3.json` and `run_p4/data_p4.json` collect the summary numbers of their phase in one file. `../report/data3d.json` does the same for `run3d/`.

## Where each report number comes from

| Report item | Files | Notes |
|---|---|---|
| Single-decision accuracy, 2D | `dmrobot/results/e1/summary.md`; Qwen3.6-27B in `run2/dmrobot/results/e1/summary.md` | 600 decisions; the 27B rows are on the 300 decisions shared by the second run |
| Single-decision accuracy, 3D | `run3d/results3d/e1/summary.txt` | 923 decisions; thinking models on 300 |
| Closed-loop success, 2D and 3D | `run2/dmrobot/results/e2/*.jsonl`, `run3d/results3d/e2/*.jsonl` | first line of each file is the run summary (`n`, `success`); the other lines are episodes |
| Elephant-1 training variants and DAgger | `run_p4/data_p4.json` → `hl`; episodes in `run_p4/results_p3/e2/el_{base,control,dagger}_*.jsonl` | 144 episodes per world |
| Learned controller under the planner (.71 → .61) | `run_p4/data_p4.json` → `stack` | compare with `el_base_*` in `hl` |
| System 1 / System 2 cascade | `run2/dmrobot/results/e1/cascade_kev*_q27.txt` (2D), `run3d/results3d/e1/cascade_ft_q{4,9}think.json` (3D) | 300 decisions; time per decision is S1 time plus escalation rate × S2 time |
| Candidate-spot selection (PIVOT-style) | `run3d/results3d/pivot/*_r1.jsonl` (one round), `*_r3.jsonl` (three rounds) | |
| Judge accuracy table | `run_p3/data_p3.json` → `judge` (`onejev4b_choice`, `elephant_choice`, `eljudge_choice`) | 800 end states in `run_p3/judge3d/test/items.jsonl` |
| Yes/no vs outcome question, SkillTable-3D | `run_p4/data_p4.json` → `judge` (`el_yesno` vs `el_mc`) | |
| PPO with judge rewards (figure) | `run_ll/ppo_priv128/log.json` (ground truth), `run_p3/results_p3/ll/ppo_judge_elephant-1/log.json` (zero-shot), `.../ppo_judge_merged/log.json` (fine-tuned) | `curve` = success per evaluation, `judge_acc` = judge vs simulator during training. Redraw with `python report/make_ppo_figure.py` |
| Repeated fine-tuned-judge PPO run | `run_p3/results_p3/ll/ppo_judge_ft_l4/` | log, training log and a checkpoint per evaluation |
| Learned controller after behaviour cloning | `run_p3/data_p3.json` → `ll_imitation` | 200 held-out scenes |
| LIBERO-Object self-training table | `run_p4/results_p4/libero/` | recompute with `python report/libero_aggregate.py`; filters in `judge_r1/filter_*.json` |
| LIBERO judge ranking (AUC .86 vs .64) | `run_p4/data_p4.json` → `libero.judge_r1` (`cor` vs `yesno`) | 300 practice attempts |
| RoboRewardBench | `run_p4/results_p4/rr/summary.json`; per-episode scores in the other `.jsonl` files | `auc_success`, `mae`, `pair_acc_same_video` |

The code that produced each folder is in `dmrobot/` and `dmrobot3d/`, and the Colab job scripts are in `dmrobot3d/colab/`. See the main README for how to re-run them.
