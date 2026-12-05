# Judge for self-training (LIBERO-Object): results

Practice seeds: [1]; training seeds: [0, 1, 2]. Each run = retrain on the 5 human demos per task plus the kept attempts, then 500 evaluation episodes on LIBERO's official start layouts.

Note: only one set of practice attempts, so the spread below is training-seed noise only; it understates the real run-to-run variation. Set PRACTICE_SEEDS="1 2 3" for a full estimate.

Starting policy (5 demos per task, no retraining): 45.2% (standard LIBERO definition: 44.8%).

| Rule | Runs | Success (mean ± sd) | Standard LIBERO success | Attempts kept | of which failures | Gap closed (all -> oracle) |
|---|---|---|---|---|---|---|
| oracle_top3 | 3 | 61.3% ± 3.9 | 59.1% | 28 | 0 | 106% |
| elephant_bidir_top1 | 3 | 59.7% ± 2.6 | 57.3% | 10 | 3 | 100% |
| oracle | 3 | 59.7% ± 2.4 | 57.5% | 46 | 0 | 100% |
| qwen9b_top3 | 3 | 55.1% ± 5.3 | 52.7% | 30 | 10 | 81% |
| elephant_bidir_top3 | 3 | 54.3% ± 1.1 | 53.7% | 30 | 10 | 78% |
| judge_top3 | 3 | 53.8% ± 2.4 | 50.7% | 30 | 10 | 75% |
| judge_top1 | 3 | 52.7% ± 1.6 | 51.1% | 10 | 3 | 71% |
| qwen9b_top1 | 3 | 51.0% ± 5.9 | 49.5% | 10 | 3 | 64% |
| qwen9b_t0.5 | 3 | 50.2% ± 5.7 | 48.9% | 19 | 6 | 60% |
| elephant_bidir_top5 | 3 | 50.1% ± 3.4 | 48.1% | 50 | 22 | 60% |
| judge_top5 | 3 | 47.7% ± 1.0 | 47.2% | 50 | 21 | 50% |
| qwen9b_top5 | 3 | 47.3% ± 2.5 | 45.3% | 50 | 21 | 48% |
| elephant_bidir_t0.5 | 3 | 43.4% ± 4.5 | 40.5% | 23 | 6 | 32% |
| judge_t0.5 | 3 | 42.0% ± 1.3 | 40.7% | 22 | 6 | 26% |
| random_top1 | 3 | 41.7% ± 10.2 | 40.5% | 10 | 8 | 25% |
| random_top3 | 3 | 37.2% ± 6.7 | 37.0% | 30 | 25 | 6% |
| random_top5 | 3 | 36.1% ± 9.6 | 35.4% | 50 | 43 | 2% |
| all | 3 | 35.7% ± 3.7 | 35.7% | 300 | 254 | 0% |

## Paired comparisons (A vs B, same practice attempts and training seed)

| Comparison | Pairs | Mean difference (points) | 95% interval | A wins / B wins | Verdict |
|---|---|---|---|---|---|
| judge_top1 vs random_top1 [success] | 3 | +11.1 | -11.2 to +33.3 | 3 / 0 | no clear difference |
| judge_top1 vs random_top1 [success_at_end] | 3 | +10.6 | -13.3 to +34.5 | 3 / 0 | no clear difference |
| judge_top1 vs all [success] | 3 | +17.1 | +3.8 to +30.3 | 3 / 0 | A better |
| judge_top1 vs all [success_at_end] | 3 | +15.4 | +4.7 to +26.1 | 3 / 0 | A better |
| random_top1 vs all [success] | 3 | +6.0 | -26.4 to +38.4 | 2 / 1 | no clear difference |
| random_top1 vs all [success_at_end] | 3 | +4.8 | -26.1 to +35.7 | 2 / 1 | no clear difference |
| qwen9b_top1 vs random_top1 [success] | 3 | +9.3 | -26.6 to +45.2 | 3 / 0 | no clear difference |
| qwen9b_top1 vs random_top1 [success_at_end] | 3 | +9.0 | -24.3 to +42.3 | 2 / 1 | no clear difference |
| judge_top1 vs qwen9b_top1 [success] | 3 | +1.7 | -13.4 to +16.8 | 2 / 1 | no clear difference |
| judge_top1 vs qwen9b_top1 [success_at_end] | 3 | +1.6 | -9.3 to +12.5 | 2 / 1 | no clear difference |
| elephant_bidir_top1 vs random_top1 [success] | 3 | +18.1 | -1.1 to +37.2 | 3 / 0 | no clear difference |
| elephant_bidir_top1 vs random_top1 [success_at_end] | 3 | +16.8 | +0.8 to +32.8 | 3 / 0 | A better |
| elephant_bidir_top1 vs all [success] | 3 | +24.1 | +8.7 to +39.4 | 3 / 0 | A better |
| elephant_bidir_top1 vs all [success_at_end] | 3 | +21.6 | +4.7 to +38.5 | 3 / 0 | A better |
| elephant_bidir_top1 vs judge_top1 [success] | 3 | +7.0 | +3.9 to +10.1 | 3 / 0 | A better |
| elephant_bidir_top1 vs judge_top1 [success_at_end] | 3 | +6.2 | -1.8 to +14.2 | 3 / 0 | no clear difference |
| elephant_bidir_top1 vs qwen9b_top1 [success] | 3 | +8.7 | -9.1 to +26.6 | 3 / 0 | no clear difference |
| elephant_bidir_top1 vs qwen9b_top1 [success_at_end] | 3 | +7.8 | -9.8 to +25.4 | 2 / 1 | no clear difference |
| judge_top3 vs random_top3 [success] | 3 | +16.6 | +5.0 to +28.2 | 3 / 0 | A better |
| judge_top3 vs random_top3 [success_at_end] | 3 | +13.7 | -2.1 to +29.5 | 3 / 0 | no clear difference |
| judge_top3 vs all [success] | 3 | +18.1 | +10.9 to +25.3 | 3 / 0 | A better |
| judge_top3 vs all [success_at_end] | 3 | +15.0 | +11.1 to +18.9 | 3 / 0 | A better |
| oracle_top3 vs judge_top3 [success] | 3 | +7.5 | +3.7 to +11.2 | 3 / 0 | A better |
| oracle_top3 vs judge_top3 [success_at_end] | 3 | +8.4 | +3.4 to +13.4 | 3 / 0 | A better |
| random_top3 vs all [success] | 3 | +1.5 | -15.6 to +18.6 | 2 / 1 | no clear difference |
| random_top3 vs all [success_at_end] | 3 | +1.3 | -16.5 to +19.1 | 2 / 1 | no clear difference |
| qwen9b_top3 vs random_top3 [success] | 3 | +17.9 | +4.9 to +30.8 | 3 / 0 | A better |
| qwen9b_top3 vs random_top3 [success_at_end] | 3 | +15.7 | +3.2 to +28.2 | 3 / 0 | A better |
| judge_top3 vs qwen9b_top3 [success] | 3 | -1.3 | -14.2 to +11.7 | 1 / 1 | no clear difference |
| judge_top3 vs qwen9b_top3 [success_at_end] | 3 | -2.0 | -12.7 to +8.7 | 1 / 2 | no clear difference |
| elephant_bidir_top3 vs random_top3 [success] | 3 | +17.1 | +1.7 to +32.6 | 3 / 0 | A better |
| elephant_bidir_top3 vs random_top3 [success_at_end] | 3 | +16.7 | +1.7 to +31.7 | 3 / 0 | A better |
| elephant_bidir_top3 vs all [success] | 3 | +18.7 | +11.9 to +25.4 | 3 / 0 | A better |
| elephant_bidir_top3 vs all [success_at_end] | 3 | +17.9 | +14.1 to +21.7 | 3 / 0 | A better |
| elephant_bidir_top3 vs judge_top3 [success] | 3 | +0.5 | -3.5 to +4.5 | 2 / 1 | no clear difference |
| elephant_bidir_top3 vs judge_top3 [success_at_end] | 3 | +2.9 | +1.9 to +4.0 | 3 / 0 | A better |
| elephant_bidir_top3 vs qwen9b_top3 [success] | 3 | -0.7 | -14.9 to +13.5 | 1 / 2 | no clear difference |
| elephant_bidir_top3 vs qwen9b_top3 [success_at_end] | 3 | +0.9 | -9.9 to +11.7 | 2 / 1 | no clear difference |
| judge_top5 vs random_top5 [success] | 3 | +11.5 | -12.6 to +35.7 | 3 / 0 | no clear difference |
| judge_top5 vs random_top5 [success_at_end] | 3 | +11.8 | -10.6 to +34.2 | 3 / 0 | no clear difference |
| judge_top5 vs all [success] | 3 | +12.0 | +3.5 to +20.5 | 3 / 0 | A better |
| judge_top5 vs all [success_at_end] | 3 | +11.5 | +4.5 to +18.4 | 3 / 0 | A better |
| random_top5 vs all [success] | 3 | +0.5 | -32.2 to +33.1 | 1 / 2 | no clear difference |
| random_top5 vs all [success_at_end] | 3 | -0.3 | -29.5 to +28.8 | 1 / 2 | no clear difference |
| qwen9b_top5 vs random_top5 [success] | 3 | +11.1 | -15.5 to +37.8 | 2 / 1 | no clear difference |
| qwen9b_top5 vs random_top5 [success_at_end] | 3 | +9.9 | -14.8 to +34.6 | 2 / 1 | no clear difference |
| judge_top5 vs qwen9b_top5 [success] | 3 | +0.4 | -3.6 to +4.4 | 2 / 1 | no clear difference |
| judge_top5 vs qwen9b_top5 [success_at_end] | 3 | +1.9 | -6.2 to +10.0 | 2 / 1 | no clear difference |
| elephant_bidir_top5 vs random_top5 [success] | 3 | +14.0 | -16.9 to +44.9 | 3 / 0 | no clear difference |
| elephant_bidir_top5 vs random_top5 [success_at_end] | 3 | +12.7 | -12.2 to +37.7 | 3 / 0 | no clear difference |
| elephant_bidir_top5 vs all [success] | 3 | +14.5 | +5.4 to +23.5 | 3 / 0 | A better |
| elephant_bidir_top5 vs all [success_at_end] | 3 | +12.4 | +3.7 to +21.1 | 3 / 0 | A better |
| elephant_bidir_top5 vs judge_top5 [success] | 3 | +2.5 | -7.6 to +12.5 | 2 / 1 | no clear difference |
| elephant_bidir_top5 vs judge_top5 [success_at_end] | 3 | +0.9 | -4.9 to +6.7 | 2 / 1 | no clear difference |
| elephant_bidir_top5 vs qwen9b_top5 [success] | 3 | +2.9 | -9.2 to +15.0 | 2 / 1 | no clear difference |
| elephant_bidir_top5 vs qwen9b_top5 [success_at_end] | 3 | +2.9 | -10.7 to +16.4 | 2 / 1 | no clear difference |

"success" = the original definition (checked after the arm releases and lifts); "standard LIBERO success" = checked when the policy stops. The judge's claim holds only if judge_top{k} beats random_top{k}.
