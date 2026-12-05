# RoboRewardBench: results

Success = human score >= 5. Metrics below are on the 2831 videos every model scored (benchmark size 2831).

| Model | Scored | Missing | Unparsed answers | Success AUC (higher better) | MAE (lower better) | MAE, expected score | Exact | MAE OXE | MAE RoboArena |
|---|---|---|---|---|---|---|---|---|---|
| elephant | 2831 | 0 | 0 | 0.865 | 0.896 | 0.798 | 0.464 | 0.767 | 1.131 |
| roboreward-8b-video | 2831 | 0 | 2 | 0.867 | 0.617 | 0.600 | 0.601 | 0.392 | 1.028 |

## Differences (paired bootstrap over the same videos, 95% interval)

| Comparison | AUC difference | 95% interval | MAE difference | 95% interval |
|---|---|---|---|---|
| elephant - roboreward-8b-video | -0.002 | -0.023 to +0.019 | +0.279 | +0.236 to +0.323 |

An AUC interval that contains 0 means the two models separate success from failure equally well, within noise.
