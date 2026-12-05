# Planner experiment: results

Success = the policy said "done" and the goal was really met. 95% intervals are Wilson intervals. "_zs" = no fine-tuning, "_ft_s<n>" = fine-tuned with seed n.

## dynamic world

| Policy | Episodes | Successes | Success | 95% interval | Thinking per episode |
|---|---|---|---|---|---|
| oracle | 48 | 48 | 100% | 93%-100% | 0.0 s |
| qwen9b_ft_s1 | 48 | 36 | 75% | 61%-85% | 1.2 s |
| elephant_ft_s2 | 48 | 35 | 73% | 59%-83% | 0.8 s |
| qwen9b_ft_s2 | 48 | 35 | 73% | 59%-83% | 1.1 s |
| elephant_ft_s1 | 48 | 34 | 71% | 57%-82% | 0.8 s |
| qwen9b_ft_s0 | 48 | 31 | 65% | 50%-77% | 0.9 s |
| elephant_ft_s0 | 48 | 30 | 62% | 48%-75% | 0.9 s |
| elephant_zs | 48 | 12 | 25% | 15%-39% | 1.2 s |
| qwen9b_zs | 48 | 11 | 23% | 13%-37% | 1.4 s |
| qwen4b_think | 48 | 5 | 10% | 5%-22% | 364.5 s |
| random | 48 | 4 | 8% | 3%-20% | 0.0 s |

elephant fine-tuned over 3 seed(s): mean 69%, sd 5.5 points, range 62%-73%.

qwen9b fine-tuned over 3 seed(s): mean 71%, sd 5.5 points, range 65%-75%.

| Comparison (A vs B) | A | B | Same episodes | A-only / B-only successes | p (paired) | p (Fisher) | Verdict |
|---|---|---|---|---|---|---|---|
| elephant_ft_s0 vs qwen4b_think | 62% (n=48) | 10% (n=48) | 48: 62% vs 10% | 25 / 0 | 5.96e-08 | 1.42e-07 | A better |
| elephant_ft_s1 vs qwen4b_think | 71% (n=48) | 10% (n=48) | 48: 71% vs 10% | 29 / 0 | 3.73e-09 | 1.44e-09 | A better |
| elephant_ft_s2 vs qwen4b_think | 73% (n=48) | 10% (n=48) | 48: 73% vs 10% | 30 / 0 | 1.86e-09 | 4.03e-10 | A better |
| qwen9b_ft_s0 vs qwen4b_think | 65% (n=48) | 10% (n=48) | 48: 65% vs 10% | 27 / 1 | 2.16e-07 | 4.82e-08 | A better |
| qwen9b_ft_s1 vs qwen4b_think | 75% (n=48) | 10% (n=48) | 48: 75% vs 10% | 32 / 1 | 7.92e-09 | 1.06e-10 | A better |
| qwen9b_ft_s2 vs qwen4b_think | 73% (n=48) | 10% (n=48) | 48: 73% vs 10% | 30 / 0 | 1.86e-09 | 4.03e-10 | A better |
| elephant_zs vs qwen4b_think | 25% (n=48) | 10% (n=48) | 48: 25% vs 10% | 10 / 3 | 0.0923 | 0.107 | no clear difference |
| qwen9b_zs vs qwen4b_think | 23% (n=48) | 10% (n=48) | 48: 23% vs 10% | 9 / 3 | 0.146 | 0.17 | no clear difference |
| elephant_ft_s0 vs elephant_zs | 62% (n=48) | 25% (n=48) | 48: 62% vs 25% | 19 / 1 | 4.01e-05 | 0.000407 | A better |
| elephant_ft_s1 vs elephant_zs | 71% (n=48) | 25% (n=48) | 48: 71% vs 25% | 23 / 1 | 2.98e-06 | 1.3e-05 | A better |
| elephant_ft_s2 vs elephant_zs | 73% (n=48) | 25% (n=48) | 48: 73% vs 25% | 23 / 0 | 2.38e-07 | 4.81e-06 | A better |
| qwen9b_ft_s0 vs qwen9b_zs | 65% (n=48) | 23% (n=48) | 48: 65% vs 23% | 23 / 3 | 8.8e-05 | 7.37e-05 | A better |
| qwen9b_ft_s1 vs qwen9b_zs | 75% (n=48) | 23% (n=48) | 48: 75% vs 23% | 27 / 2 | 1.62e-06 | 5.5e-07 | A better |
| qwen9b_ft_s2 vs qwen9b_zs | 73% (n=48) | 23% (n=48) | 48: 73% vs 23% | 25 / 1 | 8.05e-07 | 1.64e-06 | A better |
| elephant_ft_s0 vs qwen9b_ft_s0 | 62% (n=48) | 65% (n=48) | 48: 62% vs 65% | 3 / 4 | 1 | 1 | no clear difference |
| elephant_ft_s1 vs qwen9b_ft_s1 | 71% (n=48) | 75% (n=48) | 48: 71% vs 75% | 2 / 4 | 0.688 | 0.819 | no clear difference |
| elephant_ft_s2 vs qwen9b_ft_s2 | 73% (n=48) | 73% (n=48) | 48: 73% vs 73% | 3 / 3 | 1 | 1 | no clear difference |
| elephant_zs vs qwen9b_zs | 25% (n=48) | 23% (n=48) | 48: 25% vs 23% | 5 / 4 | 1 | 1 | no clear difference |

## static world

| Policy | Episodes | Successes | Success | 95% interval | Thinking per episode |
|---|---|---|---|---|---|
| oracle | 48 | 48 | 100% | 93%-100% | 0.0 s |
| elephant_ft_s2 | 48 | 37 | 77% | 63%-87% | 0.8 s |
| qwen9b_ft_s0 | 48 | 36 | 75% | 61%-85% | 0.8 s |
| qwen9b_ft_s1 | 48 | 36 | 75% | 61%-85% | 1.0 s |
| qwen9b_ft_s2 | 48 | 36 | 75% | 61%-85% | 0.9 s |
| elephant_ft_s1 | 48 | 33 | 69% | 55%-80% | 0.7 s |
| elephant_ft_s0 | 48 | 32 | 67% | 53%-78% | 0.8 s |
| qwen4b_think | 48 | 25 | 52% | 38%-66% | 251.4 s |
| elephant_zs | 48 | 22 | 46% | 33%-60% | 1.2 s |
| qwen9b_zs | 48 | 14 | 29% | 18%-43% | 1.3 s |
| random | 48 | 2 | 4% | 1%-14% | 0.0 s |

elephant fine-tuned over 3 seed(s): mean 71%, sd 5.5 points, range 67%-77%.

qwen9b fine-tuned over 3 seed(s): mean 75%, sd 0.0 points, range 75%-75%.

| Comparison (A vs B) | A | B | Same episodes | A-only / B-only successes | p (paired) | p (Fisher) | Verdict |
|---|---|---|---|---|---|---|---|
| elephant_ft_s0 vs qwen4b_think | 67% (n=48) | 52% (n=48) | 48: 67% vs 52% | 11 / 4 | 0.118 | 0.212 | no clear difference |
| elephant_ft_s1 vs qwen4b_think | 69% (n=48) | 52% (n=48) | 48: 69% vs 52% | 12 / 4 | 0.0768 | 0.144 | no clear difference |
| elephant_ft_s2 vs qwen4b_think | 77% (n=48) | 52% (n=48) | 48: 77% vs 52% | 14 / 2 | 0.00418 | 0.0183 | A better |
| qwen9b_ft_s0 vs qwen4b_think | 75% (n=48) | 52% (n=48) | 48: 75% vs 52% | 12 / 1 | 0.00342 | 0.0333 | A better |
| qwen9b_ft_s1 vs qwen4b_think | 75% (n=48) | 52% (n=48) | 48: 75% vs 52% | 13 / 2 | 0.00739 | 0.0333 | A better |
| qwen9b_ft_s2 vs qwen4b_think | 75% (n=48) | 52% (n=48) | 48: 75% vs 52% | 12 / 1 | 0.00342 | 0.0333 | A better |
| elephant_zs vs qwen4b_think | 46% (n=48) | 52% (n=48) | 48: 46% vs 52% | 5 / 8 | 0.581 | 0.683 | no clear difference |
| qwen9b_zs vs qwen4b_think | 29% (n=48) | 52% (n=48) | 48: 29% vs 52% | 1 / 12 | 0.00342 | 0.0371 | B better |
| elephant_ft_s0 vs elephant_zs | 67% (n=48) | 46% (n=48) | 48: 67% vs 46% | 10 / 0 | 0.00195 | 0.0635 | A better |
| elephant_ft_s1 vs elephant_zs | 69% (n=48) | 46% (n=48) | 48: 69% vs 46% | 12 / 1 | 0.00342 | 0.0385 | A better |
| elephant_ft_s2 vs elephant_zs | 77% (n=48) | 46% (n=48) | 48: 77% vs 46% | 16 / 1 | 0.000275 | 0.00307 | A better |
| qwen9b_ft_s0 vs qwen9b_zs | 75% (n=48) | 29% (n=48) | 48: 75% vs 29% | 22 / 0 | 4.77e-07 | 1.3e-05 | A better |
| qwen9b_ft_s1 vs qwen9b_zs | 75% (n=48) | 29% (n=48) | 48: 75% vs 29% | 22 / 0 | 4.77e-07 | 1.3e-05 | A better |
| qwen9b_ft_s2 vs qwen9b_zs | 75% (n=48) | 29% (n=48) | 48: 75% vs 29% | 22 / 0 | 4.77e-07 | 1.3e-05 | A better |
| elephant_ft_s0 vs qwen9b_ft_s0 | 67% (n=48) | 75% (n=48) | 48: 67% vs 75% | 0 / 4 | 0.125 | 0.501 | no clear difference |
| elephant_ft_s1 vs qwen9b_ft_s1 | 69% (n=48) | 75% (n=48) | 48: 69% vs 75% | 2 / 5 | 0.453 | 0.65 | no clear difference |
| elephant_ft_s2 vs qwen9b_ft_s2 | 77% (n=48) | 75% (n=48) | 48: 77% vs 75% | 3 / 2 | 1 | 1 | no clear difference |
| elephant_zs vs qwen9b_zs | 46% (n=48) | 29% (n=48) | 48: 46% vs 29% | 10 / 2 | 0.0386 | 0.14 | A better |

## Single decisions (offline, evaluation set)

| Policy | Decisions | Accuracy | Held-out families | Median latency |
|---|---|---|---|---|
| elephant_ft_s0 | 923 | 84% | 79% | 74 ms |
| elephant_ft_s1 | 923 | 83% | 80% | 74 ms |
| elephant_ft_s2 | 923 | 83% | 79% | 74 ms |
| elephant_zs | 923 | 67% | 71% | 74 ms |
| qwen4b_think | 300 | 71% | 71% | 26487 ms |
| qwen9b_ft_s0 | 923 | 83% | 79% | 93 ms |
| qwen9b_ft_s1 | 923 | 82% | 74% | 94 ms |
| qwen9b_ft_s2 | 923 | 83% | 79% | 93 ms |
| qwen9b_zs | 923 | 61% | 64% | 93 ms |

## Speed ratios (how many times slower the reasoning baseline is)

- per decision: qwen4b_think / elephant_zs: 358x
- per decision: qwen4b_think / qwen9b_zs: 285x
- per decision: qwen4b_think / elephant_ft_s0: 357x
- per decision: qwen4b_think / elephant_ft_s1: 358x
- per decision: qwen4b_think / elephant_ft_s2: 356x
- per decision: qwen4b_think / qwen9b_ft_s0: 284x
- per decision: qwen4b_think / qwen9b_ft_s1: 282x
- per decision: qwen4b_think / qwen9b_ft_s2: 286x
- per episode, dynamic: qwen4b_think / elephant_zs: 299x
- per episode, dynamic: qwen4b_think / qwen9b_zs: 263x
- per episode, dynamic: qwen4b_think / elephant_ft_s0: 423x
- per episode, dynamic: qwen4b_think / elephant_ft_s1: 436x
- per episode, dynamic: qwen4b_think / elephant_ft_s2: 454x
- per episode, dynamic: qwen4b_think / qwen9b_ft_s0: 388x
- per episode, dynamic: qwen4b_think / qwen9b_ft_s1: 309x
- per episode, dynamic: qwen4b_think / qwen9b_ft_s2: 334x
- per episode, static: qwen4b_think / elephant_zs: 219x
- per episode, static: qwen4b_think / qwen9b_zs: 191x
- per episode, static: qwen4b_think / elephant_ft_s0: 325x
- per episode, static: qwen4b_think / elephant_ft_s1: 342x
- per episode, static: qwen4b_think / elephant_ft_s2: 325x
- per episode, static: qwen4b_think / qwen9b_ft_s0: 309x
- per episode, static: qwen4b_think / qwen9b_ft_s1: 264x
- per episode, static: qwen4b_think / qwen9b_ft_s2: 267x
