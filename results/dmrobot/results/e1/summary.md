common items: 600

| run | acc (common) | acc train-fam | acc held-out fam | pick acc | place acc | median latency (s) | out tokens | lat model a + b*tok |
|---|---|---|---|---|---|---|---|---|
| kev4b | 0.735 | 0.783 | 0.638 | 0.646 | 0.848 | 0.031 | 0 | 0.031 + 0.00ms*tok |
| kev4b_ft | 0.883 | 0.963 | 0.724 | 0.869 | 0.902 | 0.030 | 0 | 0.030 + 0.00ms*tok |
| kev9b | 0.780 | 0.820 | 0.698 | 0.714 | 0.864 | 0.042 | 0 | 0.042 + 0.00ms*tok |
| q4_gen | 0.658 | 0.686 | 0.603 | 0.521 | 0.833 | 0.062 | 2 | 0.062 + 0.00ms*tok |
| q4_letter | 0.660 | 0.686 | 0.608 | 0.524 | 0.833 | 0.053 | 1 | 0.053 + 0.00ms*tok |
| q4_think | 0.717 | 0.748 | 0.653 | 0.604 | 0.860 | 6.793 | 2292 | 0.557 + 7.34ms*tok |
| q9_gen | 0.715 | 0.743 | 0.658 | 0.613 | 0.845 | 0.067 | 2 | 0.067 + 0.00ms*tok |
| q9_letter | 0.715 | 0.743 | 0.658 | 0.613 | 0.845 | 0.055 | 1 | 0.055 + 0.00ms*tok |
| q9_think | 0.720 | 0.746 | 0.668 | 0.595 | 0.879 | 12.831 | 2249 | 0.306 + 15.20ms*tok |

per-family accuracy (common items):
| run | attribute | category_sort | color_match | commonsense | count | negation | proximity | region | stack_order |
|---|---|---|---|---|---|---|---|---|---|
| kev4b | 0.88 | 0.83 | 0.70 | 0.72 | 0.80 | 0.71 | 0.48 | 0.81 | 0.69 |
| kev4b_ft | 0.97 | 0.99 | 1.00 | 0.75 | 1.00 | 0.81 | 0.61 | 0.91 | 0.91 |
| kev9b | 0.94 | 0.86 | 0.71 | 0.75 | 0.85 | 0.78 | 0.56 | 0.87 | 0.71 |
| q4_gen | 0.86 | 0.82 | 0.55 | 0.65 | 0.59 | 0.62 | 0.55 | 0.70 | 0.59 |
| q4_letter | 0.86 | 0.82 | 0.55 | 0.65 | 0.59 | 0.62 | 0.56 | 0.70 | 0.59 |
| q4_think | 0.88 | 0.70 | 0.72 | 0.68 | 0.67 | 0.75 | 0.53 | 0.76 | 0.75 |
| q9_gen | 0.86 | 0.83 | 0.62 | 0.65 | 0.72 | 0.78 | 0.55 | 0.81 | 0.62 |
| q9_letter | 0.86 | 0.83 | 0.62 | 0.65 | 0.72 | 0.78 | 0.55 | 0.81 | 0.62 |
| q9_think | 0.85 | 0.72 | 0.74 | 0.75 | 0.75 | 0.76 | 0.48 | 0.67 | 0.75 |

selective accuracy for probabilistic runs (coverage at which accuracy >= 0.95 / 0.98; ECE):
  kev4b: tau=0.5: coverage 0.69, acc on covered 0.814, acc on rest 0.559
  kev4b: tau=0.7: coverage 0.52, acc on covered 0.835, acc on rest 0.628
  kev4b: tau=0.9: coverage 0.35, acc on covered 0.880, acc on rest 0.657
  kev4b: cov@95%=0.01 cov@98%=0.01 ECE=0.133
  kev4b_ft: tau=0.5: coverage 0.87, acc on covered 0.896, acc on rest 0.797
  kev4b_ft: tau=0.7: coverage 0.76, acc on covered 0.907, acc on rest 0.810
  kev4b_ft: tau=0.9: coverage 0.65, acc on covered 0.936, acc on rest 0.784
  kev4b_ft: cov@95%=0.61 cov@98%=0.14 ECE=0.121
  kev9b: tau=0.5: coverage 0.69, acc on covered 0.873, acc on rest 0.568
  kev9b: tau=0.7: coverage 0.48, acc on covered 0.924, acc on rest 0.647
  kev9b: tau=0.9: coverage 0.29, acc on covered 0.943, acc on rest 0.712
  kev9b: cov@95%=0.27 cov@98%=0.19 ECE=0.121
  q4_letter: tau=0.5: coverage 0.93, acc on covered 0.676, acc on rest 0.439
  q4_letter: tau=0.7: coverage 0.75, acc on covered 0.732, acc on rest 0.443
  q4_letter: tau=0.9: coverage 0.59, acc on covered 0.787, acc on rest 0.480
  q4_letter: cov@95%=0.04 cov@98%=0.01 ECE=0.193
  q9_letter: tau=0.5: coverage 0.79, acc on covered 0.777, acc on rest 0.488
  q9_letter: tau=0.7: coverage 0.62, acc on covered 0.828, acc on rest 0.529
  q9_letter: tau=0.9: coverage 0.47, acc on covered 0.851, acc on rest 0.594
  q9_letter: cov@95%=0.04 cov@98%=0.02 ECE=0.095

latency models -> results/e1/latency_models.json
