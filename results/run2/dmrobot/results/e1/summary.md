common items: 300

| run | acc (common) | acc train-fam | acc held-out fam | pick acc | place acc | median latency (s) | out tokens | lat model a + b*tok |
|---|---|---|---|---|---|---|---|---|
| kev4b | 0.710 | 0.761 | 0.606 | 0.607 | 0.841 | 0.031 | 0 | 0.031 + 0.00ms*tok |
| kev4b_ft | 0.877 | 0.960 | 0.707 | 0.881 | 0.871 | 0.030 | 0 | 0.030 + 0.00ms*tok |
| kev9b | 0.770 | 0.811 | 0.687 | 0.714 | 0.841 | 0.042 | 0 | 0.042 + 0.00ms*tok |
| q27_letter | 0.790 | 0.811 | 0.747 | 0.726 | 0.871 | 0.156 | 1 | 0.156 + 0.00ms*tok |
| q27_think | 0.910 | 0.910 | 0.909 | 0.923 | 0.894 | 21.451 | 1114 | -5.435 + 41.77ms*tok |
| q4_gen | 0.673 | 0.692 | 0.636 | 0.548 | 0.833 | 0.062 | 2 | 0.062 + 0.00ms*tok |
| q4_letter | 0.673 | 0.692 | 0.636 | 0.548 | 0.833 | 0.053 | 1 | 0.053 + 0.00ms*tok |
| q4_think | 0.720 | 0.731 | 0.697 | 0.595 | 0.879 | 6.793 | 2292 | 0.557 + 7.34ms*tok |
| q9_gen | 0.693 | 0.721 | 0.636 | 0.589 | 0.826 | 0.067 | 2 | 0.067 + 0.00ms*tok |
| q9_letter | 0.693 | 0.721 | 0.636 | 0.589 | 0.826 | 0.055 | 1 | 0.055 + 0.00ms*tok |
| q9_think | 0.717 | 0.736 | 0.677 | 0.583 | 0.886 | 12.831 | 2249 | 0.306 + 15.20ms*tok |

per-family accuracy (common items):
| run | attribute | category_sort | color_match | commonsense | count | negation | proximity | region | stack_order |
|---|---|---|---|---|---|---|---|---|---|
| kev4b | 0.89 | 0.86 | 0.62 | 0.74 | 0.79 | 0.69 | 0.38 | 0.77 | 0.64 |
| kev4b_ft | 1.00 | 0.97 | 1.00 | 0.77 | 1.00 | 0.83 | 0.50 | 0.87 | 0.92 |
| kev9b | 0.97 | 0.89 | 0.62 | 0.74 | 0.86 | 0.81 | 0.50 | 0.84 | 0.69 |
| q27_letter | 0.91 | 0.92 | 0.71 | 0.84 | 0.83 | 0.92 | 0.47 | 0.81 | 0.69 |
| q27_think | 0.94 | 0.86 | 0.88 | 1.00 | 1.00 | 0.97 | 0.75 | 0.87 | 0.92 |
| q4_gen | 0.91 | 0.83 | 0.56 | 0.77 | 0.55 | 0.64 | 0.50 | 0.68 | 0.58 |
| q4_letter | 0.91 | 0.83 | 0.56 | 0.77 | 0.55 | 0.64 | 0.50 | 0.68 | 0.58 |
| q4_think | 0.91 | 0.58 | 0.71 | 0.81 | 0.69 | 0.72 | 0.56 | 0.71 | 0.78 |
| q9_gen | 0.89 | 0.81 | 0.59 | 0.71 | 0.62 | 0.75 | 0.44 | 0.81 | 0.61 |
| q9_letter | 0.89 | 0.81 | 0.59 | 0.71 | 0.62 | 0.75 | 0.44 | 0.81 | 0.61 |
| q9_think | 0.83 | 0.67 | 0.68 | 0.84 | 0.79 | 0.69 | 0.50 | 0.65 | 0.81 |

selective accuracy for probabilistic runs (coverage at which accuracy >= 0.95 / 0.98; ECE):
  kev4b: tau=0.5: coverage 0.69, acc on covered 0.793, acc on rest 0.522
  kev4b: tau=0.7: coverage 0.52, acc on covered 0.821, acc on rest 0.590
  kev4b: tau=0.9: coverage 0.36, acc on covered 0.860, acc on rest 0.627
  kev4b: cov@95%=0.02 cov@98%=0.02 ECE=0.125
  kev4b_ft: tau=0.5: coverage 0.86, acc on covered 0.880, acc on rest 0.854
  kev4b_ft: tau=0.7: coverage 0.75, acc on covered 0.903, acc on rest 0.797
  kev4b_ft: tau=0.9: coverage 0.63, acc on covered 0.932, acc on rest 0.782
  kev4b_ft: cov@95%=0.57 cov@98%=0.05 ECE=0.118
  kev9b: tau=0.5: coverage 0.67, acc on covered 0.885, acc on rest 0.540
  kev9b: tau=0.7: coverage 0.47, acc on covered 0.923, acc on rest 0.633
  kev9b: tau=0.9: coverage 0.29, acc on covered 0.966, acc on rest 0.689
  kev9b: cov@95%=0.36 cov@98%=0.21 ECE=0.114
  q27_letter: tau=0.5: coverage 0.97, acc on covered 0.804, acc on rest 0.333
  q27_letter: tau=0.7: coverage 0.89, acc on covered 0.825, acc on rest 0.500
  q27_letter: tau=0.9: coverage 0.77, acc on covered 0.849, acc on rest 0.588
  q27_letter: cov@95%=0.29 cov@98%=0.17 ECE=0.137
  q4_letter: tau=0.5: coverage 0.94, acc on covered 0.696, acc on rest 0.294
  q4_letter: tau=0.7: coverage 0.74, acc on covered 0.770, acc on rest 0.397
  q4_letter: tau=0.9: coverage 0.59, acc on covered 0.808, acc on rest 0.480
  q4_letter: cov@95%=0.01 cov@98%=0.01 ECE=0.174
  q9_letter: tau=0.5: coverage 0.77, acc on covered 0.776, acc on rest 0.412
  q9_letter: tau=0.7: coverage 0.60, acc on covered 0.838, acc on rest 0.479
  q9_letter: tau=0.9: coverage 0.45, acc on covered 0.852, acc on rest 0.564
  q9_letter: cov@95%=0.02 cov@98%=0.02 ECE=0.092

latency models -> results/e1/latency_models.json
