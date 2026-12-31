# Label-free switch between clustering and power-six refinement · 12-30-2026

**Update · 12-31-2026.** [Study 25-C](../25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results.md) now has all 21 policy evaluations. The offline switch results below are unchanged.

**Doc link:** [Readable report](https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026/RESULTS_label_free_selector.md)

**TLDR:** A frozen training-fold switch scores 0.6840 at clone correlation 0.85, close to residual clustering at 0.6859, and scores 0.7152 on clean panels against 0.7273 for power-six refinement. All three planned tests fail.

## Bottom line

The switch answers a practical question left by Study 25-A: can a label-free diagnostic pick the better of two already published estimators? On these eight panels it cannot. The 0.85 point estimate is within 0.5 pp of clustering, but the cluster interval lower bound is −0.0126, so H28-3 is not confirmed. The switch fires on 25/40 clean folds and loses 1.21 pp of clean macro accuracy. The planned signed-rank test at 0.85 also fails because only 4/8 benchmarks favor the switch.

## Measurement

Unit: benchmark-level macro five-fold accuracy after the same length residualization as Study 25-A. Denominator: eight panels, 28,133 items, 240 folds. Interval: 8-benchmark cluster bootstrap, 2,000 draws, seed 67. Test: two-sided Wilcoxon signed-rank, Holm m = 3.

A fold chooses residual clustering only when the largest residual cluster has size at least 8 and the largest absolute residual correlation is at least 0.80. Those cuts were frozen in `PREREG.md` at commit `07111cb`.

## What this does not show

It does not repair Study 25-C. At this cutoff there were zero of 21 policy evaluations. It does not license a new threshold search. Any later selector would need a new freeze.

Table: [results.md](results.md) · [JSON](results/exp28_hypothesis_tests.json) · [fold choices](results/exp28_fold_choices.csv)
