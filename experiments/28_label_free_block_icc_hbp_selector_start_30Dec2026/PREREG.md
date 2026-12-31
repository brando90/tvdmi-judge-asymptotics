# Experiment 28 analysis plan · 12-30-2026

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026/PREREG.md>

**TLDR:** Freeze a label-free training-fold switch between residual clustering and power-six refinement, then score it on the eight Study 25-A panels. No selector accuracy has been computed.

As of 12-30-2026 23:28 PST. Freeze before rebuilding caches for this study, scoring any selector fold, or running the confirmatory tests. Study 25-A macros are already known, including the exploratory finding that `CR-Block-ICC BLUE` scores 0.6859 and `CR-HBP-SRB (no guard, p=6)` scores 0.6484 at clone correlation 0.85. This plan does not retune those published estimators. Study 25-C remains unrun and is not part of this analysis.

## Why this test

Wave 4 first attempted the Wave 3 blocker, Study 25-C. At 12-30-2026 23:26 PST, mercury2 A4000 GPUs 0,2,3,4,5,6,8 were empty. Compel Experiment 10 then occupied all ten mercury2 GPUs. No SNAP GPU with at least 80 GB was idle. The online study stays blocked. This CPU study addresses the next manuscript objection: the paper currently reports two estimators and no label-free rule for choosing between them.

## Inputs and protocol

Use the same eight public panels, item counts, family representatives, clone counts, clone seeds, length residualization, five-fold splits and seed 42 as Study 25-A in `experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/PREREG.md`. Rebuild `/tmp/tvdmi_exp19_cache` and `/tmp/tvdmi_exp20_cache` from the existing download scripts. Total items must equal 28,133.

Regimes scored: Clean, Nat. Skew, Flood rho=0.75, Flood rho=0.85, Flood rho=0.90, Flood rho=0.95.

Methods:
1. `CR-HBP-SRB (no guard, p=6)` as in Study 25-A.
2. `CR-Block-ICC BLUE` as in Study 25-A, including average-linkage clustering at distance threshold 0.50.
3. `CR-Switch` defined below.

No new human ratings, model generations, paid calls or GPU jobs.

## Frozen selector

On each training fold, after the same train-only length residualization used by Study 25-A:

1. Fit the Stage-1 power-six pilot used inside `fit_block_icc_blue`.
2. Form residual correlations after that pilot.
3. Cluster with the same average-linkage rule and distance threshold 0.50.
4. Let `K_max` be the largest cluster size and `rho_max` the largest absolute off-diagonal residual correlation.
5. Choose `CR-Block-ICC BLUE` if and only if `K_max >= 8` and `rho_max >= 0.80`. Otherwise choose `CR-HBP-SRB (no guard, p=6)`.

These cuts are fixed from the attack construction of 24 clones, not from selector accuracy. They are not tuned after seeing Experiment 28 scores. Report the share of folds that select clustering in every regime.

## Confirmatory tests

Unit: benchmark-level macro accuracy, with item-level paired vectors retained for stratified intervals. Bootstrap: 2,000 draws, seed 67. Primary family size m = 3, Holm-Bonferroni at alpha 0.05, two-sided Wilcoxon signed-rank on the eight benchmark means.

- **H28-1.** At Flood rho=0.85, `CR-Switch` macro accuracy exceeds `CR-HBP-SRB (no guard, p=6)`. Confirm only if the macro difference is positive, the 8-benchmark cluster-bootstrap 95% interval excludes 0, and Holm p <= 0.05.
- **H28-2.** On Clean, `CR-Switch` is non-inferior to `CR-HBP-SRB (no guard, p=6)`: the cluster-bootstrap lower bound on the macro difference is greater than -0.005. Confirm only if that bound holds and Holm p is reported. A clean loss larger than 0.5 pp rejects non-inferiority even if other tests pass.
- **H28-3.** At Flood rho=0.85, `CR-Switch` macro accuracy is at least as high as `CR-Block-ICC BLUE` minus 0.005, using the same cluster interval. This asks whether the switch keeps the clustering gain.

Report Nat. Skew, rho=0.75, rho=0.90 and rho=0.95 as descriptive. Do not add post-hoc confirmatory tests. Any miss is reported as not confirmed.

## Measurement contract

- Oracle: a selector that sees the better of the two frozen estimators on each fold. Not used for decisions.
- Intended behavior: choose clustering when a large residual block is present, otherwise keep power-six.
- Literal compliance: follow the frozen cuts exactly.
- Degenerate: always-HBP and always-clustering are the two baselines.
- Failure: cache item count not 28,133; fold leakage of test labels into the switch; any threshold change after scores exist.

## Resources and form answer

Local CPU, `$0.00` paid spend, no GPU. Study 25-C launch abort is recorded separately.

**ICML 2027 p-hacking question: Yes.** This study injects simulated correlated clones into previously released public judge scores. It uses existing reference labels and collects no new human ratings. The switch rule is frozen before Experiment 28 scores. Earlier Study 25-A results motivated the question. No anonymous prospective registration is claimed.
