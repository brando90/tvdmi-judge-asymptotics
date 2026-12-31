# Experiment 28 results · 12-30-2026

**Update · 12-31-2026.** [Study 25-C](../25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results.md) now has all 21 policy evaluations. The offline switch results below are unchanged.

**Doc link:** [Experiment 28](https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026/results.md)

[Dated results in Google Docs](https://docs.google.com/document/d/1No5yEhPoQYr3f-jQCng2O1orzcTIa5ztBlvEna7B_fM/edit)

**Status:** COMPLETE (started 12-30-2026 23:43 PST). The frozen switch is not a usable replacement for the two estimators.
**Last updated:** 12-30-2026 23:58 PST

As of 12-30-2026, the pre-registered label-free switch has a point estimate of 0.6840 at clone correlation 0.85, close to residual clustering at 0.6859, and fails all three confirmatory tests. At the 12-30-2026 cutoff, Study 25-C was unrun: 0/21 evaluations and 0/4,200 held-out generations.

| Phase | Work | Status | Notes |
|---|---|---|---|
| P0 | Freeze PREREG.md | DONE | Commit `07111cb` before any selector score. Cuts: largest residual cluster at least 8 and largest absolute residual correlation at least 0.80. |
| P1 | Rebuild public caches | DONE | Eight panels, 28,133 items. |
| P2 | Score CR-Switch | DONE | 240 folds. Guard-free power-six and residual clustering replay Study 25-A macros exactly. |
| P3 | Confirmatory tests | DONE | H28-1, H28-2 and H28-3 not confirmed. Light QA corrected H28-3 to use the cluster-interval lower bound. |

## Confirmatory tests

Eight-benchmark macro accuracy, 2,000 cluster-bootstrap draws, seed 67. Holm family m = 3. Wilcoxon signed-rank on the eight benchmark means.

| Test | Comparison | Macro difference | Cluster 95% CI | Wilcoxon p | Holm p | Verdict |
|---|---|---|---|---|---|---|
| H28-1 | Switch vs power-six at rho=0.85 | +0.0356 (0.6840 vs 0.6484) | [+0.0017, +0.0738] | 0.21875 | 0.4375 | NOT CONFIRMED |
| H28-2 | Switch vs power-six on Clean | −0.0121 (0.7152 vs 0.7273) | [−0.0221, −0.0036] | 0.0625 | 0.1875 | NOT CONFIRMED |
| H28-3 | Switch vs clustering at rho=0.85 | −0.0019 (0.6840 vs 0.6859) | [−0.0126, +0.0069] | 1.0 | 1.0 | NOT CONFIRMED |

H28-1 required a positive macro difference, a cluster interval excluding 0, and Holm p ≤ 0.05. The interval excludes 0, but only 4/8 benchmarks favor the switch, so the signed-rank test does not pass. H28-2 required the cluster lower bound to exceed −0.005. The observed clean loss is 1.21 pp. The switch loses on 5/8 clean benchmarks and ties on 3/8. H28-3 required the cluster-interval lower bound on Switch minus clustering to be at least −0.005. The point estimate is within 0.5 pp, but the lower bound is −0.0126.

## Fold choices

The switch selects residual clustering on 25/40 clean folds, 6/40 natural-skew folds, 0/40 folds at rho=0.75, 29/40 at 0.85, 35/40 at 0.90 and 40/40 at 0.95. Clean residual clusters already meet the frozen cuts, so the switch behaves like clustering on most clean folds.

## Descriptive macros

| Regime | Power-six | Clustering | Switch | Switch chooses clustering |
|---|---:|---:|---:|---:|
| Clean | 0.7273 | 0.7143 | 0.7152 | 25/40 |
| Nat. Skew | 0.7207 | 0.7176 | 0.7189 | 6/40 |
| Flood rho=0.75 | 0.3699 | 0.4039 | 0.3699 | 0/40 |
| Flood rho=0.85 | 0.6484 | 0.6859 | 0.6840 | 29/40 |
| Flood rho=0.90 | 0.6859 | 0.6902 | 0.6895 | 35/40 |
| Flood rho=0.95 | 0.6935 | 0.6938 | 0.6938 | 40/40 |

At rho=0.75 the switch never fires, so it inherits the power-six failure already reported in Study 25-A. No threshold was changed after scores existed.

## Caveats

The eight panels share judges. The attacks are constructed. The switch was motivated by the already known Study 25-A gap at 0.85. This is an internal dated plan, not an anonymous prospective registration. Local CPU, `$0.00`.

**TLDR-end:** [tvdmi: Wave 4] Frozen switch point estimate 0.6840 at 0.85 and 0.7152 clean. All three confirmatory tests fail. Study 25-C was then at 0/21.
