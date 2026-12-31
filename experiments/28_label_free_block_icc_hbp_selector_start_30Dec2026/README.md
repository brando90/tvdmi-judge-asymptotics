# Label-free switch between residual clustering and power-six refinement · 12-30-2026

**Update · 12-31-2026.** [Study 25-C](../25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results.md) now has all 21 policy evaluations. The offline switch results below are unchanged.

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026/README.md>

**TLDR:** The frozen switch scores 0.6840 at correlation 0.85 and 0.7152 on clean panels against 0.7273. All three confirmatory tests fail. At the 12-30-2026 cutoff, Study 25-C was unrun.

This experiment tests the project goal that adding judges helps only when the aggregator respects dependence. Study 25-A already showed that residual clustering (`CR-Block-ICC BLUE`) beats guard-free power-six refinement at clone correlation 0.85, while power-six wins on clean panels. The selector uses only training-fold residual clusters.

## How this tests the project goal

If a label-free switch recovers the 0.85 clustering gain without giving up the clean-panel gain, practitioners can keep one procedure. If the switch fails, the paper must keep the two estimators as regime-specific tools.

## Reproduce

Rebuild the public caches, then run the frozen analysis.

```bash
python3 experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026/download_and_cache.py
python3 experiments/20_hbp_srb_exact_blue_real_human_prefs_and_diversity_floor_start_25Dec2026/download_pref_sets_compact.py
python3 experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026/run.py
python3 experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026/verify_numbers.py
python3 -m pytest -q experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026
```

Plan: [PREREG.md](PREREG.md). Results: [results.md](results.md). Study 25-C was still pending at this cutoff.
