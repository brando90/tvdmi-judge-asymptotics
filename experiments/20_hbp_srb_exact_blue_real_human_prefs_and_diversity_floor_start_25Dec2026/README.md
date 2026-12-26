# Experiment 20: Exact Hierarchical Block-Precision BLUE (`HBP-SRB`), Real Human Preference Benchmarks (`Pref-Sets`), and Real-LLM Diversity–Information Floor (`12-25-2026`)

- **Date:** `12-25-2026`
- **Goal:** Address every remaining theoretical, algorithmic, and empirical gap separating the Experiment 19 Clear Accept (`7.5/10`) from an ICML 2027 Oral / Best Paper Contender, at `$0.00` paid LLM API spend:
  1. **Lean 4 Module #6 (`TvdmiJudge/HierarchicalBlue.lean`):** Prove exact Sherman-Morrison hierarchical block-equicorrelated BLUE optimality & strict dominance over both independent-residual `Factor-EM` and hard `1/K_f` family balancing (Theorem T6), soft-thresholded empirical `HBP-SRB` zero-leakage stability (Theorem T7), and the Diversity–Information two-term scaling law + unidentifiable shared-bias equivalence (Theorem T8) -> `95+` total verified theorems, `0` `sorry`, standard axioms only.
  2. **Real Human Preference Benchmarks (`Pref-Sets`, `allenai/reward-bench-results/pref-sets-scores`):** Disk-safe streaming ingestion of up to `83` real reward/DPO models across `4` genuine human-preference benchmarks (`MT-Bench Real Human`, `Anthropic HH-RLHF`, `OpenAI Summarize`, `Stanford Human Preferences SHP`, `~22,775` human pairs), replacing the single-LLM + heuristic MT-Bench limitation in the main text.
  3. **Unified `HBP-SRB` Evaluation (`8` benchmarks × `25` regimes, full `CR-` parity) + Real-LLM Diversity–Information Law:** Verify `HBP-SRB` closes the clean-panel gap while preserving 100% flood immunity, and directly measure real-LLM $E[\text{err}^2] = F + A/K$, $K_{\mathrm{eff}}(K)$, dark-knowledge floor $d$, and human anchor floor-estimation curves across `RB2` ($K=174$), `Pref-Sets`, `RB1` ($K=52$), and `JudgeBench` ($K=33$).
  4. **ICML 2027 8-page Main Body Upgrade + 2-Stage Adversarial `agy` QA (`PASS`).**

## Files
- `PROTOCOL_AND_PREDICTIONS_12-25-2026.md`: Pre-registered universal `HBP-SRB` specification and falsifiable predictions.
- `download_pref_sets_compact.py`: Disk-safe streaming downloader for `allenai/reward-bench-results/pref-sets-scores`.
- `run_exp20_suite.py`: Full 8-benchmark × 25-regime 5-fold CV suite (`RAW` + `CR-` parity) + ablations + runtime.
- `run_exp20_real_diversity_floor.py`: Real-LLM Exp 18 diversity–information scaling curves, $K_{\mathrm{eff}}$ saturation, and human anchor calibration.
- `results/`, `figures/`, `qa_logs/`, `RESULTS_EXP20_ORAL_BULLETPROOF_12-25-2026.md`, `QA_REPORT_12-25-2026.md`, `results.md`.
