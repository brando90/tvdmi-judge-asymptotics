# Pre-Registered Protocol & Predictions: Experiment 19 (`12-25-2026`)

- **Date:** `12-25-2026`
- **Seed:** `42` (deterministic NumPy `default_rng(42)`)
- **Cross-Validation:** Strictly 5-fold prompt-, pair-, or question-disjoint CV. All standardization, covariance/correlation matrices, SVD/SML/EM/Ledoit–Wolf/hierarchical-clustering fits, inner-CV `α` selection, and OLS covariate orthogonalization are computed strictly on training folds with zero label access (except the explicitly marked `Supervised Ridge/Logistic` ceiling row).
- **Uncertainty & Multiple Testing:** `2,000`-repetition prompt/cluster bootstrap 95% confidence intervals; paired two-sided Wilcoxon signed-rank tests (or McNemar exact/continuity-corrected tests for binary per-prompt accuracy) comparing `SRB-Spec` against key unsupervised baselines (`Uniform Z-Mean`, `Naive SVD`, `SML`, `LW-GLS`, `Factor-EM`/`Dawid–Skene`), with Holm–Bonferroni `p_Holm` adjustment per regime.

## Pre-Registered Predictions
1. **P1 (Natural Full & Natural Family-Skew on RB2 & RB1):** On 100% real natural family-skewed panels (zero synthetic noise), `Uniform Z-Mean`, `Naive SVD`, and `SML` degrade noticeably toward the overrepresented family, while `SRB-Spec` matches or exceeds `Vanilla RB-Spec`, `HC-Bal`, and `Uniform Z-Mean` and approaches `Oracle-Family Balanced` without knowing family labels.
2. **P2 (Controlled Clone & Polarity Floods):** Under `>50%` cloned or polarity-inverted judges, `Uniform Z-Mean`, `Median`, `Trimmed Mean`, `Naive SVD`, and `SML` collapse, whereas `SRB-Spec` remains stable (within `~0.01–0.02` of clean accuracy). `LW-GLS (Σ⁻¹ 1)` collapses under polarity floods because `1` is not sign-robust, whereas `LW-GLS (Σ⁻¹ v₀)` and `SRB-Spec` remain flood-safe, with `SRB-Spec` outperforming `LW-GLS` in small-`n` / high-`K` regimes.
3. **P3 (Power `p` Tradeoff, Theorem T2):** Very small `p` (`p = 1, 2`) suffers cross-family leakage on large `K` natural panels, while `p ∈ [4, 8]` forms a broad flat plateau (confirming `p = 6` is not a fragile magic constant).
4. **P4 (Finite-Sample `n` Scaling, Theorem T3):** At high `K` (`K ≥ 80`) and small `n` (`n ∈ {25, 50, 100}`), `SRB-Spec` degrades gracefully while `LW-GLS` and `Factor-EM` suffer higher estimation variance.
5. **P5 (`JudgeBench` Elite-Minority Diagnostic, Theorem T5):** `o1-preview` (`75.4%`) exhibits lower average correlation with the remaining `32` judges than the dense GPT-4o/Llama/RM cluster does with itself, confirming the elite-minority identifiability limit; no purely unsupervised linear/spectral aggregator without anchors can reliably exceed `o1-preview` on clean `JudgeBench`.

## Failure / Re-Plan Criteria
- If `allenai/reward-bench-2-results` or `allenai/reward-bench-results` yields `< 20` aligned models, stop and inspect schema/network.
- If `SRB-Spec` is consistently outperformed by `LW-GLS`, `Factor-EM`, or `SML` across ALL natural AND flooded regimes, stop and report honestly rather than spinning results.
