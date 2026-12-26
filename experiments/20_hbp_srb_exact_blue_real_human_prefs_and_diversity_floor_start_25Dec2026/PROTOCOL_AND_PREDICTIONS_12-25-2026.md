# Protocol & Pre-Registered Predictions — Experiment 20 (`12-25-2026`)

## 1. Frozen Parameter-Free `HBP-SRB` Specification
Frozen **before** running any Experiment 20 benchmark:
- **Stage 1 (Flood-safe pilot):** `RB-Spec` with `power = 6.0` and Theorem T4 sign orientation `sign(sum(v0))`.
- **Stage 2 (Iterated Hierarchical Block-Precision, `n_iter = 6` damped steps):**
  - Universal Bickel–Levina correlation noise threshold: `lam = clip(2.5 * sqrt(log(max(K, 2)) / max(n, 1)), 0.15, 0.45)`.
  - Soft-thresholded residual correlation matrix: `R_thr[i, j] = max(|R_res[i, j]| - lam, 0) / (1 - lam)` for `i != j`, `1.0` on diagonal.
  - Effective redundancy mass: `m_eff = max(1, rowsum(R_thr), sum(|R0| > 0.985))`.
  - Tempered precision weight: `w_cur = (a / ((1 - 0.75) + 0.75 * max(1 - a^2, 0.10))) / m_eff`.
  - Damped update `z <- std(0.5 * z + 0.5 * std(C_std @ w_cur))` with flood-safe sign anchor `dot(C_std @ w_cur, z0) >= 0`.
- **Evaluation discipline:** `seed = 42`, strictly train-only 5-fold CV (shared folds across all methods), `2,000`-rep cluster-bootstrap 95% CIs, half-tie `0.5` scoring on pairwise ties, separate Holm–Bonferroni `p_Holm`, full `CR-` length-residualized parity for all 9 major methods, strictly label-free Natural Family-Skew construction (`0` access to `y_true`).

## 2. Falsifiable Predictions
- **P1 (Lean 4 T6–T8):** `TvdmiJudge/HierarchicalBlue.lean` compiles with `>= 18` new theorems (`>= 95` total across 6 modules), `0` `sorry`, `0` warnings, and standard axioms `[propext, Classical.choice, Quot.sound]` only.
- **P2 (Clean-Panel Efficiency Gain):** On unflooded natural panels (`RB2 Full/Skew`, `RB1 Full/Skew`, `Pref-Sets` natural regimes), `HBP-SRB` / `CR-HBP-SRB` improves over 1-step `SRB-Spec` (closing >= 50% of the clean `RB1` gap) while matching or beating `SVD` on `RB2` and `Natural Skew`.
- **P3 (100% Flood Immunity Retained):** On all clone and polarity/adversarial flood regimes (`RB2 WeakClone/PolarityFlood`, `RB1 AdvFlood`, `JB-GPT4o WeakClone/AdvFlood`, `Pref-Sets AdvFlood`), `HBP-SRB` / `CR-HBP-SRB` stays within `<= 2 pp` of or beats `SRB-Spec` and beats `SVD`/`SML`/`Factor-EM` by `>= 25 pp` ($p_{\mathrm{Holm}} < 10^{-10}$).
- **P4 (Real-LLM Diversity Floor & $K_{\mathrm{eff}}$ Saturation):** Across real `RB2` ($K=174$), `Pref-Sets` ($K \ge 50$), `RB1` ($K=52$), and `JudgeBench` ($K=33$), empirical $K_{\mathrm{eff}}(K_{\max}) \ll K_{\max}$ (specifically $K_{\mathrm{eff}} < 15$ on `RB2` despite $K=174$), $\rho_{\text{within}} > \rho_{\text{across}} > 0.15$, and cross-family-diverse sampling reaches higher accuracy at small $K$ than within-family-first sampling.
- **P5 (Real Anchor Calibration):** On real `RB2` and `Pref-Sets`, human anchor floor-estimation median relative error decreases monotonically as anchor size $m$ grows from `10` to `200`.
