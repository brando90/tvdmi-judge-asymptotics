# Protocol & Pre-Registered Predictions — Experiment 21 (`12-25-2026`)

## 1. Frozen Unified `HBP-SRB` Specification
Frozen before running Experiment 21:
- **Stage 1 (Flood-safe pilot):** `RB-Spec` with `power = 6.0` and Theorem T4 sign orientation `sign(sum(v0))`.
- **Stage 2 (Iterated Power-$p$ Block-Precision, `T = 5` damped steps):**
  - Residual correlation `R_res` on `E = C_std - outer(z, a)`.
  - Unified power-$p$ effective mass `m_eff = max(1, sum(|R_res|^6), sum(|R0| > 0.985))` (zero artificial `0.15` floor, zero `softThr` interior downward bias!).
  - Tempered precision weight `v = (a / ((1 - 0.75) + 0.75 * max(1 - a^2, 0.10))) / m_eff`, anchored to `dot(C_std @ v, z0) >= 0`, damped `z <- std(0.5 * z + 0.5 * std(C_std @ v))`.
- **Evaluation:** `seed = 42`, train-only 5-fold CV, `2,000`-rep bootstrap 95% CIs, half-tie `0.5`, exact Holm–Bonferroni `p_Holm`, full `CR-` length-residualized parity.

## 2. Falsifiable Predictions
- **P1 (Lean 4 T9):** `TvdmiJudge/ConvergenceRates.lean` compiles with `>= 14` new theorems (`>= 112` total across 7 modules), `0` `sorry`, `0` warnings, standard axioms `[propext, Classical.choice, Quot.sound]` only.
- **P2 (Strict Pareto Dominance):** Unified `CR-HBP-SRB` strictly beats 1-step `CR-SRB-Spec`, `CR-HBP-SRB (soft-thr)`, `CR-HC-Bal`, `CR-LW-GLS(a_hat)`, `CR-Vanilla RB-Spec`, `CR-Naive SVD`, and `CR-SML` on **both** 8-benchmark Mean Clean accuracy and 9-regime Mean Flood accuracy simultaneously, eliminating the `-5.9 pp` `RB2 WeakClone` drop.
- **P3 (Empirical Contraction):** Step norm `||z^(t) - z^(t-1)||_2` contracts monotonically across iterations `t = 1..10` on all 8 real benchmarks (confirming Theorem T9a).
- **P4 (Frontier 2025 Generative LLMs):** Across `14` Frontier 2025 Generative LLM judges on `RewardBench 2` (`N=1,763`), centered $K_{\mathrm{eff}}^{\mathrm{var}} < 4.0$ and within-provider correlation exceeds cross-provider correlation ($\rho_{\mathrm{in}} > \rho_{\mathrm{out}}$).
- **P5 (Downstream Best-of-16 RLHF):** On `AlpacaEval Best-of-16` with naturally inverted `beaver-cost` (and cloned cost floods), `HBP-SRB` matches strong-RM selection (`UltraRM-13b`) and avoids `beaver-cost` inversion where `Uniform`/`SVD` degrade.
