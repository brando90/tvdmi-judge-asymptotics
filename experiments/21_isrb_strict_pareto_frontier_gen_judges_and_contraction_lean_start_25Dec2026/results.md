# Experiment 21 Results Pointer

- **Full Report:** [RESULTS_EXP21_ORAL_BESTPAPER_12-25-2026.md](RESULTS_EXP21_ORAL_BESTPAPER_12-25-2026.md)
- **Two-Stage `agy` QA Report:** [QA_REPORT_12-25-2026.md](QA_REPORT_12-25-2026.md) (`Stage 2 VERDICT: PASS`, **`8.5/10`** Strong Accept)
- **Headline Summary:**
  - `CR-HBP-SRB` (unified damped Iterated Power-$p$, `p=6, T=5, alpha=0.75, tau0=0.10, gamma=0.5`): **`0.7273` clean / `0.7105` flood** (strictly Pareto-dominates `CR-SRB-Spec`, `CR-HBP (soft-thr)`, `CR-HC-Bal`, `CR-LW(a_hat)`, and `CR-SVD`; `RB2 WeakClone` `0.639 -> 0.701` raw / `0.646 -> 0.708` `CR-`).
  - `14` Frontier 2025 Generative LLMs (`RB2`, `N=1,763`): $K_{\mathrm{eff}}^{\mathrm{var}} = \mathbf{2.90}$; `188`-judge Cross-Paradigm Fusion (`174` RMs + `14` Gen LLMs): $K_{\mathrm{eff}}^{\mathrm{var}} = \mathbf{3.00}$ ($\rho_{\mathrm{RM}\leftrightarrow\mathrm{Gen}}=0.232$).
  - `28`-Generative-Only `JudgeBench`: `0.714/0.717` under `AdvFlood` vs `SVD`/`EM` `0.229–0.283` (`p_Holm <= 7.0e-20`).
  - Strictly Held-Out `AlpacaEval Best-of-16` RLHF (`5` input RMs, `UltraRM-13b` held out, `N=805×16`): `SRB-Spec +0.452 z`, `HBP-SRB +0.414 z` (`17.1%` #1 top-1 match); under `K=20` Cost-Clone Flood, `SVD`/`SML`/`EM` collapse to `-0.181 to -0.184 z` (`97%` hijacked) while `SRB-Spec +0.450 z` and `HBP-SRB +0.413 z` stay invariant.
  - Lean 4: **`112/112`** public theorems across `7` modules (`0` `sorry`, `0` warnings, standard axioms only).
