# Experiment 22: Primitive-Parameter $O(1/F)$ Contraction, Exact Normalized BLUE Excess-Variance Lean 4 Proofs, Real Gold-Label RLHF KL-Goodhart Curves, and 5-Seed Stability (`12-25-2026`)

- **Date:** `12-25-2026`
- **Goal:** Close the remaining theoretical and empirical gaps keeping the ICML 2027 paper at `8.5/10` (`ff92031`) at **`$0.00` paid API spend**:
  1. **Lean 4 Module #8 (`TvdmiJudge/PrimitiveContraction.lean`, `15` new public theorems -> `127/127` across `8` modules):**
     - **Theorem T10a:** Exact Gauss–Markov zero-first-order orthogonality ($\Delta^\top \Sigma_E w^\star = 0$), exact Pythagorean excess-variance identity $\Var(\hat w^\top S) - \Var(w^{\star\top} S) = \Delta^\top \Sigma_E \Delta \ge 0$, and normalized block-BLUE excess-variance rate $O(\frac{K_{\max}^2 C_\Delta^2 \eta_n^2}{F})$ decaying strictly faster than $\mathcal{I}^{-1} = O(1/F)$.
     - **Theorem T10b:** Primitive-parameter proof of local contractivity $L_{\mathrm{prim}} = C_{\mathrm{prim}} / F < 1$ (clone-count invariant, eliminating the black-box $L < 1$ assumption in Theorem 4.7(1)!).
     - **Theorem T10c:** Exact Kantorovich interior-$\rho_f$ BLUE variance ratio bound $\Var(\hat Z^{\mathrm{approx}}) \le \frac{(r_{\max}+r_{\min})^2}{4 r_{\min} r_{\max}} \Var(\hat Z^{\mathrm{BLUE}})$ (exact `1` at $\rho_f \in \{0,1\}$ or equal family ratios).
  2. **Empirical Validation Suite (`run_exp22_suite.py`):**
     - Primitive $O(1/F)$ contraction law verification across $F \in \{4, 8, 16, 32, 64\}$ & clone multiplicity $M \in \{1, 5, 20, 50\}$ plus direct empirical $\hat L_{\mathrm{emp}} < 1$ on all 8 real benchmarks.
     - **Real Gold-Label RLHF KL-Regularized Goodhart Curves** on `RewardBench 2` (`1,753 × 4 = 7,012` generations, ZERO RM proxy!) + strictly held-out `AlpacaEval / Tulu-13B` Best-of-16 KL-Goodhart curves (`12,880` generations) + transparent 4-suite Best-of-16 table (`28,320` generations).
     - 5-seed CV stability audit (`seeds 42..46`) + Hill-gated interior-BLUE ablation.
  3. **Figure 4 + ICML 2027 8-Page Manuscript Upgrade + 2-Stage Fresh-Context `agy` QA (`VERDICT: PASS`).**
