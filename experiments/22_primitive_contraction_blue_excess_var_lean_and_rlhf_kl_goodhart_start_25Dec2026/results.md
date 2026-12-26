# Experiment 22 Results Pointer

- **Full Report:** [RESULTS_EXP22_BESTPAPER_12-25-2026.md](RESULTS_EXP22_BESTPAPER_12-25-2026.md)
- **Two-Stage `agy` QA Report:** [QA_REPORT_12-25-2026.md](QA_REPORT_12-25-2026.md) (`Stage 2 VERDICT: PASS`, **`8.7/10`** Strong Accept — 95% Accept, 60% Spotlight, 24% Oral, 7% Best Paper)
- **Headline Summary:**
  - Lean 4 Module #8 (`TvdmiJudge/PrimitiveContraction.lean`): **`127/127`** public theorems across `8` modules (`0` `sorry`, `0` warnings, standard axioms only) — exact zero-first-order BLUE orthogonality & $O(1/F)$ normalized excess variance (T10a), primitive-parameter $L_{\mathrm{prim}}=C_{\mathrm{prim}}/F<1$ clone-invariant contraction (T10b), and Kantorovich interior-$\rho_f$ BLUE variance ratio (T10c).
  - Exact $K \times K$ Stage-2 Jacobians: $\rho(J)\in[0.197,0.759]<1$ and $\|J\|_2\in[0.210,0.852]<1$ across all 8 real benchmarks (`OpenAI Summarize` $\|J\|_\infty=1.227$ honestly reported); synthetic $\rho(J)$ halves $0.592\to 0.043$ ($M=1$) and stays $\le 0.295$ ($M=50$).
  - Real Gold-Label RLHF KL-Goodhart Curves (`RewardBench 2`, `7,012` gens, ZERO RM proxy): `HBP-SRB` climbs monotonically to **#1 on all 4 regimes** (`0.766` Full, `0.797` Nat. Skew, `0.701` WeakClone, `0.710` PolFlood) vs `SVD`/`SML`/`EM` plunging to `0.185–0.312`.
  - Raw 5-seed CV (`42..46`) std `<= 0.0012` across all 6 core clean/flood regimes; complete 4-suite Best-of-16 RLHF table (`28,320` gens) & balanced Hill-BLUE ablation reported transparently.
