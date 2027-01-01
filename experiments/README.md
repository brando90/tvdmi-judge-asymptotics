# Experiments

This directory contains all experiments for the TVD-MI judge asymptotics
project. Each experiment is in a numbered folder. Run each experiment from
its own folder.

## Shared utilities

`utils.py` — shared across all experiments. Provides:
- `make_joint_distribution(d, correlation)` — discretized bivariate Gaussian
- `compute_true_tvd(P_UV, P_U, P_V)` — exact TVD on a grid
- `optimal_critic(P_UV, P_U, P_V)` — Bayes-optimal binary critic h*
- `compute_delta(h, P_UV, P_U, P_V)` — Δ_c(h) for a given critic
- `fit_power_law(K_vals, errors, allow_negative_alpha=False)` — fit error = aK^{-α} + b
- `fit_loglog_power_law(K_vals, errors, k_min=8)` — pure log-log OLS without free offset artifact
- `compute_local_elasticity(K_vals, rmse_vals, k_lo=16, k_hi=256)` — unclipped local scaling elasticity
- `fit_exponential_decay(K_vals, errors)` — fit error = a·exp(-bK) + c
- Consistent matplotlib styling and color palette

## Notation

- **K**: number of judges (sweep: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
- **n**: samples per judge for estimation (sweep: 50, 100, 500, 1000, 5000)
- **ρ**: pairwise inter-judge correlation (sweep: 0, 0.01, 0.05, 0.1, 0.3, 0.5, 0.8)
- **δ**: fraction of adversarial judges (sweep: 0, 0.05, 0.1, 0.2, 0.3, 0.45)
- **γ**: per-judge competence margin above chance (sweep: 0.01, 0.05, 0.1, 0.2, 0.4)
- **β**: near-optimal witness mass geometry (sweep: 0.5, 1, 2, 4)
- **τ(c)**: ground-truth TVD-MI value

Use 500 Monte Carlo repetitions per configuration unless noted otherwise.

## Experiment plan

| # | Name | Tests | X-axis | Y-axis | Expected shape |
|---|------|-------|--------|--------|----------------|
| 00 | Lean formalization | — | — | — | Machine-checked proofs |
| 01 | Random-witness scaling | Theorem 1 | K (log) | Gap (log) | Slope = −1/β |
| 02 | Consensus scaling | Theorem 2 | K (linear) | Gap (log) | Straight line, slope = −2γ² |
| 03 | Two-axis decomposition | Theorem 3 | K × n grid | Gap | Heatmap, two error sources |
| 04 | Diversity & dependence | Variance formula | K (log) | RMSE (log) | Slope −0.5 then floor at √(σ²ρ) |
| 05 | Adversarial robustness | Breakdown threshold | δ | Gap | Phase transition at δ* = 2γ/(1+2γ) |
| 06 | Synthetic LLM-judge proxy | Simulated judge scaling | K | Corr with gold | Power-law or exponential |
| 07 | Aggregation rules | Comparison | K | Error | Method-dependent |
| 08 | TVD-MI score estimator | Bias/variance | K, n | MSE | Decreasing |
| 09 | Pairwise comparisons | Bradley-Terry | K, m | Ranking error | Decreasing |
| 10 | Diversity metrics | Correlation | Diversity | α | Predictive |
| 11 | Finite-sample bounds | Concentration | K | Bound vs error | Tight/loose |
| 12 | `12_repo_audit_bugfixes_and_next_theory_roadmap_start_21Nov2026` | Repo audit & fixes | K, B, rho, delta | Gap / RMSE / bias | Corrected `1/beta`, split-sample `K*`, oriented peer TVD-MI |
| 13 | `13_real_llm_validation_hierarchical_rb_spectral_theory_and_lean_start_21Nov2026` | Real-LLM & Lean `NewTheory` | M clones, delta, budget | Spearman / Acc / ICC(A,1) | Known-family `1/F` bound and empirical clone resistance on SummEval and MT-Bench |
| 14 | `14_affine_calibration_rewardbench2_and_confounder_em_start_21Nov2026` | Calibration, RB2, Confounders, Davis–Kahan | m anchors, c confounder, n samples | ICC(A,1) / ECE / Acc / sin^2(theta) | Bias-calibrated ICC agreement, `RB2` natural clones/cost inversion, `CR-RB-Spec`, `O(1/n)` sin^2 decay |
| 15 | `15_shrinkage_partial_confounders_and_multifactor_lean_start_21Nov2026` | `SRB-Spec`, `JudgeBench`, partial proxies `r`, rank-`r` & measure Lean | shrinkage alpha, proxy corr r, rank r, n prompts | Best-of-4 / JudgeBench Acc, `(1-r^2)c^2 v_W` floor, rank-`r` sin^2 | Residualized shrinkage `SRB-Spec` closes clean gap & stays flood-safe; `33`-judge `JudgeBench`; partial-proxy MSE matches Lean `(1-r^2)`; rank-`r` & measure-theoretic TVD bounds |
| 16 | `16_mega_qa_repo_audit_and_reconciliation_start_23Nov2026` | 3-stage sequential `agy` Mega QA audit | Three Gemini stages after the requested Claude models hit quota | Correctness, Lean 4 (`66` thms), Paper (`main`/`arxiv`), Structural RAMP/erosion | All critical/major findings reconciled, deterministic Lean/Python/PDF/anonymity/secret checks clean on `main` |
| 17 | `17_cross_company_mega_qa_and_collaborator_brief_start_23Nov2026` | Cross-company Mega QA & collaborator summary slide | Stages 1–3 (`Codex` -> `Claude` -> `Codex`) | Full repo audit + 1-page summary slide + verified Sanmi/Henry B email | Review findings and sign-off for the orchestrator’s publication and email steps |
| 18 | `18_judge_diversity_information_assumption_start_30Nov2026` | Shared-error floor, coverage & non-verifiability of diversity | `omega`, `K`, anchor `n` | MSE, `K_eff`, excess CE/RPS/TVD | `15/17` pre-registered checks pass; identical pairwise corr (`0.687`) hides `0.425` relative MSE floor |
| 19 | `19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026` | ICML 2027 bulletproofing: `UnsupervisedRBSpec.lean` (`77` thms), 5-benchmark `CR-` parity suite, ICML 2027 PDF & 2-stage `agy` QA | `K=174` RB2, `K=52` RB1, `33+5` JB, `p`/`tau0`/small-`n` | Held-out 5-fold CV Acc (`CR-` parity), Holm–Bonferroni `p_Holm` | `77/77` Lean axioms; `SRB-Spec`/`CR-SRB` flood-immune vs 9 external baselines; Stage 2 `agy` QA `PASS` (**7.5/10** ICML 2027) |
| 20 | `20_hbp_srb_exact_blue_real_human_prefs_and_diversity_floor_start_25Dec2026` | Exact Hierarchical BLUE (`HBP-SRB`), `HierarchicalBlue.lean` (`98` thms), Real Human `Pref-Sets` (`K=58`, `22,775` pairs), Real-LLM $K_{\mathrm{eff}}^{\mathrm{var}}$ saturation & 2-stage `agy` QA | `8` real benchmarks (`24` regimes, `28,133` items), `CR-` parity, `m`-anchors, `T` iters | 5-fold CV Acc, $K_{\mathrm{eff}}^{\mathrm{var}}$, $p_{\mathrm{Holm}}$, runtime | `98/98` Lean axioms; real $K_{\mathrm{eff}}^{\mathrm{var}} = 2.88\text{--}11.95$; zero-synthetic Natural Skew wins ($p_{\mathrm{Holm}} \le 5.2\times 10^{-17}$); 8-p ICML PDF; Stage 2 `agy` QA `PASS` (**8.2/10** Strong Accept) |
| 21 | `21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026` | Unified damped Iterated Power-$p$ `HBP-SRB`, `ConvergenceRates.lean` (`112` thms), `14` Frontier 2025 Gen LLMs + `188`-judge fusion, `28`-gen `JudgeBench`, strictly held-out `AlpacaEval` BoN-16 RLHF & 2-stage `agy` QA | `8` benchmarks (`24` regimes), `14` frontier LLMs, `188`-judge fusion, `805×16` BoN, `t=1..10` | 5-fold CV Acc (`CR-` Pareto), $K_{\mathrm{eff}}^{\mathrm{var}}$, held-out UltraRM $z$, step RMSD | `112/112` Lean axioms (`0` warnings); strict `CR-` Pareto dominance (`0.7273/0.7105`); `14` Gen LLMs $K_{\mathrm{eff}}^{\mathrm{var}}=2.90$, `188` fused $3.00$; held-out BoN flood invariance; Stage 2 `agy` QA `PASS` (**8.5/10** Strong Accept) |
| 22 | `22_primitive_contraction_blue_excess_var_lean_and_rlhf_kl_goodhart_start_25Dec2026` | `PrimitiveContraction.lean` (`127` thms: T10a/b/c), exact $K\times K$ Jacobian $O(1/F)$ contraction, reference-labeled `RB2` & 4-suite `Best-of-16` RLHF KL-Goodhart curves, 5-seed CV, Hill-BLUE ablation & 2-stage `agy` QA | `F=4..64 × M=1..50`, `8` real benchmarks, `7,012` RB2 gens, `28,320` BoN gens, 5 seeds | Exact $\rho(J)$/$\|J\|_2$, Ref Win-Rate vs $\sqrt{\mathrm{KL}}$, held-out UltraRM $z$, 5-seed std | `127/127` Lean axioms (`0` warnings); $\rho(J),\|J\|_2<1$ on 8/8 real benchmarks; `HBP-SRB` #1 on all 4 reference-labeled RB2 RLHF regimes; 5-seed std $\le 0.0012$; strict 8-p ICML PDF; Stage 2 `agy` QA `PASS` (**8.7/10** Strong Accept) |
| 23 | `23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard_start_27Dec2026` | `CoupledContraction.lean` (`139` thms across `9` modules: T11), numerical column-space $(z\mapsto z')$ Jacobians, zero-shot OOD (`RB2` 5-domain LODO & `4×4 Pref-Sets`), Sybil splitting ($F_a\in\{1,2,3,4,6,8,12\}$), ranked root `README.md` leaderboard *(single-seed GPT-2 GRPO withdrawn from ICML submission in Exp 24 due to C6 `position_ids`/RNG bug)* | `8` real benchmarks, `5`-dom LODO, `4×4` OOD, $F_a\in\{1..12\}$ | Column-space $\rho(J_{\mathrm{col}})$, OOD Clean/Flood Acc, Sybil Acc | `139/139` Lean axioms (`0` warnings); $\rho(J_{\mathrm{col}})\in[0.290,0.744]<1$ on `8/8` real suites; OOD Flood #1 (`0.656`/`0.607`); Sybil flip in $(8, 12]$ |
| 24 | `24_icml2027_audit_dual_family_qa_mega_report_and_hardening_start_28Dec2026` | Opposite-family ICML 2027 SAC QA (`personal-codex` `gpt-6.3-astra high` + `agy` `gemini-4-carbon-high`), decisive 11-method `Pref-Sets` sub-threshold clone ablation (`Guard-Only SVD`, `Dedup+EM`, `Pilot Only`, guard-free `HBP-SRB`, `True-Family BLUE`), C2 counterexample verification, PDF hardening (`0` Type-3 fonts, `0` overfulls, AI Disclosure), Rule 93 `mega_tech_report.pdf`, `verify_numbers.py` + `pytest` | 4 `Pref-Sets` suites (`22,775` pairs), $\rho_{\mathrm{clone}}\in[0.60,0.997]$ | Macro 5-fold `CR-` CV Acc, deterministic verification gates | Guard-free `CR-HBP-SRB` beats `CR-Guard-Only SVD` & `CR-Dedup(0.985)+EM` by `+28–32` pp on sub-threshold clones ($\rho\in[0.75,0.97]$: `0.673–0.716` vs `0.390–0.413`) and Stage 2 beats Stage-1 pilot by `+2.03` pp clean (`0.7025` vs `0.6821`); all 8 Codex C1–C8 blockers closed |
| 25 | [25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026](25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026) | Clone attacks, Sybil grid, recorded trajectories and 7B training | Eight benchmarks and five attack seeds | Accuracy and distances | Six primary clone comparisons passed. See 26 for the rate correction. [Study 25-C](25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results.md) met 0/4 primary comparisons (12-31-2026). |
| 26 | [26_local_contraction_certificates_start_30Dec2026](26_local_contraction_certificates_start_30Dec2026) | Local convergence under judge dependence | 16 trajectories and four JudgeBench panels | Rate violations and certified boxes | Conditional |
| 27 | [27_certified_pilot_entry_start_30Dec2026](27_certified_pilot_entry_start_30Dec2026) | Entry from pilot | Four fixed panels | First certified step | Within 200 updates |
| 28 | [28_label_free_block_icc_hbp_selector_start_30Dec2026](28_label_free_block_icc_hbp_selector_start_30Dec2026) | Label-free switch between clustering and power-six | Eight panels, 28,133 items | Macro accuracy | H28-1, H28-2 and H28-3 fail |
| 29 | [29_study25c_status_consistency_start_31Dec2026](29_study25c_status_consistency_start_31Dec2026) | Whether Study 25-C notes match the completed record of 21 policy evaluations | Published notes and summary JSON at `54d09d7` | Stale status claims and verdict consistency | Checker passed and 14/14 implementation tests passed |
| 30 | [30_study25c_paired_prompt_changes_start_01Jan2027](30_study25c_paired_prompt_changes_start_01Jan2027) | Can the average hide offsetting changes under power-six weighting? | 200 shared prompts, three seeds and seven released policies | Paired classifier gains, losses and probability differences | Retrospective diagnostic |

Experiments 01–05 are the core synthetic experiments that directly validate
the theorems. Experiment 06 simulates judge scores. Experiments 07–11 are
secondary extensions. Experiments 13–15 evaluate released benchmark data.

## Adding a new experiment

1. Create the next numbered folder: `NN_short_name/`.
2. Write a `README.md` inside it describing the goal, hypothesis, method,
   and expected output.
3. Implement the experiment as a standalone Python script.
4. Store results in a `results/` subfolder (gitignored if large).
