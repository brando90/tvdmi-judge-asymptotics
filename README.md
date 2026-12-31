# Reference-Free Evaluation with Judge Ensembles: Scaling Laws, Consistency Proofs and Lean 4 (TVD-MI)

> **TLDR (12-29-2026, Wave 2 Pre-Registered Update)**
> - **What it is:** a research repo on reference-free evaluation with judge ensembles (scoring with TVD-MI, Total Variation Distance–Mutual Information): does the aggregated score converge to a gold target as the number of judges $K$ grows, at what rate, and when does it break (dependent, cloned, or adversarial judges, or shared confounders)?
> - **Status:** Lean 4.29.0 formalization (**`151` machine-checked theorems across `10` modules**, including new [`SphereContractionAndSign.lean`](experiments/00_lean_formalization/lean/TvdmiJudge/SphereContractionAndSign.lean), zero `sorry`, zero warnings, standard axioms `[propext, Classical.choice, Quot.sound]`); real-LLM validation across **8 real multi-model benchmarks (`24` regimes, `28,133` items)** including aligned non-tie `RewardBench 2` (`N=1,753` of `1,865`, `K=174` RMs + `14` frontier 2025 generative LLMs + retrospective `188`-judge error-correlation fusion), `RewardBench v1` (`K=52`), `JudgeBench` (`33` GPT-4o, `28`-gen-only, `5` Claude-3.5), 4 `Pref-Sets` human benchmarks (`K=58`, `22,775` pairs), offline KL-reweighted RLHF curves on `RB2` (`7,012` gens) & held-out `AlpacaEval` Best-of-16 (`12,880` gens), zero-shot OOD flood transfer (`RB2` 5-domain LODO & `4×4 Pref-Sets`), and **Exp 25 pre-registered (`PREREG.md` freeze `ed625a6`) all-8-benchmark sub-threshold clone & `CR-Block-ICC BLUE` suite + 12-integer Sybil grid + 16-panel sphere trust-ball verification** (`guard-free CR-HBP-SRB (no guard, p=6)` `0.648–0.693` across $\rho_{\mathrm{clone}}\in\{0.85,0.90,0.95\}$ vs. collapsed `CR-Guard-Only SVD` / `CR-Dedup+EM` `0.336–0.347`, `+30.4–35.6` pp macro across all 8 benchmarks, `8/8` bench wins, $p_{\mathrm{Holm}}=0.0469$; beats `CR-Pilot Only` by `+2.09` pp clean and `CR-Block-ICC BLUE` by `+1.31` pp clean; exact Sybil transition $F_a^\star=10$ on Exp-23 grid and $F_a^\star=7$ under non-reused standardized latents; `16/16` real panels inside Lean 4 sphere trust ball; bug-free 3-seed `Qwen/Qwen2.5-7B-Instruct` online GRPO pre-registered and staged for uncrowded GPUs). Strict 8-page ICML 2027 submission (`latex_paper/icml2027/main.pdf`: `0` Type-3 fonts, `0` overfull hboxes, `0` undef refs, `0` anonymity leaks, mandatory AI Disclosure on p. 9), named arXiv preprint (`main_arxiv.pdf`), chronological Mega Tech Report (`latex_paper/mega_tech_report/mega_tech_report.pdf`), ICML 2027 p-hacking & pre-registration form draft (`docs/ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md`), and updated honest assessment (`docs/HONEST_ICML2027_READINESS_AND_AWARD_ASSESSMENT_12-29-2026.md`: **ICML 2027 `6.5–7.0/10` Solid Weak Accept ~55%–65%; TMLR Strong Accept `8.3–8.8/10` ~90%–95%; Best Paper Award NO `<0.2%`**).
> - **Where things are:** `experiments/` (`00` Lean 4, `01`–`25` empirical/theoretical experiments, roadmap in `experiments/README.md`), `theory/assumptions.md`, `latex_paper/icml2027/main.tex` & `main_arxiv.pdf`, `latex_paper/mega_tech_report/mega_tech_report.pdf`, `docs/HONEST_ICML2027_READINESS_AND_AWARD_ASSESSMENT_12-29-2026.md`, `docs/ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md`, `CLAUDE.md`, and `AGENTS.md`.

[Experiment 26](experiments/26_local_contraction_certificates_start_30Dec2026) tests whether iterative judge aggregation converges locally under dependence by bounding the full damped update.

[Experiment 27](experiments/27_certified_pilot_entry_start_30Dec2026) tests whether iteration from the pilot reaches the certified neighborhoods.

## Ranked Experiment Impact Leaderboard (Sorted Highest-to-Lowest by ICML 2027 Paper Value)

> **Purpose (Vacation Decision Guide):** Every experiment (`Exp 00`–`Exp 25`) is ranked and strictly sorted highest-to-lowest by marginal acceptance/award impact for the strict 8-page ICML 2027 submission so you can decide at a glance what stays in the main body, what belongs in the appendix/rebuttal, and what is superseded or withdrawn.

### Tier 1 — Must-Include in Main Body (Paper Backbone)

| Rank | Exp | Impact | Verified Headline Numbers | Placement | Rationale (Why Reviewers Care) |
|---:|---|---:|---|---|---|
| **1** | [`25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean`](experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026) | **9.7/10** | Pre-registered (`PREREG.md` freeze `ed625a6`, ICML Rigor 12) all-8-benchmark (`28,133` items) sub-threshold clone & `CR-Block-ICC BLUE` suite (`6/6` `H25-A1` tests pass $p_{\mathrm{Holm}}=0.0469$: guard-free `CR-HBP-SRB` `0.648–0.693` vs. `CR-Guard-Only SVD` / `CR-Dedup+EM` `0.336–0.347`, `+30.4–35.6` pp, `8/8` bench wins; `+2.09` pp clean over `CR-Pilot Only`; `+1.31` pp clean over `CR-Block-ICC BLUE`); exact 12-integer Sybil transition ($F_a^\star=10$ B1, $F_a^\star=7$ B2); `SphereContractionAndSign.lean` (`+12` thms $\rightarrow$ `151` total) verified on `16/16` real panels. | **Main Body (Sec 2, 4, 5, 6) + App. A, B, E (Fig 5, Table 6)** | Prospectively pre-registers and generalizes sub-threshold clone immunity to all `8` benchmarks (`28,133` items) with cluster + item CIs, closes the post-standardization unit-sphere contraction (`C4`) and eigengap sign (`C2`) Lean gaps, and pinpoints the exact integer Sybil boundary. |
| **2** | [`20_hbp_srb_exact_blue_real_human_prefs_and_diversity_floor`](experiments/20_hbp_srb_exact_blue_real_human_prefs_and_diversity_floor_start_25Dec2026) | **9.6/10** | Population Gauss–Markov BLUE $w_j^\star \propto a_f / [\psi_f(1+(K_f-1)\rho_f)]$; `8` real benchmarks (`24` regimes, `28,133` items); real centered $K_{\mathrm{eff}}^{\mathrm{var}}=2.88\text{--}11.95$; zero-synthetic Natural Skew wins ($p_{\mathrm{Holm}}\le 1.1\times 10^{-6}$). | **Main Body (Sec 4 & 6, Tables 2–3, Figs 1–2)** | Delivers the paper's population BLUE benchmark and its strongest empirical diagnosis: severe real-world $K_{\mathrm{eff}}^{\mathrm{var}}$ collapse across `28,133` human/benchmark preference items. |
| **3** | [`24_icml2027_audit_dual_family_qa_mega_report_and_hardening`](experiments/24_icml2027_audit_dual_family_qa_mega_report_and_hardening_start_28Dec2026) | **9.5/10** | Opposite-family ICML 2027 SAC audit closure (`C1–C8` + `M1–M12`), 4-suite `Pref-Sets` sub-threshold ablation (`22,775` pairs: `0.673–0.716` vs. `0.390–0.413`, `+28–32` pp), reproducible 4-judge sign counterexample (`C2`), withdrawal of buggy single-seed GPT-2 GRPO (`C6`), `0` Type-3 fonts, `0` overfulls, AI Disclosure. | **Main Body (Sec 4 & 6) + App. E** | Eliminated every submission-blocking mathematical overclaim, buggy GRPO claim, and ICML format violation caught by opposite-family review. |
| **4** | [`00_lean_formalization`](experiments/00_lean_formalization) | **9.4/10** | **`151/151` theorems across `10` Lean 4.29.0 modules**, `0` `sorry`, `0` warnings, standard axioms only (`3,296` `lake build` jobs), with honest end-to-end vs. structured-hypothesis scope table. | **Main Body (Sec 5, Table 1)** | Major formal-verification differentiator for ICML reviewers now covering variational TVD bounds, population BLUE, conditional $O(1/F)$ contraction, and unit-sphere post-standardization contraction. |
| **5** | [`21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean`](experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026) | **9.3/10** | Unified damped Iterated Power-$p$ `CR-HBP-SRB` (`0.7273` clean / `0.7105` flood; matches `CR-SML`/`CR-EM` within `0.08` pp clean while gaining `+33.4–33.8` pp on floods); `14` frontier 2025 Gen LLMs ($K_{\mathrm{eff}}^{\mathrm{var}}=2.90$) + retrospective `188`-judge fusion ($3.00$); `28`-gen-only `JudgeBench`. | **Main Body (Sec 4 & 6, Alg 1, Fig 2C)** | Refutes the "RMs aren't generative LLMs" objection by showing frontier 2025 LLMs hit the same $K_{\mathrm{eff}}\approx 2.9$ wall, and unifies Stage 2 into Algorithm 1. |
| **6** | [`22_primitive_contraction_blue_excess_var_lean_and_rlhf_kl_goodhart`](experiments/22_primitive_contraction_blue_excess_var_lean_and_rlhf_kl_goodhart_start_25Dec2026) | **8.8/10** | `PrimitiveContraction.lean` (T10a/b/c: zero-first-order BLUE excess variance $O(1/F)$, conditional primitive $L_{\mathrm{prim}}<1$, Kantorovich ratio); offline KL-reweighted RLHF curves on reference-labeled `RB2` (`7,012` gens); 4-suite BoN-16 (`28,320` gens); raw 5-seed `HBP-SRB` CV std $\le 0.0012$. | **Main Body (Sec 4 & 6) + App. B (Fig 4)** | Demonstrates flood-invariant offline RLHF Goodhart protection on real benchmark reference labels and checks 5-seed split stability. |
| **7** | [`19_icml2027_bulletproofing_theory_lean_baselines_natural_panels`](experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026) | **8.6/10** | `UnsupervisedRBSpec.lean` (T1–T5: weighted Gram peer-contrast identity, $O(1/F)$ conditional variance, $pK\varepsilon_R$, $\sum a_j/m_j$ sign condition, elite gap); apples-to-apples `CR-` parity against `9` external baselines. | **Main Body (Sec 2, 4, 6) + App. B (Table 4)** | Establishes the linear peer-contrast Gram bridge and rigorous `CR-` apples-to-apples baseline protocol. |
| **8** | [`18_judge_diversity_information_assumption`](experiments/18_judge_diversity_information_assumption_start_30Nov2026) | **8.5/10** | Two-term Diversity–Information law $\mathrm{MSE}(K)=F+(\sigma^2-F)/K$, linear dark-knowledge floor, and exact second-moment observational equivalence (identical pairwise corr `0.687` hides `0.425` relative MSE floor). | **Main Body (Sec 3, Thm 3.3) + App. D** | Supplies the paper's sharpest conceptual impossibility result: pairwise second moments alone cannot certify $F=0$ without human anchors. |
| **9** | [`23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard`](experiments/23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard_start_27Dec2026) | **8.1/10** | Lean Module #9 (`CoupledContraction.lean`, T11 conditional coupled contraction); numerical column-space $(z\mapsto z')$ Jacobians $\rho(J_{\mathrm{col}})\in[0.290,0.744]<1$ (`8/8` real suites); zero-shot OOD flood transfer (`RB2` 5-dom `0.656`, `4×4 Pref-Sets` `0.607`). *(Single-seed GPT-2 GRPO withdrawn in Exp 24; coarse Sybil grid superseded by Exp 25-B's exact 12-integer 5-seed sweep.)* | **Main Body (Sec 4–6) + App. B (Fig 5D, Table 6)** | Provides real-panel column-space Jacobians and zero-shot cross-domain OOD flood transfer. |
| **10** | [`15_shrinkage_partial_confounders_and_multifactor_lean`](experiments/15_shrinkage_partial_confounders_and_multifactor_lean_start_21Nov2026) | **7.9/10** | Residualized shrinkage `SRB-Spec`, partial-proxy confounder floor $(1-r^2)c^2v_W$, rank-$r$ Davis–Kahan (`0/10,500` violations), and measure-theoretic TVD bounds (`MultiFactorContinuous.lean`). | **Main Body (Sec 4, Thm 4.7) + App. C** | Completes the confounder-residualization and multi-factor perturbation theory underlying `CR-HBP-SRB`. |

### Tier 2 — High-Value Appendix & Rebuttal Ammo

| Rank | Exp | Impact | Verified Headline Numbers | Placement | Rationale (Why Reviewers Care) |
|---:|---|---:|---|---|---|
| **11** | [`14_affine_calibration_rewardbench2_and_confounder_em`](experiments/14_affine_calibration_rewardbench2_and_confounder_em_start_21Nov2026) | **7.6/10** | `ICC(A,1) < ICC(C,1)` bias gap; $m=20$ anchors cut MAE `1.130 -> 0.370` ($p=4.3\times 10^{-18}$); `CR-RB-Spec` length-confounder resilience (`0.577` vs `0.276`). | **Appendix C + Sec 4 Thm 4.7(2)** | Essential quantitative evidence for anchor calibration and scale bias; cleanly summarized in Appendix C. |
| **12** | [`13_real_llm_validation_hierarchical_rb_spectral_theory_and_lean`](experiments/13_real_llm_validation_hierarchical_rb_spectral_theory_and_lean_start_21Nov2026) | **7.4/10** | `NewTheory.lean` (injection blindness, double-centering, $1/F$); `SummEval` prompt-copying (`0.485` > best system `0.328`) & flood Spearman (`+0.703` vs `-0.500` SVD). | **Main Body (Sec 2 Thms) + App. C** | Concrete demonstration of prompt-copying blindness on real `SummEval` data; empirical tables belong in Appendix C. |
| **13** | [`12_repo_audit_bugfixes_and_next_theory_roadmap`](experiments/12_repo_audit_bugfixes_and_next_theory_roadmap_start_21Nov2026) | **7.0/10** | Corrected $1/\beta$ slopes (`R^2 >= 0.997`), split-sample cross-fitting null bias (`+0.006`, $p=0.448$, $K^\star=8$), and oriented peer TVD-MI verification. | **Main Body (Sec 3 Thms) + App. C** | Clean synthetic validation of Section 3's two-axis $(K,n)$ and split-sample theorems. |
| **14** | [`01`–`05` Core Synthetic Scaling Suite](experiments/README.md) | **6.5/10** | Controlled 500-rep Monte Carlo checks for Theorems 1–3, equicorrelated variance floor, and adversarial breakdown $\delta^\star = 2\gamma/(1+2\gamma)$. | **Appendix C (summary)** | Confirms exact synthetic rate exponents; keep concise in Appendix C so main-body space goes to real multi-LLM ecosystems. |

### Tier 3 — Historical / Diagnostic / Process-Only (Do Not Spend Main-Body Space)

| Rank | Exp | Impact | Status / Role | Placement | Rationale (Why Not Main Body) |
|---:|---|---:|---|---|---|
| **15** | [`06`–`11` Early Synthetic Extensions](experiments/README.md) | **4.5/10** | Early synthetic proxies, Bradley–Terry, diversity heuristics, finite-sample concentration diagnostics. | **Repo-Only** | Fully superseded by real-LLM benchmarks (`Exps 18–25`) and exact Lean 4 theorems (`Exp 00`). |
| **16** | [`16_mega_qa_repo_audit_and_reconciliation`](experiments/16_mega_qa_repo_audit_and_reconciliation_start_23Nov2026) & [`17_cross_company_mega_qa_and_collaborator_brief`](experiments/17_cross_company_mega_qa_and_collaborator_brief_start_23Nov2026) | **N/A (QA)** | Historical 3-stage Mega QA & cross-company (`Codex`/`Claude`) audit logs + collaborator brief. | **Repo-Only (QA Audit Trail)** | Internal quality-assurance milestones (superseded by Exps 24–25 dual-family & Light QA), not paper experiments. |

This repository studies the mathematics of reference-free evaluation with judge
ensembles, with a focus on Total Variation Distance–Mutual Information
(TVD-MI) and related judge-aggregation methods.

The core question is simple:

> As we increase the number of judges, can a reference-free evaluation signal
> converge to a gold or oracle target? If so, at what rate, under what
> assumptions, and with what failure modes?

This repo has three main goals:

1. **Scaling laws**
   Measure how evaluation error changes as the number of judges grows.

2. **Consistency theory**
   Prove when and why aggregated judge-based scores converge to a gold target.

3. **Lean 4 formalization**
   Formalize the setup, definitions, and core theorems in Lean 4 so the main
   results can be machine-checked.

## Core variables

- **K**: number of judges in the ensemble
  This is the main scaling parameter.

- **n**: number of items, tasks, or examples
  This is the sample-size parameter used to estimate population quantities and
  validate empirical scaling laws.

- **m**: number of pairwise comparisons per item
  Relevant when the evaluation protocol is pairwise.

- **rho**: dependence between judges
  Higher dependence means fewer effectively independent judges.

- **delta**: fraction of adversarial judges
  This controls robustness and possible impossibility regimes.

A good way to read this project is:

- increase **K** to study asymptotic consistency,
- increase **n** to estimate the error curve reliably,
- track **rho** and **delta** to understand when scaling helps and when it
  breaks.

## Main hypotheses

- As **K** increases, aggregate error decreases, ideally following a scaling
  law of the form

  `Error(K) ~ K^{-alpha}`

- Under suitable assumptions on judge quality, diversity, and dependence, the
  aggregated score converges to a gold or oracle target as `K -> infinity`.

- When a nontrivial fraction **delta** of judges is adversarial, there may be
  sharp robustness thresholds or impossibility results.

## What this repository contains

- `latex_paper/icml2027/`
  Primary ICML 2027 submission (`main.pdf`, strict 8-page main body) and named arXiv preprint (`main_arxiv.pdf`), plus historical `latex_paper/neurips/`.

- `experiments/`
  Numbered experiment folders (`00`–`25`), each self-contained with a README, scripts, results, and QA logs.
  See `experiments/README.md` for the full experiment catalog.

- `experiments/00_lean_formalization/lean/`
  Lean 4.29.0 sources and pinned toolchain for all ten proof modules (`151` machine-checked theorems, zero `sorry`, standard axioms only).

- `notes/`
  Working notes, open problems, and design decisions (future)

- `CLAUDE.md`
  Agent instructions and project conventions

## Planned outputs

- a theory paper on asymptotic consistency for judge ensembles
- an empirical paper on scaling laws for reference-free evaluation
- Lean 4 definitions and machine-checked proofs for the core theorems

## Current focus

- formalize the evaluation setup and target metric
- define the judge ensemble model and aggregation rule
- state the consistency theorem with explicit assumptions
- characterize or estimate the scaling-law exponent `alpha`
- analyze dependence, diversity, and adversarial judges
- formalize the core results in Lean 4

## One-sentence summary

This repository is about making reference-free evaluation mathematically
precise, empirically testable, and formally verifiable.

## Citation

If you find this repository, mathematical derivations, Lean 4 formalization, or `RB-Spec TVD-MI` experiments useful, please cite:

```bibtex
@misc{miranda2026tvdmijudgeasymptotics,
  title  = {Asymptotic Consistency of Reference-Free Evaluation with TVD-MI Judge Ensembles},
  author = {Miranda, Brando and Koyejo, Sanmi},
  year   = {2026},
  url    = {https://github.com/brando90/tvdmi-judge-asymptotics},
  note   = {Preprint and Lean 4 formalization}
}
```

## TODO

- [ ] **TODO (Authorship):** Ask Rylan Schaeffer if he wants to be an author on this paper/project, and update the paper author list and BibTeX citation above accordingly.
