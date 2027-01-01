# When does adding more judges help reference-free evaluation?

**Doc link:** [Dated results and assessment](https://docs.google.com/document/d/1No5yEhPoQYr3f-jQCng2O1orzcTIa5ztBlvEna7B_fM/edit) · [Anonymous paper](latex_paper/icml2027/main.pdf) · [Named preprint](latex_paper/icml2027/main_arxiv.pdf) · [Technical report](latex_paper/mega_tech_report/mega_tech_report.pdf)

**TLDR · 12-30-2026.** On 1,753 RewardBench 2 prompts, 174 reward models provide the variance reduction of just 2.88 independent judges. Downweighting correlated votes helps against noisy copies. At copy correlation 0.85, however, residual clustering scores 68.6% against 64.8% for the guard-free power-six estimator. A frozen label-free switch keeps 68.4% at 0.85 and loses 1.21 points on clean panels.

## ICML 2027 main track · 6.5/10 · Award NO

**Research verdict.** The results support submission as a theory and evaluation paper after author and manuscript review. The online test found a 5.50 percentage point drop in positive sentiment relative to the base model (95% interval −8.67 to −2.67). This classifier outcome cannot establish general alignment. Award odds are below 1% in my judgment, an uncalibrated estimate. The strongest results concern shared-error limits and explicit failures under controlled attacks. The eight benchmarks share judges, the attacks are constructed, and the strongest alternative sometimes wins.

**What changed on 12-30-2026.** Wave 4 could not start Study 25-C: Compel Experiment 10 occupied all ten mercury2 A4000s, and no 80 GB SNAP GPU was idle. [Experiment 28](experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026/results.md) then tested a frozen label-free switch between residual clustering and power-six refinement on the same eight panels. The switch scores 0.6840 at correlation 0.85 and 0.7152 on clean panels against 0.7273. H28-1, H28-2 and H28-3 are not confirmed. [Experiment 26](experiments/26_local_contraction_certificates_start_30Dec2026/results.md) and [Experiment 27](experiments/27_certified_pilot_entry_start_30Dec2026/results.md) remain the Wave 3 rate and entry results.

**Online training · 12-31-2026.** [Study 25-C](experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results.md) trained Qwen2.5-7B-Instruct on review continuations using 20 judges, 15 of them noisy inverted copies of one judge. The classifier rated 68.00% of outputs positive with power-six weighting, 70.33% with equal weighting and 73.50% with the base model. 0/4 comparisons met both registered criteria. The study did not establish superiority over all four comparators. All 21 evaluations used the same 200 prompts across three seeds. A sentiment classifier is a limited proxy for human preference.

[Statistical disclosure and plan history](docs/ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md) · [Experiment index](experiments/README.md) · [Lean sources](experiments/00_lean_formalization/lean)

[Experiment 30](experiments/30_study25c_paired_prompt_changes_start_01Jan2027) examines power-six weighting under correlated judges. It asks whether the average rate of positive sentiment classifications hides gains on some prompt–seed pairs and losses on others.

## Ranked evidence · 12-30-2026

Ranked by relevance to the current claims. The commit links identify evidence snapshots. Intervals are 95% when reported. Exact calculations and software checks have no sampling p-value. Other rows without intervals or tests are descriptive. Historical cases illustrate the archived grids and carry no confirmatory weight. The same items recur across studies. Do not add their sample sizes.

| Rank | Experiment Folder & Commit | Reviewer Objection Tested | Measured Result (n, CI/p) | Section/Appendix Placement |
|---:|---|---|---|---|
| 1 | [25 prereg 7b grpo 8bench subthreshold sybil and sphere lean](experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026) · [1471932](https://github.com/brando90/tvdmi-judge-asymptotics/commit/147193203aca83e56506379fd5b6ea921fa4db6f) | Do approximate copies evade duplicate filtering? | 8 benchmarks, 28,133 items. +30.4 to +35.6 pp vs two threshold defenses, Holm p = 0.046875 across six tests. Residual clustering wins at 0.85. Study 25-C completed 21/21 evaluations and met 0/4 primary comparisons. | §6, Fig. 3A–B, App. B–C |
| 2 | [28 label free block icc hbp selector](experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026) · [13663f0](https://github.com/brando90/tvdmi-judge-asymptotics/commit/13663f017619732b77184d1a6c9af14bc4af0b7b) | Can a label-free switch choose clustering or power-six? | 8 benchmarks, 28,133 items, 240 folds. Switch 0.6840 at 0.85 vs 0.6484; clean 0.7152 vs 0.7273. H28-1 Holm p = 0.4375, not confirmed. H28-2 cluster CI [−0.0221, −0.0036], not confirmed. H28-3 cluster CI lower bound −0.0126, not confirmed. | §6, App. C |
| 3 | [26 local contraction certificates](experiments/26_local_contraction_certificates_start_30Dec2026) · [dbf9da5](https://github.com/brando90/tvdmi-judge-asymptotics/commit/dbf9da5e658622324469729831ee232166fc8468) | Does a late Jacobian certify early progress? | 2/32 windows fail on 2/16 panels. Four local boxes pass among four fixed problems, 36 radius checks. | §4, §6, Fig. 3C, App. C |
| 4 | [27 certified pilot entry](experiments/27_certified_pilot_entry_start_30Dec2026) · [a4253b0](https://github.com/brando90/tvdmi-judge-asymptotics/commit/a4253b0b05b639d1ff9c0f068c29cfdff601c7ee) | Can the stored pilot reach a proven neighborhood? | 4/4 first enter at 30, 27, 89 and 22 updates. 0/4 by step five. 172 enclosures. | §6, Fig. 3D, App. C |
| 5 | [20 hbp srb exact blue real human prefs and diversity floor](experiments/20_hbp_srb_exact_blue_real_human_prefs_and_diversity_floor_start_25Dec2026) · [f56584a](https://github.com/brando90/tvdmi-judge-asymptotics/commit/f56584af23fa1e64888dd3beb87321cabf977b14) | How much independent information is in a large panel? | 8 benchmarks, 28,133 items. Centered effective size 2.88–11.95. Natural skew on HH gives 0.633 vs 0.622, Holm p ≤ 1.1×10⁻⁶. | §§4, 6 |
| 6 | [18 judge diversity information assumption](experiments/18_judge_diversity_information_assumption_start_30Nov2026) · [8252d62](https://github.com/brando90/tvdmi-judge-asymptotics/commit/8252d629910527e4b735c34b415368e58c9f4dbd) | Can pairwise agreement rule out a shared error floor? | 15/17 predictions passed. Matched second moments hide relative error 0.425 at 1,024 judges. | §3, App. E |
| 7 | [00 lean formalization](experiments/00_lean_formalization) · [a4253b0](https://github.com/brando90/tvdmi-judge-asymptotics/commit/a4253b0b05b639d1ff9c0f068c29cfdff601c7ee) | Which mathematical steps are checked? | 153/153 Lean declarations in 11 modules. Three standard axioms. The numerical enclosures are separate. | §5, Table 1 |
| 8 | [21 isrb strict pareto frontier gen judges and contraction lean](experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026) · [ff92031](https://github.com/brando90/tvdmi-judge-asymptotics/commit/ff920311a2a50131c26111a539a89e64847bcfcf) | Does the information limit also affect generative judges? | 1,753 prompts. Effective size 2.90 for 14 generative judges and 3.00 for all 188. | §6, App. B |
| 9 | [24 icml2027 audit dual family qa mega report and hardening](experiments/24_icml2027_audit_dual_family_qa_mega_report_and_hardening_start_28Dec2026) · [fe45f28](https://github.com/brando90/tvdmi-judge-asymptotics/commit/fe45f28773bea10800623145320c01b2383c66a3) | Can a positive weighted loading still orient the pilot incorrectly? | 4-judge example. Loading sum +0.1822, projected orientation −0.634. Earlier GPT-2 claim withdrawn. | §4, App. C |
| 10 | [23 coupled contraction live grpo ood sybil and readme leaderboard](experiments/23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard_start_27Dec2026) · [e9fad09](https://github.com/brando90/tvdmi-judge-asymptotics/commit/e9fad09f70dad5028cff2a047d81e0663e9be354) | Do weights transfer under flooding? | 5 held-out domains average 0.656. The 4×4 preference transfer grid averages 0.607. Offline evidence only. | §6, App. B |
| 11 | [22 primitive contraction blue excess var lean and rlhf kl goodhart](experiments/22_primitive_contraction_blue_excess_var_lean_and_rlhf_kl_goodhart_start_25Dec2026) · [e3c3951](https://github.com/brando90/tvdmi-judge-asymptotics/commit/e3c3951df03cab0a9a78c830ba475a656c820de2) | Does offline reweighting preserve reference reward? | 7,012 RewardBench 2 candidates. Flooded accuracy range 0.701–0.797. No online inference. | §6, App. B |
| 12 | [19 icml2027 bulletproofing theory lean baselines natural panels](experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026) · [8d52d3f](https://github.com/brando90/tvdmi-judge-asymptotics/commit/8d52d3f5306e4327c63de929578b0aeb660db275) | Were methods compared with the same length adjustment? | Five benchmarks in the initial parity suite and five checked algebraic results T1–T5. | §§2, 4, App. B |
| 13 | [15 shrinkage partial confounders and multifactor lean](experiments/15_shrinkage_partial_confounders_and_multifactor_lean_start_21Nov2026) · [12c0771](https://github.com/brando90/tvdmi-judge-asymptotics/commit/12c0771365a4f6b43ad7374e01277771b5394665) | Does a weak confounder proxy leave residual bias? | 500 repetitions, maximum discrepancy 0.022. Zero perturbation bound violations in 10,500 checks. | §4, App. D |
| 14 | [13 real llm validation hierarchical rb spectral theory and lean](experiments/13_real_llm_validation_hierarchical_rb_spectral_theory_and_lean_start_21Nov2026) · [12c0771](https://github.com/brando90/tvdmi-judge-asymptotics/commit/12c0771365a4f6b43ad7374e01277771b5394665) | Can copying the input score well? | 100 articles × 16 systems. Copying scores 0.485 vs best system 0.328. Flood Spearman 0.703 [0.673, 0.732]. | §2, App. D |
| 15 | [14 affine calibration rewardbench2 and confounder em](experiments/14_affine_calibration_rewardbench2_and_confounder_em_start_21Nov2026) · [12c0771](https://github.com/brando90/tvdmi-judge-asymptotics/commit/12c0771365a4f6b43ad7374e01277771b5394665) | Do a few reference anchors help calibration? | 200 splits. With 20 anchors MAE falls from 1.130 to 0.370. The p = 4.27×10⁻¹⁸ test uses 10 anchors. | App. D |
| 16 | [12 repo audit bugfixes and next theory roadmap](experiments/12_repo_audit_bugfixes_and_next_theory_roadmap_start_21Nov2026) · [12c0771](https://github.com/brando90/tvdmi-judge-asymptotics/commit/12c0771365a4f6b43ad7374e01277771b5394665) | Did selection bias distort synthetic scaling? | 500 repetitions. Split-sample null bias +0.006 [−0.006, 0.018], p = 0.448. | §3, App. D |
| 17 | [04 diversity dependence](experiments/04_diversity_dependence) · [5093d15](https://github.com/brando90/tvdmi-judge-asymptotics/commit/5093d15a7c0b3675608ba2b0f4b0156e9e3073da) | Does the reported exponent measure total error? | 20 seeds × 1,000 repetitions. Local elasticity falls from 0.50 to approximately zero as dependence rises. | §3, refit note |
| 18 | [05 adversarial robustness](experiments/05_adversarial_robustness) · [6820a39](https://github.com/brando90/tvdmi-judge-asymptotics/commit/6820a393f3ae308054b35ac4869cde12991960af) | Where does adversarial consensus fail? | 28 binary cells. At K = 1,024 the mean gap switches from +0.094 to −0.157 between 15% and 20% adversaries. | Synthetic archive |
| 19 | [03 two axis decomposition](experiments/03_two_axis_decomposition) · [6820a39](https://github.com/brando90/tvdmi-judge-asymptotics/commit/6820a393f3ae308054b35ac4869cde12991960af) | How do judge and sample counts interact? | 25 cells × 200 repetitions. At n = 5,000 the reported gap falls from 0.0741 to 0.0038 as K rises from 4 to 64. | Synthetic archive |
| 20 | [01 basic scaling law](experiments/01_basic_scaling_law) · [6820a39](https://github.com/brando90/tvdmi-judge-asymptotics/commit/6820a393f3ae308054b35ac4869cde12991960af) | Did the first witness model reproduce the predicted slope? | 4 fits. At β = 0.5 the fitted 0.517 misses 2.0. Use the corrected study 12. | Superseded, App. D |
| 21 | [02 consensus scaling](experiments/02_consensus_scaling) · [cd96e44](https://github.com/brando90/tvdmi-judge-asymptotics/commit/cd96e4471ca851ea59555c5c38e473b4e5510c62) | How close is the original consensus fit? | 5 fits. At γ = 0.01, fitted γ was 0.0356 despite R² = 0.988. | Synthetic archive |
| 22 | [11 finite sample bounds](experiments/11_finite_sample_bounds) · [6820a39](https://github.com/brando90/tvdmi-judge-asymptotics/commit/6820a393f3ae308054b35ac4869cde12991960af) | Are finite-sample bounds tight? | 20 combined cells. At K = 4 and n = 50 the bound is 0.610 vs observed mean 0.0099. | Synthetic archive |
| 23 | [10 diversity metrics](experiments/10_diversity_metrics) · [6820a39](https://github.com/brando90/tvdmi-judge-asymptotics/commit/6820a393f3ae308054b35ac4869cde12991960af) | Does disagreement predict the fitted exponent? | 27 settings. Pearson r = −0.600 for disagreement vs exponent. | Synthetic archive |
| 24 | [09 pairwise comparisons](experiments/09_pairwise_comparisons) · [cd96e44](https://github.com/brando90/tvdmi-judge-asymptotics/commit/cd96e4471ca851ea59555c5c38e473b4e5510c62) | Can sparse comparisons recover rankings? | 576 cells. Bradley–Terry mean Kendall τ = 0.0855 at γ = 1, K = 1, m = 10. | Synthetic archive |
| 25 | [08 tvd mi score](experiments/08_tvd_mi_score) · [cd96e44](https://github.com/brando90/tvdmi-judge-asymptotics/commit/cd96e4471ca851ea59555c5c38e473b4e5510c62) | How large is plug-in bias at small n? | 196 cells. At K = 1 and n = 50, bias 0.5704 and MSE 0.3284. | Synthetic archive |
| 26 | [07 aggregation rules](experiments/07_aggregation_rules) · [6820a39](https://github.com/brando90/tvdmi-judge-asymptotics/commit/6820a393f3ae308054b35ac4869cde12991960af) | Does voting scale under independent errors? | 18 method/scenario fits. Independent majority exponent 0.142, R² = 0.954. | Synthetic archive |
| 27 | [06 llm judges](experiments/06_llm_judges) · [6820a39](https://github.com/brando90/tvdmi-judge-asymptotics/commit/6820a393f3ae308054b35ac4869cde12991960af) | What did the early simulated proxy establish? | 3 fits. Mean aggregation exponent 0.779, R² = 0.999. Synthetic judges only. | Synthetic archive |
| 28 | [17 cross company mega qa and collaborator brief](experiments/17_cross_company_mega_qa_and_collaborator_brief_start_23Nov2026) · [2cbc17d](https://github.com/brando90/tvdmi-judge-asymptotics/commit/2cbc17d0e669e59af341584cd4e8a5744294ff2c) | Was there a cross-model audit? | Three historical review stages. No new sample or hypothesis test. | Audit archive |
| 29 | [16 mega qa repo audit and reconciliation](experiments/16_mega_qa_repo_audit_and_reconciliation_start_23Nov2026) · [12c0771](https://github.com/brando90/tvdmi-judge-asymptotics/commit/12c0771365a4f6b43ad7374e01277771b5394665) | Were earlier inconsistencies logged? | Three historical review stages. No new sample or hypothesis test. | Audit archive |

## Research question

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
  Numbered experiment folders (`00`–`27`) with code, results and supporting evidence.
  See `experiments/README.md` for the full experiment catalog.

- `experiments/00_lean_formalization/lean/`
  Lean 4.29.0 sources and pinned toolchain for all eleven proof modules (`153` machine-checked theorems, zero `sorry`, standard axioms only).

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
