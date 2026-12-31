# ICML 2027 statistical disclosure · 12-30-2026

**Doc link:** [Current results](https://docs.google.com/document/d/1No5yEhPoQYr3f-jQCng2O1orzcTIa5ztBlvEna7B_fM/edit)

**TLDR:** Answer **Yes** to the new-data question. Leave the optional anonymous registration field empty unless an eligible, genuinely prospective anonymous record exists.

## Answer for the present manuscript

**Yes.** Our statistical analyses include simulations and synthetic perturbations of previously released judge scores. We simulate shared errors and inject correlated, inverted judges and coordinated groups into public benchmark panels. We use existing reference labels and did not collect new human ratings for these studies. Earlier analyses informed the selection of attack settings. We distinguish the planned comparisons from exploratory comparisons and deterministic mathematical checks.

## Submission notes for the authors

The [ICML announcement of 12-28-2026](https://blog.icml.cc/2026/12/28/introducing-protections-against-p-hacking-and-llm-based-p-hacking/) includes simulated data. The optional field is separate. A repository timestamp documents internal chronology, and linking this named repository would reveal authorship. No prospective anonymous registration has been verified. Do not file a retrospective plan for completed analyses as if it preceded them. The [earlier draft](https://github.com/brando90/tvdmi-judge-asymptotics/blob/1471932/docs/ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md) is historical. Its unsupported power estimate is withdrawn.

| Study | What was known and when | Reporting scope |
|---|---|---|
| 01–24 | Includes exploratory public-panel analyses, synthetic experiments and [18's dated predictions](../experiments/18_judge_diversity_information_assumption_start_30Nov2026/results.md). Study 24 explored similar attacks on four suites. | Disclose the exploratory history and the withdrawn single-seed GPT-2 run. |
| [25-A/B](https://github.com/brando90/tvdmi-judge-asymptotics/blob/ed625a6/experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/PREREG.md) | The complete grids and tests were specified before these runs on familiar benchmarks. | Six primary benchmark-level signed-rank comparisons, Holm correction across six. Eight benchmarks share judges. The five-seed attack crossings describe the tested grid only. |
| [25-C](../experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results.md) | Plan at ed625a6. Rollout corrections before running. Memory repair at 01798c9 after initial calibration and base evaluation, before any optimizer update. | 12-31-2026. Three fresh seeds, 21 evaluations and 4,200 newly generated continuations. 0/4 primary comparisons passed. Classifier outcomes are a proxy. |
| 25-D | Post-formalization trajectory diagnostics. | A late Jacobian does not prove a uniform rate. |
| [26](https://github.com/brando90/tvdmi-judge-asymptotics/blob/72e4cbf/experiments/26_local_contraction_certificates_start_30Dec2026/PREREG.md) | Prespecified deterministic reanalysis of the 16 recorded trajectories and four reconstructed cases. | Two failed rate predictions. Local invariant boxes for four fixed inputs. |
| [27](https://github.com/brando90/tvdmi-judge-asymptotics/blob/62edf44/experiments/27_certified_pilot_entry_start_30Dec2026/PREREG.md) | Motivated by 26, frozen before propagating these trajectories. The recorded hash has one extra leading zero. The runner checks identical bytes. | Four certified entries. No independent replication, new training, sampling p-values or inferential intervals. |
| [28](https://github.com/brando90/tvdmi-judge-asymptotics/blob/07111cb/experiments/28_label_free_block_icc_hbp_selector_start_30Dec2026/PREREG.md) | Motivated by the Study 25-A gap at correlation 0.85. Switch cuts and three tests frozen before Experiment 28 scores. | H28-1, H28-2 and H28-3 not confirmed. Same eight panels and constructed clones. |

**Study 25-A construction.** The freeze specifies up to 12 representatives, but its parenthesis assumes 12 on GPT-4o. The [saved panels](../experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results/exp25a_8bench_subthreshold_all.csv) contain eight representatives on GPT-4o and five on Claude-3.5. The other six use twelve. With 24 copies on those six, the adversarial share is 24/36, so the freeze's claim of over 70% everywhere was incorrect. The grid comprises 11 clone correlations, clean and natural skew. The comparisons against residual clustering under attack and against power four are descriptive. No change to the original plans.
