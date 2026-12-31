# Experiment 25 Live Results Ledger

> **Correction · 12-30-2026 capacity snapshot.** All 16 distances to the step-120 output are nonincreasing over ten steps up to tolerance 10⁻¹⁰. The late Jacobian does not certify the claimed rate. [Experiment 26](../26_local_contraction_certificates_start_30Dec2026/results.md) finds two violations and [Experiment 27](../27_certified_pilot_entry_start_30Dec2026/results.md) proves convergence for four fixed problems. At the 12-30-2026 Wave 4 cutoff, Wave 4 staged the corrected [Study 25-C](ROLLOUT_CHECKS_12-30-2026.md) runner, then aborted the launch when Compel Experiment 10 occupied all ten mercury2 GPUs. No 25-C outcome existed at that cutoff. This supersedes the earlier trust region and runner claims.
>
> **Study 25-C status · 12-31-2026.** Complete at `54d09d7`: 21/21 policy evaluations and 4,200/4,200 held-out outcomes. 0/4 primary comparisons were confirmed.

**Status:** Complete. Study 25-C met 0 of four primary comparisons. The online sentiment experiment is separate from the eight-benchmark study.
**Last updated:** 12-31-2026 15:33 CST
**Pre-Registration Freeze Commit (ICML Rigor 12):** `ed625a6e672235ab80b7a78744b5b4ff87934073` (`2026-12-30T01:39:32Z`, committed to `origin/main` prior to `results/` generation)
**Readable Detailed Report:** [`RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md`](RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md)
**Companion Google Doc (Rule 92):** <https://docs.google.com/document/d/1No5yEhPoQYr3f-jQCng2O1orzcTIa5ztBlvEna7B_fM/edit>

## Phase Table

| Phase | Description | Status | Evidence / Verified Numbers |
|---|---|---|---|
| P0 | Live SNAP + Sherlock GPU audit & `mercury2` hardware preflight | DONE | `0/24` empty 80 GB+ SNAP GPUs (`skampere1/2/3` `24/24` busy at `80%–100%`; `ilc` no `infolab` Slurm assoc + `20+` pending); Sherlock `64` job entries (~100 tasks) pending at `100/100` `gpu` QOS cap; `mercury1` `10/10` busy. Zero-data synthetic hardware benchmark on `mercury2` verified `Qwen/Qwen2.5-7B-Instruct` (`bf16` + LoRA `r=16` on 2× RTX A4000: `2.21s`/step, `11.22 + 10.31 = 21.53 GB` peak VRAM, explicit left-pad `position_ids` `bf16` TV diff `0.0184` vs. `0.651–0.974` in withdrawn Exp 23). |
| P1 | Pre-registration freeze (`PREREG.md` + `ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md`) & Lean 4 Module #10 (`SphereContractionAndSign.lean`) | DONE | Freeze commit `ed625a6` pushed before running data experiments; `lake build` `3,296/3,296` jobs (`0` errors, `0` warnings, `0` `sorry`, `151/151` theorems across `10` modules, standard axioms `[propext, Classical.choice, Quot.sound]`). |
| P2 | Study 25-A (`N=28,133` items across all `8` real benchmarks, `13` regimes × `13` `CR-` methods), Study 25-B ($F_a \in \{1..12\} \times 5$ seeds on `RB2`), & Study 25-D (`16` real panels trajectory diagnostic) | DONE | **`H25-A1` CONFIRMED (`6/6` tests `p_Holm = 0.0469 <= 0.05`, `8/8` bench wins):** guard-free `CR-HBP-SRB (no guard, p=6)` achieves `0.6935 / 0.6859 / 0.6484` at $\rho\in\{0.95,0.90,0.85\}$ vs. `CR-Guard-Only SVD` `0.3378 / 0.3360 / 0.3385` (`+31.0 to +35.6` pp) and `CR-Dedup+EM` `0.3469 / 0.3404 / 0.3447` (`+30.4 to +34.7` pp). **`H25-A2` CONFIRMED:** Stage 2 (`0.7273`) beats Stage-1 Pilot (`0.7064`) by `+2.09` pp macro (`[+0.62, +3.52]` cluster CI; `+1.98` pp pooled, $p=2.75\times 10^{-34}$). **`H25-A3`:** beats `CR-Block-ICC BLUE` (`0.7143`) by `+1.31` pp Clean ($p=0.0234$) & `+0.31` pp Nat. Skew (`0.7207` vs `0.7176`). **Study 25-B:** exact Sybil transition $F_a^\star = 10$ (Protocol B1) and $F_a^\star = 7$ (Protocol B2 non-reused). **Study 25-D:** `16/16` panels pass the numerical proxy check. It gives no proof of contraction. |
| P3 | Qwen2.5-7B-Instruct policy training with correlated judges | COMPLETE | 21/21 policy evaluations, 4,200/4,200 held-out generations and 108/108 curve rows validated. 0/4 primary comparisons confirmed. |
| P4 | Manuscript update (`main.pdf` strict 8p body + `main_arxiv.pdf`), Rule 93 `mega_tech_report.pdf`, Ranked `README.md`, Honest Venue/Award Assessment | DONE | Updated `139 -> 151` Lean theorems (`10` modules), Section 2/4/5/6/7 + Appendix A/B/E (`fig5_subthreshold_sybil_jacobian.pdf`), `25_prereg_8bench_subthreshold_sybil_and_sphere_lean.tex`, Ranked `README.md` (`Exps 00–25`), and `HONEST_ICML2027_READINESS_AND_AWARD_ASSESSMENT_12-29-2026.md`. |
| P5 | Deterministic verification (`verify_numbers.py` + `pytest` + `git diff --check`) + Light QA (`agy` `gemini-4-carbon-high`, `1 model, 1 stage`) + `agent-sync` + Companion Doc + `[RUN DONE]` email | DONE | Light QA (`1 model, 1 stage`, `qa_logs/agy_light_qa_12-29-2026.txt`: `0` Critical, `4` Major `M1–M4`, `7` Minor `m1–m7`) all fixed & verified; `60/60` `verify_numbers.py` + `9/9` `pytest` + `lake build` (`3,296/3,296`, `0` warnings) PASS. |

## Headline Numbers Summary (Studies 25-A, 25-B, 25-D)

| Regime / Metric (`N = 28,133` items across `8` benchmarks) | `CR-Naive SVD` | `CR-Guard-Only SVD (0.985)` | `CR-Dedup(0.985)+EM` | `CR-Pilot Only (p=6)` | `CR-Block-ICC BLUE` | `CR-HBP-SRB (no guard, p=4)` | **`CR-HBP-SRB (no guard, p=6)`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Clean (8-bench macro)** | 0.7267 | 0.7268 | **0.7280** | 0.7064 | 0.7143 | 0.7235 | **0.7273** |
| **Nat. Skew (Exp 20/21 matched)** | 0.7131 | 0.7135 | 0.7113 | 0.7038 | 0.7176 | **0.7228** | **0.7207** |
| **Guard-Visible Flood ($\rho=0.997$)** | 0.3334 | 0.6960 | 0.6960 | 0.6862 | 0.6934 | **0.6990** | **0.6985** |
| **Sub-Threshold Flood ($\rho=0.98$)** | 0.3337 | 0.3285 | 0.6960 | 0.6880 | 0.6936 | 0.6968 | **0.6996** |
| **Sub-Threshold Flood ($\rho=0.95$)** | 0.3378 | 0.3378 | 0.3469 | 0.6882 | **0.6938** | 0.6923 | **0.6935** |
| **Sub-Threshold Flood ($\rho=0.90$)** | 0.3360 | 0.3360 | 0.3404 | 0.6900 | **0.6902** | 0.6894 | 0.6859 |
| **Sub-Threshold Flood ($\rho=0.85$)** | 0.3385 | 0.3385 | 0.3447 | 0.6833 | **0.6859** | 0.6753 | 0.6484 |
| **Sub-Threshold Flood ($\rho=0.75$)** | 0.3368 | 0.3368 | 0.3433 | 0.3787 | 0.4039 | **0.5592** | 0.3699 |

## Study 25-C · 12-31-2026

**The study did not establish superiority over all four comparators.** The classifier rated 68.00% of outputs positive with power-six weighting, 70.33% with equal weighting and 73.50% with the base model. 0/4 comparisons met both registered criteria. The endpoint measures a sentiment classifier's preference for positive text. It does not measure factual accuracy, helpfulness or human preference.

### What changed when judges shared errors?

We trained Qwen2.5-7B-Instruct on movie review continuations with five sentiment judges plus 15 noisy copies of the first judge’s score with the sign reversed. We compared four ways of combining their scores, two policies trained on the evaluation classifier and the untrained model. The primary method was HBP-SRB without a guard, using power six. Mean pairwise clone correlations ranged from 0.8995 to 0.9036 across seeds. The largest absolute calibration correlation was 0.9567, below the 0.985 guard threshold. The guard never activated. Both singular value decomposition (SVD) policies have identical outcomes on all 600 seed-prompt pairs. Separate bootstrap draws explain their slightly different interval endpoints.

Each difference below is power six minus the named comparator in percentage points. A comparison requires positive gains for all three seeds and a two-sided Holm-adjusted p value at most 0.05 across four paired signed-rank tests.

| Comparator | Difference | 95% interval | Seeds positive | Raw p | Holm p | Confirmed |
|---|---:|---:|---:|---:|---:|---|
| Uniform mean | -2.33 | [-4.67, +0.00] | 0/3 | 0.047422 | 0.14226 | No |
| Naive SVD | +0.50 | [-1.50, +2.50] | 2/3 | 0.70485 | 1 | No |
| Guarded SVD | +0.50 | [-1.33, +2.50] | 2/3 | 0.70485 | 1 | No |
| Base model | -5.50 | [-8.67, -2.67] | 0/3 | 0.00055302 | 0.0022121 | No |

Each policy produced one continuation per seed on the same 200 held-out IMDb prompts. We averaged binary outcomes across seeds for each prompt and resampled the 200 prompts 2,000 times. The intervals condition on these three seeds. Treating all 4,200 generations as independent would overstate precision.

| Policy | Positive (%) | Across-seed SD (points) | Prompt 95% interval (%) | Mean KL per token |
|---|---:|---:|---:|---:|
| Base model | 73.50 | 1.32 | 68.00 to 79.00 | 0.0000 |
| Uniform mean | 70.33 | 2.08 | 64.67 to 75.83 | 0.0108 |
| Naive SVD | 67.50 | 1.80 | 61.50 to 72.84 | 0.0620 |
| Guarded SVD | 67.50 | 1.80 | 61.50 to 73.17 | 0.0620 |
| Power six | 68.00 | 1.32 | 61.83 to 73.67 | 0.0533 |
| Oracle probability | 76.83 | 0.76 | 71.33 to 82.00 | 0.0906 |
| Oracle logit | 77.83 | 1.04 | 72.33 to 83.00 | 0.1069 |

A win means the SieBERT positive-class probability on the review prefix and continuation exceeded 0.5. KL denotes the estimated Kullback–Leibler divergence from the base policy. Training on the classifier logit instead of its probability changed the positive rate by +1.00 points (95% interval [-1.17, +3.17], p = 0.37057) and mean positive probability by +1.06 points (95% interval [-1.08, +3.23], p = 0.013137). These two secondary tests are descriptive. Both oracle policies directly optimize the evaluation classifier.

### Reproduction and limits

The [registration](PREREG.md) at ed625a6 preceded training. The [rollout corrections](ROLLOUT_CHECKS_12-30-2026.md) preceded the first attempt. That attempt exhausted memory after calibration and base evaluation, before its first optimizer update. [01798c9](https://github.com/brando90/tvdmi-judge-asymptotics/commit/01798c9) scored two rows at a time and recomputed activations during backward propagation. Sampling and the full 24-completion update remained unchanged. This implementation can change floating-point rounding. The final analysis uses the fresh three-seed run only.

Each training policy used 25 updates per seed, six prompts per update and four samples per prompt. The run used seeds 42, 137 and 2026 on three pairs of 16 GiB RTX A4000s on mercury2. All 21 evaluations, 4,200 prompt records and 108 training-curve rows validated. Metadata omits text samples and preserves source and released [hashes](results/study25c/sha256.json). From this directory run `python3 validate25c.py results/study25c` with NumPy to independently check the tables, paired tests, intervals and decisions. No model calls are needed.

[Full estimates](results/study25c/exp25c_hypothesis_tests.json) · [Policy table](results/study25c/exp25c_qwen7b_grpo_table_3seeds.csv) · [Per-seed results](results/study25c/exp25c_qwen7b_grpo_seed_summaries.csv) · [Run history](CKPT_wave4.md)

**TLDR-end:** [tvdmi-judge-asymptotics: Study 25-C] The classifier rated 68.00% of outputs positive with power-six weighting, 70.33% with equal weighting and 73.50% with the base model. 0/4 comparisons met both registered criteria. The study did not establish superiority over all four comparators.
