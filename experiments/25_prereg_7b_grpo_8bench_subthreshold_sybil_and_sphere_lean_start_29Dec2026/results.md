# Experiment 25 Live Results Ledger

> **Correction · 12-30-2026.** All 16 distances to the step-120 output are nonincreasing over ten steps up to tolerance 10⁻¹⁰. The late Jacobian does not certify the claimed rate. [Experiment 26](../26_local_contraction_certificates_start_30Dec2026/results.md) finds two violations and [Experiment 27](../27_certified_pilot_entry_start_30Dec2026/results.md) proves convergence for four fixed problems. Wave 4 staged the corrected [Study 25-C](ROLLOUT_CHECKS_12-30-2026.md) runner, then aborted the launch when Compel Experiment 10 occupied all ten mercury2 GPUs. No 25-C outcome exists yet. This supersedes the earlier trust region and runner claims.

**Status:** PARTIAL. Studies 25-A, 25-B and 25-D remain complete. Study 25-C launch aborted at 12-30-2026 23:27 PST after Compel Experiment 10 occupied all 10 mercury2 GPUs. Evidence remains 0/21 evaluations and 0/4,200 held-out generations. `$0.00` paid API spend.
**Last updated:** 12-30-2026 23:28 PST
**Pre-Registration Freeze Commit (ICML Rigor 12):** `ed625a6e672235ab80b7a78744b5b4ff87934073` (`2026-12-30T01:39:32Z`, committed to `origin/main` prior to `results/` generation)
**Readable Detailed Report:** [`RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md`](RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md)
**Companion Google Doc (Rule 92):** <https://docs.google.com/document/d/1No5yEhPoQYr3f-jQCng2O1orzcTIa5ztBlvEna7B_fM/edit>

## Phase Table

| Phase | Description | Status | Evidence / Verified Numbers |
|---|---|---|---|
| P0 | Live SNAP + Sherlock GPU audit & `mercury2` hardware preflight | DONE | `0/24` empty 80 GB+ SNAP GPUs (`skampere1/2/3` `24/24` busy at `80%–100%`; `ilc` no `infolab` Slurm assoc + `20+` pending); Sherlock `64` job entries (~100 tasks) pending at `100/100` `gpu` QOS cap; `mercury1` `10/10` busy. Zero-data synthetic hardware benchmark on `mercury2` verified `Qwen/Qwen2.5-7B-Instruct` (`bf16` + LoRA `r=16` on 2× RTX A4000: `2.21s`/step, `11.22 + 10.31 = 21.53 GB` peak VRAM, explicit left-pad `position_ids` `bf16` TV diff `0.0184` vs. `0.651–0.974` in withdrawn Exp 23). |
| P1 | Pre-registration freeze (`PREREG.md` + `ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md`) & Lean 4 Module #10 (`SphereContractionAndSign.lean`) | DONE | Freeze commit `ed625a6` pushed before running data experiments; `lake build` `3,296/3,296` jobs (`0` errors, `0` warnings, `0` `sorry`, `151/151` theorems across `10` modules, standard axioms `[propext, Classical.choice, Quot.sound]`). |
| P2 | Study 25-A (`N=28,133` items across all `8` real benchmarks, `13` regimes × `13` `CR-` methods), Study 25-B ($F_a \in \{1..12\} \times 5$ seeds on `RB2`), & Study 25-D (`16` real panels trajectory diagnostic) | DONE | **`H25-A1` CONFIRMED (`6/6` tests `p_Holm = 0.0469 <= 0.05`, `8/8` bench wins):** guard-free `CR-HBP-SRB (no guard, p=6)` achieves `0.6935 / 0.6859 / 0.6484` at $\rho\in\{0.95,0.90,0.85\}$ vs. `CR-Guard-Only SVD` `0.3378 / 0.3360 / 0.3385` (`+31.0 to +35.6` pp) and `CR-Dedup+EM` `0.3469 / 0.3404 / 0.3447` (`+30.4 to +34.7` pp). **`H25-A2` CONFIRMED:** Stage 2 (`0.7273`) beats Stage-1 Pilot (`0.7064`) by `+2.09` pp macro (`[+0.62, +3.52]` cluster CI; `+1.98` pp pooled, $p=2.75\times 10^{-34}$). **`H25-A3`:** beats `CR-Block-ICC BLUE` (`0.7143`) by `+1.31` pp Clean ($p=0.0234$) & `+0.31` pp Nat. Skew (`0.7207` vs `0.7176`). **Study 25-B:** exact Sybil transition $F_a^\star = 10$ (Protocol B1) and $F_a^\star = 7$ (Protocol B2 non-reused). **Study 25-D:** `16/16` panels pass the numerical proxy check. It gives no proof of contraction. |
| P3 | Study 25-C (3-Seed `Qwen/Qwen2.5-7B-Instruct` Live Online GRPO Sweep) | BLOCKED (GPU) | Wave 4 · 12-30-2026 23:27 PST. Corrected runner staged (`sha256 4bdebf13...`). Launch aborted: mercury2 GPUs 0–9 all at 15,626 MiB from Compel Experiment 10 (`compel_exp10_daemon`). 0/24 SNAP 80 GB+ GPUs idle. skampere2 GPU 5 holds an active rl-4-code-verification job and was left untouched. Evidence remains 0/21 and 0/4,200. |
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

**TLDR-end:** [tvdmi-judge-asymptotics: wave-2-derisking] Pre-registered (`ed625a6`) and completed Lean 4 Module #10 (`SphereContractionAndSign.lean`, `151/151` theorems, `0 sorry`), all-8-benchmark (`28,133` items) sub-threshold clone & `CR-Block-ICC BLUE` suite (`H25-A1` `6/6` confirmed `p_Holm=0.0469`, `+30.4` to `+35.6` pp over `CR-Guard-Only SVD` & `CR-Dedup+EM`; `H25-A2` `+2.09` pp Stage-2 clean gain), exact 12-integer Sybil grid ($F_a^\star=10$ B1, $F_a^\star=7$ B2), and `16/16` real-panel trajectory diagnostic at `$0.00` spend, with the original 3-seed `Qwen2.5-7B-Instruct` GRPO staged for uncrowded GPUs.
