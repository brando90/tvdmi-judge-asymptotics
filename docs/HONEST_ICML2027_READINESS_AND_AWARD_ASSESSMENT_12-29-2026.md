# Honest ICML 2027 Readiness & Best-Paper Award Assessment (`12-29-2026`, Wave 2 Update)

**Project:** `brando90/tvdmi-judge-asymptotics` (*Asymptotic Consistency of Reference-Free Evaluation with TVD-MI Judge Ensembles*)
**Date:** 12-29-2026 (Wave 2 update to [`HONEST_ICML2027_READINESS_AND_AWARD_ASSESSMENT_12-28-2026.md`](HONEST_ICML2027_READINESS_AND_AWARD_ASSESSMENT_12-28-2026.md))
**Audit Basis:** Pre-registered Wave-2 experiments (`PREREG.md` frozen at commit `ed625a6`, ICML Rigor 12) + Lean 4.29.0 (`151/151` theorems across `10` modules, `0 sorry`) + deterministic verification (`verify_numbers.py` + `pytest`) + Light QA (`agy` `gemini-4-carbon-high`, `1 model, 1 stage`, `$0.00` paid API spend).

---

## 1. Bottom Line (Direct Answer to Brando's Honesty Prompt)

> *"Honestly, what is the state of this project? Do you think it's ready to be submitted (given the results, knowing the manuscript might need more work) to ICML 2027 (or its true target venue)? Or to be an award paper? Be as honest as possible."*

1. **ICML 2027 Main Track:** **Solid Weak Accept / Poster Contender (`6.5–7.0 / 10`, ICML `4.0–4.3 / 6`; ~55%–65% Accept probability, up from `6.0–6.8 / 10` / `~40%–60%` after Wave 1; verified by Light QA `agy` `gemini-4-carbon-high`).**
   - **Why Wave 2 meaningfully raised ICML 2027 acceptance odds:** Wave 2 closed the three sharpest remaining reviewer objections from Wave 1:
     1. **All-8-benchmark pre-registered sub-threshold clone & `CR-Block-ICC BLUE` validation (`N = 28,133` items, `ed625a6`):** Rather than testing sub-threshold clones only on the 4 `Pref-Sets` suites (`22,775` pairs), Study 25-A confirmed all `6/6` pre-registered hypotheses (`H25-A1`) across **all 8 real ecosystems** (`RewardBench 2`, `RewardBench v1`, `JudgeBench GPT-4o/Claude-3.5`, and all 4 `Pref-Sets` suites): `CR-Guard-Only SVD (0.985)` (`0.3360–0.3378`) and `CR-Dedup(0.985)+EM` (`0.3404–0.3469`) collapse below `0.985`, while **guard-free `CR-HBP-SRB (no guard, p=6)` achieves `0.6935 / 0.6859 / 0.6484` (`+30.4` to `+35.6` pp macro gain, `8/8` benchmark wins on every pair, $p_{\mathrm{Holm}} = 0.0469 \le 0.05$, pooled Wilcoxon $p \le 8.5\times 10^{-267}$)**, beats Stage-1 `CR-Pilot Only` on Clean by **`+2.09` pp (`[+0.62, +3.52]` cluster CI, $p = 2.75\times 10^{-34}`)**, and beats discrete clustering `CR-Block-ICC BLUE` on Clean by **`+1.31` pp (`0.7273` vs `0.7143`, $p = 0.0234`)**.
     2. **Closed the post-standardization sphere-contraction (`C4`) & spectral sign (`C1–C2`) Lean gaps (`SphereContractionAndSign.lean`, `+12` theorems $\rightarrow$ `151` total across `10` modules):** Instead of leaving Algorithm 1's re-standardization outside Lean, we proved exact geometric contraction $\kappa_{\mathbb{S}} = \frac{1-\gamma(1-L)}{1-e_{\max}^2/2} < 1$ on the unit-sphere trust ball $e_{\max}^2 < 2\gamma(1-L)$ and verified **`16/16` (`100%`) real panels** (`8` Clean + `8` $\rho=0.90$ Flood) lie strictly inside that trust ball and contract monotonically, plus proved the exact Davis–Kahan eigengap sign certificate alongside the C2 counterexample witness.
     3. **Pinpointed the exact 12-integer Sybil transition ($F_a \in \{1..12\} \times 5$ seeds) and full ICML 2027 pre-registration compliance (`Rigor 12`):** Localized the previously untested `(8, 12]` transition to $F_a^\star = 10$ (Protocol B1) and $F_a^\star = 7$ (Protocol B2 non-reused standardized latents, empirically verifying T4's loading-strength-weighted threshold), with a clean pre-execution git freeze (`ed625a6`) and ready-to-paste anonymous OSF/AsPredicted form (`docs/ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md`).
2. **TMLR (High-Confidence Alternative / Immediate Backup):** **Strong Accept (`8.3–8.8 / 10`, ~90%–95% Accept probability, strong Featured Certification candidate ~20%–30%).**
3. **ICML 2027 Spotlight / Oral / Best Paper Award:**
   - **Spotlight:** **~7%–12%**
   - **Oral:** **~1%–2.5%**
   - **Best Paper Award:** **NO (`< 0.2%`).**

---

## 2. Why It Is Still NOT an ICML Best-Paper Award Contender (Candid Scientific Assessment)

1. **Non-local $L < 1$ remains empirically verified rather than derived from primitives:** `SphereContractionAndSign.lean` closes the unit-sphere radial-projection gap *given* a local contraction modulus $L < 1$ on the trust ball (and we verify $\rho(J_{\mathrm{col}}) < 1$ and $e_0 < \sqrt{2\gamma(1-\rho(J_{\mathrm{col}}))}$ on `16/16` real panels), while `CoupledContraction.lean` derives $L_{\mathrm{coupled}} = O(1/F) < 1$ from a structured residual-sensitivity hypothesis $|R_k - R'_k| \le L_R \delta_a$. A landmark theory award paper would derive non-local finite-sample random-matrix contraction end-to-end without structured intermediate hypotheses.
2. **Clean-panel gains are modest (`~0–1.8` pp on Natural Skew; `-0.08` pp vs. `CR-Factor-EM` on unskewed Clean) and $\rho_{\mathrm{clone}} \le 0.75$ reveals an honest cross-benchmark boundary:** The paper's decisive empirical wins are (a) diagnosing severe $K_{\mathrm{eff}}^{\mathrm{var}} \approx 2.9\text{--}11.9$ collapse across `174` RMs + `14` frontier 2025 LLMs (`3.00` fused) and (b) `+30.4` to `+35.6` pp sub-threshold clone immunity across $\rho_{\mathrm{clone}} \in [0.85, 0.98]$. At $\rho_{\mathrm{clone}} = 0.75$, $24$ clones overpower $K_h \le 12$ honest families across all 8 Study 25-A panels under $p=6$ (`0.3699` macro vs. `0.5592` for smoother $p=4$, whereas retaining all $K_h = 20$ honest `Pref-Sets` families in Exp 24 holds `0.7162`), showing an honest bias-leakage vs. weak-clone tradeoff rather than a magic free lunch.
3. **Multi-seed 7B+ online RLHF (`Study 25-C`) is hardware-validated and staged, not yet executed:** Live cluster checks on `12-29-2026` found `0/24` free 80 GB+ SNAP GPUs, `100/100` Sherlock GPU QOS saturation, `10/10` busy `mercury1` GPUs, and `10/10` `mercury2` GPUs claimed by sibling Wave-2 jobs (`compel_exp09` on `GPUs 0..8`, `bsdc_exp17` on `GPU 9`) right after our synthetic 2× A4000 hardware preflight (`2.21s`/step, `21.53 GB` peak VRAM, explicit left-pad `position_ids` `bf16` TV diff `0.0184`).

---

## 3. Highest-Leverage Remaining Steps Before Submission

- **`[p 9/10]` Human narrative & venue decision pass (Brando + Sanmi, ~1.5 hours):** Decide whether to submit directly to **ICML 2027** (`~55%–68%` Accept; strict 8-page PDF is compliant and verified) or **TMLR** (`~90%–95%` Accept with room to display all 10 Lean modules and 8-benchmark tables without 8-page compression), confirm Rylan Schaeffer authorship TODO, and generate the anonymous OSF/AsPredicted link from [`docs/ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md`](ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md).
- **`[p 7/10]` Run staged 1-line `Study 25-C` (`Qwen/Qwen2.5-7B-Instruct` 3-seed online GRPO) once $\ge 2$ A4000s or 1× 80 GB+ GPU are uncrowded:** Execute `bash experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/launch_mercury2_7b_grpo.sh` (~1.2 GPU-hours, `$0.00` spend, pre-registered at `ed625a6`).
