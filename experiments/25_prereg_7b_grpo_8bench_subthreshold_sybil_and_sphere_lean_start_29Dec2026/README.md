# Experiment 25: Pre-Registered All-8-Benchmark Sub-Threshold Clone & `CR-Block-ICC BLUE` Suite, Exact 12-Integer Sybil Transition, Sphere-Projected Contraction & Spectral Sign Lean 4 Module (`151` Theorems), and 7B Online GRPO (`12-29-2026`)

> **Correction · 12-30-2026 capacity snapshot.** All 16 distances to the step-120 output are nonincreasing over ten steps up to tolerance 10⁻¹⁰. The late Jacobian does not certify the claimed rate. [Experiment 26](../26_local_contraction_certificates_start_30Dec2026/results.md) finds two violations and [Experiment 27](../27_certified_pilot_entry_start_30Dec2026/results.md) proves convergence for four fixed problems. As of 12-30-2026, [Study 25-C](ROLLOUT_CHECKS_12-30-2026.md) was unrun and its corrected runner had only CPU checks. This supersedes the earlier trust region and runner claims.
>
> **Study 25-C status · 12-31-2026.** The completed record at `54d09d7` reports 21/21 policy evaluations and 4,200/4,200 held-out outcomes. 0/4 primary comparisons were confirmed. See [results.md](results.md).

## Goal & Pre-Registration Audit Trail (ICML 2027 Rigor 12)

Study 25-C tests whether correcting for correlated judges helps a trained policy agree with a held-out sentiment classifier when 15 of 20 judges are correlated copies. [Current run record](CKPT_wave4.md)

Before executing any Wave-2 statistical hypothesis test, we wrote and committed [`PREREG.md`](PREREG.md) and [`docs/ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md`](../../docs/ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md) to `origin/main` at freeze commit **`ed625a6e672235ab80b7a78744b5b4ff87934073`** (`2026-12-30T01:39:32Z`, prior to `results/` creation).

## Executed & Verified Components (`$0.00` Paid API Spend)
1. **Lean 4.29.0 Module #10 — [`SphereContractionAndSign.lean`](../00_lean_formalization/lean/TvdmiJudge/SphereContractionAndSign.lean) (`+12` theorems $\rightarrow$ `151` total across `10` modules, `3,296/3,296` `lake build` jobs, `0 sorry`, `0 warnings`, standard axioms `[propext, Classical.choice, Quot.sound]`):**
   - **Section A (`C1` variational linear contrast bridge):** `bounded_peer_contrast_le_two_tvd`, `bounded_peer_contrast_scheffe_attains_two_tvd`, `weighted_gram_rayleigh_le_four_tvd_sq`.
   - **Section B (`C4` post-standardization unit-sphere contraction):** `codex_midpoint_sphere_renorm_witness`, `unit_sphere_radial_projection_lipschitz`, `unit_sphere_damped_inner_lower_bound`, `sphere_projected_damped_step_contraction` ($\kappa_{\mathbb{S}} = \frac{1-\gamma(1-L)}{1-e_{\max}^2/2} < 1$ on $e_{\max}^2 < 2\gamma(1-L)$), `sphere_projected_damped_geometric_convergence`.
   - **Section C (`C2` spectral eigengap sign recovery vs. adversarial residual block boundary):** `spectral_sign_orientation_certified`, `davis_kahan_chordal_from_sin_bound`, `c2_counterexample_t4_holds_yet_signal_subdominant`, `anchor_sign_orientation_immune_to_residual_blocks`.
2. **Study 25-A (`run_exp25_8bench_subthreshold_and_sybil.py`, `N = 28,133` items across all `8` real benchmarks, `12` regimes $\times$ `13` `CR-` methods):**
   - **`H25-A1` CONFIRMED (`6/6` pre-registered sub-threshold comparisons pass Holm–Bonferroni $p_{\mathrm{Holm}} = 0.046875 \le 0.05$ across `8` benchmarks, `8/8` benchmark wins on every pair; 28,133-item paired Wilcoxon $p \le 8.5\times 10^{-267}$):** Across $\rho_{\mathrm{clone}} \in \{0.95, 0.90, 0.85\} < 0.985$, `CR-Guard-Only SVD (0.985)` collapses to `0.3378 / 0.3360 / 0.3385` and `CR-Dedup(0.985)+EM` collapses to `0.3469 / 0.3404 / 0.3447`, whereas **guard-free `CR-HBP-SRB (no guard, p=6)` achieves `0.6935 / 0.6859 / 0.6484` (`+30.37` to `+35.57` pp macro gain)**.
   - **`H25-A2` CONFIRMED (`Clean` Stage-2 recovery across `28,133` items):** `CR-HBP-SRB (no guard, p=6)` (`0.7273`) beats Stage-1 `CR-Pilot Only (p=6)` (`0.7064`) by **`+2.09` pp macro** (`7/8` benchmarks; 8-benchmark cluster 95% CI `[+0.62, +3.52]` pp; stratified macro CI `[+1.60, +2.56]` pp; pooled 28,133-item diff `+1.98` pp `[+1.65, +2.29]`, Wilcoxon $p = 2.75\times 10^{-34}$).
   - **`H25-A3` (`CR-HBP-SRB` vs. discrete `CR-Block-ICC BLUE`):** Smooth `CR-HBP-SRB (p=6)` beats `CR-Block-ICC BLUE` by **`+1.31` pp on `Clean` (`0.7273` vs. `0.7143`, `7/8` benchmarks, $p = 0.0234$)** and `+0.31` pp on `Nat. Skew` (`0.7207` vs. `0.7176`), while `CR-Block-ICC BLUE` holds higher accuracy at lower sub-threshold correlation $\rho=0.85$ (`0.6859` vs. `0.6484`) and smoother `p=4` holds `0.5592` at $\rho=0.75$ where $24$ clones overpower $K_h \le 12$ honest families under `p=6` (`0.3699`) and `CR-Block-ICC BLUE` (`0.4039`; vs. `0.7162` when retaining $K_h=20$ honest `Pref-Sets` families in Exp 24).
3. **Study 25-B (Exact 12-Integer Multi-Cluster Sybil Grid $F_a \in \{1..12\} \times 5$ Attack Seeds on `RewardBench 2`, $F_h = 11$):**
   - **Protocol B1 (Exp 23 matched):** Localizes the previously untested `(8, 12]` flip to **`F_a* = 10`** (`0.7077 ± 0.0035` at $F_a=9 \rightarrow 0.3881 ± 0.1185$ at $F_a=10 \rightarrow 0.0478 ± 0.0017$ at $F_a=11$).
   - **Protocol B2 (Train-fold-standardized, non-reused adversarial latents, closing Codex `M9`):** Flips sharply at **`F_a* = 7`** (`0.7002 ± 0.0015` at $F_a=6 \rightarrow 0.0461 ± 0.0018$ at $F_a=7$), empirically confirming T4's *loading-strength-weighted* family threshold ($F_h a_h/c_{\mathrm{hi}} > F_a a_a/c_{\mathrm{lo}}$).
4. **Study 25-D** is a ten-step trajectory diagnostic. It does not establish uniform contraction.
5. **Study 25-C** has a [corrected runner and CPU checks](ROLLOUT_CHECKS_12-30-2026.md). The [12-31-2026 analysis](results.md) covers all 4,200 generations. The classifier rated 68.00% of outputs positive with power-six weighting, 70.33% with equal weighting and 73.50% with the base model. 0/4 comparisons met both registered criteria.

## Reproduction Commands
```bash
python3 experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/run_exp25_8bench_subthreshold_and_sybil.py
python3 experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/run_exp25_sphere_trustball_and_sign_diagnostics.py
python3 experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/generate_exp25_figures.py
python3 experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/verify_numbers.py
pytest -q experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/test_exp25_and_paper.py
```
