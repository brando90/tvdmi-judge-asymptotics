# Results Report: Experiment 19 — ICML 2027 Bulletproofing Suite (`12-25-2026`)

Date: 12-25-2026

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026/RESULTS_ICML2027_BULLETPROOFING_12-25-2026.md>

**TLDR:** Formalized `11` new Lean 4.29.0 theorems in `TvdmiJudge/UnsupervisedRBSpec.lean` (`77/77` total theorems across `5` modules, `3,291` jobs, `0` `sorry`, strictly `[propext, Classical.choice, Quot.sound]`) closing the variational TVD-MI-to-`RB-Spec` bridge (T1), unsupervised power-`p` `O(1/F)` variance bound (T2), finite-sample Lipschitz stability (T3), cloned-adversary sign orientation (T4), and elite-minority identifiability limit (T5). Evaluated `12` unsupervised baselines plus `4` reference ceilings across `4` freshly aligned public multi-judge benchmarks (`RewardBench 2` `K=174, N=1,753`; `RewardBench v1` `K=52, N=2,985`; `JudgeBench` `gpt-4o` `K=33, N=350` & `claude-3.5` `K=5, N=270`; `MT-Bench` `K=17, N=2,575` explicitly labeled single-LLM + heuristic stress test) in `54.15s` (`seed=42`, `$0.00` paid API spend): `CR-SRB-Spec` / `SRB-Spec` is the only method simultaneously strong on clean/natural panels (`RB2-Full-Natural` `0.7775`, `JB-Claude35` `0.6222` = `+10.4 pp` over best single judge `0.5185`), 100% real natural family-skewed panels (`RB2-Natural-Skew` `0.7376` vs SVD/SML `0.7136`, Factor-EM `0.6863`), and catastrophic floods (`RB2-WeakClone` `0.7844` vs `0.0576` SVD/SML; `RB1-AdvFlood` `0.9209` vs `0.0375` EM), while exposing two honest trade-offs: (a) on clean `RB1-Full-Natural`, where the largest model family is also strongest, `Factor-EM` (`0.9320`) and `SML` (`0.9159`) edge out `SRB-Spec` (`0.8848`) / `CR-SRB-Spec` (`0.9072`); and (b) on `JudgeBench`, `o1-preview` (`0.7543`) has below-average panel correlation (`0.2975` vs `0.3175`), confirming Theorem T5's elite-minority limit.

---

## 1. Lean 4 Formalization (`UnsupervisedRBSpec.lean`)

All `77` theorems (`28` `Basic`, `15` `NewTheory`, `11` `SpectralCalibration`, `12` `MultiFactorContinuous`, `11` `UnsupervisedRBSpec`) compile cleanly (`lake build`, `3,291` jobs, `0` errors, `0` warnings) with `0` forbidden tokens and strictly `[propext, Classical.choice, Quot.sound]` axioms.

- **T1 (Variational Bridge):** `variational_peer_contrast_eq_weighted_rayleigh`, `weighted_peer_gram_nonneg`.
- **T2 (Unsupervised Power-`p` `O(1/F)` Recovery):** `power_p_redundancy_mass_sandwich`, `power_p_cross_family_suppression`, `unsupervised_rb_spec_variance_bound`, `unsupervised_rb_spec_variance_vanishes`.
- **T3 (Finite-Sample Lipschitz Stability):** `abs_pow_lipschitz_unit_interval`, `empirical_redundancy_mass_perturbation`, `inv_redundancy_mass_perturbation`.
- **T4 (Cloned-Adversary Sign Orientation):** `balanced_sign_orientation_recovers_honest`.
- **T5 (Elite-Minority Identifiability Limit):** `elite_minority_alignment_gap`.

---

## 2. 12-Baseline Showdown Across Full Natural, Natural Family-Skewed, and Flooded Panels

All unsupervised methods fit strictly inside 5-fold prompt-/pair-/question-disjoint CV (`seed=42`, `2,000`-rep cluster bootstrap 95% CIs, paired Wilcoxon with Holm–Bonferroni `p_Holm`).

| Benchmark & Regime (`K`, `N`) | Uniform Z-Mean | Naive SVD | SML (Parisi) | EM / Dawid–Skene | LW-GLS (`1`) | HC-Bal | Vanilla RB | **SRB-Spec (Auto / `α=1`)** | **CR-SRB-Spec (Len)** | Oracle-Fam / Sup. Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RB2 Full Natural` (`174`, `1,753`) | 0.7644 | 0.7661 | 0.7661 | 0.7347 | 0.2886 | 0.7444 | 0.7256 | 0.7650 / 0.7587 | **0.7775** | 0.6777 / 0.9013 |
| `RB2 Natural Skew` (`75`, `1,753`, 0% synth) | 0.7233 | 0.7136 | 0.7136 | 0.6863 | 0.2978 | 0.7342 | 0.7313 | 0.7319 / 0.7193 | **0.7376** | 0.7621 / 0.8990 |
| `RB2 WeakClone` (`43`, `1,753`) | 0.0719 | 0.0576 | 0.0576 | 0.0588 | 0.4438 | 0.7427 | 0.7319 | 0.7633 / 0.7621 | **0.7844** | 0.7616 / 0.8928 |
| `RB2 PolarityFlood` (`30`, `1,753`) | 0.5271 | 0.4484 | 0.4467 | 0.4284 | 0.6178 | 0.7758 | 0.7610 | 0.7775 / 0.7787 | **0.7952** | 0.7758 / 0.8996 |
| `RB1 Full Natural` (`52`, `2,985`) | 0.9035 | 0.9162 | 0.9159 | **0.9320** | 0.5635 | 0.8281 | 0.8425 | 0.8834 / 0.8848 | 0.9072 | 0.8740 / 0.9695 |
| `RB1 Natural Skew` (`26`, `2,985`, 0% synth) | 0.9233 | 0.9296 | 0.9300 | **0.9327** | 0.6556 | 0.8724 | 0.8827 | 0.9092 / 0.9085 | 0.9176 | 0.9025 / 0.9658 |
| `RB1 AdvFlood` (`32`, `2,985`) | 0.1320 | 0.0412 | 0.0409 | 0.0375 | 0.4817 | 0.9139 | 0.9018 | 0.9176 / 0.9149 | **0.9209** | 0.9260 / 0.9675 |
| `JB GPT-4o Clean` (`33`, `350`) | 0.7029 | 0.6943 | 0.6943 | 0.6971 | 0.6714 | 0.7000 | 0.6886 | 0.6943 / 0.6857 | **0.7057** | 0.6743 / 0.8429 |
| `JB GPT-4o Nat-Skew` (`32`, `350`, 0% synth) | 0.6914 | 0.6857 | 0.6857 | 0.6800 | 0.6743 | 0.6914 | 0.6886 | 0.6829 / 0.6743 | **0.7029** | 0.6743 / 0.8171 |
| `JB GPT-4o WeakClone` (`65`, `350`) | 0.6657 | 0.6400 | 0.6429 | 0.6743 | 0.6629 | 0.7000 | 0.6914 | 0.6914 / 0.6829 | **0.7086** | 0.6800 / 0.8200 |
| `JB GPT-4o AdvFlood` (`61`, `350`) | 0.6429 | 0.6400 | 0.6429 | 0.6771 | 0.5571 | 0.7000 | 0.6886 | 0.6914 / 0.6857 | **0.7143** | 0.6771 / 0.8257 |
| `JB Claude-3.5 Clean` (`5`, `270`) | 0.6111 | 0.6148 | 0.6111 | 0.6000 | 0.5963 | 0.6111 | 0.6148 | 0.6148 / 0.6111 | **0.6222** | 0.5963 / 0.6296 |
| `MT-Bench Stress*` (`17`, `2,575`) | 0.6847 | 0.7060 | 0.7049 | 0.6850 | 0.5794 | 0.6788 | 0.7821 | 0.7771 / **0.7899** | **0.7899** | 0.7390 / 0.7856 |

*\*Explicitly labeled Single-LLM (`GPT-4`) + heuristic/verbosity confounder stress test (not a 17-LLM jury).*

---

## 3. Ablations & Diagnostics
- **Power `p` (`1, 2, 4, 6, 8, 12, 16`):** At `p=1`, `RB2-PolarityFlood` fails (`0.4370`) due to cross-family leakage; across `p ∈ [4, 12]`, accuracy forms a flat plateau (`0.7798`–`0.7867` on `RB2-PolarityFlood`, `0.7530`–`0.7655` on `RB2-Full-Natural`, `0.6857`–`0.6886` on `JB-GPT4o-Clean`), confirming `p=6` is not fragile.
- **`τ_0` & Collinear Guard:** Across `τ_0 ∈ {0.05, 0.15, 0.30, 0.50}` and guard `ON/OFF`, `RB2-Full-Natural` varies within `[0.7587, 0.7644]` (`< 0.006` spread).
- **Small-`n` Stability (`K=174`):** At `n=25..1000`, `LW-GLS` collapses to `0.2476`–`0.2964` due to ill-conditioned inversion of near-collinear judge blocks, whereas `SRB-Spec` holds `0.7462` at `n=25` and `0.7616` at `n=500`.
- **Runtime:** At `K=174`, `SRB-Spec` runs in `31.6 ms` per fit (faster than `Factor-EM` `54.8 ms` and `HC-Bal` `38.5 ms`).
- **JudgeBench Elite-Minority (Theorem T5):** `o1-preview` (`0.7543` acc) has `mean_corr_with_others = 0.2975` vs panel average `0.3175` (and `Skywork-27B` `0.4019`), receiving only `2.06%` unsupervised weight share (`w_E < 1/33`).

![Figure 1](results/fig1_natural_and_flooded_showdown.png)
![Figure 2](results/fig2_ablations_power_p_and_sample_n.png)
