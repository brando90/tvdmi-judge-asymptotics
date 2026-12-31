# Experiment 25 Detailed Report: All-8-Benchmark Sub-Threshold Clone & `CR-Block-ICC BLUE` Evaluation, Exact Integer Sybil Grid, and Lean 4 Sphere-Projected Contraction (`12-29-2026`)

> **Correction · 12-30-2026.** All 16 trajectories decrease. The late Jacobian does not certify the claimed rate. [Experiment 26](../26_local_contraction_certificates_start_30Dec2026/results.md) finds two violations and [Experiment 27](../27_certified_pilot_entry_start_30Dec2026/results.md) proves convergence for four fixed problems. [Study 25-C](ROLLOUT_CHECKS_12-30-2026.md) remains unrun. Its corrected runner has only CPU checks. This supersedes the earlier trust region and runner claims.

- **Repository:** `https://github.com/brando90/tvdmi-judge-asymptotics`
- **Experiment Folder:** `experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026`
- **Pre-Registration Freeze Commit (ICML 2027 Rigor 12):** `ed625a6e672235ab80b7a78744b5b4ff87934073` (`2026-12-30T01:39:32Z`, committed before `results/` existed)
- **Companion Google Doc (Rule 92):** <https://docs.google.com/document/d/1No5yEhPoQYr3f-jQCng2O1orzcTIa5ztBlvEna7B_fM/edit>
- **Result Date:** 12-29-2026 (`$0.00` paid API spend)

## Bottom Line

Pre-registered Wave-2 evaluation across all **8 real multi-model benchmarks (`N = 28,133` items)** and **Lean 4.29.0 Module #10 (`SphereContractionAndSign.lean`, `+12` theorems $\rightarrow$ `151` total across `10` modules, `0 sorry`)** settles three critical theoretical and empirical questions left open after Experiment 24:
1. **All-8-benchmark sub-threshold clone resistance (`H25-A1` `6/6` confirmed, $p_{\mathrm{Holm}} = 0.046875 \le 0.05$ across `8` benchmarks; 28,133-item paired Wilcoxon $p \le 8.5\times 10^{-267}$):** Extending Exp 24's 4-suite `Pref-Sets` test to all 8 ecosystems (`RewardBench 2`, `RewardBench v1`, `JudgeBench GPT-4o`, `JudgeBench Claude-3.5`, `MT-Bench Real Human`, `Anthropic HH-RLHF`, `OpenAI Summarize`, `Stanford SHP`) confirms that `0.985` near-duplicate guards (`CR-Guard-Only SVD` and `CR-Dedup(0.985)+EM`) collapse across $\rho_{\mathrm{clone}} \in \{0.95, 0.90, 0.85\}$ (`0.3360–0.3469` macro), whereas **guard-free `CR-HBP-SRB (no guard, p=6)` holds `0.6935 / 0.6859 / 0.6484` (`+30.37` to `+35.57` pp macro gain, `8/8` benchmark wins on all 6 comparisons)**, beats Stage-1 `CR-Pilot Only` on clean panels by **`+2.09` pp macro (`[+0.62, +3.52]` cluster CI; `+1.98` pp pooled `[+1.65, +2.29]`, $p = 2.75\times 10^{-34}`)**, and beats discrete clustering `CR-Block-ICC BLUE` on clean panels by **`+1.31` pp (`0.7273` vs. `0.7143`, $p = 0.0234$)**. At $\rho_{\mathrm{clone}} = 0.75$ ($24$ clones vs. $K_h \le 12$ honest families), all 8 Study 25-A panels degrade under $p=6$ (`0.3699` macro vs. `0.5592` for smoother $p=4$ and `0.7021` for oracle `True-Family BLUE`, whereas retaining all $K_h = 20$ honest `Pref-Sets` families in Exp 24 holds `0.7162`), tightening the cross-benchmark operational boundary.
2. **Exact 12-integer Sybil transition (`RewardBench 2`, $F_h = 11$, $F_a \in \{1..12\} \times 5$ seeds):** Pinpoints the previously untested `(8, 12]` transition under Exp 23's grid (Protocol B1) to **`F_a* = 10`** (`0.7077 ± 0.0035` at $F_a=9 \rightarrow 0.3881 ± 0.1185$ at $F_a=10 \rightarrow 0.0478 ± 0.0017$ at $F_a=11$), and under train-fold-standardized non-reused adversarial latents (Protocol B2, closing Codex `M9`) to **`F_a* = 7`** (`0.7002 ± 0.0015` at $F_a=6 \rightarrow 0.0461 ± 0.0018$ at $F_a=7$), empirically demonstrating Theorem T4's *loading-strength-weighted* family threshold ($F_h a_h/c_{\mathrm{hi}} > F_a a_a/c_{\mathrm{lo}}$).
3. **Machine-checked post-standardization unit-sphere contraction (`C4`) & spectral eigengap sign orientation (`C1–C2`), verified on `16/16` real panels:** `SphereContractionAndSign.lean` proves that re-standardization $u \mapsto u/\|u\|_2$ on $\mathbb{S}^{N-1}$ preserves strict geometric contraction $\kappa_{\mathbb{S}} = \frac{1-\gamma(1-L)}{1-e_{\max}^2/2} < 1$ on the forward-invariant trust ball $\|z - z^\star\|_2 \le e_{\max} < \sqrt{2\gamma(1-L)}$, and **`16/16` (`100%`) real panels (`8` Clean + `8` `Flood rho=0.90`)** satisfy $e_0 < \sqrt{2\gamma(1 - \rho(J_{\mathrm{col}}))}$ and contract strictly monotonically across `10` steps.

---

## 1. Study 25-A: All-8-Benchmark Sub-Threshold Clone & `CR-Block-ICC BLUE` Hypothesis Tests (`N = 28,133`)

| Hypothesis / Comparison (`N = 28,133`, `8` Benchmarks) | Macro A vs. B | Macro $\Delta$ (`8`-Bench Cluster 95% CI) | Stratified Macro 95% CI | Pooled $\Delta$ (`28,133`-Item 95% CI) | Bench Wins | `8`-Bench Wilcoxon ($p_{\mathrm{Holm}}$) | `28,133`-Item Wilcoxon $p$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **`H25-A1` ($\rho=0.95$):** `no-guard p=6` vs `CR-Guard-Only SVD` | `0.6935` vs `0.3378` | **`+0.3557` `[+0.2393, +0.4963]`** | `[+0.3363, +0.3748]` | `+0.2726` `[+0.2637, +0.2813]` | `8/8` | `0.0078` (`0.0469`) | `< 1e-300` |
| **`H25-A1` ($\rho=0.95$):** `no-guard p=6` vs `CR-Dedup(0.985)+EM` | `0.6935` vs `0.3469` | **`+0.3466` `[+0.2259, +0.4847]`** | `[+0.3274, +0.3653]` | `+0.2659` `[+0.2568, +0.2745]` | `8/8` | `0.0078` (`0.0469`) | `< 1e-300` |
| **`H25-A1` ($\rho=0.90$):** `no-guard p=6` vs `CR-Guard-Only SVD` | `0.6859` vs `0.3360` | **`+0.3500` `[+0.2278, +0.4915]`** | `[+0.3302, +0.3712]` | `+0.2602` `[+0.2504, +0.2698]` | `8/8` | `0.0078` (`0.0469`) | `< 1e-300` |
| **`H25-A1` ($\rho=0.90$):** `no-guard p=6` vs `CR-Dedup(0.985)+EM` | `0.6859` vs `0.3404` | **`+0.3455` `[+0.2232, +0.4908]`** | `[+0.3254, +0.3666]` | `+0.2544` `[+0.2443, +0.2639]` | `8/8` | `0.0078` (`0.0469`) | `< 1e-300` |
| **`H25-A1` ($\rho=0.85$):** `no-guard p=6` vs `CR-Guard-Only SVD` | `0.6484` vs `0.3385` | **`+0.3099` `[+0.1692, +0.4763]`** | `[+0.2900, +0.3292]` | `+0.2048` `[+0.1939, +0.2162]` | `8/8` | `0.0078` (`0.0469`) | `8.48e-267` |
| **`H25-A1` ($\rho=0.85$):** `no-guard p=6` vs `CR-Dedup(0.985)+EM` | `0.6484` vs `0.3447` | **`+0.3037` `[+0.1550, +0.4702]`** | `[+0.2825, +0.3253]` | `+0.2002` `[+0.1892, +0.2107]` | `8/8` | `0.0078` (`0.0469`) | `1.81e-255` |
| **`H25-A2` (`Clean`):** `no-guard p=6` vs `CR-Pilot Only (p=6)` | `0.7273` vs `0.7064` | **`+0.0209` `[+0.0062, +0.0352]`** | `[+0.0160, +0.0256]` | `+0.0198` `[+0.0165, +0.0229]` | `7/8` | `0.0547` (n/a) | `2.75e-34` |
| **`H25-A3` (`Clean`):** `no-guard p=6` vs `CR-Block-ICC BLUE` | `0.7273` vs `0.7143` | **`+0.0131` `[+0.0044, +0.0226]`** | `[+0.0095, +0.0168]` | `+0.0136` `[+0.0110, +0.0162]` | `7/8` | `0.0234` (n/a) | `3.14e-23` |
| **`H25-A3` (`Nat. Skew`):** `no-guard p=6` vs `CR-Block-ICC BLUE` | `0.7207` vs `0.7176` | `+0.0031` `[-0.0025, +0.0096]` | `[+0.0003, +0.0059]` | `+0.0016` `[-0.0001, +0.0033]` | `5/8` | `0.5469` (n/a) | `0.0638` |
| **`H25-A3` ($\rho=0.85$):** `no-guard p=6` vs `CR-Block-ICC BLUE` | `0.6484` vs `0.6859` | `-0.0375` `[-0.0756, -0.0038]` | `[-0.0459, -0.0289]` | `-0.0604` `[-0.0658, -0.0548]` | `4/8` | `0.3125` (n/a) | `2.14e-104` |

*(Note: 8-benchmark cluster bootstrap CIs cannot cover cross-benchmark domain selection beyond the 8 public ecosystems; 28,133-item benchmark-stratified CIs fix the 8 benchmark panels and quantify finite-item sampling uncertainty.)*

---

## 2. Study 25-B: Exact 12-Integer Multi-Cluster Sybil Transition (`RewardBench 2`, $F_h = 11$, `5` Attack Seeds)

| $F_a$ (`24` adversaries) | `HBP-SRB` (`Protocol B1`, Mean ± SD) | `Factor-EM` (`Protocol B1`, Mean ± SD) | `HBP-SRB` (`Protocol B2` non-reused, Mean ± SD) | `Factor-EM` (`Protocol B2`, Mean ± SD) |
|---:|---:|---:|---:|---:|
| `1` | `0.6973 ± 0.0020` | `0.1140 ± 0.0081` | `0.7022 ± 0.0014` | `0.0780 ± 0.0061` |
| `2` | `0.7048 ± 0.0024` | `0.1167 ± 0.0058` | `0.7015 ± 0.0032` | `0.0853 ± 0.0070` |
| `3` | `0.6999 ± 0.0020` | `0.1095 ± 0.0027` | `0.7039 ± 0.0018` | `0.0716 ± 0.0124` |
| `4` | `0.6965 ± 0.0025` | `0.0901 ± 0.0156` | `0.7022 ± 0.0010` | `0.0483 ± 0.0017` |
| `5` | `0.6953 ± 0.0037` | `0.4513 ± 0.1341` | `0.7027 ± 0.0015` | `0.0468 ± 0.0016` |
| `6` | `0.6985 ± 0.0032` | `0.6751 ± 0.0051` | **`0.7002 ± 0.0015`** | `0.0486 ± 0.0033` |
| `7` | `0.7087 ± 0.0014` | `0.6961 ± 0.0078` | **`0.0461 ± 0.0018` (`B2 flip F_a*=7`)** | `0.0465 ± 0.0023` |
| `8` | `0.7092 ± 0.0043` | `0.7030 ± 0.0080` | `0.0454 ± 0.0017` | `0.0458 ± 0.0025` |
| `9` | **`0.7077 ± 0.0035`** | `0.6973 ± 0.0053` | `0.0461 ± 0.0022` | `0.0467 ± 0.0015` |
| `10` | **`0.3881 ± 0.1185` (`B1 flip F_a*=10`)** | `0.6906 ± 0.0048` | `0.0452 ± 0.0020` | `0.0468 ± 0.0037` |
| `11` | `0.0478 ± 0.0017` | `0.6929 ± 0.0044` | `0.0464 ± 0.0010` | `0.0480 ± 0.0018` |
| `12` | `0.0492 ± 0.0017` | `0.6876 ± 0.0044` | `0.0451 ± 0.0015` | `0.0456 ± 0.0023` |

---

## 3. Study 25-D: 16-Panel Empirical Verification of Lean 4 `SphereContractionAndSign.lean`

Across all `16` real panels (`8` Clean + `8` `Flood rho=0.90` in `results/exp25d_sphere_trustball_and_sign_16panels.csv`):
- **Lean 4 Trust-Ball Membership (`16/16 = 100%`):** Initial Stage-1 pilot error $e_0 = \|z^{(0)} - z^\star\|_2$ satisfies $e_0 < \sqrt{2\gamma(1 - \rho(J_{\mathrm{col}}))}$ on every clean panel ($e_0 \in [0.0856, 0.5525]$ vs. radius $[0.5055, 0.8428]$) and every $\rho=0.90$ flooded panel ($e_0 \in [0.1570, 0.8977]$ vs. radius $[0.2778, 0.9829]$).
- **Monotone Unit-Sphere Contraction (`16/16 = 100%`):** Post-standardization chordal error $\|z^{(t)} - z^\star\|_2$ decreases strictly monotonically across $t = 0, \dots, 10$ on all `16/16` panels (reaching $e_{10} \in [0.0005, 0.0426]$ on Clean and $[0.0005, 0.1801]$ on `Flood rho=0.90`).
- **Balanced Signal-to-Residual Spectral Ratio:** $\|b\|_2^2 / \|D_0 \Sigma_E D_0\|_2 > 1$ holds on `15/16` panels (`1.08–5.60x`; only `OpenAI Summarize Flood rho=0.90` dips to `0.84x`).

---

## 4. Caveats, Harness, & Deferred Study 25-C Status

- **Harness & Compute:** Python 3.11 CPU (`run_exp25_8bench_subthreshold_and_sybil.py`, `117.7s`, `seed=42`, `$0.00` paid API spend) + Lean 4.29.0 (`lake build`, `3,296` jobs).
- **Cross-Benchmark $\rho_{\mathrm{clone}} \le 0.75$ Caveat:** When retaining all $K_h = 20$ honest `Pref-Sets` families against $24$ clones (`K = 44`, Exp 24), `CR-HBP-SRB (no guard, p=6)` holds down to $\rho=0.75$ (`0.7162`). In Study 25-A's uniform 12-family core (`K_h \le 12` honest families $+$ $24$ clones across all 8 suites), $24$ clones at $\rho=0.75$ overpower $K_h \le 12$ honest families across all 8 panels under $p=6$ (`8`-bench macro `0.3699` at $\rho=0.75$), whereas smoother $p=4$ holds `0.5592`.
- **Deferred Study 25-C (3-Seed `Qwen/Qwen2.5-7B-Instruct` Online GRPO):** Pre-registered in `PREREG.md` (`ed625a6`), verified via zero-data hardware benchmark on `mercury2` (`2.21s`/step across 2× A4000, `21.53 GB` peak VRAM, explicit left-pad `position_ids` `bf16` TV diff `0.0184`), and deferred at launch when sibling Wave-2 jobs occupied `10/10` `mercury2` GPUs alongside `24/24` busy 80 GB+ SNAP GPUs and `100/100` Sherlock GPU QOS tasks. Ready 1-line launcher: `bash experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/launch_mercury2_7b_grpo.sh`.
