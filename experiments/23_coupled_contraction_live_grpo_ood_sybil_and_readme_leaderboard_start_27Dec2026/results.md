# Experiment 23 Results Summary (`12-27-2026`)

## 1. Lean 4.29.0 Module #9 (`CoupledContraction.lean` -> `139/139` Theorems)
- `lake build` (`3,295` jobs): **`0` errors, `0` warnings**.
- `#print axioms` gate: **`139/139` public theorems across `9` modules**, `0` `sorry`, strictly standard axioms `[propext, Classical.choice, Quot.sound]`.
- Structured-hypothesis scope: assumes postulated residual-correlation Lipschitz sensitivity $|R_k - R'_k| \le L_R \delta_a$ and within-family (or $O(1/F)$ cross-family) leakage so $L_m = pL_R = O(1)$ is clone-count invariant (global unthresholded panels carry $K/K_f = O(F)$).

## 2. Live Online GRPO on Real Pretrained `GPT-2` (`K=20` Flood, 200 Held-Out IMDb Prompts, External `RoBERTa-Large` Gold)
Executed settings: `25` online GRPO steps, `BATCH_P=8`, `G=4` live rollouts/prompt, zero-dropout actor (`policy.eval()` with `torch.enable_grad()`), DeepSeek per-token $k_3$ KL ($\beta=0.04$), `LR=3e-5`, zero-leakage calibration on `256` unlabeled base rollouts.

| Policy | Held-Out Gold Win-Rate (95% CI) | Mean Gold Prob | Mean $k_3$ KL | $p_{\mathrm{Holm}}$ vs `HBP-SRB` (Win / Prob) |
|---|---:|---:|---:|---:|
| `Base GPT-2` (untrained) | `0.635` `[0.565, 0.700]` | `0.637` | `0.000` | `4.6e-6` / `1.1e-11` |
| `Uniform Z-Mean` (hijacked) | `0.530` `[0.460, 0.600]` | `0.530` | `0.954` | `1.7e-11` / `2.3e-20` |
| `Naive SVD` (hijacked) | `0.495` `[0.425, 0.565]` | `0.495` | `1.215` | `1.6e-12` / `2.1e-21` |
| `Factor-EM` (hijacked) | `0.515` `[0.445, 0.585]` | `0.517` | `1.518` | `4.7e-12` / `1.3e-21` |
| **`SRB-Spec (a=1.0)`** (ours) | **`0.840`** `[0.785, 0.890]` | **`0.839`** | `2.457` | `0.194` / `0.215` (n.s.) |
| **`HBP-SRB`** (ours) | **`0.805`** `[0.755, 0.860]` | **`0.801`** | `1.995` | `1.0` / `1.0` |
| `Oracle Gold` (bounded prob) | `0.745` `[0.680, 0.805]` | `0.746` | `1.288` | `0.091` / `3.4e-3` |

## 3. Exact Full-State `(z, a, m_eff)` Coupled Jacobians (`8/8` Real Benchmarks `< 1`)
Evaluated on orthonormal basis $Q$ of $\mathrm{col}(C_{\mathrm{std}})$ with zero frozen variables (fixed-point residual $\le 7.5\times 10^{-8}$):
- **`MT-Bench Human` (`K=58`):** $\rho = 0.2896$, $\|J\|_2 = 0.2899$
- **`JudgeBench GPT-4o` (`K=33`):** $\rho = 0.2947$, $\|J\|_2 = 0.2947$
- **`Anthropic HH` (`K=58`):** $\rho = 0.3729$, $\|J\|_2 = 0.3732$
- **`RewardBench 2` (`K=174`):** $\rho = 0.6386$, $\|J\|_2 = 0.6400$
- **`Stanford SHP` (`K=58`):** $\rho = 0.7029$, $\|J\|_2 = 0.7041$
- **`RewardBench v1` (`K=52`):** $\rho = 0.7031$, $\|J\|_2 = 0.7115$
- **`OpenAI Summarize` (`K=58`):** $\rho = 0.7274$, $\|J\|_2 = 0.7275$
- **`JudgeBench Claude-3.5` (`K=5`):** $\rho = 0.7444$, $\|J\|_2 = 0.7449$

## 4. Zero-Shot OOD Transfer & Multi-Cluster Sybil Breakdown
- **`RB2` 5-Domain LODO (`1,753` prompts, Clean / PolarityFlood):** `HBP-SRB` `0.706 / 0.656` (#1 Flood), `SRB-Spec` `0.703 / 0.651`, `HC-Bal` `0.700 / 0.625`, `Uniform` `0.707 / 0.256`, `Factor-EM` `0.684 / 0.200`, `SML` `0.710 / 0.192`, `Naive SVD` `0.708 / 0.192`.
- **`4×4 Pref-Sets` OOD (`12` off-diagonal pairs, Clean / AdvFlood):** `HBP-SRB` `0.676 / 0.607` (#1 Flood), `SRB-Spec` `0.674 / 0.605`, `HC-Bal` `0.659 / 0.593`, `Uniform` `0.706 / 0.498`, `Factor-EM` `0.683 / 0.440`, `SML` `0.689 / 0.435`, `Naive SVD` `0.690 / 0.434`.
- **Single-Cluster Clones (`0% -> 80%`, `RB2`):** `HBP-SRB` flat at `0.7062`; `SVD`/`EM` collapse at `38.9%`.
- **Multi-Cluster Sybil (`RB2`, $F_h=11$, 24 adversaries across $F_a \in \{1..12\}$):** `HBP-SRB` holds `0.6954–0.7131` for all $F_a \le 8 < 11$ and flips precisely at $F_a = 12 > 11$ (`0.0502`, exact Theorem T4 boundary); `Factor-EM` recovers at $F_a \ge 6$ (`0.6760` at $F_a=12$) as diluted noisy clusters favor honest correlation.
