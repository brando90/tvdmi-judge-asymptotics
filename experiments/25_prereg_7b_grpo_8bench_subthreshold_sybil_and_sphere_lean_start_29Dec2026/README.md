# Experiment 25 — Pre-Registered 3-Seed `Qwen2.5-7B-Instruct` Online GRPO, All-8-Benchmark Sub-Threshold Clone & Block-ICC BLUE Suite, Exact Sybil $F_a \in \{1..12\}$, and `SphereContractionAndSign.lean` (`151` Lean Theorems)

**Start date:** 12-29-2026
**Pre-registration protocol:** [`PREREG.md`](PREREG.md) (committed and pushed to `origin/main` prior to executing Studies 25-A, 25-B, and 25-C)
**Paid API spend:** `$0.00`

## Goal & How It Tests the Project Thesis

Tests whether reference-free `TVD-MI` spectral/block-precision judge aggregation (`HBP-SRB` / `CR-HBP-SRB`):
1. **Formal Theory (`SphereContractionAndSign.lean`, +12 Lean 4.29.0 theorems $\rightarrow$ `151` total):** Closes the variational linear-contrast lower-bound bridge to `TV(p, q)`, proves post-standardization unit-sphere damped contraction with an explicit forward-invariant trust ball, and establishes the Davis–Kahan spectral eigengap sufficient condition for heuristic sign orientation alongside the rational 4-judge boundary and anchor-sign immunity.
2. **Study 25-A (`run_exp25_8bench_subthreshold_and_sybil.py`):** Generalizes Exp 24's sub-threshold correlated-clone ablation ($\rho_{\mathrm{clone}} \in [0.60, 0.997]$) from 4 `Pref-Sets` suites to **all 8 real multi-model benchmarks (`28,133` items)** with matched `Exp 20/21` panels, `CR-Block-ICC BLUE`, $p \in \{4,6,8,12\}$, and paired benchmark-cluster + item-stratified 95% bootstrap confidence intervals.
3. **Study 25-B (`run_exp25_8bench_subthreshold_and_sybil.py`):** Measures every integer $F_a \in \{1,\dots,12\}$ across 5 attack seeds on `RewardBench 2` ($F_h = 11$) under both Exp 23's generator and a train-fold-standardized, non-reused independent-latent generator.
4. **Study 25-C (`run_exp25_qwen7b_grpo.py` on `mercury2` free RTX A4000 GPUs `2..7`):** Executes a bug-free, 3-seed (`42, 137, 2026`) live online `GRPO` training sweep on **`Qwen/Qwen2.5-7B-Instruct`** (`bf16` + LoRA `r=16`) under a $K=20$ sub-threshold ($\rho_{\mathrm{clone}}=0.90$) clone-flooded real neural judge ensemble, fixing left-padded `position_ids`, `T=1.0` sampling-density alignment, isolated minibatch RNG streams, and testing both `Oracle Gold (Prob)` and `Oracle Gold (Logit)` plus `Guard-Only SVD (0.985)`.
