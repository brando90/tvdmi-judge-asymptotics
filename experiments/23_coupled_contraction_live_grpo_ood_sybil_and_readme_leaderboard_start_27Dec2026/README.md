# Experiment 23 — Fully Coupled Contraction (`CoupledContraction.lean`), Live Online GRPO (`GPT-2`), OOD Transfer, Sybil Breakdown & Ranked `README.md` Leaderboard

**Date:** `12-27-2026` | **Status:** COMPLETE (Stage 1 QA fixes applied; ready for Stage 2 fresh-context `agy` QA)

## Goal
Close the final two theoretical and empirical gaps identified by Experiment 22 Stage 2 QA (`8.7/10`), and add a ranked Experiment Impact Leaderboard (`Exp 00`–`Exp 23`) to the root `README.md`:
1. **Lean 4 Module #9 (`TvdmiJudge/CoupledContraction.lean`, 12 new public theorems -> `139/139` across 9 modules):** Machine-check local $O(1/F)$ contraction and $2\times 2$ product-space contraction of the fully coupled $(a, m_{\mathrm{eff}}(a))$ Stage-2 operator (Theorem T11), verified with `0` `sorry`, `0` warnings, and standard axioms `[propext, Classical.choice, Quot.sound]`.
2. **Live Online GRPO Policy Training on Real Pretrained `GPT-2` (`run_exp23_live_grpo.py`, Apple Silicon MPS):** `25` online GRPO steps (`BATCH_P=8`, `G=4` live rollouts/prompt, zero-dropout actor, DeepSeek per-token $k_3$ KL penalty $\beta=0.04$, `LR=3e-5`) under a $K=20$ flood (`5` distinct real neural sentiment models + `15` noisy inverted clones; zero-leakage weights fit strictly on `256` unlabeled base rollouts), evaluated on `200` strictly held-out IMDb test prompts by an external gold evaluator (`siebert/sentiment-roberta-large-english`).
3. **Full-State Coupled Jacobians, Zero-Shot OOD Transfer, & Multi-Cluster Sybil Breakdown (`run_exp23_ood_and_sybil.py`):** Exact full-state $(z, a, m_{\mathrm{eff}})$ Jacobians on $\mathrm{col}(C_{\mathrm{std}})$ across all `8/8` real benchmarks, zero-shot OOD weight transfer (`RB2` **5-Domain** LODO & `4×4 Pref-Sets`), and single-cluster (`0% -> 80%`) + multi-cluster Sybil ($F_a \in \{1..12\}$, $F_h=11$) sweeps validating Theorem T4.
4. **Root `README.md` Ranked Experiment Impact Leaderboard (`Exp 00`–`Exp 23`):** Sorted across Tiers 1–3 with verified numbers, paper placement, and rationale.

## Artifacts
- `run_exp23_live_grpo.py` -> `results/exp23_live_grpo_{curves,eval200}.csv`, `results/exp23_live_grpo_samples.json`
- `run_exp23_ood_and_sybil.py` -> `results/exp23_{coupled_jacobians_8bench,ood_rb2_lodo,ood_prefsets_4x4,sybil_breakdown}.csv`
- `generate_exp23_figure.py` -> `figures/fig5_live_grpo_coupled_sybil.{pdf,png}` (synced to `latex_paper/icml2027/figures/`)
- `RESULTS_EXP23_LIVE_GRPO_COUPLED_12-27-2026.md`, `results.md`, `qa_logs/stage{1,2}_agy_qa.log`, `QA_REPORT_12-27-2026.md`
