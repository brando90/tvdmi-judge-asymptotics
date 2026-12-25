# Live Results: Experiment 19 — ICML 2027 Bulletproofing Suite (`12-25-2026`)

Date: 12-25-2026

**Status:** RUNNING (started `12-25-2026 14:45 CST`)
**Last updated:** `12-25-2026 14:46 CST`
**Doc link:** <https://github.com/brandomiranda/tvdmi-judge-asymptotics/blob/main/experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026/results.md>

| Phase | Status | Notes |
|---|---|---|
| 0. Bootstrap Exp 19 & `[RUN START]` email | DONE | Synced `origin/main` (Exp 18 already on `main`); pushed `fd67704` & sent `[RUN START]` email |
| 1. Lean 4 `UnsupervisedRBSpec.lean` (Theorems T1–T5) | DONE | `11` new theorems (`77` total across `5` modules); `lake build` `3,291` jobs clean; `77/77` standard axioms, `0` `sorry` |
| 2. 5-Benchmark × 12-Baseline Empirical Suite & Ablations | DONE | `54.15s`, `seed=42`, `$0.00` spend: RB2 (`K=174`), RB1 (`K=52`), JB (`33+5`), MT-Bench (`17`), `p`/`τ_0`/`n`/runtime ablations + 2 figures |
| 3. ICML 2027 Manuscript (`latex_paper/icml2027/`) | DONE | Anonymous `main.pdf` (`10`p, `7`-page main body, `0` errors/undef/anon leaks) + named `main_arxiv.pdf` (`12`p), visually verified |
| 4. 2-Stage `agy` QA & Post-QA Deterministic Gate | IN PROGRESS | Running Stage 1 `agy` QA (`gemini-4-neon-xhigh`, `xhigh`) |
| 5. Publish, `agent-sync`, Drive mirror & `[RUN DONE]` email | PENDING | Final commit on `origin/main`, `agent-sync`, honest ICML 2027 / award assessment |

**TLDR-end:** [tvdmi: exp19-icml2027-bulletproof] Initialized Experiment 19 on `12-25-2026 14:46 CST` after syncing `origin/main`; starting Lean 4 formalization, 5-benchmark 12-baseline empirical suite, ICML 2027 manuscript build, and 2-stage `agy` QA.
