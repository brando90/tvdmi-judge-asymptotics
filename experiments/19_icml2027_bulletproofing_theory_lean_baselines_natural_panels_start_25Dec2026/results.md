# Live Results: Experiment 19 — ICML 2027 Bulletproofing Suite (`12-25-2026`)

Date: 12-25-2026

**Status:** COMPLETE (`12-25-2026 15:43 CST`, started `12-25-2026 14:45 CST`; predicted `35m ± 15m`, actual `~58m` including Stage 1 QA full re-run & Stage 2 fresh-context QA)
**Last updated:** `12-25-2026 15:43 CST`
**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026/results.md>

| Phase | Status | Notes |
|---|---|---|
| 0. Bootstrap Exp 19 & `[RUN START]` email | DONE | Synced `origin/main` (Exp 18 present); pushed `fd67704`; sent `[RUN START]` email |
| 1. Lean 4 `UnsupervisedRBSpec.lean` (T1–T5) | DONE | `11` new theorems (`77/77` total across `5` modules); `lake build` `3,291` jobs, `0` `sorry`, standard axioms only |
| 2. 5-Benchmark Multi-Baseline Suite & Ablations | DONE | Post-QA-fixed `run_exp19_suite.py` (`408.85s`, `seed=42`, `$0.00` spend): full `CR-` parity, fixed `LW-GLS(a_hat)`, label-free Natural Skew, T4 `sum(v0)`, half-tie `0.5`, `p`/`tau0`/small-`n`/runtime ablations |
| 3. ICML 2027 Manuscript (`latex_paper/icml2027/`) | DONE | Anonymous `main.pdf` (`12`p, `7`-page main body, `0` errors/undef/anon leaks) + named `main_arxiv.pdf` (`14`p) with complete Appendix A proofs & Appendix B tables |
| 4. 2-Stage `agy` QA & Post-QA Deterministic Gate | DONE | Stage 1 (`gemini-4-neon-high`) `NEEDS_FIXES` (`5C/4M` fixed) -> Stage 2 fresh (`gemini-4-neon-high`) **`PASS`** (`0C/0M`, `6m` polished; **7.5/10** ICML 2027); full deterministic gate PASSED |
| 5. Publish, `agent-sync`, Drive & `[RUN DONE]` email | DONE | Pushed to `origin/main`, logged to `~/agent-sync`, sent `[RUN DONE]` email |

**TLDR-end:** [tvdmi: exp19-icml2027-bulletproof] Completed Experiment 19 (`77/77` Lean 4 theorems, 5-benchmark multi-baseline `CR-` parity suite, 7-page main-body ICML 2027 PDF, and 2-stage `agy` QA `PASS` at **7.5/10** Clear Accept).
