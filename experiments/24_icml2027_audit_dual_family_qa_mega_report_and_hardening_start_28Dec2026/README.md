# Experiment 24 — Dual-Family Adversarial ICML 2027 QA, PDF/Font/Overfull Hardening, Deterministic Verification, and Mega Tech Report (`12-28-2026`)

## Goal
Following the `12-28-2026` coordinator wave dispatch:
1. Check live cluster GPU availability across all five direct-access SNAP nodes (`skampere1`–`3`, `mercury1`–`2`) and Sherlock (`gpu` partition) for the optional Best-Paper upgrade (`[p 6/10]` 7B-scale online GRPO instruction-following sweep under the explicit guardrail: *"if an 80 GB+ SNAP/Sherlock GPU is idle and uncrowded"*).
   - **Verified live `12-28-2026 18:36 CST`:** SNAP has `0/44` empty GPUs (`0/24` empty 80 GB+ GPUs across `skampere1` 8/8 A100, `skampere2` 8/8 H200, `skampere3` 8/8 B200; `mercury1` 10/10 A4000, `mercury2` 10/10 A4000) and Sherlock `gpu` partition is at its `100/100` `gpu` QOS cap with ~50+ higher-priority sibling project jobs queued. Per guardrails, we do not crowd or queue on top of sibling projects.
2. Close all remaining high-leverage submission-readiness and scientific-rigor gaps at `$0.00` cash spend:
   - Run **independent opposite-family adversarial ICML 2027 Area Chair QA** via `personal-codex` (`gpt-6.3-astra`, `high` effort, read-only) on the entire ICML 2027 manuscript, Lean 4 formalization (`139` theorems), and Exps 19–23 code/CSVs (Exps 19–23 previously had same-family `agy` Gemini QA only).
   - Fix all verified Critical, Major, and Minor findings from opposite-family QA (plus any decisive bounded local experiment if warranted).
   - Eliminate all `16` Type 3 bitmap/custom fonts (`DejaVuSans`/`STIX*`) from vector PDF figures (`pdf.fonttype = 42`), fix both `Overfull \hbox` warnings (`7.66pt` Table 2, `7.24pt` Table 6), and verify `0` undefined references/citations and `0` double-blind anonymization leaks across `main.pdf` and `main_arxiv.pdf`.
   - Build deterministic verification (`verify_numbers.py` + `pytest` unit test suite) checking Lean theorem counts, zero `sorry`/non-standard axioms, and paper-to-CSV exact numeric agreement.
   - Initialize and build the canonical chronological Rule 93 `latex_paper/mega_tech_report/mega_tech_report.pdf`.
   - Produce a brutally honest dual-family `docs/HONEST_ICML2027_READINESS_AND_AWARD_ASSESSMENT_12-28-2026.md`, refresh root `README.md` Ranked Experiment-Impact Leaderboard, sync Rule 92 Companion Google Doc, and run final post-fix `agy` (`gemini-4-carbon-high`) + deterministic verification.
