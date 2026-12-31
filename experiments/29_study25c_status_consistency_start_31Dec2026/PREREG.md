# Experiment 29 preregistration: Study 25-C status consistency (12-31-2026)

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/29_study25c_status_consistency_start_31Dec2026/PREREG.md> (intended; unpublished until this folder lands on `main`)

**TLDR:** Freeze the document-consistency check before editing Study 25-C notes. This plan uses published records and synthetic fixtures only. It does not recompute the registered tests.

Date: 12-31-2026
Source commit: `54d09d73b9dabb1e1330323a7a0a9fb558015bfa` on `origin/main`
Experiment folder: `experiments/29_study25c_status_consistency_start_31Dec2026`

## Project tie

This check supports the repository goal of testing when aggregated judge scores track a gold target. Study 25-C already compared correlated-judge aggregation with a held-out sentiment classifier. The remaining risk is documentary: current-status notes can still say the study is unrun after the completed record landed.

## Frozen inputs

1. Experiment 25 README, ledger `results.md`, detailed report `RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md`, rollout notes `ROLLOUT_CHECKS_12-30-2026.md` and checkpoint `CKPT_wave4.md`, all as of `54d09d7`.
2. Published summary `experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results/study25c/exp25c_hypothesis_tests.json`.
3. Ordinary synthetic Markdown and JSON fixtures created for this check.

The freeze-time plan `PREREG.md` in Experiment 25 stays unchanged. Prompt-level CSVs and sample text stay unread.

## Registered scientific verdict already published at 54d09d7

These values are inputs, not new measurements:

- 21/21 policy evaluations
- 4,200/4,200 held-out outcomes
- `n_total_test_generations = 4200`
- `all_4_primary_hypotheses_confirmed = false`
- H25-C1, H25-C2, H25-C3 and H25-C4 each have `confirmed = false`
- 0/4 primary comparisons confirmed

This experiment will not recompute Wilcoxon tests, bootstrap intervals or classifier scores.

## Stale current-status claims

A current-status claim is stale when undated or present-tense text asserts that Study 25-C is unrun, that no 25-C outcome exists, that no policy has been trained or evaluated, or that the study still has 0 of 21 evaluations or 0 of 4,200 outcomes.

Dated historical snapshots remain allowed when the same section or line names the earlier date and marks the text as a snapshot, cutoff, earlier status or freeze-time record. Capacity notes from 12-29-2026 and 12-30-2026 stay as dated history.

## Decision criterion

Pass only if all of the following hold after reconciliation:

1. The five in-scope current-status documents contain no stale present-tense unrun claim.
2. Earlier capacity snapshots remain present and dated.
3. The published JSON still reports 4,200 generations, four unconfirmed primary comparisons and `all_4_primary_hypotheses_confirmed = false`.
4. Synthetic fixtures detect a stale current-status claim, accept a dated historical snapshot, accept a matching registered verdict and reject a mismatched verdict.

No run may depend on relaxing an eligibility gate. No GPU job, model call or private-sample inspection is part of this plan.

## Stopping rule

Stop after the deterministic checker and fixture tests pass, or after recording a remaining documentation gate if a required published file is missing. Do not open a new scientific analysis of the 4,200 outcomes.
