# Experiment 29: Study 25-C current-status consistency against 54d09d7 (12-31-2026)

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/29_study25c_status_consistency_start_31Dec2026/README.md>

**TLDR:** This check verifies that the five Study 25-C notes report the completed record at `54d09d7`. The record contains 21 policy evaluations across three seeds, 4,200 held-out outcomes, and 0 of 4 confirmed primary comparisons.

This check supports the project goal of testing when aggregated judge scores track a gold target by keeping the completed Study 25-C comparison and the earlier capacity snapshots traceable.

## Goal

Reconcile lingering present-tense unrun statements in the Experiment 25 README, ledger and linked reproducibility notes against source commit `54d09d73b9dabb1e1330323a7a0a9fb558015bfa`. Date earlier capacity snapshots. Add a deterministic consistency test for stale current-status claims and the registered verdict.

## Scope

- In scope: `experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/README.md`, `results.md`, `RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md`, `ROLLOUT_CHECKS_12-30-2026.md` and `CKPT_wave4.md`.
- Published verdict source: `results/study25c/exp25c_hypothesis_tests.json` at `54d09d7`.
- Out of scope: retraining, prompt-level sample inspection, changing the Study 25-C analysis, eligibility-gate changes, and new scientific measurements.

## Decision criterion

Each note has one dated current-status line with the completion counts and verdict. The checker also scans for common unrun and zero-count wording in Markdown and requires the earlier snapshot labels. Only the 12-29-2026 and 12-30-2026 snapshots qualify as historical for that scan. The summary JSON at `54d09d7` fixes the verdict and the 7-policy, 3-seed design.

## Plan

See the [preregistration](PREREG.md) and [implementation results](results.md).

## Reproduction

From the experiment directory, with the five Markdown notes and the published summary in the checkout, run with Python 3.10 or newer. Both commands use the standard library.

```bash
python3 -B check_study25c_status.py
python3 -B -m unittest -v test_study25c_status
```
