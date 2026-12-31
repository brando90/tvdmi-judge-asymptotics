# Experiment 29: Study 25-C current-status consistency against 54d09d7 (12-31-2026)

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/29_study25c_status_consistency_start_31Dec2026/README.md> (intended; unpublished until this folder lands on `main`)

**TLDR:** This check asks whether published Study 25-C notes still describe the completed 21-policy, 4,200-outcome record at commit `54d09d7`, where 0 of 4 registered primary comparisons were confirmed.

This experiment supports the project goal of testing when aggregated judge scores track a gold target: it keeps the online Study 25-C record readable, so later claims about correlated-judge aggregation rest on the completed comparison rather than a leftover unrun snapshot.

## Goal

Reconcile lingering present-tense unrun statements in the Experiment 25 README, ledger and linked reproducibility notes against source commit `54d09d73b9dabb1e1330323a7a0a9fb558015bfa`. Date earlier capacity snapshots. Add a deterministic consistency test for stale current-status claims and the registered verdict.

## Scope

- In scope: `experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/README.md`, `results.md`, `RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md`, `ROLLOUT_CHECKS_12-30-2026.md` and `CKPT_wave4.md`.
- Published verdict source: `results/study25c/exp25c_hypothesis_tests.json` at `54d09d7`.
- Out of scope: retraining, prompt-level sample inspection, changing the Study 25-C analysis, eligibility-gate changes, and new scientific measurements.

## Decision criterion

The check passes only when current-status text no longer claims that Study 25-C is unrun, dated historical snapshots remain labeled with their dates, and the published registered verdict remains 21 evaluations, 4,200 outcomes and 0/4 confirmed primary comparisons.

## Plan

See [PREREG.md](PREREG.md). Results: [results.md](results.md).

## Reproduction

```bash
cd experiments/29_study25c_status_consistency_start_31Dec2026
python3 check_study25c_status.py
python3 -m pytest -q test_study25c_status.py
```
