# Experiment 29 Live Results Ledger

**Status:** Complete. Current-status Study 25-C notes match the published 54d09d7 record. This is a documentation check, not a new scientific measurement.
**Last updated:** 12-31-2026 17:52 CST
**Pre-Registration Freeze Commit:** `478518a` (`Preregister the Study 25-C status-consistency check`)
**Source record:** `54d09d73b9dabb1e1330323a7a0a9fb558015bfa`

## Phase Table

| Phase | Description | Status | Evidence / Verified Numbers |
|---|---|---|---|
| P0 | Preregister the consistency check | DONE | `PREREG.md` committed at `478518a` before note edits |
| P1 | Date earlier capacity snapshots and replace present-tense unrun banners | DONE | Experiment 25 `README.md`, `results.md`, `RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md`, `ROLLOUT_CHECKS_12-30-2026.md`, `CKPT_wave4.md` |
| P2 | Deterministic consistency test | DONE | `python3 check_study25c_status.py` printed `PASS`. `pytest -q test_study25c_status.py` passed 7/7 |

## Scientific outcome already published at 54d09d7

Study 25-C completed 21/21 policy evaluations and 4,200/4,200 held-out outcomes. 0/4 primary comparisons met both registered criteria. The published summary still has `n_total_test_generations = 4200` and `all_4_primary_hypotheses_confirmed = false`. This experiment did not recompute those tests and did not inspect prompt-level samples.

## Implementation findings

At `54d09d7`, five current-status notes still used present-tense unrun language: the Experiment 25 README and detailed report said Study 25-C “remains unrun”; the ledger said “No 25-C outcome exists yet”; the rollout notes said no policy had been trained and listed 0 of 21 evaluations; the Wave 4 checkpoint kept a present-tense 0/21 line inside an earlier cutoff section. Those earlier capacity statements are now dated snapshots. Current-status lines report the completed 21-policy, 4,200-outcome, 0/4 record.

## Remaining gate

Independent coordinator QA is still outstanding. Notes outside this assignment’s file list, including some 12-30-2026 Experiment 27 and 28 records, still describe Study 25-C as unrun at their own cutoffs.

## Reproduction

```bash
cd experiments/29_study25c_status_consistency_start_31Dec2026
python3 check_study25c_status.py
python3 -m pytest -q test_study25c_status.py
```

**TLDR-end:** [tvdmi-judge-asymptotics: Study 25-C status] Current-status notes now match the completed 21/21, 4,200-outcome, 0/4 Study 25-C record. The checker passed and 7/7 implementation tests passed.
