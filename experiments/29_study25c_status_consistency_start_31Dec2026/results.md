# Experiment 29 results: Study 25-C status consistency (12-31-2026)

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/29_study25c_status_consistency_start_31Dec2026/results.md>

**TLDR:** The five Study 25-C notes match the published record. The offline checker and 14 implementation tests passed in the 12-31-2026 independent review (1 model, 1 stage).

**Pre-Registration Freeze Commit:** `478518a` (`Preregister the Study 25-C status-consistency check`)
**Source record:** `54d09d73b9dabb1e1330323a7a0a9fb558015bfa`

## Phase Table

| Phase | Description | Status | Evidence / Verified Numbers |
|---|---|---|---|
| P0 | Preregister the consistency check | DONE | `PREREG.md` committed at `478518a` before note edits |
| P1 | Date earlier capacity snapshots and replace present-tense unrun banners | DONE | Experiment 25 `README.md`, `results.md`, `RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md`, `ROLLOUT_CHECKS_12-30-2026.md`, `CKPT_wave4.md` |
| P2 | Deterministic consistency test | DONE | The initial checker and 7/7 tests passed. The reviewed checker and 14/14 standard-library tests passed after the fixes below. |

## Scientific outcome already published at 54d09d7

Study 25-C completed 21/21 policy evaluations across seven policies and three seeds, with 4,200/4,200 held-out outcomes. 0/4 primary comparisons met both registered criteria. The [published ledger](../25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results.md#study-25-c--12-31-2026) gives the estimates, intervals, and criteria. This review checked the existing documentation and aggregate receipt.

## Implementation findings

The checker flagged seven lines across all five notes at `54d09d7` and zero lines after reconciliation. The Experiment 25 README and detailed report said Study 25-C “remains unrun.” The ledger said “No 25-C outcome exists yet.” The rollout notes and Wave 4 checkpoint still reported zero evaluations. All five now give the completed status and date the earlier snapshots.

The initial checker missed stale headings, alternate unrun wording, and standalone zero counts. It also allowed a later date to make an unrun claim appear historical. The review added regression cases for those forms, required the registered counts in each note's status line, and checked that the summary has exactly four primary comparison flags set to false. The checker covers the five specified notes and uses line-based Markdown matching.

## Remaining gate

The offline check has no remaining gate. Its inputs are the committed notes and summary JSON. Historical records in Experiments 26–28 fall outside this check.

## Reproduction

```bash
cd experiments/29_study25c_status_consistency_start_31Dec2026
python3 -B check_study25c_status.py
python3 -B -m unittest -v test_study25c_status
```
