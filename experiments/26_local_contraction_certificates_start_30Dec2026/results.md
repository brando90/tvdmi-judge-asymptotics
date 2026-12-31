# Local convergence of judge refinement · 12-30-2026

**Doc link:** [Experiment 26](https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/26_local_contraction_certificates_start_30Dec2026/results.md)

**Status:** RUNNING (started 12-30-2026 19:09 CST)

**Last updated:** 12-30-2026 19:17 CST

As of 12-30-2026, **two of 16 trajectories violate the predicted five-step rate**. A separate interval calculation certifies a neighborhood on each of four JudgeBench panels. No pilot lies in its certified box. [Plan frozen at 72e4cbf](PREREG.md).

| Phase | Status | Evidence |
|---|---|---|
| Capacity | DONE | 0/24 direct large GPUs and 0/16 visible Sherlock H100s free. No jobs to harvest or release. |
| A. Archived rates | DONE | [All windows](results/windows.csv), 2/32 primary violations |
| B. Local certificates | DONE | [All 36 attempts](results/boxes.csv), [inputs](results/inputs.json), [summary](results/summary.json) |
| Proof | DONE | 9/9 regression checks and both new Lean declarations passed |

## A. Why the previous inference fails

The Jacobian at a late iterate measures local sensitivity. Substituting its spectral radius for a uniform constant predicts five-step upper bounds of 0.046930 and 0.437040 for flooded MT-Bench and OpenAI Summarize. The stored errors are 0.056000 and 0.533891. Both violations occur in steps 0–5. None occurs in steps 5–10. The largest excess is 0.096851. Distances use the 120-step numerical reference. All 16 recorded trajectories can decrease monotonically while violating a proposed rate.

| Formula | Point estimate | Failed panels / 16 | Failed windows / 32 | Maximum excess |
|---|---|---:|---:|---:|
| Original | Spectral radius | 2 | 2 | 0.096851 |
| Original | Operator norm | 3 | 4 | 0.096851 |
| Hemisphere, squared error | Spectral radius | 4 | 4 | 0.259709 |
| Hemisphere, squared error | Operator norm | 4 | 4 | 0.259709 |

For the operator norm the original factor also exceeds one on flooded Anthropic HH, failing the strict rate condition in both windows. The comparisons are deterministic checks on eight benchmark pairs. Confidence intervals and p-values do not apply. They test the numerical substitution, leaving the conditional theorem intact.

## B. What holds locally

All four reconstructed initial errors agree with the archive to within 2.2 × 10⁻¹⁵. For each 400-step center c we check the entire coefficient box c + P[−r,r]ᴷ in the stored basis P. Bounds below round upward. The last column bounds the center displacement in that same norm.

| JudgeBench | Judges | Largest certified grid radius | Derivative bound | Defect |
|---|---:|---:|---:|---:|
| GPT-4o clean | 33 | 2⁻²⁴ | 0.677 | 2.51 × 10⁻¹⁷ |
| GPT-4o flooded | 32 | 2⁻²⁴ | 0.585 | 2.94 × 10⁻¹⁷ |
| Claude-3.5 clean | 5 | 2⁻²⁰ | 0.886 | 4.19 × 10⁻¹⁷ |
| Claude-3.5 flooded | 17 | 2⁻²⁰ | 0.815 | 2.00 × 10⁻¹⁷ |

Each derivative bound q is below one and the center displacement is below (1 − q)r. The mean value inequality makes each box invariant. The contraction mapping theorem gives a unique fixed point within each box. This result applies to the exact real update defined by the stored rounded correlations and pilot. It establishes neither accuracy nor convergence from initialization. [Study 27](../27_certified_pilot_entry_start_30Dec2026/results.md) separately addresses entry. Local CPU, no GPU, no model calls, $0.00 paid spend.

## Analytic result

[Hemisphere.lean](../00_lean_formalization/lean/TvdmiJudge/Hemisphere.lean) proves a separate conditional result. For a unit target, unit current vector and unit proposal, suppose the current squared distance is at most two and the proposal reduces distance by a factor L < 1. With damping 0 < g ≤ 1, normalization leaves squared distance at most (1 − g + gL²) times its previous value. The premise must hold at each step. This extends the permitted initial cap, without establishing that premise from a point Jacobian. Lean 4.29.0 checked the step and a boundary witness using only propext, Classical.choice and Quot.sound.

**TLDR-end:** [tvdmi-judge-asymptotics: Wave 3] The rate fails on two panels. Four smaller, explicitly bounded neighborhoods certify.
