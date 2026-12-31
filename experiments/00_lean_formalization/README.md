# Experiment 00 — Lean 4 Formalization

## Goal

Formalize the main consistency theorems for TVD-MI judge ensembles in Lean 4
so the core results are machine-checked.

## Status as of 12-30-2026

The project contains 153 checked declarations. The mathematical overview is in [main_theorem.tex](main_theorem.tex). The eleven [Lean modules](lean/TvdmiJudge) contain the exact hypotheses and conclusions.

| Module | Theorems | Coverage |
|---|---:|---|
| Basic | 28 | Algebraic and limiting statements for coverage, consensus, dependence, and ranking |
| NewTheory | 15 | Finite total variation, peer contrasts, clone families, and weight inequalities |
| SpectralCalibration | 11 | Bias, calibration, shared variance, and conditional spectral perturbation |
| MultiFactorContinuous | 12 | Shrinkage, proxy projection, conditional rank bounds, and measurable event witnesses |
| UnsupervisedRBSpec | 11 | Weighted Gram identity, loading sign and stability |
| HierarchicalBlue | 21 | Family covariance and precision weights |
| ConvergenceRates | 14 | Conditional damped rates and perturbation |
| PrimitiveContraction | 15 | Conditional sensitivity and variance ratios |
| CoupledContraction | 12 | Coupled state perturbation |
| SphereContractionAndSign | 12 | Projection, contrast and orientation |
| Hemisphere | 2 | Conditional squared-error step on the closed hemisphere and boundary witness |

[Experiment 26](../26_local_contraction_certificates_start_30Dec2026) separates the analytic hemisphere step from the independent interval arithmetic certificates. No panel data are included in the Lean proof.

Run `lake build` from [lean/](lean/). The rank bounds start from Rayleigh inequalities. The continuous event result takes the positive and negative set conditions of a Hahn decomposition as hypotheses.
