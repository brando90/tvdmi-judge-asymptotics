# Exp 04 refit: why the exponent rises with rho (11-30-2026)

**Harness / model:** plain Python 3 + numpy/scipy simulation on CPU (seeded, 20 seeds x 1000 reps). No LLM judge and no API calls, so there is no model to name. Code: `refit.py`, `plot_refit.py`. Raw per-seed MSE: `results_refit_11-30-2026/raw_mse_per_seed.npz`; all fits: `refit_results.json`.
Dated Google Doc: https://docs.google.com/document/d/1WALC5rxOXYRA7CsV_TaZcDPLsQxsHbjRvQKIYrNmhS0/edit


## Bottom line
- The committed table (0.52 to 0.86, rising with rho) is **not a simulation bug**. I reproduced it to 8 digits by rerunning the April code (commit cd96e44, seed 42). It is a **mislabelled fit**: that code fits RMSE = a·K^-α + b with a free floor b, so α is the decay rate of RMSE *above the floor*.
- Theory: MSE = f + A/K with f = σ²ρ and A = σ²(1-ρ). So RMSE - floor ~ 1/K once K >> (1-ρ)/ρ: α goes from 0.5 at ρ=0 up to 1 as ρ grows. Fitting the exact noise-free theory curve with the same code gives 0.50, 0.54, 0.63, 0.69, 0.82, 0.89, 0.96, matching the table. So "rising with rho" is what theory says for that quantity. Nothing in it contradicts Exp 18 Thm 1.
- The quantity that **flattens** is the local elasticity of RMSE (-d log RMSE / d log K, K 16 to 256): 0.50, 0.30, 0.13, 0.08, 0.02, 0.01, 0.00 (theory 0.50, 0.30, 0.13, 0.07, 0.02, 0.01, 0.00). That is "scaling stops helping" and is the one to quote for the law.
- Fitting the model of Thm 1 directly (MSE = f + A·K^-β, β free): β = 1.01 to 1.03 for rho up to 0.5 (theory 1); at rho 0.8 β = 1.11 ± 0.37 (too little reducible part to fit).
- The table's rho=0.8 value (0.72, R²=0.79) is fit noise: over 20 seeds the same fit gives 0.98 ± 0.41 (exact theory 0.96). Rho=0.05 vs 0.1 (0.66 > 0.65) is also noise; the 20-seed means are monotone.
- Stale artifact: `main.py` was changed on Nov 21 (6820a39) to report local elasticity, but `results/` and `results_summary/` were never regenerated, so they still hold the April legacy-fit table. Added a superseded note on them.
- Second finding: README says clipping affects < 0.1% of samples. It is 11.4% per score (σ = 0.316, bound at 0.5 = 1.58σ). Clipping shrinks the variance: fitted floor is 0.0642 vs theory 0.0800 at rho 0.8 (unclipped refit: 0.0803). It does not change the exponents (unclipped legacy fit: 0.50, 0.54, 0.63, 0.69, 0.82, 0.89, 1.01).

## Table (20 independent seeds × 1000 reps per (rho,K), K = 1..1024; clipped as in main.py; ± is sd over seeds)

| rho | committed table | legacy fit, 20 seeds | legacy fit on exact theory | local elasticity RMSE 16-256 | theory | β (MSE=f+A/K^β) | f fitted | f theory σ²ρ |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.52 | 0.50±0.02 | 0.50 | 0.501±0.012 | 0.500 | 1.01±0.01 | 0.0000 | 0.0000 |
| 0.01 | 0.54 | 0.54±0.03 | 0.54 | 0.301±0.010 | 0.297 | 1.01±0.01 | 0.0008 | 0.0010 |
| 0.05 | 0.66 | 0.62±0.03 | 0.63 | 0.131±0.009 | 0.128 | 1.01±0.03 | 0.0039 | 0.0050 |
| 0.1 | 0.65 | 0.68±0.04 | 0.69 | 0.077±0.008 | 0.074 | 1.01±0.03 | 0.0079 | 0.0100 |
| 0.3 | 0.73 | 0.81±0.06 | 0.82 | 0.024±0.007 | 0.023 | 1.02±0.06 | 0.0237 | 0.0300 |
| 0.5 | 0.86 | 0.88±0.10 | 0.89 | 0.011±0.007 | 0.010 | 1.03±0.10 | 0.0396 | 0.0500 |
| 0.8 | 0.72 | 0.98±0.41 | 0.96 | 0.002±0.007 | 0.003 | 1.11±0.37 | 0.0642 | 0.0800 |

Metrics: the proper-score metric here is RMSE/MSE of the aggregate against tau(c) (a simulation, no TVD-MI or correlation columns exist, so no Spearman/Pearson are reported).

![exponents](results_refit_11-30-2026/exp4_refit_exponents.png)

## What to say in the paper
Report the reducible-part exponent as 1 (in MSE) and the floor σ²ρ; use local elasticity to show saturation. Do not describe the legacy α as "effective scaling exponent degrading with dependence".

## Not done
- No change to the shared K range or sigma; the simulation was not redesigned. Old table files are kept, with a superseded note.
