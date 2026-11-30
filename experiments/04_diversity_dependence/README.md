# Experiment 04 — Diversity and Dependence (ρ Effect)

**Tests:** Variance of equicorrelated ensemble mean (Proposition 4.2 in main_theorem.tex)

## Theory prediction

For correlated scalar scores with pairwise correlation ρ:

    Var(S̄_K | c) = σ² · ((1 − ρ)/K + ρ)

When ρ > 0, there is an irreducible error floor of σ²ρ.

## Simulation design

1. **Judge score model**: For a fixed candidate c with true quality τ(c) = 0.5:
   - Generate K correlated scores S_1,...,S_K from a multivariate normal
     with mean τ(c), variance σ² = 0.1, and equicorrelation ρ.
   - Note: τ(c) = 0.5 and σ² = 0.1 ensure clipping to [0,1] has
     small effect on the exponents, but NOT negligible: about 11% of scores are clipped (sigma = 0.316, bound at 0.5 = 1.58 sigma); it lowers the fitted floor (see results_refit_11-30-2026.md).
   - Use the standard equicorrelation construction:
     S_j = √ρ · Z_common + √(1−ρ) · Z_j + τ(c), where Z's are i.i.d.
     N(0, σ²).
   - Clip scores to [0,1].
   - Aggregate: S̄_K = mean of {S_1,...,S_K}.

2. **Protocol**: For each K in the sweep and each ρ in
   {0, 0.01, 0.05, 0.1, 0.3, 0.5, 0.8}:
   - Generate 1000 repetitions.
   - Record RMSE of S̄_K relative to τ(c).

## Plots

- Log-log plot of RMSE vs K, one curve per ρ.
  - For ρ = 0, verify slope = −0.5.
  - For ρ > 0, show the curve flattening to the floor √(σ²ρ).
  - Overlay theoretical prediction as dashed lines.
- Separate plot: fitted exponent α̂ vs ρ, showing how effective scaling
  degrades with dependence.

## Output files

- `main.py`
- `results/exp4_rmse_vs_K.pdf` / `.png`
- `results/exp4_exponent_vs_rho.pdf` / `.png`

## Run

```bash
python main.py
```


## Update 11-30-2026
The committed fitted-exponent table (results/, results_summary/) came from the April free-floor fit a*K^-alpha + b and is the exponent of the *reducible* part (theory: rises 0.5 to 1 with rho). Saturation is shown by the local elasticity. See `results_refit_11-30-2026.md`; code `refit.py`.
