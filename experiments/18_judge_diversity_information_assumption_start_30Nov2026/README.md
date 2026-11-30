# Experiment 18: Does a judge diversity / information assumption fix the TVD-MI judge scaling law? (design, 11-30-2026)

Date: 11-30-2026. Requested by Brando (WhatsApp, Thu Nov 26 2026, voice): if the judges have no diversity or information, scaling the number of judges cannot work, so the law must also scale with the judges' knowledge, diversity or information; run experiments and try the theory.

**Run harness:** every run here is plain Python (numpy, scipy, matplotlib) on a CPU; no LLM is called, so no model is involved. Real-LLM checks are listed under "Not done".

## Bottom line of the design (what is proposed)

The existing law says the error of a K-judge ensemble shrinks like K^{-1/2}. We replace it with

    E[(TVD-MI error of the K-judge mean)^2]  =  F  +  A / K,        K_eff(K) = sigma^2 / (F + (sigma^2 - F) / K)

where F is a **floor** that more judges cannot remove, and two assumptions decide whether F is 0:

* **A1 Diversity (error-cancellation).** Judges are draws from a population whose *mean error field* is zero: E_j[ s_j(c) - tau(c) | c ] = 0. If not, F = ||mean error field||^2 > 0, and the pairwise error correlation among judges is rho = F / sigma^2, so K_eff saturates at 1/rho.
* **A2 Information (coverage).** Every part of the gold target that matters is known to a positive fraction of the judges. Parts known to no judge ("dark" knowledge, fraction d) are a floor for *any* aggregator (data processing). With balanced coverage the mean aggregator reaches d at a geometric rate (1-p)^K; with unbalanced coverage (a shared core plus a thin tail) the plain mean keeps an extra penalty (Cauchy-Schwarz) even at K = infinity.
* **A3** bounded per-judge variance (sigma^2 < infinity): gives the 1/K term.

Per-judge information (noise level sigma_e, i.e. how good each judge is) only moves A, never F: better judges cannot fix a diversity floor, and more judges cannot fix a missing-information floor.

## Experiments (all synthetic, closed-form predictions frozen in `PROTOCOL_AND_PREDICTIONS_11-30-2026.md` and `predict.py` before running)

| # | Question | Controls |
|---|---|---|
| E1 | Does a shared-bias fraction omega (diversity) create the floor F = l^2 F omega, and does sigma_e leave F alone? | null: omega = 0 (diverse): exponent -1/2, no floor. positive: omega = 1 (clones): all of the error is floor |
| E2 | Does knowledge coverage create the floor d (dark) plus the unbalanced-coverage penalty, and do diverse low-information judges still converge? | null: balanced no-dark world must reach 0; positive: clones that know little must stay at 0.9 |
| E3 | Can the diversity assumption be checked from judge agreement alone (reference-free)? | two worlds with identical judge score law, floor 0 vs 0.4 sigma^2; anchor-size sweep for estimating F with a few gold items |

Metrics in every table: TVD-MI error (RMSE on the TVD-MI scale) first, then the proper scores of the pairwise preference the ensemble implies (cross-entropy CE, RPS, TVD to the true preference probability), then Spearman and Pearson as secondary columns. Figures use `grid(True)`.

## Files

`predict.py` (frozen predictions), `run_exp18.py` (runs E1-E3), `results/` (csv, json, png/pdf), `results.md`, `JUDGE_DIVERSITY_INFORMATION_THEORY_11-30-2026.tex/.pdf` (theory with derivations and limits).

## Result (11-30-2026)

15 of 17 frozen predictions passed, 2 reported as failed; see `results.md` and the Google Doc linked there.

## Not done (stated up front)

No real LLM judge matrices (JudgeBench, RewardBench 2, SummEval) are re-analysed here: the checkout holds only summary tables, not per-judge score matrices. That check is the natural Experiment 19.
