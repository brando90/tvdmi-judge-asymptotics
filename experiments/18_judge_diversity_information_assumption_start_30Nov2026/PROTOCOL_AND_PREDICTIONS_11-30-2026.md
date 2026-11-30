# Experiment 18 protocol and frozen predictions (11-30-2026, written before any simulation was run)

Harness: Python (numpy/scipy) CPU simulation, no LLM. Seeds: master seed 18, replicate r uses seed 18*1000+r.

## Generative model (E1)
Systems c = 1..N (N = 300; train = first 150, test = last 150). Gold tau_c = 0.5 + 0.15 g_c, g_c ~ N(0,1).
Judge j score: S_jc = tau_c + sum_{f=1..3} L_jf u_cf + sigma_e eps_jc, with u_cf, eps_jc ~ N(0,1) i.i.d.
Loadings L_jf = ell (sqrt(omega) + sqrt(1-omega) z_jf), z_jf ~ N(0,1), ell = 0.06 (so ell^2 * 3 = 0.0108 is the per-judge confounder variance).
Grid: omega in {0, .1, .25, .5, 1}; sigma_e in {.03, .1, .3}; K in {1,2,4,...,1024}; R = 60 replicates. Scores are not clipped.
TVD-MI error = RMSE of the plain mean of the first K judges against tau (no gold used to fit it). Pairwise preference: gold probability p*(c,c') = sigmoid((tau_c - tau_c')/0.1), label ~ Bernoulli(p*), 4000 random train pairs and 4000 test pairs; ensemble probability = sigmoid(a (S_c - S_c') + b) with (a,b) fit by cross-entropy on train pairs; test CE, RPS (Brier), TVD = mean |p_hat - p*|. Spearman and Pearson of the K-mean vs tau on the test systems are secondary.

## Frozen predictions E1 (exact K-law, full table in results/predictions.json)
Error variance of the K-mean = ell^2*3*(omega + (1-omega)/K) + sigma_e^2/K.
* P1.1 (null) omega = 0: the fitted log-log slope of RMSE vs K over K = 1..1024 lies in [-0.55, -0.45] for every sigma_e, and RMSE^2 at K = 1024 is below 1.5 * (0.0108 + sigma_e^2)/1024 (no floor).
* P1.2 (positive) omega = 1, sigma_e = 0.03: RMSE(1024)/RMSE(1) >= 0.9 (prediction 0.961): adding judges gives nothing.
* P1.3 For every (omega, sigma_e, K) cell the measured RMSE is within 10% of the formula.
* P1.4 For every omega > 0, RMSE^2 at K = 1024 is >= 0.9 * 0.0108 * omega (floor), and the floor does not move with sigma_e (floor estimates for the three sigma_e agree within 15%).
* P1.5 Pairwise error correlation between two judges equals 0.0108*omega/(0.0108 + sigma_e^2) within 0.03 (K = 64, measured on the residual S - tau).
* P1.6 (proper scores) At K = 1024, sigma_e = 0.03, the excess (over the oracle that scores with tau itself) of test CE, RPS and TVD increases with omega: Spearman rank correlation across the five omega values >= 0.9 for each. At omega = 0 the excess CE at K = 1024 is below 0.5 times the excess CE at K = 4. (Wording cleaned up before any run; the rule is the same as the earlier draft's last clause.)
* P1.7 Spearman/Pearson are reported but no claim is made on them; the claim is only that they cannot show a floor that RPS/CE/TVD show later than they do (reported descriptively).

## Generative model (E2: knowledge coverage)
M = 20 equal-variance components g_m ~ N(0,1); tau = 0.5 + 0.15 sum_m g_m / sqrt(M). Component class: core (known by every judge, fraction `core`), dark (known by no judge, fraction `dark`), mid (each judge knows it independently w.p. p). Judge output = 0.5 + 0.15 sum_{m known} g_m/sqrt(M) + 0.05 eps. Mean aggregator, affine-calibrated on 2000 train systems; 2000 test systems, R = 40, K up to 1024. Error is the calibrated test MSE relative to Var(tau).
Worlds (core, dark, p): unbalanced (.25,.25,.3); balanced (0,.25,.6); no_dark_balanced (0,0,.3); clones_know_little (.1,.9,0); diverse_know_little (0,.5,.1).
* P2.1 floor of the mean aggregator at K = 1024 equals 1 - (sum pi)^2/(M sum pi^2): 0.458, 0.25, 0.0, 0.9, 0.5 respectively, each within 0.03 absolute.
* P2.2 (null control) no_dark_balanced: relative MSE at K = 1024 is below 0.03.
* P2.3 (positive control) clones_know_little stays within 0.03 of 0.9 for all K >= 1.
* P2.4 coverage of non-dark components by at least one judge at K in {1,2,4,8,16,32,64} equals the table in results/predictions.json within 0.05 absolute.
* P2.5 A learned linear aggregator (OLS of tau on the scores of K = 32 judges, 5000 train systems) has test relative MSE >= dark - 0.01 in every world (nobody beats the dark floor) and <= the mean aggregator's + 0.01.
* P2.6 diverse_know_little: relative MSE at K = 4 exceeds that at K = 64 by at least 0.2 (slow geometric approach, rate (1-p)^K), while clones_know_little shows difference below 0.03.

## E3: agreement cannot verify diversity
World A: S_jc = tau_c + noise (shared component is the gold). World B: S_jc = s_c + noise, s_c = rho_s * tau_c + sqrt(1-rho_s^2)*eta_c (tau standardised, same variance), rho_s = 0.8, so the law of the score matrix is identical in A and B (Gaussian, same covariance). sigma_e = 0.1 on the tau scale (SD 0.15), K = 64 for the correlation and 1024 for the error, N = 2000.
* P3.1 the mean pairwise inter-judge correlation of the two worlds differs by less than 0.01.
* P3.2 error relative to Var(tau) at K = 1024, uncalibrated: world A below 0.02, world B = 2*(1-0.8) = 0.40 within 0.03; calibrated: 0 vs 0.36 (1 - 0.64).
* P3.3 anchor: estimating the floor F from n_gold gold items as mean((Xbar_K - tau)^2) - sigma_e^2/K: median relative error over 400 draws is <= 0.20 at n_gold = 50 and <= 0.10 at n_gold = 200 (CLT: SE about F * sqrt(2/n)).

## Decision rule
The assumption "fixes" the scaling law if P1.1-P1.4, P2.1-P2.3 and P3.1-P3.2 all hold: then the two-term law with F set by diversity/information describes the grid, and without A1/A2 the K^{-1/2} law fails by the predicted amount. Any failed prediction is reported as failed in results.md.
