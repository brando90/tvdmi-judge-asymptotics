# Experiment 18 results (11-30-2026): does a judge diversity / information assumption fix the TVD-MI judge scaling law?

Harness: Python (numpy/scipy) CPU simulation, no LLM and no model. Predictions were frozen in `predict.py` and the protocol file before the run (commit 6e8329e).

Dated Google Doc (same content, bottom line first): https://docs.google.com/document/d/14GUkJD7lvUNJtDiHjXsIaCPut_pKiT0sdW-B8uHtHvQ/edit

## Bottom line

**Predictions passed: 15 of 17.** The 2 failed rows (P2.3, P2.5) are small-K / estimation-noise misses explained below; the main claims P1.1-P1.4, P2.1, P2.2 and P3.1-P3.3 all passed.

## Prediction scorecard

| id | claim | pass | measured |
|---|---|---|---|
| P1.1 | omega=0, sigma_e=0.03: slope in [-0.55,-0.45]; MSE(1024) < 1.5*(0.0108+se^2)/1024 | PASS | slope=-0.503; MSE(1024)=1.07e-05 vs limit 1.71e-05 |
| P1.1 | omega=0, sigma_e=0.1: slope in [-0.55,-0.45]; MSE(1024) < 1.5*(0.0108+se^2)/1024 | PASS | slope=-0.502; MSE(1024)=1.96e-05 vs limit 3.05e-05 |
| P1.1 | omega=0, sigma_e=0.3: slope in [-0.55,-0.45]; MSE(1024) < 1.5*(0.0108+se^2)/1024 | PASS | slope=-0.501; MSE(1024)=9.77e-05 vs limit 1.48e-04 |
| P1.2 | omega=1, sigma_e=0.03: RMSE(1024)/RMSE(1) >= 0.9 | PASS | ratio=0.963 (pred 0.961) |
| P1.3 | every cell within 10% of formula | PASS | worst relative gap 0.065 at (omega,sigma_e,K)=(0.0, 0.03, 4.0) |
| P1.4 | floor present for omega>0 (MSE(1024)>=0.9*floor) and unchanged across sigma_e (within 15%) | PASS | omega=0.1: floor_fit(se=.03/.1/.3)=0.00113/0.00113/0.00112 (theory 0.00108), c1=True, c2=True; omega=0.25: floor_fit(se=.03/.1/.3)=0.00274/0.00274/0.00274 (theory 0.00270), c1=True, c2=True; omega=0.5: floor_fit(se=.03/.1/.3)=0.00545/0.00546/0.00546 (theory 0.00540), c1=True, c2=True; omega=1.0: floor_fit(se=.03/.1/.3)=0.01097/0.01098/0.01098 (theory 0.01080), c1=True, c2=True |
| P1.5 | pairwise error correlation within 0.03 of theory | PASS | all 15 cells within 0.03 |
| P1.6 | proper scores increase with omega at K=1024; omega=0 improves with K | PASS | excess_ce: rho=1.00; excess_rps: rho=1.00; excess_tvd: rho=1.00; omega=0 excess CE K=1024 0.0002 vs K=4 0.0375 |
| P2.1 | mean-aggregator floor at K=1024 within 0.03 of formula | PASS | unbalanced: 0.459 vs 0.458; balanced: 0.251 vs 0.250; no_dark_balanced: 0.003 vs 0.000; clones_know_little: 0.896 vs 0.900; diverse_know_little: 0.513 vs 0.500 |
| P2.2 | no_dark_balanced MSE(1024) < 0.03 | PASS | 0.0033 |
| P2.3 | clones_know_little within 0.03 of 0.9 at all K>=1 | **FAIL** | range 0.896-0.947 |
| P2.4 | coverage within 0.05 of formula | PASS | worst gap 0.037 |
| P2.5 | learned aggregator (32 judges) >= dark-0.01 and <= mean+0.01 | **FAIL** | unbalanced: learned=0.334 dark=0.25 mean32=0.477; balanced: learned=0.265 dark=0.25 mean32=0.273; no_dark_balanced: learned=0.056 dark=0 mean32=0.095; clones_know_little: learned=0.913 dark=0.9 mean32=0.899; diverse_know_little: learned=0.685 dark=0.5 mean32=0.745 |
| P2.6 | diverse_know_little: MSE(K=4)-MSE(K=64) >= 0.2; clones difference < 0.03 | PASS | diverse 0.937->0.658; clones 0.917->0.897 |
| P3.1 | mean pairwise correlation of worlds differs < 0.01 | PASS | A=0.6874 B=0.6867 |
| P3.2 | uncal rel error K=1024: A<0.02, B=0.40+-0.03; calibrated A~0, B~0.36 | PASS | A uncal=0.000 cal=0.000; B uncal=0.425 cal=0.379 |
| P3.3 | anchor median rel err <=0.20 at n=50 and <=0.10 at n=200 | PASS | n=50: 0.145; n=200: 0.081 |

## E1 table: TVD-MI error first, then proper scores, then Spearman/Pearson (sigma_e = 0.03, selected K)

TVD-MI error = RMSE of the plain K-judge mean vs gold. Excess CE / RPS / TVD are over the oracle that scores with the gold itself. Spearman and Pearson are secondary.

| omega | K | TVD-MI RMSE | formula RMSE | excess CE | excess RPS | excess TVD | Spearman | Pearson |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 1 | 0.1061 | 0.1082 | 0.0883 | 0.0344 | 0.1346 | 0.820 | 0.834 |
| 0.0 | 4 | 0.0576 | 0.0541 | 0.0375 | 0.0145 | 0.0777 | 0.928 | 0.937 |
| 0.0 | 16 | 0.0280 | 0.0270 | 0.0112 | 0.0043 | 0.0365 | 0.980 | 0.983 |
| 0.0 | 64 | 0.0132 | 0.0135 | 0.0026 | 0.0010 | 0.0153 | 0.995 | 0.996 |
| 0.0 | 256 | 0.0071 | 0.0068 | 0.0008 | 0.0003 | 0.0067 | 0.998 | 0.999 |
| 0.0 | 1024 | 0.0033 | 0.0034 | 0.0002 | 0.0001 | 0.0020 | 1.000 | 1.000 |
| 0.1 | 1 | 0.1100 | 0.1082 | 0.0903 | 0.0352 | 0.1363 | 0.813 | 0.827 |
| 0.1 | 4 | 0.0647 | 0.0611 | 0.0460 | 0.0178 | 0.0881 | 0.911 | 0.921 |
| 0.1 | 16 | 0.0416 | 0.0418 | 0.0230 | 0.0088 | 0.0585 | 0.958 | 0.964 |
| 0.1 | 64 | 0.0360 | 0.0353 | 0.0176 | 0.0067 | 0.0513 | 0.968 | 0.973 |
| 0.1 | 256 | 0.0339 | 0.0335 | 0.0159 | 0.0060 | 0.0488 | 0.971 | 0.976 |
| 0.1 | 1024 | 0.0332 | 0.0330 | 0.0152 | 0.0058 | 0.0479 | 0.972 | 0.977 |
| 0.25 | 1 | 0.1120 | 0.1082 | 0.0921 | 0.0360 | 0.1379 | 0.807 | 0.822 |
| 0.25 | 4 | 0.0734 | 0.0704 | 0.0568 | 0.0219 | 0.1014 | 0.889 | 0.901 |
| 0.25 | 16 | 0.0569 | 0.0571 | 0.0395 | 0.0151 | 0.0822 | 0.927 | 0.936 |
| 0.25 | 64 | 0.0542 | 0.0533 | 0.0366 | 0.0139 | 0.0796 | 0.933 | 0.941 |
| 0.25 | 256 | 0.0528 | 0.0523 | 0.0353 | 0.0134 | 0.0782 | 0.935 | 0.943 |
| 0.25 | 1024 | 0.0524 | 0.0520 | 0.0348 | 0.0132 | 0.0777 | 0.936 | 0.944 |
| 0.5 | 1 | 0.1134 | 0.1082 | 0.0959 | 0.0375 | 0.1422 | 0.799 | 0.815 |
| 0.5 | 4 | 0.0859 | 0.0835 | 0.0729 | 0.0282 | 0.1200 | 0.856 | 0.870 |
| 0.5 | 16 | 0.0760 | 0.0761 | 0.0629 | 0.0242 | 0.1101 | 0.880 | 0.892 |
| 0.5 | 64 | 0.0752 | 0.0742 | 0.0622 | 0.0238 | 0.1098 | 0.882 | 0.894 |
| 0.5 | 256 | 0.0743 | 0.0737 | 0.0614 | 0.0235 | 0.1090 | 0.884 | 0.895 |
| 0.5 | 1024 | 0.0740 | 0.0735 | 0.0611 | 0.0234 | 0.1088 | 0.885 | 0.896 |
| 1.0 | 1 | 0.1088 | 0.1082 | 0.1023 | 0.0398 | 0.1504 | 0.789 | 0.808 |
| 1.0 | 4 | 0.1057 | 0.1050 | 0.0992 | 0.0386 | 0.1473 | 0.798 | 0.815 |
| 1.0 | 16 | 0.1050 | 0.1042 | 0.0985 | 0.0383 | 0.1465 | 0.800 | 0.817 |
| 1.0 | 64 | 0.1048 | 0.1040 | 0.0984 | 0.0383 | 0.1465 | 0.800 | 0.817 |
| 1.0 | 256 | 0.1048 | 0.1039 | 0.0984 | 0.0383 | 0.1465 | 0.800 | 0.817 |
| 1.0 | 1024 | 0.1047 | 0.1039 | 0.0984 | 0.0383 | 0.1464 | 0.800 | 0.817 |

### Effective number of judges K_eff at K = 1024 (sigma_e = 0.03)

| omega | measured K_eff | formula K_eff | floor (fit) | floor (theory) |
|---|---|---|---|---|
| 0.0 | 1094.1 | 1024.0 | 0.00008 | 0.00000 |
| 0.1 | 10.6 | 10.7 | 0.00113 | 0.00108 |
| 0.25 | 4.3 | 4.3 | 0.00274 | 0.00270 |
| 0.5 | 2.1 | 2.2 | 0.00545 | 0.00540 |
| 1.0 | 1.1 | 1.1 | 0.01097 | 0.01080 |

## E2 table: knowledge coverage (relative MSE of the mean aggregator; dark = floor for any aggregator)

| world | dark | formula floor of mean | measured K=1 | K=8 | K=64 | K=1024 | learned 32 judges | mean 32 judges |
|---|---|---|---|---|---|---|---|---|
| unbalanced | 0.25 | 0.458 | 0.699 | 0.512 | 0.465 | 0.459 | 0.334 | 0.477 |
| balanced | 0.25 | 0.250 | 0.609 | 0.336 | 0.262 | 0.251 | 0.265 | 0.273 |
| no_dark_balanced | 0 | 0.000 | 0.803 | 0.328 | 0.051 | 0.003 | 0.056 | 0.095 |
| clones_know_little | 0.9 | 0.900 | 0.947 | 0.908 | 0.897 | 0.896 | 0.913 | 0.899 |
| diverse_know_little | 0.5 | 0.500 | 0.975 | 0.892 | 0.658 | 0.513 | 0.685 | 0.745 |

## E3: agreement cannot verify diversity

| world | pair corr (K=64) | uncal rel. error K=1024 | calibrated | Spearman | Pearson |
|---|---|---|---|---|---|
| A (shared component is gold) | 0.6874 | 0.000 | 0.000 | 1.000 | 1.000 |
| B (shared component corr 0.8 with gold) | 0.6867 | 0.425 | 0.379 | 0.763 | 0.782 |

Anchor size needed to estimate the floor in world B (400 draws each):

| gold items n | median relative error | CLT guide 0.67*sqrt(2/n) |
|---|---|---|
| 20 | 0.250 | 0.213 |
| 50 | 0.145 | 0.135 |
| 100 | 0.098 | 0.095 |
| 200 | 0.081 | 0.067 |
| 500 | 0.066 | 0.043 |

Figures (grid on): `results/fig1_e1_tvdmi_error_vs_K.png`, `fig2_e1_proper_scores_vs_K.png`, `fig3_e1_keff.png`, `fig4_e2_coverage.png`, `fig5_e3_anchor.png`.

## The two failed predictions (reported as failed; the frozen criteria were not changed)

- **P2.3** (clones_know_little within 0.03 of 0.9 at every K): measured 0.947 at K=1, 0.931 at K=2, 0.917 at K=4, then 0.899 at K=32 and 0.896 from K=256 on. The floor formula (0.9) is a K->infinity statement; at small K the judge noise (0.05, against a signal SD of only 0.047 for the shared core) adds error on top of it, which my prediction ignored. From K=32 up it holds within 0.003. The claim that clones stay stuck at the floor holds; the exact all-K tolerance was too tight.
- **P2.5** (learned 32-judge aggregator at most mean aggregator + 0.01): the half 'learned >= dark - 0.01' held in all five worlds (nobody beats the dark floor). The half 'learned <= mean + 0.01' failed only in clones_know_little (0.913 vs 0.899, gap 0.014): with 32 fitted weights on 5000 systems the fitted weights add estimation variance (about 33/5000 = 0.007 in relative MSE) and a world with nothing to learn gets only the penalty. In the other four worlds the learned aggregator beats the mean by up to 0.14 (unbalanced), consistent with Theorem 2(c).

## Limits and what was not done

- Synthetic Gaussian worlds only; no real LLM judge matrices (the checkout holds summary tables only). Real judges share training data, which in this theory is the floor-positive case; whether the real floor is large is untested here (next experiment).
- Spearman/Pearson were reported but not used for any claim.
- Judge strength (sigma_e) changes only the 1/K term in these runs, as predicted; this is a property of the model, not evidence about real judges.
- Theory: `JUDGE_DIVERSITY_INFORMATION_THEORY_11-30-2026.pdf` (Thm 1 two-term law, Thm 2 coverage, Thm 4 agreement cannot verify A1, Thm 5 anchor size).
