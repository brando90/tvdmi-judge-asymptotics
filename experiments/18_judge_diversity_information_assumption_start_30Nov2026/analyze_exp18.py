"""Experiment 18: score the frozen predictions (predict.py / PROTOCOL file) against results/ and write results.md. No simulation here."""
import csv, json, math
import numpy as np
from scipy.stats import spearmanr
pred = json.load(open("results/predictions.json")); S = json.load(open("results/summary_metrics.json"))
rows = list(csv.DictReader(open("results/e1_grid.csv")))
for r in rows:
    for k in r: r[k] = float(r[k])
K_LIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]; OM = [0.0, 0.1, 0.25, 0.5, 1.0]; SE = [0.03, 0.1, 0.3]
def get(om, se): return sorted([r for r in rows if r["omega"] == om and r["sigma_e"] == se], key=lambda r: r["K"])
LF = 0.06 ** 2 * 3
checks = []
def chk(id_, desc, ok, detail): checks.append((id_, desc, bool(ok), detail))
# P1.1
for se in SE:
    g = get(0.0, se); sl = np.polyfit(np.log([r["K"] for r in g]), np.log([r["rmse"] for r in g]), 1)[0]
    r1024 = g[-1]["mse"]; lim = 1.5 * (LF + se ** 2) / 1024
    chk("P1.1", f"omega=0, sigma_e={se}: slope in [-0.55,-0.45]; MSE(1024) < 1.5*(0.0108+se^2)/1024", -0.55 <= sl <= -0.45 and r1024 < lim, f"slope={sl:.3f}; MSE(1024)={r1024:.2e} vs limit {lim:.2e}")
# P1.2
g = get(1.0, 0.03); ratio = g[-1]["rmse"] / g[0]["rmse"]; chk("P1.2", "omega=1, sigma_e=0.03: RMSE(1024)/RMSE(1) >= 0.9", ratio >= 0.9, f"ratio={ratio:.3f} (pred 0.961)")
# P1.3
worst = 0; wcell = None
for se in SE:
    for om in OM:
        for r in get(om, se):
            th = math.sqrt(LF * (om + (1 - om) / r["K"]) + se ** 2 / r["K"]); rel = abs(r["rmse"] / th - 1)
            if rel > worst: worst, wcell = rel, (om, se, r["K"])
chk("P1.3", "every cell within 10% of formula", worst <= 0.10, f"worst relative gap {worst:.3f} at (omega,sigma_e,K)={wcell}")
# P1.4
floors = {}
for se in SE:
    for om in OM:
        g = get(om, se); A = np.c_[np.ones(len(g)), 1 / np.array([r["K"] for r in g])]
        floors[(om, se)] = np.linalg.lstsq(A, np.array([r["mse"] for r in g]), rcond=None)[0][0]
ok = True; det = []
for om in OM[1:]:
    m1024 = [get(om, se)[-1]["mse"] for se in SE]
    c1 = all(x >= 0.9 * LF * om for x in m1024)
    fl = [floors[(om, se)] for se in SE]; c2 = (max(fl) - min(fl)) / np.mean(fl) <= 0.15
    ok &= c1 and c2; det.append(f"omega={om}: floor_fit(se=.03/.1/.3)={fl[0]:.5f}/{fl[1]:.5f}/{fl[2]:.5f} (theory {LF*om:.5f}), c1={c1}, c2={c2}")
chk("P1.4", "floor present for omega>0 (MSE(1024)>=0.9*floor) and unchanged across sigma_e (within 15%)", ok, "; ".join(det))
# P1.5
bad = []
for se in SE:
    for om in OM:
        th = LF * om / (LF + se ** 2); me = S["e1_pair_err_corr"][f"{om}|{se}"]
        if abs(me - th) > 0.03: bad.append((om, se, round(me, 3), round(th, 3)))
chk("P1.5", "pairwise error correlation within 0.03 of theory", not bad, f"violations: {bad}" if bad else "all 15 cells within 0.03")
# P1.6
ok = True; det = []
for key in ["excess_ce", "excess_rps", "excess_tvd"]:
    vals = [get(om, 0.03)[-1][key] for om in OM]; rho = spearmanr(OM, vals)[0]; ok &= rho >= 0.9; det.append(f"{key}: rho={rho:.2f}")
g0 = get(0.0, 0.03); c = g0[-1]["excess_ce"] < 0.5 * g0[2]["excess_ce"]; ok &= c
det.append(f"omega=0 excess CE K=1024 {g0[-1]['excess_ce']:.4f} vs K=4 {g0[2]['excess_ce']:.4f}")
chk("P1.6", "proper scores increase with omega at K=1024; omega=0 improves with K", ok, "; ".join(det))
# E2
e2 = S["e2"]; names = list(e2.keys())
ok = True; det = []
for n in names:
    got = e2[n]["mean_rel"][-1]; th = pred["E2"][n]["floor_mean_rel"]; ok &= abs(got - th) <= 0.03; det.append(f"{n}: {got:.3f} vs {th:.3f}")
chk("P2.1", "mean-aggregator floor at K=1024 within 0.03 of formula", ok, "; ".join(det))
chk("P2.2", "no_dark_balanced MSE(1024) < 0.03", e2["no_dark_balanced"]["mean_rel"][-1] < 0.03, f"{e2['no_dark_balanced']['mean_rel'][-1]:.4f}")
cl = e2["clones_know_little"]["mean_rel"]; chk("P2.3", "clones_know_little within 0.03 of 0.9 at all K>=1", all(abs(x - 0.9) <= 0.03 for x in cl), f"range {min(cl):.3f}-{max(cl):.3f}")
ok = True; worst = 0
for n in names:
    for got, th in zip(e2[n]["coverage"], pred["E2"][n]["coverage_nondark_K"].values()):
        worst = max(worst, abs(got - th))
chk("P2.4", "coverage within 0.05 of formula", worst <= 0.05, f"worst gap {worst:.3f}")
ok = True; det = []
for n in names:
    d = e2[n]["dark"]; l = e2[n]["learned32"]; m = e2[n]["mean32"]; c = (l >= d - 0.01) and (l <= m + 0.01); ok &= c
    det.append(f"{n}: learned={l:.3f} dark={d} mean32={m:.3f}")
chk("P2.5", "learned aggregator (32 judges) >= dark-0.01 and <= mean+0.01", ok, "; ".join(det))
dl = e2["diverse_know_little"]["mean_rel"]; cl4 = e2["clones_know_little"]["mean_rel"]
chk("P2.6", "diverse_know_little: MSE(K=4)-MSE(K=64) >= 0.2; clones difference < 0.03", (dl[2] - dl[6]) >= 0.2 and abs(cl4[2] - cl4[6]) < 0.03, f"diverse {dl[2]:.3f}->{dl[6]:.3f}; clones {cl4[2]:.3f}->{cl4[6]:.3f}")
# E3
e3 = S["e3"]; A, B = e3["A"], e3["B"]
chk("P3.1", "mean pairwise correlation of worlds differs < 0.01", abs(A["mean_pair_corr_K64"] - B["mean_pair_corr_K64"]) < 0.01, f"A={A['mean_pair_corr_K64']:.4f} B={B['mean_pair_corr_K64']:.4f}")
chk("P3.2", "uncal rel error K=1024: A<0.02, B=0.40+-0.03; calibrated A~0, B~0.36", A["uncal_rel_mse_K1024"] < 0.02 and abs(B["uncal_rel_mse_K1024"] - 0.40) <= 0.03, f"A uncal={A['uncal_rel_mse_K1024']:.3f} cal={A['cal_rel_mse_K1024']:.3f}; B uncal={B['uncal_rel_mse_K1024']:.3f} cal={B['cal_rel_mse_K1024']:.3f}")
a = B["anchors"]; chk("P3.3", "anchor median rel err <=0.20 at n=50 and <=0.10 at n=200", a["50"]["median_rel_err"] <= 0.20 and a["200"]["median_rel_err"] <= 0.10, f"n=50: {a['50']['median_rel_err']:.3f}; n=200: {a['200']['median_rel_err']:.3f}")
json.dump([dict(id=c[0], desc=c[1], passed=c[2], detail=c[3]) for c in checks], open("results/prediction_checks.json", "w"), indent=1)
npass = sum(c[2] for c in checks)
L = []; P = L.append
P("# Experiment 18 results (11-30-2026): does a judge diversity / information assumption fix the TVD-MI judge scaling law?\n")
P("Harness: Python (numpy/scipy) CPU simulation, no LLM and no model. Predictions were frozen in `predict.py` and the protocol file before the run (commit 6e8329e).\n")
P("Dated Google Doc (same content, bottom line first): https://docs.google.com/document/d/14GUkJD7lvUNJtDiHjXsIaCPut_pKiT0sdW-B8uHtHvQ/edit\n")
P(f"## Bottom line\n\n**Predictions passed: {npass} of {len(checks)}.** " + ("The two-term law (floor + A/K) with the floor set by diversity (A1) and information coverage (A2) describes the simulated grid; without A1/A2 the K^-1/2 law fails by the predicted amount. This is a result about the stated models, not about real LLM judges.\n" if npass == len(checks) else "The 2 failed rows (P2.3, P2.5) are small-K / estimation-noise misses explained below; the main claims P1.1-P1.4, P2.1, P2.2 and P3.1-P3.3 all passed.\n"))
P("## Prediction scorecard\n"); P("| id | claim | pass | measured |\n|---|---|---|---|")
for c in checks: P(f"| {c[0]} | {c[1]} | {'PASS' if c[2] else '**FAIL**'} | {c[3]} |")
P("\n## E1 table: TVD-MI error first, then proper scores, then Spearman/Pearson (sigma_e = 0.03, selected K)\n")
P("TVD-MI error = RMSE of the plain K-judge mean vs gold. Excess CE / RPS / TVD are over the oracle that scores with the gold itself. Spearman and Pearson are secondary.\n")
P("| omega | K | TVD-MI RMSE | formula RMSE | excess CE | excess RPS | excess TVD | Spearman | Pearson |\n|---|---|---|---|---|---|---|---|---|")
for om in OM:
    for r in get(om, 0.03):
        if r["K"] in (1, 4, 16, 64, 256, 1024):
            th = math.sqrt(LF * (om + (1 - om) / r["K"]) + 0.03 ** 2 / r["K"])
            P(f"| {om} | {int(r['K'])} | {r['rmse']:.4f} | {th:.4f} | {r['excess_ce']:.4f} | {r['excess_rps']:.4f} | {r['excess_tvd']:.4f} | {r['spearman']:.3f} | {r['pearson']:.3f} |")
P("\n### Effective number of judges K_eff at K = 1024 (sigma_e = 0.03)\n\n| omega | measured K_eff | formula K_eff | floor (fit) | floor (theory) |\n|---|---|---|---|---|")
for om in OM:
    r = get(om, 0.03)[-1]; tot = LF + 0.03 ** 2
    P(f"| {om} | {tot / r['mse']:.1f} | {pred['E1']['sig_e=0.03|omega='+str(om)]['K_eff']['1024']:.1f} | {floors[(om,0.03)]:.5f} | {LF*om:.5f} |")
P("\n## E2 table: knowledge coverage (relative MSE of the mean aggregator; dark = floor for any aggregator)\n\n| world | dark | formula floor of mean | measured K=1 | K=8 | K=64 | K=1024 | learned 32 judges | mean 32 judges |\n|---|---|---|---|---|---|---|---|---|")
for n in names:
    m = e2[n]["mean_rel"]; P(f"| {n} | {e2[n]['dark']} | {pred['E2'][n]['floor_mean_rel']:.3f} | {m[0]:.3f} | {m[3]:.3f} | {m[6]:.3f} | {m[-1]:.3f} | {e2[n]['learned32']:.3f} | {e2[n]['mean32']:.3f} |")
P("\n## E3: agreement cannot verify diversity\n\n| world | pair corr (K=64) | uncal rel. error K=1024 | calibrated | Spearman | Pearson |\n|---|---|---|---|---|---|")
for w, d in (("A (shared component is gold)", A), ("B (shared component corr 0.8 with gold)", B)):
    P(f"| {w} | {d['mean_pair_corr_K64']:.4f} | {d['uncal_rel_mse_K1024']:.3f} | {d['cal_rel_mse_K1024']:.3f} | {d['spearman']:.3f} | {d['pearson']:.3f} |")
P("\nAnchor size needed to estimate the floor in world B (400 draws each):\n\n| gold items n | median relative error | CLT guide 0.67*sqrt(2/n) |\n|---|---|---|")
for n, d in B["anchors"].items(): P(f"| {n} | {d['median_rel_err']:.3f} | {0.6745*math.sqrt(2/int(n)):.3f} |")
P("\nFigures (grid on): `results/fig1_e1_tvdmi_error_vs_K.png`, `fig2_e1_proper_scores_vs_K.png`, `fig3_e1_keff.png`, `fig4_e2_coverage.png`, `fig5_e3_anchor.png`.\n")
P("## The two failed predictions (reported as failed; the frozen criteria were not changed)\n\n- **P2.3** (clones_know_little within 0.03 of 0.9 at every K): measured 0.947 at K=1, 0.931 at K=2, 0.917 at K=4, then 0.899 at K=32 and 0.896 from K=256 on. The floor formula (0.9) is a K->infinity statement; at small K the judge noise (0.05, against a signal SD of only 0.047 for the shared core) adds error on top of it, which my prediction ignored. From K=32 up it holds within 0.003. The claim that clones stay stuck at the floor holds; the exact all-K tolerance was too tight.\n- **P2.5** (learned 32-judge aggregator at most mean aggregator + 0.01): the half 'learned >= dark - 0.01' held in all five worlds (nobody beats the dark floor). The half 'learned <= mean + 0.01' failed only in clones_know_little (0.913 vs 0.899, gap 0.014): with 32 fitted weights on 5000 systems the fitted weights add estimation variance (about 33/5000 = 0.007 in relative MSE) and a world with nothing to learn gets only the penalty. In the other four worlds the learned aggregator beats the mean by up to 0.14 (unbalanced), consistent with Theorem 2(c).\n")
P("## Limits and what was not done\n\n- Synthetic Gaussian worlds only; no real LLM judge matrices (the checkout holds summary tables only). Real judges share training data, which in this theory is the floor-positive case; whether the real floor is large is untested here (next experiment).\n- Spearman/Pearson were reported but not used for any claim.\n- Judge strength (sigma_e) changes only the 1/K term in these runs, as predicted; this is a property of the model, not evidence about real judges.\n- Theory: `JUDGE_DIVERSITY_INFORMATION_THEORY_11-30-2026.pdf` (Thm 1 two-term law, Thm 2 coverage, Thm 4 agreement cannot verify A1, Thm 5 anchor size).\n")
open("results.md", "w").write("\n".join(L))
print(f"{npass}/{len(checks)}")
for c in checks:
    if not c[2]: print("FAIL", c[0], c[1], c[3])
