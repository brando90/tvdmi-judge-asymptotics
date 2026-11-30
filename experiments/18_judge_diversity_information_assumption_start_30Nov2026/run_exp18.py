"""Experiment 18 runner (E1 shared-bias floor, E2 knowledge coverage, E3 agreement cannot verify diversity).
Python/numpy/scipy CPU simulation, no LLM. Run: python run_exp18.py  (about 10-20 min on 4 CPUs). Predictions: predict.py (frozen first)."""
import json, math, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor

OUT = "results"
K_LIST = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
ELL, NF = 0.06, 3
SIG_E = [0.03, 0.1, 0.3]
OMEGA = [0.0, 0.1, 0.25, 0.5, 1.0]
N, NTR, R = 300, 150, 60
NPAIR = 4000
TEMP = 0.1

def sigmoid(x): return 1 / (1 + np.exp(-x))

def fit_logit(d, y):
    """CE fit of p = sigmoid(a d + b); returns (a, b)."""
    def f(w):
        z = w[0] * d + w[1]
        p = sigmoid(z)
        eps = 1e-12
        loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        g = p - y
        return loss, np.array([np.mean(g * d), np.mean(g)])
    s = float(np.std(d)) + 1e-9
    r = minimize(f, np.array([1.0 / s, 0.0]), jac=True, method="L-BFGS-B")
    return r.x

def scores(dtr, ytr, dte, yte, pstar):
    a, b = fit_logit(dtr, ytr)
    p = np.clip(sigmoid(a * dte + b), 1e-9, 1 - 1e-9)
    ce = -np.mean(yte * np.log(p) + (1 - yte) * np.log(1 - p))
    rps = np.mean((p - yte) ** 2)          # binary RPS = Brier
    tvd = np.mean(np.abs(p - pstar))
    return ce, rps, tvd

def e1_rep(args):
    omega, se, r = args
    rng = np.random.default_rng(18 * 1000 + r)
    Kmax = K_LIST[-1]
    g = rng.standard_normal(N); tau = 0.5 + 0.15 * g
    u = rng.standard_normal((N, NF))
    z = rng.standard_normal((NF, Kmax))
    L = ELL * (math.sqrt(omega) + math.sqrt(1 - omega) * z)
    S = tau[:, None] + u @ L + se * rng.standard_normal((N, Kmax))
    tr = np.arange(NTR); te = np.arange(NTR, N)
    def pairs(idx):
        i = rng.choice(idx, NPAIR); j = rng.choice(idx, NPAIR)
        m = i != j
        return i[m], j[m]
    itr, jtr = pairs(tr); ite, jte = pairs(te)
    pstar_tr = sigmoid((tau[itr] - tau[jtr]) / TEMP); pstar_te = sigmoid((tau[ite] - tau[jte]) / TEMP)
    ytr = (rng.random(len(itr)) < pstar_tr).astype(float); yte = (rng.random(len(ite)) < pstar_te).astype(float)
    orc = scores(tau[itr] - tau[jtr], ytr, tau[ite] - tau[jte], yte, pstar_te)
    cs = np.cumsum(S, axis=1)
    rows = []
    for K in K_LIST:
        sb = cs[:, K - 1] / K
        mse = float(np.mean((sb - tau) ** 2))
        ce, rps, tvd = scores(sb[itr] - sb[jtr], ytr, sb[ite] - sb[jte], yte, pstar_te)
        sp = spearmanr(sb[te], tau[te])[0]; pe = pearsonr(sb[te], tau[te])[0]
        rows.append((K, mse, ce - orc[0], rps - orc[1], tvd - orc[2], sp, pe))
    res = S[:, :8] - tau[:, None]
    c = np.corrcoef(res.T); paircorr = float((c.sum() - 8) / 56)
    return omega, se, r, rows, paircorr, orc

def run_e1():
    tasks = [(om, se, r) for se in SIG_E for om in OMEGA for r in range(R)]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(e1_rep, tasks, chunksize=6))
    agg = {}
    for omega, se, r, rows, pc, orc in out:
        d = agg.setdefault((omega, se), {"rows": [], "pc": [], "orc": []})
        d["rows"].append(rows); d["pc"].append(pc); d["orc"].append(orc)
    table = []
    for (omega, se), d in agg.items():
        arr = np.array(d["rows"])             # R x len(K) x 7
        m = arr.mean(0)
        for ki, K in enumerate(K_LIST):
            table.append(dict(omega=omega, sigma_e=se, K=K, rmse=float(math.sqrt(m[ki, 1])), mse=float(m[ki, 1]),
                excess_ce=float(m[ki, 2]), excess_rps=float(m[ki, 3]), excess_tvd=float(m[ki, 4]),
                spearman=float(m[ki, 5]), pearson=float(m[ki, 6])))
    pcs = {f"{om}|{se}": float(np.mean(d["pc"])) for (om, se), d in agg.items()}
    return table, pcs

def run_e2():
    M = 20; Ntr = Nte = 2000; R2 = 40; Kmax = 1024
    worlds = {"unbalanced": (.25, .25, .3), "balanced": (0, .25, .6), "no_dark_balanced": (0, 0, .3),
              "clones_know_little": (.1, .9, 0), "diverse_know_little": (0, .5, .1)}
    Ks = K_LIST
    res = {}
    for name, (core, dark, p) in worlds.items():
        nd = int(round(dark * M)); nc = int(round(core * M)); nm = M - nd - nc
        mean_rel = np.zeros((R2, len(Ks))); cov = np.zeros((R2, 7)); learned = np.zeros(R2); mean32 = np.zeros(R2)
        for r in range(R2):
            rng = np.random.default_rng(1800 + r)
            Kn = np.zeros((Kmax, M))
            Kn[:, nd:nd + nc] = 1
            Kn[:, nd + nc:] = rng.random((Kmax, nm)) < p
            Ntot = Ntr + Nte
            G = rng.standard_normal((Ntot, M))
            tau = 0.5 + 0.15 * G.sum(1) / math.sqrt(M)
            X = 0.5 + 0.15 * (G @ Kn.T) / math.sqrt(M) + 0.05 * rng.standard_normal((Ntot, Kmax))
            cs = np.cumsum(X, axis=1)
            for ki, K in enumerate(Ks):
                xb = cs[:, K - 1] / K
                A = np.c_[np.ones(Ntr), xb[:Ntr]]
                coef = np.linalg.lstsq(A, tau[:Ntr], rcond=None)[0]
                pred = coef[0] + coef[1] * xb[Ntr:]
                mean_rel[r, ki] = np.mean((pred - tau[Ntr:]) ** 2) / 0.15 ** 2
                if K == 32: mean32[r] = mean_rel[r, ki]
            for ci, K in enumerate([1, 2, 4, 8, 16, 32, 64]):
                known = Kn[:K].max(0)
                nondark = np.arange(nd, M)
                cov[r, ci] = known[nondark].mean() if len(nondark) else 0
            # learned (gold-anchored) linear aggregator on 32 judges, 5000 train systems
            Gl = rng.standard_normal((7000, M)); taul = 0.5 + 0.15 * Gl.sum(1) / math.sqrt(M)
            Xl = 0.5 + 0.15 * (Gl @ Kn[:32].T) / math.sqrt(M) + 0.05 * rng.standard_normal((7000, 32))
            A = np.c_[np.ones(5000), Xl[:5000]]
            coef = np.linalg.lstsq(A, taul[:5000], rcond=None)[0]
            pr = np.c_[np.ones(2000), Xl[5000:]] @ coef
            learned[r] = np.mean((pr - taul[5000:]) ** 2) / 0.15 ** 2
        res[name] = dict(core=core, dark=dark, p=p, K=Ks, mean_rel=mean_rel.mean(0).tolist(), mean_rel_sd=mean_rel.std(0).tolist(),
                         coverage=cov.mean(0).tolist(), learned32=float(learned.mean()), mean32=float(mean32.mean()))
    return res

def run_e3():
    rng = np.random.default_rng(1830)
    Nn = 2000; rho_s = 0.8; sd = 0.15; se = 0.1
    z = rng.standard_normal(Nn); tau = 0.5 + sd * z
    out = {}
    for world in "AB":
        eta = rng.standard_normal(Nn)
        s = z if world == "A" else rho_s * z + math.sqrt(1 - rho_s ** 2) * eta
        def X(K): return 0.5 + sd * s[:, None] + se * rng.standard_normal((Nn, K))
        X64 = X(64); c = np.corrcoef(X64.T); mean_corr = float((c.sum() - 64) / (64 * 63))
        X1k = X(1024); xb = X1k.mean(1)
        uncal = float(np.mean((xb - tau) ** 2) / sd ** 2)
        A = np.c_[np.ones(Nn), xb]; coef = np.linalg.lstsq(A, tau, rcond=None)[0]
        cal = float(np.mean((A @ coef - tau) ** 2) / sd ** 2)
        Ftrue = (sd ** 2) * 2 * (1 - (1.0 if world == "A" else rho_s))
        anchors = {}
        for ng in [20, 50, 100, 200, 500]:
            ests = []
            for _ in range(400):
                idx = rng.choice(Nn, ng, replace=False)
                ests.append(np.mean((xb[idx] - tau[idx]) ** 2) - se ** 2 / 1024)
            ests = np.array(ests)
            anchors[ng] = dict(median_abs_err=float(np.median(np.abs(ests - Ftrue))), median_rel_err=(float(np.median(np.abs(ests - Ftrue) / Ftrue)) if Ftrue > 0 else None),
                               mean_est=float(ests.mean()), F_true=Ftrue)
        sp = float(spearmanr(xb, tau)[0]); pe = float(pearsonr(xb, tau)[0])
        out[world] = dict(mean_pair_corr_K64=mean_corr, uncal_rel_mse_K1024=uncal, cal_rel_mse_K1024=cal, spearman=sp, pearson=pe, anchors=anchors)
    return out

def fit_floor(ks, mses):
    A = np.c_[np.ones(len(ks)), 1 / np.array(ks, float)]
    coef = np.linalg.lstsq(A, np.array(mses), rcond=None)[0]
    return float(coef[0]), float(coef[1])

def figs(e1, e2, e3, pcs):
    cols = {0.0: "#1b6ca8", 0.1: "#2a9d8f", 0.25: "#8a9a1b", 0.5: "#e08a1e", 1.0: "#c1272d"}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, se in zip(axs, SIG_E):
        for om in OMEGA:
            rows = [r for r in e1 if r["omega"] == om and r["sigma_e"] == se]
            ax.loglog([r["K"] for r in rows], [r["rmse"] for r in rows], "o-", color=cols[om], label=f"omega={om}")
            th = [math.sqrt(ELL ** 2 * NF * (om + (1 - om) / K) + se ** 2 / K) for K in K_LIST]
            ax.loglog(K_LIST, th, "--", color="k", lw=0.8)
        ax.set_title(f"sigma_e={se} (dashed: frozen formula)"); ax.set_xlabel("K judges"); ax.grid(True, which="both", alpha=.4)
    axs[0].set_ylabel("TVD-MI error (RMSE vs gold)"); axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_e1_tvdmi_error_vs_K.png", dpi=140); fig.savefig(f"{OUT}/fig1_e1_tvdmi_error_vs_K.pdf"); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, key, lab in zip(axs, ["excess_ce", "excess_rps", "excess_tvd"], ["excess CE over oracle", "excess RPS over oracle", "excess TVD to true preference"]):
        for om in OMEGA:
            rows = [r for r in e1 if r["omega"] == om and r["sigma_e"] == 0.03]
            ax.loglog([r["K"] for r in rows], [max(r[key], 1e-6) for r in rows], "o-", color=cols[om], label=f"omega={om}")
        ax.set_title(f"{lab} (sigma_e=0.03)"); ax.set_xlabel("K judges"); ax.grid(True, which="both", alpha=.4)
    axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig2_e1_proper_scores_vs_K.png", dpi=140); fig.savefig(f"{OUT}/fig2_e1_proper_scores_vs_K.pdf"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for om in OMEGA:
        rows = [r for r in e1 if r["omega"] == om and r["sigma_e"] == 0.03]
        tot = ELL ** 2 * NF + 0.03 ** 2
        ax.loglog([r["K"] for r in rows], [tot / r["mse"] for r in rows], "o-", color=cols[om], label=f"omega={om}")
    ax.set_xlabel("K judges"); ax.set_ylabel("measured K_eff = sigma^2 / MSE"); ax.grid(True, which="both", alpha=.4); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_e1_keff.png", dpi=140); fig.savefig(f"{OUT}/fig3_e1_keff.pdf"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    pal = ["#1b6ca8", "#2a9d8f", "#8a9a1b", "#c1272d", "#e08a1e"]
    for (name, d), c in zip(e2.items(), pal):
        ax.semilogx(d["K"], d["mean_rel"], "o-", color=c, label=name)
        ax.axhline(d["dark"], color=c, ls=":", lw=1)
    ax.set_xlabel("K judges"); ax.set_ylabel("relative MSE of mean aggregator (dotted: dark floor)"); ax.grid(True, which="both", alpha=.4); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_e2_coverage.png", dpi=140); fig.savefig(f"{OUT}/fig4_e2_coverage.pdf"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ngs = list(e3["B"]["anchors"].keys())
    ax.loglog(ngs, [e3["B"]["anchors"][n]["median_rel_err"] for n in ngs], "o-", color="#c1272d", label="median |relative error| of floor estimate")
    ax.loglog(ngs, [0.6745 * math.sqrt(2 / int(n)) for n in ngs], "k--", label="0.67*sqrt(2/n)")
    ax.set_xlabel("gold anchor items n"); ax.grid(True, which="both", alpha=.4); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_e3_anchor.png", dpi=140); fig.savefig(f"{OUT}/fig5_e3_anchor.pdf"); plt.close(fig)

if __name__ == "__main__":
    t0 = time.time()
    e1, pcs = run_e1(); print("E1 done", time.time() - t0, flush=True)
    e2 = run_e2(); print("E2 done", time.time() - t0, flush=True)
    e3 = run_e3(); print("E3 done", time.time() - t0, flush=True)
    import csv
    with open(f"{OUT}/e1_grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(e1[0].keys())); w.writeheader(); w.writerows(e1)
    json.dump(dict(e1_pair_err_corr=pcs, e2=e2, e3=e3), open(f"{OUT}/summary_metrics.json", "w"), indent=1)
    figs(e1, e2, e3, pcs)
    print("all done", time.time() - t0)
