"""Exp 04 refit: re-simulate raw (rho,K) squared errors, save them, and fit exponents several ways.
Usage: python refit.py OUTDIR   (numpy/scipy only; CPU, no API)"""
import sys, os, json, numpy as np
from scipy.optimize import curve_fit
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
K_SWEEP = np.array([1,2,4,8,16,32,64,128,256,512,1024])
RHOS = [0,0.01,0.05,0.1,0.3,0.5,0.8]
TAU, SIG2 = 0.5, 0.1; SIG = np.sqrt(SIG2)
NREP, NSEED = 1000, 20

def sim(rho, K, nrep, rng, clip):
    zc = rng.standard_normal((nrep,1))*SIG
    zi = rng.standard_normal((nrep,K))*SIG
    S = np.sqrt(rho)*zc + np.sqrt(1-rho)*zi + TAU
    if clip: S = np.clip(S,0,1)
    return (S.mean(1)-TAU)**2          # squared error per rep

def power_floor(K, e):                  # legacy fit: e = a K^-alpha + b
    f = lambda k,a,al,b: a*k**(-al)+b
    try:
        p,_ = curve_fit(f, K.astype(float), e, p0=[1,.5,0], maxfev=10000, bounds=([0,0,-1],[100,5,1]))
        return p[1]
    except Exception: return np.nan
def elasticity(K, e, lo=16, hi=256):
    i,j = list(K).index(lo), list(K).index(hi)
    return -np.log(e[j]/e[i])/np.log(K[j]/K[i])
def mse_floor(K, mse, free_beta):       # MSE = f + A K^-beta
    if free_beta:
        f = lambda k,fl,A,be: fl + A*k**(-be)
        p,_ = curve_fit(f, K.astype(float), mse, p0=[mse[-1],mse[0],1], maxfev=20000, bounds=([0,0,0.05],[1,10,5]), sigma=mse, absolute_sigma=False)
        return p
    f = lambda k,fl,A: fl + A/k
    p,_ = curve_fit(f, K.astype(float), mse, p0=[mse[-1],mse[0]], bounds=([0,0],[1,10]), sigma=mse)
    return np.r_[p, 1.0]
def legacy(rho, K, rmse):
    return power_floor(K, rmse) if rho==0 else power_floor(K[:8], rmse[:8])
def fits(rho, K, mse):
    rmse = np.sqrt(mse)
    fl,A,be = mse_floor(K, mse, True)
    fl1,A1,_ = mse_floor(K, mse, False)
    return dict(legacy_a_Kpow_plus_b=legacy(rho,K,rmse), local_elast_16_256=elasticity(K,rmse),
                mse_floor_f=fl1, mse_floor_A=A1, mse_beta_free=be)

rows = []; raw = {}
for clip in (True, False):
    for rho in RHOS:
        per_seed = []
        mse_runs = np.zeros((NSEED, len(K_SWEEP)))
        for s in range(NSEED):
            rng = np.random.default_rng(1000*s + 7)
            for ik,K in enumerate(K_SWEEP):
                mse_runs[s,ik] = sim(rho, int(K), NREP, rng, clip).mean()
        raw[f"clip={clip}/rho={rho}"] = mse_runs.tolist()
        for s in range(NSEED):
            d = fits(rho, K_SWEEP, mse_runs[s]); per_seed.append(d)
        pooled = fits(rho, K_SWEEP, mse_runs.mean(0))
        row = dict(clip=clip, rho=rho)
        for k in per_seed[0]:
            v = np.array([d[k] for d in per_seed])
            row[k+"_seed_mean"] = float(np.nanmean(v)); row[k+"_seed_sd"] = float(np.nanstd(v)); row[k+"_pooled"] = float(pooled[k])
        rows.append(row)
# noise-free theory
theory = []
for rho in RHOS:
    mse = SIG2*((1-rho)/K_SWEEP + rho)
    d = fits(rho, K_SWEEP, mse); d['rho']=rho; d['floor_theory']=SIG2*rho; theory.append(d)
json.dump(dict(K=K_SWEEP.tolist(), rows=rows, theory=theory, nrep=NREP, nseed=NSEED), open(f"{out}/refit_results.json","w"), indent=1)
np.savez_compressed(f"{out}/raw_mse_per_seed.npz", K=K_SWEEP, **{k.replace('/','_').replace('=',''):np.array(v) for k,v in raw.items()})
print("done")
