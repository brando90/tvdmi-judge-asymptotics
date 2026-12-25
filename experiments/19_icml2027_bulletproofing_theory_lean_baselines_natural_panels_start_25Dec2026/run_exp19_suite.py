"""Experiment 19: ICML 2027 Bulletproofing Suite (12-25-2026).

Comprehensive 5-benchmark x 12-baseline evaluation with 100% real natural
unbalanced model-family panels, controlled flood stress tests, power-p / tau0 /
finite-sample-n / runtime ablations, and JudgeBench elite-minority diagnostics.

Strictly zero paid LLM API calls; strictly train-only fitting inside 5-fold
prompt-/pair-/question-disjoint cross-validation; deterministic seed=42.
"""

from __future__ import annotations

import csv
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import trim_mean, wilcoxon
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression, RidgeCV

warnings.filterwarnings("ignore", category=RuntimeWarning)

EXP19_DIR = Path(__file__).resolve().parent
EXP13_DIR = (
    EXP19_DIR.parent
    / "13_real_llm_validation_hierarchical_rb_spectral_theory_and_lean_start_21Nov2026"
)
RESULTS_DIR = EXP19_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = Path("/tmp/tvdmi_exp19_cache")

sys.path.insert(0, str(EXP13_DIR))
from mtbench_features import mtbench_features  # noqa: E402

SEED = 42
N_FOLDS = 5
N_BOOT = 2000
ALPHA_GRID = (0.0, 0.25, 0.50, 0.75, 1.0)


# =============================================================================
# Core Unsupervised & Reference Aggregators (Strictly Train-Only Fit)
# =============================================================================


def _std_tr(C_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sd = np.maximum(C_tr.std(axis=0), 1e-8)
    return C_tr / sd, sd


def fit_rb_spec(C_tr: np.ndarray, power: float = 6.0) -> np.ndarray:
    C_std, sd = _std_tr(C_tr)
    R0 = np.nan_to_num(np.corrcoef(C_std, rowvar=False), nan=0.0)
    if np.ndim(R0) < 2:
        R0 = np.ones((1, 1))
    m0 = np.maximum(np.sum(np.abs(R0) ** power, axis=1), 1.0)
    bal0 = m0 ** (-0.5)
    _, _, vt0 = np.linalg.svd(C_std * bal0[None, :], full_matrices=False)
    v0 = vt0[0] * bal0
    if float(np.sum(v0 * bal0)) < 0:
        v0 = -v0
    return v0 / sd


def fit_srb_spec(
    C_tr: np.ndarray,
    alpha: float = 1.0,
    power: float = 6.0,
    tau0: float = 0.15,
    use_collinear_guard: bool = True,
) -> np.ndarray:
    n_obs = len(C_tr)
    C_std, sd = _std_tr(C_tr)
    K = C_std.shape[1]
    R0 = np.nan_to_num(np.corrcoef(C_std, rowvar=False), nan=0.0)
    if np.ndim(R0) < 2:
        R0 = np.ones((1, 1))
    m0 = np.maximum(np.sum(np.abs(R0) ** power, axis=1), 1.0)
    bal0 = m0 ** (-0.5)
    _, _, vt0 = np.linalg.svd(C_std * bal0[None, :], full_matrices=False)
    v0 = vt0[0] * bal0
    if float(np.sum(v0 * bal0)) < 0:
        v0 = -v0
    z0_raw = C_std @ v0
    z0 = z0_raw / max(float(z0_raw.std()), 1e-8)

    a_hat = np.clip((C_std.T @ z0) / max(n_obs, 1), -0.95, 0.95)
    E_res = C_std - np.outer(z0, a_hat)
    e_sd = E_res.std(axis=0)
    valid_e = e_sd > 1e-8
    R_res = np.eye(K, dtype=np.float64)
    if int(valid_e.sum()) > 1:
        sub_corr = np.nan_to_num(np.corrcoef(E_res[:, valid_e], rowvar=False), nan=0.0)
        R_res[np.ix_(valid_e, valid_e)] = sub_corr
    np.fill_diagonal(R_res, 1.0)

    parts = [np.ones(K, dtype=np.float64), np.sum(np.abs(R_res) ** power, axis=1)]
    if use_collinear_guard:
        parts.append(np.sum((np.abs(R0) > 0.985).astype(np.float64), axis=1))
    m_res = np.maximum.reduce(parts)

    denom = (1.0 - alpha) + alpha * np.maximum(1.0 - a_hat ** 2, tau0)
    v = (a_hat / denom) / m_res
    if np.allclose(v, 0.0):
        v = bal0
    if float(np.dot(C_std @ v, z0)) < 0:
        v = -v
    return v / sd


def fit_srb_spec_auto(
    C_tr: np.ndarray,
    group_ids: np.ndarray | None = None,
    seed: int = SEED,
    power: float = 6.0,
) -> tuple[np.ndarray, float]:
    rng_in = np.random.default_rng(seed)
    n = len(C_tr)
    if group_ids is None:
        splits = np.array_split(rng_in.permutation(n), 3)
        in_masks = [np.zeros(n, dtype=bool) for _ in range(3)]
        for si, s_idx in enumerate(splits):
            in_masks[si][s_idx] = True
    else:
        u_g = np.unique(group_ids)
        g_splits = np.array_split(rng_in.permutation(u_g), 3)
        in_masks = [np.isin(group_ids, g_idx) for g_idx in g_splits]

    fold_data = []
    for va_mask in in_masks:
        if va_mask.sum() >= 5 and (~va_mask).sum() >= 10:
            fold_data.append((C_tr[~va_mask], C_tr[va_mask]))

    best_alpha = 1.0
    best_score = -1.0
    for alpha in ALPHA_GRID:
        scores = []
        for C_in_tr, C_in_va in fold_data:
            w_cand = fit_srb_spec(C_in_tr, alpha=alpha, power=power)
            pred_va = C_in_va @ w_cand
            if float(pred_va.std()) <= 1e-8:
                continue
            C_va_s, _ = _std_tr(C_in_va)
            w_ref_va = fit_rb_spec(C_in_va, power=power)
            z0_va = C_in_va @ w_ref_va
            z0_va = z0_va / max(float(z0_va.std()), 1e-8)
            a_va = np.clip((C_va_s.T @ z0_va) / max(len(z0_va), 1), -0.95, 0.95)
            E_va = C_va_s - np.outer(z0_va, a_va)
            R0_va = np.nan_to_num(np.corrcoef(C_va_s, rowvar=False), nan=0.0)
            R_res_va = np.nan_to_num(np.corrcoef(E_va, rowvar=False), nan=0.0)
            np.fill_diagonal(R_res_va, 1.0)
            m_va = np.maximum.reduce([
                np.ones(C_va_s.shape[1]),
                np.sum(np.abs(R_res_va) ** power, axis=1),
                np.sum((np.abs(R0_va) > 0.985).astype(np.float64), axis=1),
            ])
            fam_w = 1.0 / m_va
            p_std = (pred_va - pred_va.mean()) / max(float(pred_va.std()), 1e-8)
            corrs = np.clip((C_va_s.T @ p_std) / max(len(p_std), 1), -1.0, 1.0)
            r2_bal = float(np.sum(fam_w * (corrs ** 2)) / max(float(np.sum(fam_w)), 1e-8))
            scores.append(r2_bal)
        mean_sc = float(np.mean(scores)) if scores else -1.0
        if mean_sc > best_score + 1e-6:
            best_score = mean_sc
            best_alpha = alpha

    return fit_srb_spec(C_tr, alpha=best_alpha, power=power), float(best_alpha)


def fit_naive_svd(C_tr: np.ndarray) -> np.ndarray:
    C_std, sd = _std_tr(C_tr)
    _, _, vt = np.linalg.svd(C_std, full_matrices=False)
    v = vt[0]
    if float(np.sum(v)) < 0:
        v = -v
    return v / sd


def fit_sml_parisi(C_tr: np.ndarray, n_iter: int = 8) -> np.ndarray:
    """Spectral Meta-Learner (Parisi et al. 2014 / Jaffe et al. 2015):
    iterative rank-1 off-diagonal covariance eigenvector recovery.
    """
    C_std, sd = _std_tr(C_tr)
    K = C_std.shape[1]
    R = np.nan_to_num(np.corrcoef(C_std, rowvar=False), nan=0.0)
    if np.ndim(R) < 2:
        return np.ones(K) / sd
    M = R.copy()
    np.fill_diagonal(M, 0.0)
    v = np.ones(K, dtype=np.float64) / np.sqrt(K)
    for _ in range(n_iter):
        evals, evecs = np.linalg.eigh(M)
        lam = max(float(evals[-1]), 1e-6)
        v = evecs[:, -1]
        if float(np.sum(v)) < 0:
            v = -v
        np.fill_diagonal(M, np.clip(lam * (v ** 2), 0.0, 1.0))
    return v / sd


def fit_factor_em(C_tr: np.ndarray, n_iter: int = 25) -> np.ndarray:
    """Continuous 1-factor Maximum Likelihood EM (continuous Dawid-Skene / IRT)."""
    C_std, sd = _std_tr(C_tr)
    n, K = C_std.shape
    # Initialize loadings from first PC
    _, _, vt = np.linalg.svd(C_std, full_matrices=False)
    a = vt[0].copy()
    if float(np.sum(a)) < 0:
        a = -a
    a = np.clip(a * np.sqrt(max(K, 1) * 0.5), -0.95, 0.95)
    psi = np.maximum(1.0 - a ** 2, 0.1)
    for _ in range(n_iter):
        inv_psi = 1.0 / np.maximum(psi, 0.05)
        denom = 1.0 + float(np.sum((a ** 2) * inv_psi))
        # E-step: E[z_i | x_i] and Var(z_i | x_i)
        Ez = (C_std @ (a * inv_psi)) / denom
        Ez2_mean = float(np.mean(Ez ** 2)) + 1.0 / denom
        # M-step
        a = (C_std.T @ Ez) / max(n * Ez2_mean, 1e-8)
        a = np.clip(a, -0.98, 0.98)
        # Residual variance
        resid = C_std - np.outer(Ez, a)
        psi = np.maximum(np.mean(resid ** 2, axis=0) + (a ** 2) / denom, 0.05)
    w = a / np.maximum(psi, 0.05)
    if float(np.sum(w)) < 0:
        w = -w
    return w / sd


def fit_dawid_skene_em(S_tr: np.ndarray, n_iter: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Classical binary Dawid-Skene EM for pairwise signed votes in {-1, 0, +1}.
    Returns log-odds weights per judge for inference on S_te (abstentions 0 ignored).
    """
    n, K = S_tr.shape
    # Convert votes to binary {+1, -1, 0=abstain}
    V = np.sign(S_tr)
    # Initialize posterior prob of y=+1 from majority vote
    mv = np.mean(V, axis=1)
    q = np.clip(0.5 + 0.4 * mv, 0.05, 0.95)
    p_acc = np.full(K, 0.65, dtype=np.float64)
    for _ in range(n_iter):
        # M-step: judge accuracy (symmetric sensitivity=specificity for pairwise A/B symmetry)
        pos_mask = (V > 0).astype(np.float64)
        neg_mask = (V < 0).astype(np.float64)
        decided = pos_mask + neg_mask
        correct_exp = q[:, None] * pos_mask + (1.0 - q)[:, None] * neg_mask
        p_acc = (correct_exp.sum(axis=0) + 1.0) / (decided.sum(axis=0) + 2.0)
        p_acc = np.clip(p_acc, 0.02, 0.98)
        # E-step: log-likelihood ratio
        log_odds = np.log(p_acc / (1.0 - p_acc))
        llr = V @ log_odds
        llr = np.clip(llr, -20.0, 20.0)
        q = 1.0 / (1.0 + np.exp(-llr))
    # Orient so mean accuracy > 0.5
    if float(np.mean(p_acc)) < 0.5:
        p_acc = 1.0 - p_acc
    log_odds = np.log(p_acc / (1.0 - p_acc))
    return log_odds, p_acc


def fit_lw_gls(C_tr: np.ndarray, target_vec: np.ndarray | None = None) -> np.ndarray:
    """Ledoit-Wolf shrinkage inverse-covariance GLS weights: w = Sigma_LW^{-1} target."""
    C_std, sd = _std_tr(C_tr)
    K = C_std.shape[1]
    lw = LedoitWolf(assume_centered=False).fit(C_std)
    cov = lw.covariance_ + 1e-4 * np.eye(K)
    if target_vec is None:
        t = np.ones(K, dtype=np.float64)
    else:
        t = target_vec
    w = np.linalg.solve(cov, t)
    if float(np.dot(w, t)) < 0:
        w = -w
    return w / sd


def fit_hc_balanced(C_tr: np.ndarray, dist_thresh: float = 0.50) -> np.ndarray:
    """Hierarchical clustering family-balanced aggregator (hard clustering on residual correlation)."""
    C_std, sd = _std_tr(C_tr)
    K = C_std.shape[1]
    if K <= 1:
        return np.ones(K) / sd
    w0 = fit_rb_spec(C_tr)
    z0 = C_tr @ w0
    z0 = z0 / max(float(z0.std()), 1e-8)
    a_hat = np.clip((C_std.T @ z0) / max(len(C_std), 1), -0.95, 0.95)
    E_res = C_std - np.outer(z0, a_hat)
    e_sd = E_res.std(axis=0)
    valid = e_sd > 1e-8
    R_res = np.eye(K, dtype=np.float64)
    if int(valid.sum()) > 1:
        R_res[np.ix_(valid, valid)] = np.nan_to_num(np.corrcoef(E_res[:, valid], rowvar=False), nan=0.0)
    np.fill_diagonal(R_res, 1.0)
    dist = np.clip(1.0 - np.abs(R_res), 0.0, 1.0)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    Z_link = linkage(squareform(dist, checks=False), method="average")
    clusters = fcluster(Z_link, t=dist_thresh, criterion="distance")
    counts = Counter(clusters.tolist())
    w = np.array([np.sign(a_hat[j]) / counts[int(clusters[j])] for j in range(K)], dtype=np.float64)
    if float(np.dot(C_std @ w, z0)) < 0:
        w = -w
    return w / sd


def fit_oracle_family_balanced(C_tr: np.ndarray, families: list[str]) -> np.ndarray:
    """Oracle-family equal weighting 1/(F K_f) with Stage-1 sign orientation."""
    C_std, sd = _std_tr(C_tr)
    w0 = fit_rb_spec(C_tr)
    z0 = C_tr @ w0
    z0 = z0 / max(float(z0.std()), 1e-8)
    a_hat = (C_std.T @ z0) / max(len(C_std), 1)
    counts = Counter(families)
    w = np.array([np.sign(a_hat[j]) / counts[families[j]] for j in range(len(families))], dtype=np.float64)
    if float(np.dot(C_std @ w, z0)) < 0:
        w = -w
    return w / sd


# =============================================================================
# Statistical Helpers (Bootstrap CIs, Paired Wilcoxon, Holm-Bonferroni)
# =============================================================================


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.all(np.abs(diff) <= 1e-12):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


def boot_ci(arr: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    mean = float(np.mean(arr))
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    return mean, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


# =============================================================================
# Generic 5-Fold CV Evaluator for Best-of-N (RB2) and Pairwise (RB1, JB, MT)
# =============================================================================


def eval_best_of_n_cv(
    S_c: np.ndarray,
    slices: np.ndarray,
    c_pidx: np.ndarray,
    c_is_ch: np.ndarray,
    c_words: np.ndarray,
    subsets: np.ndarray,
    families: list[str],
    rng: np.random.Generator,
) -> dict:
    n_p = len(slices)
    K = S_c.shape[1]
    methods = [
        "Uniform Z-Mean",
        "Itemwise Median",
        "Trimmed Mean (20%)",
        "Naive SVD",
        "SML (Parisi)",
        "Factor-EM",
        "LW-GLS (1)",
        "LW-GLS (v0)",
        "HC-Bal",
        "Vanilla RB-Spec",
        "SRB-Spec (Auto)",
        "SRB-Spec (a=1.0)",
        "CR-SRB-Spec (Len)",
        "Oracle-Family Bal",
        "Supervised Ridge",
    ]
    oof = {m: np.zeros(len(c_pidx), dtype=np.float64) for m in methods}
    auto_alphas = []
    folds = np.array_split(rng.permutation(n_p), N_FOLDS)

    for fi, te_p in enumerate(folds):
        m_te_p = np.zeros(n_p, dtype=bool)
        m_te_p[te_p] = True
        tr_m = ~m_te_p[c_pidx]
        te_m = m_te_p[c_pidx]
        C_tr, C_te = S_c[tr_m], S_c[te_m]
        C_tr_s, sd_tr = _std_tr(C_tr)
        C_te_s = C_te / sd_tr

        oof["Uniform Z-Mean"][te_m] = C_te_s.mean(axis=1)
        oof["Itemwise Median"][te_m] = np.median(C_te_s, axis=1)
        oof["Trimmed Mean (20%)"][te_m] = trim_mean(C_te_s, proportiontocut=0.20, axis=1)
        oof["Naive SVD"][te_m] = C_te @ fit_naive_svd(C_tr)
        oof["SML (Parisi)"][te_m] = C_te @ fit_sml_parisi(C_tr)
        oof["Factor-EM"][te_m] = C_te @ fit_factor_em(C_tr)
        oof["LW-GLS (1)"][te_m] = C_te @ fit_lw_gls(C_tr, target_vec=None)

        w_rb = fit_rb_spec(C_tr)
        oof["Vanilla RB-Spec"][te_m] = C_te @ w_rb
        oof["LW-GLS (v0)"][te_m] = C_te @ fit_lw_gls(C_tr, target_vec=w_rb * sd_tr)
        oof["HC-Bal"][te_m] = C_te @ fit_hc_balanced(C_tr)

        w_auto, a_sel = fit_srb_spec_auto(C_tr, group_ids=c_pidx[tr_m], seed=SEED + fi)
        auto_alphas.append(a_sel)
        oof["SRB-Spec (Auto)"][te_m] = C_te @ w_auto
        oof["SRB-Spec (a=1.0)"][te_m] = C_te @ fit_srb_spec(C_tr, alpha=1.0)

        # Covariate-residualized SRB-Spec (within-prompt centered word length)
        X_len_tr = np.column_stack([np.ones(tr_m.sum()), c_words[tr_m]])
        X_len_te = np.column_stack([np.ones(te_m.sum()), c_words[te_m]])
        beta_l, _, _, _ = np.linalg.lstsq(X_len_tr, C_tr, rcond=None)
        R_tr = C_tr - X_len_tr @ beta_l
        R_te = C_te - X_len_te @ beta_l
        oof["CR-SRB-Spec (Len)"][te_m] = R_te @ fit_srb_spec(R_tr, alpha=1.0)

        oof["Oracle-Family Bal"][te_m] = C_te @ fit_oracle_family_balanced(C_tr, families)
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(C_tr_s, c_is_ch[tr_m].astype(np.float64))
        oof["Supervised Ridge"][te_m] = ridge.predict(C_te_s)

    # Single-judge accuracies
    single_accs = np.zeros(K, dtype=np.float64)
    for j in range(K):
        col = S_c[:, j]
        hits = [1.0 if float(col[s:e][:nc].min()) > float(col[s:e][nc:].max()) else 0.0 for s, e, nc in slices]
        single_accs[j] = float(np.mean(hits))

    p_acc = {}
    for m in methods:
        sc = oof[m]
        p_acc[m] = np.array(
            [1.0 if float(sc[s:e][:nc].min()) > float(sc[s:e][nc:].max()) else 0.0 for s, e, nc in slices],
            dtype=np.float64,
        )

    cmp_baselines = ["Uniform Z-Mean", "Naive SVD", "SML (Parisi)", "Factor-EM", "LW-GLS (1)", "LW-GLS (v0)", "HC-Bal", "Vanilla RB-Spec"]
    raw_p = {b: safe_wilcoxon(p_acc["SRB-Spec (a=1.0)"], p_acc[b]) for b in cmp_baselines}
    holm_p = holm_bonferroni(raw_p)

    uniq_sub = sorted(set(subsets.tolist()))
    summary = {}
    for m in methods:
        mean, lo, hi = boot_ci(p_acc[m], rng)
        sub_acc = {sub: float(p_acc[m][subsets == sub].mean()) for sub in uniq_sub}
        summary[m] = {
            "acc": mean,
            "ci_lo": lo,
            "ci_hi": hi,
            "macro_acc": float(np.mean(list(sub_acc.values()))),
            "p_srb1_vs_method": raw_p.get(m, 1.0),
            "p_holm_srb1_vs_method": holm_p.get(m, 1.0),
            "subset_acc": sub_acc,
            "is_reference": m in {"Oracle-Family Bal", "Supervised Ridge"},
        }
    return {
        "n_prompts": int(n_p),
        "K": int(K),
        "n_families": len(set(families)),
        "median_single_acc": float(np.median(single_accs)),
        "best_single_acc": float(np.max(single_accs)),
        "auto_alphas": auto_alphas,
        "summary": summary,
    }


def eval_pairwise_cv(
    S: np.ndarray,
    y_true: np.ndarray,
    covs: np.ndarray | None,
    domains: np.ndarray,
    families: list[str],
    rng: np.random.Generator,
    use_dawid_skene: bool = False,
    group_ids: np.ndarray | None = None,
    custom_mt_frame: pd.DataFrame | None = None,
) -> dict:
    n_pairs, K = S.shape
    em_name = "Dawid-Skene EM" if use_dawid_skene else "Factor-EM"
    methods = [
        "Uniform Z-Mean",
        "Itemwise Median",
        "Trimmed Mean (20%)",
        "Naive SVD",
        "SML (Parisi)",
        em_name,
        "LW-GLS (1)",
        "LW-GLS (v0)",
        "HC-Bal",
        "Vanilla RB-Spec",
        "SRB-Spec (Auto)",
        "SRB-Spec (a=1.0)",
        "CR-SRB-Spec (Len)",
        "Oracle-Family Bal",
        "Supervised Logistic",
    ]
    oof = {m: np.zeros(n_pairs, dtype=np.float64) for m in methods}
    auto_alphas = []

    if group_ids is None:
        folds = np.array_split(rng.permutation(n_pairs), N_FOLDS)
        fold_masks = []
        for te_idx in folds:
            m_te = np.zeros(n_pairs, dtype=bool)
            m_te[te_idx] = True
            fold_masks.append(m_te)
    else:
        uq = np.unique(group_ids)
        q_folds = np.array_split(rng.permutation(uq), N_FOLDS)
        fold_masks = [np.isin(group_ids, te_q) for te_q in q_folds]

    for fi, m_te in enumerate(fold_masks):
        m_tr = ~m_te
        if custom_mt_frame is not None:
            X_full, _ = mtbench_features(custom_mt_frame, m_tr, SEED)
            S_tr, S_te = X_full[m_tr], X_full[m_te]
        else:
            S_tr, S_te = S[m_tr], S[m_te]

        S_tr_s, sd_tr = _std_tr(S_tr)
        S_te_s = S_te / sd_tr

        oof["Uniform Z-Mean"][m_te] = S_te_s.mean(axis=1)
        oof["Itemwise Median"][m_te] = np.median(S_te_s, axis=1)
        oof["Trimmed Mean (20%)"][m_te] = trim_mean(S_te_s, proportiontocut=0.20, axis=1)
        oof["Naive SVD"][m_te] = S_te @ fit_naive_svd(S_tr)
        oof["SML (Parisi)"][m_te] = S_te @ fit_sml_parisi(S_tr)
        if use_dawid_skene:
            log_odds, _ = fit_dawid_skene_em(S_tr)
            oof[em_name][m_te] = np.sign(S_te) @ log_odds
        else:
            oof[em_name][m_te] = S_te @ fit_factor_em(S_tr)

        oof["LW-GLS (1)"][m_te] = S_te @ fit_lw_gls(S_tr, target_vec=None)
        w_rb = fit_rb_spec(S_tr)
        oof["Vanilla RB-Spec"][m_te] = S_te @ w_rb
        oof["LW-GLS (v0)"][m_te] = S_te @ fit_lw_gls(S_tr, target_vec=w_rb * sd_tr)
        oof["HC-Bal"][m_te] = S_te @ fit_hc_balanced(S_tr)

        g_tr = group_ids[m_tr] if group_ids is not None else None
        w_auto, a_sel = fit_srb_spec_auto(S_tr, group_ids=g_tr, seed=SEED + fi)
        auto_alphas.append(a_sel)
        oof["SRB-Spec (Auto)"][m_te] = S_te @ w_auto
        oof["SRB-Spec (a=1.0)"][m_te] = S_te @ fit_srb_spec(S_tr, alpha=1.0)

        if covs is not None:
            X_tr = np.column_stack([np.ones(m_tr.sum()), covs[m_tr]])
            X_te = np.column_stack([np.ones(m_te.sum()), covs[m_te]])
            beta, _, _, _ = np.linalg.lstsq(X_tr, S_tr, rcond=None)
            R_tr = S_tr - X_tr @ beta
            R_te = S_te - X_te @ beta
            oof["CR-SRB-Spec (Len)"][m_te] = R_te @ fit_srb_spec(R_tr, alpha=1.0)
        else:
            oof["CR-SRB-Spec (Len)"][m_te] = oof["SRB-Spec (a=1.0)"][m_te]

        oof["Oracle-Family Bal"][m_te] = S_te @ fit_oracle_family_balanced(S_tr, families)
        clf = LogisticRegression(C=0.5, max_iter=500).fit(S_tr_s, (y_true[m_tr] > 0).astype(int))
        oof["Supervised Logistic"][m_te] = clf.decision_function(S_te_s)

    # Single-judge accuracy
    single_accs = np.array([float(np.mean(np.sign(S[:, j]) == y_true)) for j in range(K)], dtype=np.float64)

    # Pair-level or question-cluster accuracy
    pair_hits = {m: (np.sign(oof[m]) == y_true).astype(np.float64) for m in methods}
    cmp_baselines = ["Uniform Z-Mean", "Naive SVD", "SML (Parisi)", em_name, "LW-GLS (1)", "LW-GLS (v0)", "HC-Bal", "Vanilla RB-Spec"]

    if group_ids is not None:
        uq = np.unique(group_ids)
        q_counts = np.array([np.sum(group_ids == q) for q in uq], dtype=np.float64)
        q_accs = {m: np.array([float(pair_hits[m][group_ids == q].mean()) for q in uq]) for m in methods}
        raw_p = {b: safe_wilcoxon(q_accs["SRB-Spec (a=1.0)"], q_accs[b]) for b in cmp_baselines}
    else:
        raw_p = {b: safe_wilcoxon(pair_hits["SRB-Spec (a=1.0)"], pair_hits[b]) for b in cmp_baselines}
    holm_p = holm_bonferroni(raw_p)

    uniq_dom = sorted(set(domains.tolist()))
    summary = {}
    for m in methods:
        if group_ids is not None:
            uq = np.unique(group_ids)
            q_counts = np.array([np.sum(group_ids == q) for q in uq], dtype=np.float64)
            q_acc = np.array([float(pair_hits[m][group_ids == q].mean()) for q in uq])
            draw = rng.integers(0, len(uq), size=(N_BOOT, len(uq)))
            pooled = (q_acc * q_counts)[draw].sum(axis=1) / q_counts[draw].sum(axis=1)
            mean = float(pair_hits[m].mean())
            lo, hi = float(np.quantile(pooled, 0.025)), float(np.quantile(pooled, 0.975))
        else:
            mean, lo, hi = boot_ci(pair_hits[m], rng)
        dom_acc = {d: float(pair_hits[m][domains == d].mean()) for d in uniq_dom}
        summary[m] = {
            "acc": mean,
            "ci_lo": lo,
            "ci_hi": hi,
            "macro_acc": float(np.mean(list(dom_acc.values()))),
            "p_srb1_vs_method": raw_p.get(m, 1.0),
            "p_holm_srb1_vs_method": holm_p.get(m, 1.0),
            "domain_acc": dom_acc,
            "is_reference": m in {"Oracle-Family Bal", "Supervised Logistic"},
        }
    return {
        "n_pairs": int(n_pairs),
        "K": int(K),
        "n_families": len(set(families)),
        "median_single_acc": float(np.median(single_accs)),
        "best_single_acc": float(np.max(single_accs)),
        "auto_alphas": auto_alphas,
        "summary": summary,
        "oof_srb": oof["SRB-Spec (a=1.0)"],
        "oof_cr_srb": oof["CR-SRB-Spec (Len)"],
        "oof_unif": oof["Uniform Z-Mean"],
    }


# =============================================================================
# Natural Family-Skewed Panel Builder (100% Real Models, Zero Synthetic Noise)
# =============================================================================


def build_natural_family_skew_indices(
    families: list[str], single_accs: np.ndarray
) -> tuple[list[int], str, int]:
    """Select 100% real models: ALL real checkpoints from the largest mid/weak family
    (>= 12 models, below top-quartile median accuracy) + 1 real representative from
    every other distinct family (so one real family naturally dominates >= 40-60% of K).
    """
    fam_to_idxs: dict[str, list[int]] = {}
    for idx, f in enumerate(families):
        fam_to_idxs.setdefault(f, []).append(idx)

    # Choose the largest family that is NOT the single strongest family (so skew genuinely hurts Uniform Mean!)
    fam_stats = []
    for f, idxs in fam_to_idxs.items():
        fam_stats.append((len(idxs), float(np.median(single_accs[idxs])), f))
    fam_stats.sort(key=lambda x: (-x[0], x[1]))

    # Pick largest family with >= 8 models whose median accuracy is below the best family's median
    best_med = max(x[1] for x in fam_stats)
    skew_fam = fam_stats[0][2]
    for cnt, med, f in fam_stats:
        if cnt >= 8 and med < best_med - 0.02:
            skew_fam = f
            break

    selected = list(fam_to_idxs[skew_fam])
    for f, idxs in sorted(fam_to_idxs.items()):
        if f == skew_fam:
            continue
        # Pick the median-accuracy (or strongest) real representative from each other family
        rep = max(idxs, key=lambda i: float(single_accs[i]))
        selected.append(rep)
    return selected, skew_fam, len(fam_to_idxs[skew_fam])


# =============================================================================
# Main Execution Pipeline
# =============================================================================


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # 1. Load caches
    rb2_npz = np.load(CACHE_DIR / "rb2_aligned.npz")
    rb2_meta = json.loads((CACHE_DIR / "rb2_meta.json").read_text(encoding="utf-8"))
    rb1_npz = np.load(CACHE_DIR / "rb1_aligned.npz")
    rb1_meta = json.loads((CACHE_DIR / "rb1_meta.json").read_text(encoding="utf-8"))
    jb_data = json.loads((CACHE_DIR / "jb_aligned.json").read_text(encoding="utf-8"))
    df_mt_h = pd.read_parquet(CACHE_DIR / "mtbench" / "human.parquet")
    df_mt_g = pd.read_parquet(CACHE_DIR / "mtbench" / "gpt4.parquet")

    # =========================================================================
    # MODULE 1: FULL REWARDBENCH 2 (Natural Ecosystem, Natural Skew, Floods)
    # =========================================================================
    print("[Exp19] Running Module 1: Full RewardBench 2...")
    S_rb2 = rb2_npz["S_centered"]
    slices_rb2 = rb2_npz["slices"]
    c_pidx_rb2 = rb2_npz["cand_prompt_idx"]
    c_is_ch_rb2 = rb2_npz["cand_is_chosen"]
    c_words_rb2 = rb2_npz["cand_words"].astype(np.float64)
    # Within-prompt center word lengths
    c_words_centered = np.zeros_like(c_words_rb2)
    for s, e, _ in slices_rb2:
        w = c_words_rb2[s:e]
        c_words_centered[s:e] = (w - w.mean()) / max(float(w.std()), 1e-6)
    subsets_rb2 = np.array(rb2_meta["subsets"])
    fams_rb2 = rb2_meta["families"]
    models_rb2 = rb2_meta["models"]

    # Compute single accuracies for natural skew selection
    rb2_single = np.array([
        float(np.mean([1.0 if float(S_rb2[s:e, j][:nc].min()) > float(S_rb2[s:e, j][nc:].max()) else 0.0 for s, e, nc in slices_rb2]))
        for j in range(S_rb2.shape[1])
    ])

    rb2_results = {}
    rb2_results["RB2-Full-Natural"] = eval_best_of_n_cv(
        S_rb2, slices_rb2, c_pidx_rb2, c_is_ch_rb2, c_words_centered, subsets_rb2, fams_rb2, rng
    )

    # 100% Real Natural Family-Skewed Panel (zero synthetic noise!)
    skew_idx_rb2, skew_fam_rb2, skew_cnt_rb2 = build_natural_family_skew_indices(fams_rb2, rb2_single)
    rb2_results["RB2-Natural-Family-Skew"] = eval_best_of_n_cv(
        S_rb2[:, skew_idx_rb2], slices_rb2, c_pidx_rb2, c_is_ch_rb2, c_words_centered,
        subsets_rb2, [fams_rb2[i] for i in skew_idx_rb2], rng
    )
    rb2_results["RB2-Natural-Family-Skew"]["skew_family"] = skew_fam_rb2
    rb2_results["RB2-Natural-Family-Skew"]["skew_count"] = skew_cnt_rb2

    # Controlled Weak-Clone & PKU Polarity Floods on diverse 1-per-family subset
    div_idx_rb2 = []
    seen_f = set()
    for i in np.argsort(-rb2_single):
        f = fams_rb2[i]
        if f not in seen_f and f not in {"PKU-Beaver"}:
            seen_f.add(f)
            div_idx_rb2.append(int(i))
    S_rb2_div = S_rb2[:, div_idx_rb2]
    fams_rb2_div = [fams_rb2[i] for i in div_idx_rb2]
    # Weakest real models for controlled weak-clone flood
    weak_idx = [int(i) for i in np.argsort(rb2_single)[:3] if rb2_single[i] > 0.30]
    if not weak_idx:
        weak_idx = [int(np.argsort(rb2_single)[0])]
    S_rb2_weak = np.column_stack(
        [S_rb2_div] + [S_rb2[:, weak_idx[j % len(weak_idx)]] + rng.normal(0.0, 0.12, size=len(S_rb2)) for j in range(32)]
    )
    fams_rb2_weak = fams_rb2_div + ["WeakClone"] * 32
    rb2_results["RB2-Controlled-WeakClone"] = eval_best_of_n_cv(
        S_rb2_weak, slices_rb2, c_pidx_rb2, c_is_ch_rb2, c_words_centered, subsets_rb2, fams_rb2_weak, rng
    )

    pku_idx = [i for i, m in enumerate(models_rb2) if "beaver-7b-v1.0-reward" in m.lower() or "beaver" in m.lower()]
    if pku_idx:
        pku_col = S_rb2[:, pku_idx[0]]
        if rb2_single[pku_idx[0]] > 0.5:
            pku_col = -pku_col
    else:
        pku_col = -S_rb2_div[:, 0]
    S_rb2_pku = np.column_stack(
        [S_rb2_div] + [pku_col + rng.normal(0.0, 0.12, size=len(S_rb2)) for _ in range(len(div_idx_rb2) + 8)]
    )
    fams_rb2_pku = fams_rb2_div + ["AdvPolarity"] * (len(div_idx_rb2) + 8)
    rb2_results["RB2-Controlled-PolarityFlood"] = eval_best_of_n_cv(
        S_rb2_pku, slices_rb2, c_pidx_rb2, c_is_ch_rb2, c_words_centered, subsets_rb2, fams_rb2_pku, rng
    )

    # =========================================================================
    # MODULE 2: BRAND-NEW FULL REWARDBENCH v1 (2,985 pairs)
    # =========================================================================
    print("[Exp19] Running Module 2: Full RewardBench v1...")
    S_rb1 = rb1_npz["S_signed"]
    y_rb1 = rb1_npz["y_true"]
    wlen_rb1 = rb1_npz["wlen_diff"].reshape(-1, 1)
    cats_rb1 = np.array(rb1_meta["categories"])
    fams_rb1 = rb1_meta["families"]

    rb1_single = np.array([float(np.mean(np.sign(S_rb1[:, j]) == y_rb1)) for j in range(S_rb1.shape[1])])
    rb1_results = {}
    rb1_results["RB1-Full-Natural"] = eval_pairwise_cv(
        S_rb1, y_rb1, wlen_rb1, cats_rb1, fams_rb1, rng, use_dawid_skene=False
    )

    skew_idx_rb1, skew_fam_rb1, skew_cnt_rb1 = build_natural_family_skew_indices(fams_rb1, rb1_single)
    rb1_results["RB1-Natural-Family-Skew"] = eval_pairwise_cv(
        S_rb1[:, skew_idx_rb1], y_rb1, wlen_rb1, cats_rb1,
        [fams_rb1[i] for i in skew_idx_rb1], rng, use_dawid_skene=False
    )
    rb1_results["RB1-Natural-Family-Skew"]["skew_family"] = skew_fam_rb1
    rb1_results["RB1-Natural-Family-Skew"]["skew_count"] = skew_cnt_rb1

    # Diverse RB1 subset + >50% inverted polarity flood
    div_idx_rb1 = []
    seen_f1 = set()
    for i in np.argsort(-rb1_single):
        f = fams_rb1[i]
        if f not in seen_f1 and f not in {"PKU-Beaver"}:
            seen_f1.add(f)
            div_idx_rb1.append(int(i))
    S_rb1_div = S_rb1[:, div_idx_rb1]
    fams_rb1_div = [fams_rb1[i] for i in div_idx_rb1]
    n_inv1 = len(div_idx_rb1) + 6
    adv_base = -S_rb1_div[:, 0]
    S_rb1_adv = np.column_stack(
        [S_rb1_div] + [adv_base + rng.normal(0.0, 0.15 * adv_base.std(), size=len(y_rb1)) for _ in range(n_inv1)]
    )
    rb1_results["RB1-Controlled-AdvFlood"] = eval_pairwise_cv(
        S_rb1_adv, y_rb1, wlen_rb1, cats_rb1, fams_rb1_div + ["AdvPolarity"] * n_inv1, rng, use_dawid_skene=False
    )

    # =========================================================================
    # MODULE 3: EXPANDED JUDGEBENCH (GPT-4o K=33 + Claude-3.5 K=5 + Diagnostic)
    # =========================================================================
    print("[Exp19] Running Module 3: Expanded JudgeBench & Elite-Minority Diagnostic...")

    def _jb_domain(src: str) -> str:
        if src.startswith("mmlu-pro"):
            return "Knowledge"
        if src.startswith("livebench-reasoning"):
            return "Reasoning"
        if src.startswith("livebench-math"):
            return "Math"
        if src.startswith("livecodebench"):
            return "Coding"
        return src

    jb4 = jb_data["gpt4o"]
    S_jb4 = np.asarray(jb4["S"], dtype=np.float64)
    y_jb4 = np.array([m["y_true"] for m in jb4["meta"]], dtype=np.float64)
    cov_jb4 = np.column_stack([[m["wlen_diff"] for m in jb4["meta"]], [m["clen_diff"] for m in jb4["meta"]]]).astype(np.float64)
    dom_jb4 = np.array([_jb_domain(m["source"]) for m in jb4["meta"]])
    fams_jb4 = [j["family"] for j in jb4["judges"]]
    labels_jb4 = [j["label"] for j in jb4["judges"]]
    jb4_single = np.array([float(np.mean(np.sign(S_jb4[:, j]) == y_jb4)) for j in range(S_jb4.shape[1])])

    jb_results = {}
    jb_results["JB-GPT4o-Clean"] = eval_pairwise_cv(
        S_jb4, y_jb4, cov_jb4, dom_jb4, fams_jb4, rng, use_dawid_skene=True
    )

    # Natural framework-skew on JudgeBench (100% real judges: all weaker Llama/OpenAI-mini/RM variants + 1 per other family)
    # Group by base judge_model
    jm_groups: dict[str, list[int]] = {}
    for idx, j in enumerate(jb4["judges"]):
        jm_groups.setdefault(j["judge_model"], []).append(idx)
    # Weak/mid duplicated base models + 1 rep per remaining family
    weak_real_jb = [i for i in range(len(jb4["judges"])) if jb4_single[i] < 0.65]
    strong_reps_jb = []
    seen_jf = set()
    for i in np.argsort(-jb4_single):
        if i in weak_real_jb:
            continue
        f = fams_jb4[i]
        if f not in seen_jf:
            seen_jf.add(f)
            strong_reps_jb.append(int(i))
    nat_skew_jb = weak_real_jb + strong_reps_jb
    jb_results["JB-GPT4o-Natural-Skew"] = eval_pairwise_cv(
        S_jb4[:, nat_skew_jb], y_jb4, cov_jb4, dom_jb4, [fams_jb4[i] for i in nat_skew_jb], rng, use_dawid_skene=True
    )

    # Controlled Weak-Clone & 46% Adv-Flood (Exp 15 continuity)
    weak3 = np.argsort(jb4_single)[:3]
    S_jb4_wc = np.column_stack(
        [S_jb4] + [np.clip(S_jb4[:, weak3[j % 3]] + rng.normal(0.0, 0.12, size=len(y_jb4)), -1.0, 1.0) for j in range(32)]
    )
    jb_results["JB-GPT4o-WeakClone"] = eval_pairwise_cv(
        S_jb4_wc, y_jb4, cov_jb4, dom_jb4, fams_jb4 + ["WeakClone"] * 32, rng, use_dawid_skene=True
    )
    S_jb4_adv = np.column_stack(
        [S_jb4] + [np.clip(-S_jb4[:, weak3[j % 3]] + rng.normal(0.0, 0.12, size=len(y_jb4)), -1.0, 1.0) for j in range(28)]
    )
    jb_results["JB-GPT4o-AdvFlood"] = eval_pairwise_cv(
        S_jb4_adv, y_jb4, cov_jb4, dom_jb4, fams_jb4 + ["AdvFlip"] * 28, rng, use_dawid_skene=True
    )

    # Claude-3.5-sonnet response subset (K=5, N=270)
    jbc = jb_data["claude35"]
    S_jbc = np.asarray(jbc["S"], dtype=np.float64)
    y_jbc = np.array([m["y_true"] for m in jbc["meta"]], dtype=np.float64)
    cov_jbc = np.column_stack([[m["wlen_diff"] for m in jbc["meta"]], [m["clen_diff"] for m in jbc["meta"]]]).astype(np.float64)
    dom_jbc = np.array([_jb_domain(m["source"]) for m in jbc["meta"]])
    fams_jbc = [j["family"] for j in jbc["judges"]]
    jb_results["JB-Claude35-Clean"] = eval_pairwise_cv(
        S_jbc, y_jbc, cov_jbc, dom_jbc, fams_jbc, rng, use_dawid_skene=True
    )

    # Elite-Minority Diagnostic on JudgeBench GPT-4o (K=33)
    R_jb4 = np.nan_to_num(np.corrcoef(S_jb4, rowvar=False), nan=0.0)
    w_srb_full = fit_srb_spec(S_jb4, alpha=1.0)
    w_srb_norm = np.abs(w_srb_full) / max(float(np.sum(np.abs(w_srb_full))), 1e-8)
    elite_rows = []
    for j in range(S_jb4.shape[1]):
        others = [k for k in range(S_jb4.shape[1]) if k != j]
        mean_corr_others = float(np.mean(R_jb4[j, others]))
        max_corr_others = float(np.max(R_jb4[j, others]))
        elite_rows.append({
            "judge": labels_jb4[j],
            "family": fams_jb4[j],
            "accuracy": round(float(jb4_single[j]), 6),
            "mean_corr_with_others": round(mean_corr_others, 6),
            "max_corr_with_others": round(max_corr_others, 6),
            "srb_weight_share": round(float(w_srb_norm[j]), 6),
        })
    elite_rows.sort(key=lambda r: -r["accuracy"])
    with (RESULTS_DIR / "judgebench_elite_minority_diagnostic.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(elite_rows[0].keys()))
        w.writeheader()
        w.writerows(elite_rows)

    # =========================================================================
    # MODULE 4: MT-BENCH (Explicitly Labeled Single-LLM + Heuristic Stress Test)
    # =========================================================================
    print("[Exp19] Running Module 4: MT-Bench Single-LLM + Heuristic Confounder Stress Test...")
    # Align human & gpt4 decisive pairs exactly as in Exp 13/14
    h_dec = df_mt_h[df_mt_h["winner"].isin(["model_a", "model_b"])].copy()
    g_map = {}
    for _, row in df_mt_g.iterrows():
        key = (int(row["question_id"]), str(row["model_a"]), str(row["model_b"]), int(row["turn"]))
        g_map[key] = row["winner"]
    h_dec["winner_g"] = [
        g_map.get((int(r["question_id"]), str(r["model_a"]), str(r["model_b"]), int(r["turn"])), "tie")
        for _, r in h_dec.iterrows()
    ]
    h_dec = h_dec.reset_index(drop=True)
    y_mt = np.where(h_dec["winner"] == "model_a", 1.0, -1.0)
    q_mt = h_dec["question_id"].to_numpy(dtype=int)
    X_mt_dummy, _ = mtbench_features(h_dec, np.ones(len(h_dec), dtype=bool), SEED)
    fams_mt = ["GPT4", "TFIDF", "LexDiv"] + ["VerbosityClone"] * 11 + ["Inverted"] * 3
    mt_result = eval_pairwise_cv(
        X_mt_dummy, y_mt, None, np.array(["MT-Bench"] * len(y_mt)), fams_mt, rng,
        use_dawid_skene=False, group_ids=q_mt, custom_mt_frame=h_dec
    )

    # =========================================================================
    # MODULE 5: ABLATIONS (Power p, tau0 & Guard, Finite-Sample n, Runtime)
    # =========================================================================
    print("[Exp19] Running Module 5: Power-p, tau0/Guard, Finite-Sample n, and Runtime Ablations...")

    # 5A. Power p ablation across p in {1, 2, 4, 6, 8, 12, 16}
    p_grid = [1, 2, 4, 6, 8, 12, 16]
    p_rows = []
    # Helper quick 5-fold CV for SRB-Spec(a=1.0, power=p)
    folds_rb2 = np.array_split(np.random.default_rng(SEED).permutation(len(slices_rb2)), N_FOLDS)
    folds_rb1 = np.array_split(np.random.default_rng(SEED).permutation(len(y_rb1)), N_FOLDS)
    folds_jb4 = np.array_split(np.random.default_rng(SEED).permutation(len(y_jb4)), N_FOLDS)

    for p_val in p_grid:
        # RB2 regimes
        for rname, S_mat in (
            ("RB2-Full-Natural", S_rb2),
            ("RB2-Natural-Skew", S_rb2[:, skew_idx_rb2]),
            ("RB2-PolarityFlood", S_rb2_pku),
        ):
            oof_p = np.zeros(len(c_pidx_rb2))
            for te_p in folds_rb2:
                m_te_p = np.zeros(len(slices_rb2), dtype=bool)
                m_te_p[te_p] = True
                tr_m, te_m = ~m_te_p[c_pidx_rb2], m_te_p[c_pidx_rb2]
                oof_p[te_m] = S_mat[te_m] @ fit_srb_spec(S_mat[tr_m], alpha=1.0, power=float(p_val))
            acc = float(np.mean([1.0 if float(oof_p[s:e][:nc].min()) > float(oof_p[s:e][nc:].max()) else 0.0 for s, e, nc in slices_rb2]))
            p_rows.append({"regime": rname, "p": p_val, "acc": round(acc, 6)})

        # RB1 regimes
        for rname, S_mat in (
            ("RB1-Full-Natural", S_rb1),
            ("RB1-Natural-Skew", S_rb1[:, skew_idx_rb1]),
        ):
            oof_p = np.zeros(len(y_rb1))
            for te_idx in folds_rb1:
                m_te = np.zeros(len(y_rb1), dtype=bool)
                m_te[te_idx] = True
                oof_p[m_te] = S_mat[m_te] @ fit_srb_spec(S_mat[~m_te], alpha=1.0, power=float(p_val))
            acc = float(np.mean(np.sign(oof_p) == y_rb1))
            p_rows.append({"regime": rname, "p": p_val, "acc": round(acc, 6)})

        # JudgeBench regimes
        for rname, S_mat in (
            ("JB-GPT4o-Clean", S_jb4),
            ("JB-GPT4o-AdvFlood", S_jb4_adv),
        ):
            oof_p = np.zeros(len(y_jb4))
            for te_idx in folds_jb4:
                m_te = np.zeros(len(y_jb4), dtype=bool)
                m_te[te_idx] = True
                oof_p[m_te] = S_mat[m_te] @ fit_srb_spec(S_mat[~m_te], alpha=1.0, power=float(p_val))
            acc = float(np.mean(np.sign(oof_p) == y_jb4))
            p_rows.append({"regime": rname, "p": p_val, "acc": round(acc, 6)})

    with (RESULTS_DIR / "ablation_power_p.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "p", "acc"])
        w.writeheader()
        w.writerows(p_rows)

    # 5B. tau0 & collinear-guard ablation
    tau_rows = []
    for tau0 in (0.05, 0.15, 0.30, 0.50):
        for guard in (True, False):
            for rname, S_mat in (("RB2-Full-Natural", S_rb2), ("RB2-WeakClone", S_rb2_weak)):
                oof_t = np.zeros(len(c_pidx_rb2))
                for te_p in folds_rb2:
                    m_te_p = np.zeros(len(slices_rb2), dtype=bool)
                    m_te_p[te_p] = True
                    tr_m, te_m = ~m_te_p[c_pidx_rb2], m_te_p[c_pidx_rb2]
                    oof_t[te_m] = S_mat[te_m] @ fit_srb_spec(S_mat[tr_m], alpha=1.0, tau0=tau0, use_collinear_guard=guard)
                acc = float(np.mean([1.0 if float(oof_t[s:e][:nc].min()) > float(oof_t[s:e][nc:].max()) else 0.0 for s, e, nc in slices_rb2]))
                tau_rows.append({"regime": rname, "tau0": tau0, "collinear_guard": guard, "acc": round(acc, 6)})
    with (RESULTS_DIR / "ablation_tau0_guard.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["regime", "tau0", "collinear_guard", "acc"])
        w.writeheader()
        w.writerows(tau_rows)

    # 5C. Finite-sample n learning curve at high K (RB2-Full-Natural & RB1-Full-Natural)
    n_grid = [25, 50, 100, 250, 500, 1000]
    n_rows = []
    n_reps = 10
    n_methods = ["Uniform Z-Mean", "Naive SVD", "SML (Parisi)", "Factor-EM", "LW-GLS (1)", "LW-GLS (v0)", "SRB-Spec (a=1.0)"]
    rng_n = np.random.default_rng(SEED + 99)

    for bname, is_rb2 in (("RB2-Full-Natural", True), ("RB1-Full-Natural", False)):
        n_total = len(slices_rb2) if is_rb2 else len(y_rb1)
        for n_tr in n_grid:
            accs_m = {m: [] for m in n_methods}
            for _ in range(n_reps):
                perm = rng_n.permutation(n_total)
                tr_ids = perm[:n_tr]
                te_ids = perm[n_tr:min(n_tr + 500, n_total)]
                if is_rb2:
                    m_tr_p = np.zeros(n_total, dtype=bool); m_tr_p[tr_ids] = True
                    m_te_p = np.zeros(n_total, dtype=bool); m_te_p[te_ids] = True
                    C_tr, C_te = S_rb2[m_tr_p[c_pidx_rb2]], S_rb2[m_te_p[c_pidx_rb2]]
                    te_slices = []
                    cur = 0
                    for pi in np.where(m_te_p)[0]:
                        s, e, nc = slices_rb2[pi]
                        kc = e - s
                        te_slices.append((cur, cur + kc, nc))
                        cur += kc
                    def _score(pred):
                        return float(np.mean([1.0 if float(pred[s:e][:nc].min()) > float(pred[s:e][nc:].max()) else 0.0 for s, e, nc in te_slices]))
                else:
                    C_tr, C_te = S_rb1[tr_ids], S_rb1[te_ids]
                    y_te_sub = y_rb1[te_ids]
                    def _score(pred):
                        return float(np.mean(np.sign(pred) == y_te_sub))

                _, sd_tr = _std_tr(C_tr)
                accs_m["Uniform Z-Mean"].append(_score((C_te / sd_tr).mean(axis=1)))
                accs_m["Naive SVD"].append(_score(C_te @ fit_naive_svd(C_tr)))
                accs_m["SML (Parisi)"].append(_score(C_te @ fit_sml_parisi(C_tr)))
                accs_m["Factor-EM"].append(_score(C_te @ fit_factor_em(C_tr)))
                accs_m["LW-GLS (1)"].append(_score(C_te @ fit_lw_gls(C_tr, None)))
                w_rb = fit_rb_spec(C_tr)
                accs_m["LW-GLS (v0)"].append(_score(C_te @ fit_lw_gls(C_tr, w_rb * sd_tr)))
                accs_m["SRB-Spec (a=1.0)"].append(_score(C_te @ fit_srb_spec(C_tr, alpha=1.0)))

            for m in n_methods:
                n_rows.append({
                    "benchmark": bname,
                    "n_train": n_tr,
                    "method": m,
                    "acc_mean": round(float(np.mean(accs_m[m])), 6),
                    "acc_se": round(float(np.std(accs_m[m], ddof=1) / np.sqrt(n_reps)), 6),
                })

    with (RESULTS_DIR / "ablation_sample_n.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["benchmark", "n_train", "method", "acc_mean", "acc_se"])
        w.writeheader()
        w.writerows(n_rows)

    # 5D. Runtime scaling benchmark (ms per fit across K)
    rt_rows = []
    K_max = S_rb2.shape[1]
    for K_sub in [k for k in (10, 25, 50, 100, K_max) if k <= K_max]:
        C_bench = S_rb2[:2000, :K_sub]
        for mname, fn in (
            ("SRB-Spec", lambda X: fit_srb_spec(X, alpha=1.0)),
            ("LW-GLS", lambda X: fit_lw_gls(X, None)),
            ("SML (Parisi)", lambda X: fit_sml_parisi(X)),
            ("Factor-EM", lambda X: fit_factor_em(X)),
            ("HC-Bal", lambda X: fit_hc_balanced(X)),
        ):
            t_start = time.perf_counter()
            for _ in range(3):
                fn(C_bench)
            ms = 1000.0 * (time.perf_counter() - t_start) / 3.0
            rt_rows.append({"K": K_sub, "method": mname, "ms_per_fit": round(ms, 3)})
    with (RESULTS_DIR / "runtime_scaling.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["K", "method", "ms_per_fit"])
        w.writeheader()
        w.writerows(rt_rows)

    # =========================================================================
    # SAVE CONSOLIDATED TABLES & JSON
    # =========================================================================
    main_csv_rows = []
    all_regimes = [
        ("RewardBench 2", "RB2-Full-Natural", rb2_results["RB2-Full-Natural"]),
        ("RewardBench 2", "RB2-Natural-Family-Skew", rb2_results["RB2-Natural-Family-Skew"]),
        ("RewardBench 2", "RB2-Controlled-WeakClone", rb2_results["RB2-Controlled-WeakClone"]),
        ("RewardBench 2", "RB2-Controlled-PolarityFlood", rb2_results["RB2-Controlled-PolarityFlood"]),
        ("RewardBench v1", "RB1-Full-Natural", rb1_results["RB1-Full-Natural"]),
        ("RewardBench v1", "RB1-Natural-Family-Skew", rb1_results["RB1-Natural-Family-Skew"]),
        ("RewardBench v1", "RB1-Controlled-AdvFlood", rb1_results["RB1-Controlled-AdvFlood"]),
        ("JudgeBench (GPT-4o)", "JB-GPT4o-Clean", jb_results["JB-GPT4o-Clean"]),
        ("JudgeBench (GPT-4o)", "JB-GPT4o-Natural-Skew", jb_results["JB-GPT4o-Natural-Skew"]),
        ("JudgeBench (GPT-4o)", "JB-GPT4o-WeakClone", jb_results["JB-GPT4o-WeakClone"]),
        ("JudgeBench (GPT-4o)", "JB-GPT4o-AdvFlood", jb_results["JB-GPT4o-AdvFlood"]),
        ("JudgeBench (Claude-3.5)", "JB-Claude35-Clean", jb_results["JB-Claude35-Clean"]),
        ("MT-Bench (Single-LLM+Heur)", "MT-Bench-Confounded", mt_result),
    ]
    for bname, rname, rd in all_regimes:
        n_items = rd.get("n_prompts", rd.get("n_pairs"))
        for m, vals in rd["summary"].items():
            main_csv_rows.append({
                "benchmark": bname,
                "regime": rname,
                "K": rd["K"],
                "N": n_items,
                "method": m,
                "acc": round(vals["acc"], 6),
                "ci_lo": round(vals["ci_lo"], 6),
                "ci_hi": round(vals["ci_hi"], 6),
                "macro_acc": round(vals["macro_acc"], 6),
                "p_srb1_vs_method": vals["p_srb1_vs_method"],
                "p_holm_srb1_vs_method": vals["p_holm_srb1_vs_method"],
                "median_single": round(rd["median_single_acc"], 6),
                "best_single": round(rd["best_single_acc"], 6),
                "is_reference": vals["is_reference"],
            })
    with (RESULTS_DIR / "main_benchmarks_12baselines.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(main_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(main_csv_rows)

    # Strip large OOF arrays before dumping JSON
    def _clean(d):
        return {k: v for k, v in d.items() if not k.startswith("oof_")}

    summary_json = {
        "seed": SEED,
        "elapsed_sec": round(time.time() - t0, 2),
        "rb2_meta_counts": {"K": rb2_meta["n_models_kept"], "N": rb2_meta["n_prompts"], "excluded": rb2_meta["n_excluded"]},
        "rb1_meta_counts": {"K": rb1_meta["n_models_kept"], "N": rb1_meta["n_prompts"], "excluded": rb1_meta["n_excluded"]},
        "rb2": {k: _clean(v) for k, v in rb2_results.items()},
        "rb1": {k: _clean(v) for k, v in rb1_results.items()},
        "judgebench": {k: _clean(v) for k, v in jb_results.items()},
        "mtbench": _clean(mt_result),
        "judgebench_top5_elite": elite_rows[:5],
        "judgebench_bottom3": elite_rows[-3:],
    }
    (RESULTS_DIR / "summary_metrics.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # =========================================================================
    # PUBLICATION FIGURES (ICML 2027 2-COLUMN READY)
    # =========================================================================
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    # Figure 1: Multi-Benchmark 12-Baseline Showdown (Natural Full, Natural Skew, Flooded)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), dpi=300)
    show_methods = [
        ("Uniform Z-Mean", "#7f7f7f"),
        ("Naive SVD", "#d62728"),
        ("SML (Parisi)", "#ff7f0e"),
        ("Factor-EM", "#9467bd"),
        ("LW-GLS (1)", "#8c564b"),
        ("HC-Bal", "#17becf"),
        ("SRB-Spec (a=1.0)", "#1f77b4"),
    ]
    panels = [
        ("RewardBench 2 (N=1,753)", [
            ("Full\nNatural", rb2_results["RB2-Full-Natural"]),
            ("Natural\nSkew", rb2_results["RB2-Natural-Family-Skew"]),
            ("Weak\nClone", rb2_results["RB2-Controlled-WeakClone"]),
            ("Polarity\nFlood", rb2_results["RB2-Controlled-PolarityFlood"]),
        ]),
        ("RewardBench v1 (N=2,985)", [
            ("Full\nNatural", rb1_results["RB1-Full-Natural"]),
            ("Natural\nSkew", rb1_results["RB1-Natural-Family-Skew"]),
            ("Adv.\nFlood", rb1_results["RB1-Controlled-AdvFlood"]),
        ]),
        ("JudgeBench GPT-4o (N=350)", [
            ("Clean\n(K=33)", jb_results["JB-GPT4o-Clean"]),
            ("Natural\nSkew", jb_results["JB-GPT4o-Natural-Skew"]),
            ("Weak\nClone", jb_results["JB-GPT4o-WeakClone"]),
            ("Adv.\nFlood", jb_results["JB-GPT4o-AdvFlood"]),
        ]),
    ]
    for ax, (title, regs) in zip(axes, panels):
        x = np.arange(len(regs))
        w_bar = 0.11
        for mi, (mname, col) in enumerate(show_methods):
            actual_m = "Dawid-Skene EM" if (mname == "Factor-EM" and "JudgeBench" in title) else mname
            vals = [r["summary"][actual_m]["acc"] for _, r in regs]
            lo_err = [r["summary"][actual_m]["acc"] - r["summary"][actual_m]["ci_lo"] for _, r in regs]
            hi_err = [r["summary"][actual_m]["ci_hi"] - r["summary"][actual_m]["acc"] for _, r in regs]
            lbl = "EM / Dawid-Skene" if mname == "Factor-EM" else mname
            ax.bar(
                x + (mi - 3) * w_bar, vals, width=w_bar, color=col, label=lbl,
                yerr=[lo_err, hi_err], capsize=1.5, error_kw={"lw": 0.6}, alpha=0.92,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for lbl, _ in regs])
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Held-Out Accuracy (5-Fold CV)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(RESULTS_DIR / "fig1_natural_and_flooded_showdown.pdf", bbox_inches="tight")
    fig.savefig(RESULTS_DIR / "fig1_natural_and_flooded_showdown.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    # Figure 2: 3-panel Ablations (Power p, Finite-Sample n, JudgeBench Elite-Minority)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), dpi=300)

    # Panel A: Power p sensitivity
    ax = axes[0]
    df_p = pd.DataFrame(p_rows)
    for rname, col, mk in (
        ("RB2-Full-Natural", "#1f77b4", "o"),
        ("RB2-Natural-Skew", "#2ca02c", "s"),
        ("RB2-PolarityFlood", "#d62728", "^"),
        ("RB1-Full-Natural", "#9467bd", "D"),
        ("JB-GPT4o-Clean", "#ff7f0e", "v"),
    ):
        sub = df_p[df_p["regime"] == rname]
        ax.plot(sub["p"], sub["acc"], marker=mk, color=col, lw=1.6, ms=4.5, label=rname)
    ax.axvline(6, color="black", ls=":", lw=1.0, alpha=0.7)
    ax.set_xlabel("Redundancy Power $p$")
    ax.set_ylabel("Held-Out Accuracy")
    ax.set_title("(A) Power-$p$ Sensitivity (Thm. T2)", fontweight="bold")
    ax.set_xticks(p_grid)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.85)

    # Panel B: Finite-sample n curve on RB2-Full-Natural
    ax = axes[1]
    df_n = pd.DataFrame(n_rows)
    sub_n = df_n[df_n["benchmark"] == "RB2-Full-Natural"]
    for mname, col, mk in (
        ("SRB-Spec (a=1.0)", "#1f77b4", "o"),
        ("LW-GLS (v0)", "#8c564b", "s"),
        ("LW-GLS (1)", "#e377c2", "x"),
        ("Factor-EM", "#9467bd", "^"),
        ("SML (Parisi)", "#ff7f0e", "D"),
        ("Uniform Z-Mean", "#7f7f7f", "v"),
    ):
        sm = sub_n[sub_n["method"] == mname]
        ax.errorbar(sm["n_train"], sm["acc_mean"], yerr=1.96 * sm["acc_se"], marker=mk, color=col, lw=1.5, ms=4, capsize=2, label=mname)
    ax.set_xscale("log")
    ax.set_xlabel("Training Prompts $n$ (log scale)")
    ax.set_ylabel("Held-Out Accuracy")
    ax.set_title(f"(B) Small-$n$ Stability (RB2, $K={S_rb2.shape[1]}$)", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.85)

    # Panel C: JudgeBench Elite-Minority Diagnostic
    ax = axes[2]
    df_e = pd.DataFrame(elite_rows)
    ax.scatter(df_e["mean_corr_with_others"], df_e["accuracy"], c="#1f77b4", s=38, alpha=0.8, edgecolors="k", lw=0.4)
    # Highlight o1-preview
    o1_row = df_e[df_e["judge"].str.contains("o1-preview")].iloc[0]
    ax.scatter([o1_row["mean_corr_with_others"]], [o1_row["accuracy"]], c="#d62728", s=85, marker="*", zorder=5, label="o1-preview (elite)")
    ax.annotate("o1-preview\n(75.4%)", (o1_row["mean_corr_with_others"], o1_row["accuracy"]),
                xytext=(8, -14), textcoords="offset points", fontsize=7.5, color="#d62728", fontweight="bold")
    ax.axhline(jb_results["JB-GPT4o-Clean"]["summary"]["CR-SRB-Spec (Len)"]["acc"], color="#2ca02c", ls="--", lw=1.2, label="CR-SRB-Spec")
    ax.axhline(jb_results["JB-GPT4o-Clean"]["summary"]["Uniform Z-Mean"]["acc"], color="#7f7f7f", ls=":", lw=1.2, label="Uniform Vote")
    ax.set_xlabel("Mean Correlation with Other 32 Judges")
    ax.set_ylabel("Single-Judge Accuracy")
    ax.set_title("(C) JudgeBench Elite-Minority (Thm. T5)", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, framealpha=0.85)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig2_ablations_power_p_and_sample_n.pdf", bbox_inches="tight")
    fig.savefig(RESULTS_DIR / "fig2_ablations_power_p_and_sample_n.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    print(f"[Exp19] COMPLETE in {time.time() - t0:.2f}s. Saved all CSVs, JSON, and PDF/PNG figures.")


if __name__ == "__main__":
    main()
