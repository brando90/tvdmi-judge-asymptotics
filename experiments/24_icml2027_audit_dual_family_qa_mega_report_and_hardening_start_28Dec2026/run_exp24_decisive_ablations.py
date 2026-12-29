#!/usr/bin/env python3
"""Experiment 24 — Decisive Ablation Suite addressing Opposite-Family Codex SAC Findings (C2, C7).

Runs on cached real human preference benchmarks (Pref-Sets, 4 benchmarks, K=58 real models,
22,775 pairs; /tmp/tvdmi_exp20_cache/pref_sets_aligned.npz) — zero paid spend, deterministic seed=42.

Tests:
  Part A (C7 Decisive Test): Compare 11 CR- aggregators across:
    1. Clean (K=58)
    2. Label-Free Natural Skew (K=29)
    3. Near-Duplicate Inverted Flood (rho ~ 0.995, sigma=0.05 — the Exp 20-21 attack)
    4. Sub-Threshold Partially Correlated Inverted Clones (rho_clone in {0.60, 0.75, 0.85, 0.92, 0.96, 0.99})
       where rho_clone < 0.985 renders the 0.985 collinearity guard (g_j) completely blind!
    Methods:
      - CR-Uniform, CR-Naive SVD, CR-Factor-EM
      - CR-Guard-Only SVD (Codex C7 baseline: g_j = sum 1{|R|>0.985}, leading SVD with g_j^-0.5)
      - CR-Dedup(0.985)+SVD, CR-Dedup(0.985)+EM (greedy deduplication |R|>0.985 then SVD/EM)
      - CR-RB-Spec Pilot (p=6, Stage 1 only, no guard)
      - CR-HBP-SRB (no guard, p=6, T=5)
      - CR-HBP-SRB (default, p=6, T=5, with 0.985 guard)
      - CR-HBP-SRB (p=8, T=5, no guard)
      - CR-True-Family BLUE (oracle family metadata from pref_sets_meta.json)
  Part B (C2 Counterexample Verification): Reproduce Codex's exact 4-judge valid factor panel
    where T4 (sum a_j / m_j > 0) holds yet heuristic sign(sum v_0) flips both Stage 1 and Stage 2.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP19_DIR = REPO_ROOT / "experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
EXP20_DIR = REPO_ROOT / "experiments/20_hbp_srb_exact_blue_real_human_prefs_and_diversity_floor_start_25Dec2026"
EXP21_DIR = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026"
EXP24_DIR = Path(__file__).resolve().parent
RES_DIR = EXP24_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

for d in (EXP19_DIR, EXP20_DIR, EXP21_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import run_exp19_suite as e19
import run_exp21_suite as e21

CACHE20 = Path("/tmp/tvdmi_exp20_cache")
SEED = 42


def _cr_residualize(D_tr: np.ndarray, X_tr: np.ndarray, D_te: np.ndarray, X_te: np.ndarray):
    A_tr = np.column_stack([np.ones(len(X_tr)), X_tr])
    A_te = np.column_stack([np.ones(len(X_te)), X_te])
    beta, *_ = np.linalg.lstsq(A_tr, D_tr, rcond=None)
    return D_tr - A_tr @ beta, D_te - A_te @ beta


def fit_guard_only_svd(C_tr: np.ndarray, thr: float = 0.985) -> np.ndarray:
    """Codex C7 baseline: g_j = sum_k 1{|R_jk|>0.985}, weighted SVD with g_j^{-1/2}, no Stage 2."""
    Cn, _, sd = e19._std_tr(C_tr)
    R = np.nan_to_num(np.corrcoef(Cn, rowvar=False), nan=0.0)
    np.fill_diagonal(R, 1.0)
    g = np.maximum((np.abs(R) > thr).sum(axis=1).astype(np.float64), 1.0)
    d = 1.0 / np.sqrt(g)
    _, _, vt = np.linalg.svd(Cn * d[None, :], full_matrices=False)
    v = vt[0] * d
    if np.sum(v) < 0:
        v = -v
    return v / sd


def _greedy_dedup_indices(C_tr: np.ndarray, thr: float = 0.985) -> list[int]:
    Cn, _, _ = e19._std_tr(C_tr)
    R = np.nan_to_num(np.corrcoef(Cn, rowvar=False), nan=0.0)
    np.fill_diagonal(R, 1.0)
    K = C_tr.shape[1]
    kept: list[int] = []
    for j in range(K):
        if not any(abs(R[j, k]) > thr for k in kept):
            kept.append(j)
    return kept


def fit_dedup_svd(C_tr: np.ndarray, thr: float = 0.985) -> np.ndarray:
    kept = _greedy_dedup_indices(C_tr, thr=thr)
    w = np.zeros(C_tr.shape[1], dtype=np.float64)
    w[kept] = e19.fit_naive_svd(C_tr[:, kept])
    return w


def fit_dedup_em(C_tr: np.ndarray, thr: float = 0.985) -> np.ndarray:
    kept = _greedy_dedup_indices(C_tr, thr=thr)
    w = np.zeros(C_tr.shape[1], dtype=np.float64)
    w[kept] = e19.fit_factor_em(C_tr[:, kept])
    return w


def fit_pilot_only(C_tr: np.ndarray, p: int = 6) -> np.ndarray:
    """Stage-1 RB-Spec power-p pilot alone (NO Stage 2, NO collinearity guard)."""
    Cn, _, sd = e19._std_tr(C_tr)
    R = np.nan_to_num(np.corrcoef(Cn, rowvar=False), nan=0.0)
    np.fill_diagonal(R, 1.0)
    m = np.maximum(np.sum(np.abs(R) ** p, axis=1), 1.0)
    d = 1.0 / np.sqrt(m)
    _, _, vt = np.linalg.svd(Cn * d[None, :], full_matrices=False)
    v = vt[0] * d
    if np.sum(v) < 0:
        v = -v
    return v / sd


def fit_hbp_no_guard(C_tr: np.ndarray, p: int = 6, T: int = 5, alpha: float = 0.75, tau0: float = 0.10, gamma: float = 0.5) -> np.ndarray:
    """Unified HBP-SRB (damped Iterated Power-p) WITHOUT the 0.985 collinearity guard."""
    Cn, _, sd = e19._std_tr(C_tr)
    n, K = Cn.shape
    R0 = np.nan_to_num(np.corrcoef(Cn, rowvar=False), nan=0.0)
    np.fill_diagonal(R0, 1.0)
    m0 = np.maximum(np.sum(np.abs(R0) ** p, axis=1), 1.0)
    d0 = 1.0 / np.sqrt(m0)
    _, _, vt = np.linalg.svd(Cn * d0[None, :], full_matrices=False)
    v0 = vt[0] * d0
    if np.sum(v0) < 0:
        v0 = -v0
    z0 = Cn @ v0
    z0 = (z0 - z0.mean()) / max(float(z0.std()), 1e-8)
    z = z0.copy()
    a = np.clip((Cn.T @ z) / max(n, 1), -0.95, 0.95)
    v = v0.copy()
    for _ in range(T):
        E = Cn - np.outer(z, a)
        Es = E - E.mean(axis=0, keepdims=True)
        Esd = np.where(Es.std(axis=0) > 1e-8, Es.std(axis=0), 1.0)
        R_res = np.nan_to_num(np.corrcoef(Es / Esd[None, :], rowvar=False), nan=0.0)
        np.fill_diagonal(R_res, 1.0)
        m_eff = np.maximum(np.sum(np.abs(R_res) ** p, axis=1), 1.0)
        denom = (1.0 - alpha) + alpha * np.maximum(1.0 - a ** 2, tau0)
        v = (a / denom) / m_eff
        z_new = Cn @ v
        if float(z_new @ z0) < 0:
            v = -v
            z_new = -z_new
        z_new = (z_new - z_new.mean()) / max(float(z_new.std()), 1e-8)
        z = (1.0 - gamma) * z + gamma * z_new
        z = (z - z.mean()) / max(float(z.std()), 1e-8)
        a = np.clip((Cn.T @ z) / max(n, 1), -0.96, 0.96)
    return v / sd


def fit_true_family_blue(C_tr: np.ndarray, families: list[str], tau0: float = 0.10) -> np.ndarray:
    """Oracle known-family hierarchical BLUE: estimate a_f, psi_f, rho_f using true family IDs."""
    Cn, _, sd = e19._std_tr(C_tr)
    n, K = Cn.shape
    # Pilot using exact 1/K_f family balancing
    fam_counts = {}
    for f in families:
        fam_counts[f] = fam_counts.get(f, 0) + 1
    m_true = np.array([float(fam_counts[f]) for f in families])
    d0 = 1.0 / np.sqrt(m_true)
    _, _, vt = np.linalg.svd(Cn * d0[None, :], full_matrices=False)
    v0 = vt[0] * d0
    if np.sum(v0) < 0:
        v0 = -v0
    z = Cn @ v0
    z = (z - z.mean()) / max(float(z.std()), 1e-8)
    a = np.clip((Cn.T @ z) / max(n, 1), -0.96, 0.96)
    E = Cn - np.outer(z, a)
    psi = np.maximum(E.var(axis=0), tau0)
    R_res = np.nan_to_num(np.corrcoef(E, rowvar=False), nan=0.0)
    np.fill_diagonal(R_res, 1.0)
    m_star = np.ones(K, dtype=np.float64)
    for f in set(families):
        idx = [i for i, ff in enumerate(families) if ff == f]
        Kf = len(idx)
        if Kf > 1:
            sub = R_res[np.ix_(idx, idx)]
            rho_f = float(np.clip((sub.sum() - Kf) / (Kf * (Kf - 1)), 0.0, 0.999))
            m_star[idx] = 1.0 + (Kf - 1) * rho_f
    v = (a / psi) / m_star
    if float((Cn @ v) @ z) < 0:
        v = -v
    return v / sd


def eval_5fold_cr(D: np.ndarray, X: np.ndarray, y: np.ndarray, fit_fn, seed: int = 42) -> tuple[float, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)
    oof = np.zeros(n, dtype=np.float64)
    for fi in range(5):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        D_tr, D_te = _cr_residualize(D[tr], X[tr], D[te], X[te])
        w = fit_fn(D_tr)
        oof[te] = D_te @ w
    correct = e19.pair_acc_with_half_tie(oof, y)
    return float(correct.mean()), correct


def make_corr_inverted_flood(D: np.ndarray, rho_target: float, n_clones: int = 24, seed: int = 42) -> np.ndarray:
    """Create n_clones inverted noisy clones of judge 0 with exact pairwise correlation rho_target."""
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    base = -D[:, 0]
    base = (base - base.mean()) / max(float(base.std()), 1e-8)
    # Pairwise corr between s_k = sqrt(rho)*base + sqrt(1-rho)*eps_k is exactly rho_target!
    noise_sd = np.sqrt(max(1.0 - rho_target, 1e-9) / max(rho_target, 1e-9))
    clones = base[:, None] + noise_sd * rng.standard_normal((n, n_clones))
    return np.hstack([D, clones])


def verify_c2_counterexample() -> dict:
    """Reproduce Codex C2 counterexample: T4 holds (sum a_j/m_j > 0) yet sign(sum v_0) flips."""
    a = np.array([0.2, 0.2, -0.15, -0.15])
    R = np.outer(a, a)
    np.fill_diagonal(R, 1.0)
    R[2, 3] = R[3, 2] = 0.85
    eig_resid = np.linalg.eigvalsh(R - np.outer(a, a))
    p = 6
    m = np.sum(np.abs(R) ** p, axis=1)
    t4_sum = float(np.sum(a / m))
    # Construct exact centered score matrix with sample correlation = R
    L = np.linalg.cholesky(R)
    # Use orthonormal 4 columns in R^8 centered (Hadamard-like) so sample cov = R exactly
    H = np.array([
        [ 1,  1,  1,  1],
        [ 1,  1, -1, -1],
        [ 1, -1,  1, -1],
        [ 1, -1, -1,  1],
        [-1, -1, -1, -1],
        [-1, -1,  1,  1],
        [-1,  1, -1,  1],
        [-1,  1,  1, -1],
    ], dtype=np.float64) / np.sqrt(8.0)
    C = H @ L.T
    v0 = fit_pilot_only(C, p=6)
    w_hbp = e21.fit_hbp_srb_power(C)
    return {
        "min_eig_residual_cov": float(eig_resid.min()),
        "t4_sum_a_over_m": t4_sum,
        "pilot_alignment_aTv": float(a @ v0),
        "hbp_alignment_aTw": float(a @ w_hbp),
        "counterexample_confirmed": bool(eig_resid.min() > 0 and t4_sum > 0 and (a @ v0) < 0 and (a @ w_hbp) < 0),
    }


def main() -> None:
    t0 = time.time()
    print("=== Exp 24 Decisive Ablation Suite (Pref-Sets 4 benchmarks, 22,775 pairs) ===", flush=True)

    c2_res = verify_c2_counterexample()
    print("C2 Counterexample verification:", json.dumps(c2_res, indent=2), flush=True)
    (RES_DIR / "exp24_c2_counterexample.json").write_text(json.dumps(c2_res, indent=2))

    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    pf_meta = json.load(open(CACHE20 / "pref_sets_meta.json"))
    models = pf_meta["models"]
    families = pf_meta["families"]

    bench_keys = [
        ("mtbench_human", "MT-Bench Human"),
        ("anthropic_hh", "Anthropic HH"),
        ("summarize", "OpenAI Summarize"),
        ("shp", "Stanford SHP"),
    ]

    # Build Natural Skew subset (matching Exp 20-21 label-free largest family + 1 per other family)
    fam_to_idx: dict[str, list[int]] = {}
    for i, f in enumerate(families):
        fam_to_idx.setdefault(f, []).append(i)
    largest_fam = max(fam_to_idx, key=lambda f: len(fam_to_idx[f]))
    skew_idx = list(fam_to_idx[largest_fam]) + [idxs[0] for f, idxs in sorted(fam_to_idx.items()) if f != largest_fam]
    skew_fams = [families[i] for i in skew_idx]

    rows = []
    rho_sweep_rows = []

    S_all = pf["S_signed"].astype(np.float64)
    X_all = pf["wlen_diff"].astype(np.float64).reshape(-1, 1)
    y_all = pf["y_true"].astype(np.float64)
    bg_all = pf["bench_group"]

    for b_idx, (bkey, bname) in enumerate(bench_keys):
        mask = bg_all == bkey
        D = S_all[mask]
        X = X_all[mask]
        y = y_all[mask]
        print(f"\n[{bname}] N={len(y)}, K={D.shape[1]}", flush=True)

        # 1. Clean, Natural Skew, Near-Duplicate Flood (sigma=0.05, matching Exp 20-21), Sub-threshold rho=0.85 & 0.95
        D_clean = D
        D_skew = D[:, skew_idx]
        # Exp 20-21 AdvFlood: 13 honest (1 per family) + 24 inverted clones with sigma=0.05 (rho ~ 0.9975)
        honest13 = [idxs[0] for _, idxs in sorted(fam_to_idx.items())]
        honest13_fams = [families[i] for i in honest13]
        D_h13 = D[:, honest13]

        regimes = [
            ("Clean (K=58)", D_clean, families),
            ("Nat. Skew (K=29)", D_skew, skew_fams),
            ("Flood rho=0.997 (guard-visible)", make_corr_inverted_flood(D_h13, 0.997, 24, SEED + b_idx), honest13_fams + ["AdvClone"] * 24),
            ("Flood rho=0.95 (sub-threshold)", make_corr_inverted_flood(D_h13, 0.95, 24, SEED + 10 + b_idx), honest13_fams + ["AdvClone"] * 24),
            ("Flood rho=0.85 (sub-threshold)", make_corr_inverted_flood(D_h13, 0.85, 24, SEED + 20 + b_idx), honest13_fams + ["AdvClone"] * 24),
            ("Flood rho=0.75 (sub-threshold)", make_corr_inverted_flood(D_h13, 0.75, 24, SEED + 30 + b_idx), honest13_fams + ["AdvClone"] * 24),
        ]

        for rname, D_reg, fams_reg in regimes:
            methods = [
                ("CR-Uniform", lambda C: np.ones(C.shape[1]) / C.shape[1] / np.where(C.std(axis=0) > 1e-8, C.std(axis=0), 1.0)),
                ("CR-Naive SVD", e19.fit_naive_svd),
                ("CR-Factor-EM", e19.fit_factor_em),
                ("CR-Guard-Only SVD", fit_guard_only_svd),
                ("CR-Dedup(0.985)+SVD", fit_dedup_svd),
                ("CR-Dedup(0.985)+EM", fit_dedup_em),
                ("CR-Pilot Only (p=6)", lambda C: fit_pilot_only(C, p=6)),
                ("CR-HBP-SRB (no guard, p=6)", lambda C: fit_hbp_no_guard(C, p=6)),
                ("CR-HBP-SRB (default, p=6+guard)", e21.fit_hbp_srb_power),
                ("CR-HBP-SRB (no guard, p=8)", lambda C: fit_hbp_no_guard(C, p=8)),
                ("CR-True-Family BLUE", lambda C, fr=fams_reg: fit_true_family_blue(C, fr)),
            ]
            for mname, mfn in methods:
                acc, _ = eval_5fold_cr(D_reg, X, y, mfn, seed=SEED)
                rows.append({"benchmark": bname, "N": len(y), "regime": rname, "method": mname, "acc": acc})

        # Fine rho sweep on MT-Bench Human & Anthropic HH & Summarize & SHP
        for rho_val in [0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.997]:
            D_r = make_corr_inverted_flood(D_h13, rho_val, 24, SEED + 100 + b_idx)
            for mname, mfn in [
                ("CR-Naive SVD", e19.fit_naive_svd),
                ("CR-Guard-Only SVD", fit_guard_only_svd),
                ("CR-Dedup(0.985)+EM", fit_dedup_em),
                ("CR-Pilot Only (p=6)", lambda C: fit_pilot_only(C, p=6)),
                ("CR-HBP-SRB (no guard, p=6)", lambda C: fit_hbp_no_guard(C, p=6)),
                ("CR-HBP-SRB (default, p=6+guard)", e21.fit_hbp_srb_power),
            ]:
                acc, _ = eval_5fold_cr(D_r, X, y, mfn, seed=SEED)
                rho_sweep_rows.append({"benchmark": bname, "N": len(y), "rho_clone": rho_val, "method": mname, "acc": acc})

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "exp24_decisive_ablations_prefsets.csv", index=False)
    df_rho = pd.DataFrame(rho_sweep_rows)
    df_rho.to_csv(RES_DIR / "exp24_subthreshold_rho_sweep.csv", index=False)

    print("\n=== MACRO-AVERAGE ACROSS 4 PREF-SETS BENCHMARKS (22,775 PAIRS) ===", flush=True)
    piv = df.pivot_table(index="method", columns="regime", values="acc", aggfunc="mean")
    col_order = [
        "Clean (K=58)",
        "Nat. Skew (K=29)",
        "Flood rho=0.997 (guard-visible)",
        "Flood rho=0.95 (sub-threshold)",
        "Flood rho=0.85 (sub-threshold)",
        "Flood rho=0.75 (sub-threshold)",
    ]
    print(piv[col_order].round(4).to_string(), flush=True)

    print("\n=== SUB-THRESHOLD RHO SWEEP MACRO-AVERAGE (4 BENCHMARKS) ===", flush=True)
    piv_r = df_rho.pivot_table(index="method", columns="rho_clone", values="acc", aggfunc="mean")
    print(piv_r.round(4).to_string(), flush=True)
    print(f"\nCompleted in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
