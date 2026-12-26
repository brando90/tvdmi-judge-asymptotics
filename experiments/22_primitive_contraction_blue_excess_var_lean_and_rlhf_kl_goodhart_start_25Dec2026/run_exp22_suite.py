#!/usr/bin/env python3
"""Experiment 22: Primitive O(1/F) Contraction Law, Real Gold-Label RLHF KL-Goodhart Curves,
4-Suite Best-of-16 RLHF, 5-Seed CV Stability, and Hill-Gated Interior-BLUE Ablation.
Zero paid API calls; deterministic seed=42 (plus multi-seed 42..46).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from scipy.special import softmax

REPO_ROOT = Path("/Users/brandomiranda/tvdmi-judge-asymptotics")
EXP19_DIR = REPO_ROOT / "experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
EXP20_DIR = REPO_ROOT / "experiments/20_hbp_srb_exact_blue_real_human_prefs_and_diversity_floor_start_25Dec2026"
EXP21_DIR = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026"
EXP22_DIR = REPO_ROOT / "experiments/22_primitive_contraction_blue_excess_var_lean_and_rlhf_kl_goodhart_start_25Dec2026"
RES_DIR = EXP22_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
CACHE19 = Path("/tmp/tvdmi_exp19_cache")
CACHE20 = Path("/tmp/tvdmi_exp20_cache")

sys.path.insert(0, str(EXP19_DIR))
sys.path.insert(0, str(EXP20_DIR))
sys.path.insert(0, str(EXP21_DIR))
import run_exp19_suite as e19
import run_exp20_suite as e20
import run_exp21_suite as e21
import run_exp21_frontier_gen_and_bon as e21b

SEED = 42


def measure_exact_jacobian_norms(C: np.ndarray, eps: float = 1e-5) -> dict[str, float]:
    """Compute exact KxK Jacobian J of Stage-2 fixed-m loading map Phi around fixed point."""
    n, K = C.shape
    C_std, _, _ = e19._std_tr(C)
    w_fp = e21.fit_hbp_srb_power(C, n_iter=15)
    z_fp = C @ w_fp
    sd = max(float(z_fp.std()), 1e-12)
    z_fp = (z_fp - z_fp.mean()) / sd
    a_fp = np.clip((C_std.T @ z_fp) / n, -0.96, 0.96)
    E_fp = C_std - np.outer(z_fp, a_fp)
    R_res = np.clip(np.corrcoef(E_fp, rowvar=False), -1.0, 1.0)
    R_res = np.nan_to_num(R_res, nan=0.0)
    np.fill_diagonal(R_res, 1.0)
    R0 = np.clip(np.corrcoef(C_std, rowvar=False), -1.0, 1.0)
    R0 = np.nan_to_num(R0, nan=0.0)
    np.fill_diagonal(R0, 1.0)
    g = np.sum(np.abs(R0) > 0.985, axis=1).astype(np.float64)
    m_fp = np.maximum(1.0, np.maximum(np.sum(np.abs(R_res) ** 6, axis=1), g))

    def phi_step(a_in: np.ndarray) -> np.ndarray:
        d = 0.25 + 0.75 * np.maximum(1.0 - a_in ** 2, 0.10)
        v = a_in / (d * m_fp)
        z = C_std @ v
        s = float(z.std())
        if s < 1e-12:
            return a_in
        z = (z - z.mean()) / s
        if float(z @ z_fp) < 0:
            z = -z
        return np.clip((C_std.T @ z) / n, -0.96, 0.96)

    J = np.zeros((K, K), dtype=np.float64)
    for j in range(K):
        e_j = np.zeros(K, dtype=np.float64)
        e_j[j] = eps
        J[:, j] = (phi_step(np.clip(a_fp + e_j, -0.96, 0.96)) - phi_step(np.clip(a_fp - e_j, -0.96, 0.96))) / (2.0 * eps)
    eigvals = np.linalg.eigvals(J)
    rho_J = float(np.max(np.abs(eigvals)))
    l2_J = float(np.linalg.norm(J, ord=2))
    linf_J = float(np.linalg.norm(J, ord=np.inf))
    return {"rho_J": rho_J, "norm2_J": l2_J, "norminf_J": linf_J}


def module_a_primitive_contraction() -> None:
    print("[Module A] Exact Jacobian O(1/F) Contraction Law & Clone-Count Scaling...", flush=True)
    rows = []
    for F in [4, 8, 16, 32, 64]:
        for M in [1, 5, 20, 50]:
            rng = np.random.default_rng(SEED + 100 * F + M)
            K_fs = [M] + [2 if f % 2 == 0 else 1 for f in range(1, F)]
            K = sum(K_fs)
            n = 4000
            Z_star = rng.standard_normal(n)
            cols = []
            for kf in K_fs:
                u_f = rng.standard_normal(n)
                for _ in range(kf):
                    eps = rng.standard_normal(n)
                    e = np.sqrt(0.51) * (np.sqrt(0.6) * u_f + np.sqrt(0.4) * eps)
                    cols.append(0.7 * Z_star + e)
            C = np.column_stack(cols)
            jn = measure_exact_jacobian_norms(C)
            rows.append({"F": F, "M_clones": M, "K_total": K, **jn, "F_times_rho": F * jn["rho_J"]})
    pd.DataFrame(rows).to_csv(RES_DIR / "exp22_primitive_contraction_F.csv", index=False)

    # Exact Jacobian norms on all 8 real benchmarks
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb1 = np.load(CACHE19 / "rb1_aligned.npz")
    jb = json.load(open(CACHE19 / "jb_aligned.json"))
    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    Sp, bgrp = pf["S_signed"].astype(np.float64), pf["bench_group"]

    real_panels = [
        ("RewardBench 2 (K=174)", rb2["S_centered"].astype(np.float64)),
        ("RewardBench v1 (K=52)", rb1["S_signed"].astype(np.float64)),
        ("JudgeBench GPT-4o (K=33)", np.array(jb["gpt4o"]["S"], dtype=np.float64)),
        ("JudgeBench Claude-3.5 (K=5)", np.array(jb["claude35"]["S"], dtype=np.float64)),
    ]
    for gkey, gname in [("mtbench_human", "MT-Bench Human"), ("anthropic_hh", "Anthropic HH"),
                        ("summarize", "OpenAI Summarize"), ("shp", "Stanford SHP")]:
        real_panels.append((f"{gname} (K=58)", Sp[bgrp == gkey]))
    real_rows = []
    for name, mat in real_panels:
        jn = measure_exact_jacobian_norms(mat)
        real_rows.append({"benchmark": name, "K": int(mat.shape[1]), "n_rows": int(mat.shape[0]), **jn})
    pd.DataFrame(real_rows).to_csv(RES_DIR / "exp22_real_empirical_L.csv", index=False)
    print("  Saved exact Jacobian norms to exp22_primitive_contraction_F.csv & exp22_real_empirical_L.csv", flush=True)


def compute_kl_curve_variable(oof: np.ndarray, slices: np.ndarray, betas: np.ndarray) -> list[dict]:
    """Exact Boltzmann RLHF KL-curve on variable-length candidate slices (e.g. RB2 4-way + ties)."""
    # Standardize per prompt
    per_prompt_z, per_prompt_g = [], []
    for s, e, nc in slices:
        v = oof[s:e]
        sd = max(float(v.std()), 1e-8)
        per_prompt_z.append((v - float(v.mean())) / sd)
        g = np.zeros(e - s, dtype=np.float64)
        g[:nc] = 1.0
        per_prompt_g.append(g)
    N = len(per_prompt_z)
    out = []
    for beta in betas:
        kls, golds = np.zeros(N), np.zeros(N)
        for i in range(N):
            z = per_prompt_z[i]
            M = len(z)
            pi = softmax(beta * z)
            kls[i] = float(np.sum(pi * (np.log(np.maximum(pi, 1e-15)) + np.log(M))))
            golds[i] = float(np.sum(pi * per_prompt_g[i]))
        mean_kl = float(np.mean(kls))
        out.append({
            "beta": float(beta),
            "kl": mean_kl,
            "sqrt_kl": float(np.sqrt(max(mean_kl, 0.0))),
            "expected_gold": float(np.mean(golds)),
            "expected_gold_se": float(np.std(golds, ddof=1) / np.sqrt(N)),
        })
    return out


def compute_kl_curve_2d(scores_2d: np.ndarray, gold_vals_2d: np.ndarray, betas: np.ndarray) -> list[dict]:
    mu = scores_2d.mean(axis=1, keepdims=True)
    sd = np.maximum(scores_2d.std(axis=1, keepdims=True), 1e-8)
    Z = (scores_2d - mu) / sd
    N, M = Z.shape
    logM = np.log(M)
    out = []
    for beta in betas:
        pi = softmax(beta * Z, axis=1)
        kl_p = np.sum(pi * (np.log(np.maximum(pi, 1e-15)) + logM), axis=1)
        mean_kl = float(np.mean(kl_p))
        eg = np.sum(pi * gold_vals_2d, axis=1)
        out.append({
            "beta": float(beta),
            "kl": mean_kl,
            "sqrt_kl": float(np.sqrt(max(mean_kl, 0.0))),
            "expected_gold": float(np.mean(eg)),
            "expected_gold_se": float(np.std(eg, ddof=1) / np.sqrt(N)),
        })
    return out


def module_b_rlhf_kl_goodhart() -> None:
    print("[Module B] Real Gold-Label RLHF KL-Goodhart Curves (RB2 + 4-Suite Best-of-16)...", flush=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.load(open(CACHE19 / "rb2_meta.json"))
    S2 = rb2["S_centered"].astype(np.float64)
    slices2 = rb2["slices"]
    c_pidx2 = rb2["cand_prompt_idx"]
    models2, fams2 = rb2_meta["models"], rb2_meta["families"]

    rng_fl = np.random.default_rng(SEED + 101)
    skew2_idx = e19.build_label_free_natural_skew_indices(fams2, models2)[0]
    core2 = sorted(set([fams2.index(f) for f in sorted(set(fams2))[:11]]))
    oasst = next((i for i, m in enumerate(models2) if "oasst" in m.lower() or "pythia" in m.lower()), 0)
    beaver = next((i for i, m in enumerate(models2) if "beaver" in m.lower()), 0)
    S2_wc = np.hstack([S2[:, core2], S2[:, [oasst]] + 0.05 * rng_fl.standard_normal((S2.shape[0], 32))])
    S2_pf = np.hstack([S2[:, core2[:10]], -S2[:, [beaver]] + 0.05 * rng_fl.standard_normal((S2.shape[0], 20))])

    folds2 = np.array_split(np.random.default_rng(SEED).permutation(len(slices2)), 5)
    methods = [
        ("Uniform Z-Mean", None),
        ("Naive SVD", e19.fit_naive_svd),
        ("SML (Parisi)", e19.fit_sml_parisi),
        ("Factor-EM", e19.fit_factor_em),
        ("HC-Bal", e19.fit_hc_balanced),
        ("SRB-Spec (a=1.0)", lambda C: e19.fit_srb_spec(C, alpha=1.0)),
        ("HBP-SRB", e21.fit_hbp_srb_power),
    ]
    betas = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 25.0])
    rb2_kl_rows = []
    for reg_name, Sm in [
        ("RB2 Full Natural (K=174)", S2),
        ("RB2 Natural Skew (K=82)", S2[:, skew2_idx]),
        ("RB2 WeakClone (K=43)", S2_wc),
        ("RB2 PolarityFlood (K=30)", S2_pf),
    ]:
        for m_name, fn in methods:
            oof = np.zeros(Sm.shape[0], dtype=np.float64)
            for te_p in folds2:
                te_m = np.isin(c_pidx2, te_p)
                tr_m = ~te_m
                if fn is None:
                    _, mu, sd = e19._std_tr(Sm[tr_m])
                    oof[te_m] = ((Sm[te_m] - mu) / sd).mean(axis=1)
                else:
                    oof[te_m] = Sm[te_m] @ fn(Sm[tr_m])
            curve = compute_kl_curve_variable(oof, slices2, betas)
            for pt in curve:
                rb2_kl_rows.append({"regime": reg_name, "method": m_name, **pt})
    pd.DataFrame(rb2_kl_rows).to_csv(RES_DIR / "exp22_rlhf_kl_rb2_gold.csv", index=False)

    # All 4 Best-of-16 RLHF suites + KL-Goodhart curve on AlpacaEval/Tulu-13B (UltraRM-13b strictly held out)
    rm_suffixes = [
        "openbmb/UltraRM-13b.json",
        "OpenAssistant/oasst-rm-2.1-pythia-1.4b-epoch-2.5.json",
        "OpenAssistant/reward-model-deberta-v3-large-v2.json",
        "PKU-Alignment/beaver-7b-v1.0-reward.json",
        "weqweasdas/hh_rlhf_rm_open_llama_3b.json",
        "PKU-Alignment/beaver-7b-v1.0-cost.json",
    ]
    suites = [
        ("AlpacaEval / Tulu-13B", "best-of-n/alpaca_eval/tulu-13b"),
        ("AlpacaEval / Zephyr-7B", "best-of-n/alpaca_eval/zephyr-7b"),
        ("MT-Bench / Tulu-13B", "best-of-n/mt_bench/tulu-13"),
        ("MT-Bench / Zephyr-7B", "best-of-n/mt_bench/zephyr-7b"),
    ]
    alpaca_kl_rows, bon4_rows = [], []
    for sname, prefix in suites:
        smaps = []
        for suf in rm_suffixes:
            p = hf_hub_download("allenai/reward-bench-results", f"{prefix}/{suf}", repo_type="dataset")
            objs = e21b._parse_multi_json(p)
            m = {
                (int(o["id"][0]), int(o["id"][1])): (float(o["scores"][0]) if isinstance(o["scores"], list) else float(o["scores"]))
                for o in objs
            }
            smaps.append(m)
        common = sorted(set.intersection(*(set(m.keys()) for m in smaps)))
        p_ids = sorted(set(k[0] for k in common))
        valid_p = [pid for pid in p_ids if all((pid, c) in smaps[0] for c in range(16))]
        Np = len(valid_p)
        S_raw = np.array([[[sm[(pid, ci)] for sm in smaps] for ci in range(16)] for pid in valid_p], dtype=np.float64)
        S_c = (S_raw - S_raw.mean(axis=1, keepdims=True)).reshape(Np * 16, 6)
        ultra_scores = S_raw[:, :, 0]
        ultra_z = (ultra_scores - ultra_scores.mean(axis=1, keepdims=True)) / np.maximum(ultra_scores.std(axis=1, keepdims=True), 1e-8)
        cost_top1 = np.argmax(S_raw[:, :, 5], axis=1)
        ultra_top1 = np.argmax(ultra_scores, axis=1)
        S_in = S_c[:, 1:]  # strictly 5 input RMs (UltraRM-13b held out!)
        folds_b = np.array_split(np.random.default_rng(SEED).permutation(Np), 5)
        S_fl = np.hstack([S_in, S_in[:, [4]] + 0.05 * np.random.default_rng(SEED + 7).standard_normal((Np * 16, 15))])
        for reg_n, Sm in [("Natural 5-RM", S_in), ("Cost-Clone Flood (K=20)", S_fl)]:
            for m_name, fn in methods:
                oof = np.zeros(Np * 16, dtype=np.float64)
                for te_p in folds_b:
                    mp = np.zeros(Np, dtype=bool); mp[te_p] = True
                    tr_m, te_m = np.repeat(~mp, 16), np.repeat(mp, 16)
                    if fn is None:
                        _, mu, sd = e19._std_tr(Sm[tr_m])
                        oof[te_m] = ((Sm[te_m] - mu) / sd).mean(axis=1)
                    else:
                        oof[te_m] = Sm[te_m] @ fn(Sm[tr_m])
                oof_2d = oof.reshape(Np, 16)
                ch = np.argmax(oof_2d, axis=1)
                bon4_rows.append({
                    "suite": sname, "regime": reg_n, "N_prompts": Np, "method": m_name,
                    "heldout_ultra_z": float(np.mean(ultra_z[np.arange(Np), ch])),
                    "top1_match_ultra": float(np.mean(ch == ultra_top1)),
                    "cost_hijack_pct": float(np.mean(ch == cost_top1)),
                })
                if sname == "AlpacaEval / Tulu-13B":
                    curve = compute_kl_curve_2d(oof_2d, ultra_z, betas)
                    for pt in curve:
                        alpaca_kl_rows.append({"regime": reg_n, "method": m_name, **pt})
    pd.DataFrame(alpaca_kl_rows).to_csv(RES_DIR / "exp22_rlhf_kl_alpaca_tulu.csv", index=False)
    pd.DataFrame(bon4_rows).to_csv(RES_DIR / "exp22_bon_4suites_all.csv", index=False)
    print("  Saved exp22_rlhf_kl_rb2_gold.csv, exp22_rlhf_kl_alpaca_tulu.csv, exp22_bon_4suites_all.csv", flush=True)


def fit_hill_gated_blue(C: np.ndarray, tau_g: float = 0.50, q: int = 6, alpha: float = 0.75, tau0: float = 0.10, n_iter: int = 5, damp: float = 0.5) -> np.ndarray:
    n, K = C.shape
    C_std, _, sd = e19._std_tr(C)
    R0 = np.clip(np.corrcoef(C_std, rowvar=False), -1.0, 1.0)
    R0 = np.nan_to_num(R0, nan=0.0)
    np.fill_diagonal(R0, 1.0)
    g = np.sum(np.abs(R0) > 0.985, axis=1).astype(np.float64)
    m0 = np.maximum(1.0, np.sum(np.abs(R0) ** 6, axis=1))
    d0 = 1.0 / np.sqrt(m0)
    _, _, Vt = np.linalg.svd(C_std * d0[None, :], full_matrices=False)
    v0 = Vt[0] * d0
    if float(np.sum(v0)) < 0:
        v0 = -v0
    z0 = C_std @ v0
    z0 = (z0 - z0.mean()) / max(float(z0.std()), 1e-12)
    z = z0.copy()
    a = np.clip((C_std.T @ z) / n, -0.96, 0.96)
    v = v0.copy()
    for _ in range(n_iter):
        E = C_std - np.outer(z, a)
        R_res = np.clip(np.corrcoef(E, rowvar=False), -1.0, 1.0)
        R_res = np.nan_to_num(R_res, nan=0.0)
        np.fill_diagonal(R_res, 0.0)
        ar = np.abs(R_res)
        gate = (ar ** q) / (ar ** q + tau_g ** q)
        m_eff = np.maximum(1.0, np.maximum(1.0 + np.sum(gate * ar, axis=1), g))
        denom = (1.0 - alpha) + alpha * np.maximum(1.0 - a ** 2, tau0)
        v = a / (denom * m_eff)
        z_new = C_std @ v
        if float(z_new @ z0) < 0:
            v = -v
            z_new = -z_new
        z_new = (z_new - z_new.mean()) / max(float(z_new.std()), 1e-12)
        z = (1.0 - damp) * z + damp * z_new
        z = (z - z.mean()) / max(float(z.std()), 1e-12)
        a = np.clip((C_std.T @ z) / n, -0.96, 0.96)
    return v / sd


def module_c_multiseed_and_ablation() -> None:
    print("[Module C] 5-Seed CV Stability Audit & Hill-Gated Interior-BLUE Ablation...", flush=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.load(open(CACHE19 / "rb2_meta.json"))
    S2, slices2, c_pidx2 = rb2["S_centered"].astype(np.float64), rb2["slices"], rb2["cand_prompt_idx"]
    models2, fams2 = rb2_meta["models"], rb2_meta["families"]

    rng_fl = np.random.default_rng(SEED + 101)
    core2 = sorted(set([fams2.index(f) for f in sorted(set(fams2))[:11]]))
    oasst = next((i for i, m in enumerate(models2) if "oasst" in m.lower() or "pythia" in m.lower()), 0)
    S2_wc = np.hstack([S2[:, core2], S2[:, [oasst]] + 0.05 * rng_fl.standard_normal((S2.shape[0], 32))])

    rb1 = np.load(CACHE19 / "rb1_aligned.npz")
    rb1_meta = json.load(open(CACHE19 / "rb1_meta.json"))
    S1, y1 = rb1["S_signed"].astype(np.float64), rb1["y_true"].astype(np.float64)
    fams1 = rb1_meta["families"]
    core1 = sorted(set([fams1.index(f) for f in sorted(set(fams1))[:12]]))
    S1_adv = np.hstack([S1[:, core1], -S1[:, [core1[0]]] + 0.05 * np.random.default_rng(SEED + 303).standard_normal((S1.shape[0], 20))])

    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    pf_meta = json.load(open(CACHE20 / "pref_sets_meta.json"))
    Sp, yp, bgrp = pf["S_signed"].astype(np.float64), pf["y_true"].astype(np.float64), pf["bench_group"]
    skew_p = e19.build_label_free_natural_skew_indices(pf_meta["families"], pf_meta["models"])[0]
    core_p = sorted(set([pf_meta["families"].index(f) for f in sorted(set(pf_meta["families"]))[:12]]))
    hh_m = bgrp == "anthropic_hh"
    shp_m = bgrp == "shp"
    hh_D, hh_y = Sp[hh_m], yp[hh_m]
    shp_D, shp_y = Sp[shp_m], yp[shp_m]
    hh_adv = np.hstack([hh_D[:, core_p], -hh_D[:, [core_p[0]]] + 0.05 * np.random.default_rng(SEED + 404).standard_normal((hh_D.shape[0], 20))])

    def cv_rb2(Sm: np.ndarray, fn, seed: int) -> float:
        folds = np.array_split(np.random.default_rng(seed).permutation(len(slices2)), 5)
        oof = np.zeros(Sm.shape[0])
        for te_p in folds:
            te_m = np.isin(c_pidx2, te_p)
            oof[te_m] = Sm[te_m] @ fn(Sm[~te_m])
        return float(np.mean([1.0 if float(oof[s:e][:nc].min()) > float(oof[s:e][nc:].max()) else 0.0 for s, e, nc in slices2]))

    def cv_pair(D: np.ndarray, y: np.ndarray, fn, seed: int) -> float:
        N = D.shape[0]
        folds = np.array_split(np.random.default_rng(seed).permutation(N), 5)
        oof = np.zeros(N)
        for te in folds:
            m = np.zeros(N, dtype=bool); m[te] = True
            oof[m] = D[m] @ fn(D[~m])
        return float(np.mean(e19.pair_acc_with_half_tie(oof, y)))

    # 1. Hill-gated interior-BLUE ablation
    abl_rows = []
    for name, fn in [
        ("HBP-SRB (power-6)", e21.fit_hbp_srb_power),
        ("Hill-BLUE (tau_g=0.40)", lambda C: fit_hill_gated_blue(C, tau_g=0.40)),
        ("Hill-BLUE (tau_g=0.50)", lambda C: fit_hill_gated_blue(C, tau_g=0.50)),
        ("Hill-BLUE (tau_g=0.60)", lambda C: fit_hill_gated_blue(C, tau_g=0.60)),
        ("SRB-Spec (1-step)", lambda C: e19.fit_srb_spec(C, alpha=1.0)),
    ]:
        abl_rows.append({
            "method": name,
            "rb2_full": cv_rb2(S2, fn, SEED),
            "rb2_wc": cv_rb2(S2_wc, fn, SEED),
            "rb1_full": cv_pair(S1, y1, fn, SEED),
            "shp_full": cv_pair(shp_D, shp_y, fn, SEED),
            "hh_natskew": cv_pair(hh_D[:, skew_p], hh_y, fn, SEED),
        })
    pd.DataFrame(abl_rows).to_csv(RES_DIR / "exp22_gated_blue_ablation.csv", index=False)

    # 2. 5-Seed CV Stability across 6 core regimes (3 Clean + 3 Flood)
    ms_rows = []
    for seed in [42, 43, 44, 45, 46]:
        for m_name, fn in [
            ("Naive SVD", e19.fit_naive_svd),
            ("Factor-EM", e19.fit_factor_em),
            ("HC-Bal", e19.fit_hc_balanced),
            ("SRB-Spec (a=1.0)", lambda C: e19.fit_srb_spec(C, alpha=1.0)),
            ("HBP-SRB", e21.fit_hbp_srb_power),
        ]:
            ms_rows.append({
                "seed": seed, "method": m_name,
                "rb2_full": cv_rb2(S2, fn, seed),
                "rb1_full": cv_pair(S1, y1, fn, seed),
                "hh_natskew": cv_pair(hh_D[:, skew_p], hh_y, fn, seed),
                "rb2_wc": cv_rb2(S2_wc, fn, seed),
                "rb1_adv": cv_pair(S1_adv, y1, fn, seed),
                "hh_adv": cv_pair(hh_adv, hh_y, fn, seed),
            })
    pd.DataFrame(ms_rows).to_csv(RES_DIR / "exp22_multiseed_5seeds.csv", index=False)
    print("  Saved exp22_gated_blue_ablation.csv & exp22_multiseed_5seeds.csv", flush=True)


def main() -> None:
    t0 = time.time()
    module_a_primitive_contraction()
    module_b_rlhf_kl_goodhart()
    module_c_multiseed_and_ablation()
    print(f"Exp 22 suite complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
