#!/usr/bin/env python3
"""Experiment 25 — Pre-Registered Studies 25-A & 25-B (CPU, $0.00 spend, seed=42).

Study 25-A: All-8-Benchmark Decisive Sub-Threshold Correlated-Clone & CR-Block-ICC BLUE Suite
  - Benchmarks (8 real ecosystems, N = 28,133 items):
      1. RewardBench 2 (K=174, N=1,753 prompts, 7,012 candidates)
      2. RewardBench v1 (K=52, N=2,985 pairs)
      3. JudgeBench GPT-4o (K=33, N=350 pairs)
      4. JudgeBench Claude-3.5 (K=5, N=270 pairs)
      5. MT-Bench Real Human (K=58, N=3,355 pairs)
      6. Anthropic HH-RLHF (K=58, N=8,679 pairs)
      7. OpenAI Summarize (K=58, N=9,000 pairs)
      8. Stanford SHP (K=58, N=1,741 pairs)
  - Regimes: Clean, Label-Free Natural Skew (matching Exp 20/21 e19.build_label_free_natural_skew_indices),
    and Correlated Inverted-Clone Sweep rho_clone in {0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.997}.
  - 12 Unsupervised CR- Methods + 1 Oracle Family-Metadata Reference.
  - Saves full out-of-fold per-item correctness arrays for primary comparisons and computes
    2,000-rep 8-benchmark cluster-bootstrap CIs, 2,000-rep benchmark-stratified item-bootstrap CIs,
    and Holm-Bonferroni adjusted Wilcoxon signed-rank p-values (H25-A1, H25-A2, H25-A3).

Study 25-B: Exact Integer Multi-Cluster Sybil Transition Grid F_a in {1..12} on RewardBench 2 (F_h=11)
  - Every integer F_a in 1..12 x 5 attack seeds [101..105] x 2 protocols:
      Protocol B1: Exp 23 matched generator on all integers 1..12
      Protocol B2: Train-fold-standardized, non-reused independent adversarial cluster latents
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP19_DIR = REPO_ROOT / "experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
EXP21_DIR = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026"
EXP24_DIR = REPO_ROOT / "experiments/24_icml2027_audit_dual_family_qa_mega_report_and_hardening_start_28Dec2026"
EXP25_DIR = Path(__file__).resolve().parent
RES_DIR = EXP25_DIR / "results"

for d in (EXP19_DIR, EXP21_DIR, EXP24_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import run_exp19_suite as e19
import run_exp21_suite as e21
import run_exp24_decisive_ablations as e24

CACHE19 = Path("/tmp/tvdmi_exp19_cache")
CACHE20 = Path("/tmp/tvdmi_exp20_cache")
SEED = 42
N_BOOT = 2000
RHO_GRID = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.997]
SYBIL_SEEDS = [101, 102, 103, 104, 105]


def fit_block_icc_blue(
    C_tr: np.ndarray,
    dist_thresh: float = 0.50,
    alpha: float = 0.75,
    tau0: float = 0.10,
) -> np.ndarray:
    """Unsupervised hierarchical clustering + estimated within-cluster ICC BLUE mass 1 + (K_c - 1) * rho_hat_c."""
    w0, z0, a_hat, C_std, _, sd = e19._stage1_pilot(C_tr, power=6.0)
    K = C_std.shape[1]
    if K <= 1:
        return w0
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
    clusters = fcluster(linkage(squareform(dist, checks=False), method="average"), t=dist_thresh, criterion="distance")
    m_star = np.ones(K, dtype=np.float64)
    c_list = clusters.tolist()
    for cid in set(c_list):
        idx = [i for i, c in enumerate(c_list) if c == cid]
        Kc = len(idx)
        if Kc > 1:
            sub = np.abs(R_res[np.ix_(idx, idx)])
            rho_c = float(np.clip((sub.sum() - Kc) / (Kc * (Kc - 1)), 0.0, 0.999))
            m_star[idx] = 1.0 + (Kc - 1) * rho_c
    denom = (1.0 - alpha) + alpha * np.maximum(1.0 - a_hat ** 2, tau0)
    v = (a_hat / denom) / m_star
    if np.allclose(v, 0.0):
        return w0
    if float(np.dot(C_std @ v, z0)) < 0:
        v = -v
    return v / sd


def make_corr_inverted_clones(S_honest: np.ndarray, base_col: np.ndarray, rho_target: float, n_clones: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = S_honest.shape[0]
    b = -base_col.astype(np.float64)
    b = (b - b.mean()) / max(float(b.std()), 1e-8)
    noise_sd = np.sqrt(max(1.0 - rho_target, 1e-9) / max(rho_target, 1e-9))
    clones = b[:, None] + noise_sd * rng.standard_normal((n, n_clones))
    return np.hstack([S_honest, clones])


def build_method_registry(families_reg: list[str]):
    return [
        ("CR-Uniform", None),
        ("CR-Naive SVD", e19.fit_naive_svd),
        ("CR-Factor-EM", e19.fit_factor_em),
        ("CR-Guard-Only SVD (0.985)", lambda C: e24.fit_guard_only_svd(C, thr=0.985)),
        ("CR-Dedup(0.985)+EM", lambda C: e24.fit_dedup_em(C, thr=0.985)),
        ("CR-Block-ICC BLUE", fit_block_icc_blue),
        ("CR-Pilot Only (p=6)", lambda C: e24.fit_pilot_only(C, p=6)),
        ("CR-HBP-SRB (no guard, p=4)", lambda C: e24.fit_hbp_no_guard(C, p=4)),
        ("CR-HBP-SRB (no guard, p=6)", lambda C: e24.fit_hbp_no_guard(C, p=6)),
        ("CR-HBP-SRB (default, p=6+guard)", e21.fit_hbp_srb_power),
        ("CR-HBP-SRB (no guard, p=8)", lambda C: e24.fit_hbp_no_guard(C, p=8)),
        ("CR-HBP-SRB (no guard, p=12)", lambda C: e24.fit_hbp_no_guard(C, p=12)),
        ("CR-True-Family BLUE (oracle)", lambda C, fr=families_reg: e24.fit_true_family_blue(C, fr)),
    ]


def eval_rb2_5fold_cr_all(S_mat: np.ndarray, slices: np.ndarray, c_pidx: np.ndarray, c_words: np.ndarray, families_reg: list[str], folds: list[np.ndarray]) -> dict[str, np.ndarray]:
    n_p = len(slices)
    methods = build_method_registry(families_reg)
    oof_scores = {m: np.zeros(len(c_pidx), dtype=np.float64) for m, _ in methods}

    for te_p in folds:
        m_te_p = np.zeros(n_p, dtype=bool)
        m_te_p[te_p] = True
        tr_m, te_m = ~m_te_p[c_pidx], m_te_p[c_pidx]
        C_tr, C_te = S_mat[tr_m], S_mat[te_m]
        X_tr = np.column_stack([np.ones(tr_m.sum()), c_words[tr_m]])
        X_te = np.column_stack([np.ones(te_m.sum()), c_words[te_m]])
        beta, *_ = np.linalg.lstsq(X_tr, C_tr, rcond=None)
        R_tr, R_te = C_tr - X_tr @ beta, C_te - X_te @ beta
        _, mu_r, sd_r = e19._std_tr(R_tr)
        for mname, fn in methods:
            if fn is None:
                oof_scores[mname][te_m] = ((R_te - mu_r) / sd_r).mean(axis=1)
            else:
                oof_scores[mname][te_m] = R_te @ fn(R_tr)

    out_correct: dict[str, np.ndarray] = {}
    for mname, _ in methods:
        sc = oof_scores[mname]
        out_correct[mname] = np.array(
            [1.0 if float(sc[s:e][:nc].min()) > float(sc[s:e][nc:].max()) else 0.0 for s, e, nc in slices],
            dtype=np.float64,
        )
    return out_correct


def eval_pair_5fold_cr_all(D_mat: np.ndarray, X_cov: np.ndarray, y_true: np.ndarray, families_reg: list[str], fold_masks: list[np.ndarray]) -> dict[str, np.ndarray]:
    n = len(y_true)
    methods = build_method_registry(families_reg)
    oof_scores = {m: np.zeros(n, dtype=np.float64) for m, _ in methods}

    for m_te in fold_masks:
        m_tr = ~m_te
        C_tr, C_te = D_mat[m_tr], D_mat[m_te]
        X_tr = np.column_stack([np.ones(m_tr.sum()), X_cov[m_tr]])
        X_te = np.column_stack([np.ones(m_te.sum()), X_cov[m_te]])
        beta, *_ = np.linalg.lstsq(X_tr, C_tr, rcond=None)
        R_tr, R_te = C_tr - X_tr @ beta, C_te - X_te @ beta
        _, mu_r, sd_r = e19._std_tr(R_tr)
        for mname, fn in methods:
            if fn is None:
                oof_scores[mname][m_te] = ((R_te - mu_r) / sd_r).mean(axis=1)
            else:
                oof_scores[mname][m_te] = R_te @ fn(R_tr)

    return {mname: e19.pair_acc_with_half_tie(oof_scores[mname], y_true) for mname, _ in methods}


def paired_cluster_and_stratified_stats(
    per_bench_vecs_a: list[np.ndarray],
    per_bench_vecs_b: list[np.ndarray],
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> dict[str, float]:
    n_b = len(per_bench_vecs_a)
    bench_means_a = np.array([float(v.mean()) for v in per_bench_vecs_a], dtype=np.float64)
    bench_means_b = np.array([float(v.mean()) for v in per_bench_vecs_b], dtype=np.float64)
    bench_diffs = bench_means_a - bench_means_b
    macro_diff = float(bench_diffs.mean())

    # 1. 8-benchmark cluster bootstrap CI
    c_idx = rng.integers(0, n_b, size=(n_boot, n_b))
    c_boots = bench_diffs[c_idx].mean(axis=1)
    cluster_ci_lo, cluster_ci_hi = float(np.quantile(c_boots, 0.025)), float(np.quantile(c_boots, 0.975))

    # 2. Benchmark-stratified item bootstrap CI (macro & pooled)
    strat_macro_boots = np.zeros(n_boot, dtype=np.float64)
    strat_pooled_num = np.zeros(n_boot, dtype=np.float64)
    total_n = sum(len(v) for v in per_bench_vecs_a)
    for va, vb in zip(per_bench_vecs_a, per_bench_vecs_b):
        d = va - vb
        nb_items = len(d)
        idx = rng.integers(0, nb_items, size=(n_boot, nb_items))
        b_means = d[idx].mean(axis=1)
        strat_macro_boots += b_means / n_b
        strat_pooled_num += b_means * nb_items
    strat_pooled_boots = strat_pooled_num / total_n

    pooled_a = np.concatenate(per_bench_vecs_a)
    pooled_b = np.concatenate(per_bench_vecs_b)
    pooled_diff = float((pooled_a - pooled_b).mean())

    return {
        "macro_a": float(bench_means_a.mean()),
        "macro_b": float(bench_means_b.mean()),
        "macro_diff": macro_diff,
        "n_bench_wins": int(np.sum(bench_diffs > 0)),
        "n_bench_total": int(n_b),
        "bench_cluster_ci_lo": cluster_ci_lo,
        "bench_cluster_ci_hi": cluster_ci_hi,
        "strat_macro_ci_lo": float(np.quantile(strat_macro_boots, 0.025)),
        "strat_macro_ci_hi": float(np.quantile(strat_macro_boots, 0.975)),
        "pooled_diff": pooled_diff,
        "strat_pooled_ci_lo": float(np.quantile(strat_pooled_boots, 0.025)),
        "strat_pooled_ci_hi": float(np.quantile(strat_pooled_boots, 0.975)),
        "p_wilcoxon_8bench": e19.safe_wilcoxon(bench_means_a, bench_means_b),
        "p_wilcoxon_28133items": e19.safe_wilcoxon(pooled_a, pooled_b),
    }


def run_study_25a() -> dict:
    print("=== Study 25-A: All-8-Benchmark Sub-Threshold Clone & Block-ICC BLUE Suite (N=28,133) ===", flush=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.loads((CACHE19 / "rb2_meta.json").read_text())
    rb1 = np.load(CACHE19 / "rb1_aligned.npz")
    rb1_meta = json.loads((CACHE19 / "rb1_meta.json").read_text())
    jb = json.loads((CACHE19 / "jb_aligned.json").read_text())
    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    pf_meta = json.loads((CACHE20 / "pref_sets_meta.json").read_text())

    # Assemble 8 benchmark descriptors
    benches = []
    # 1. RB2
    S2, slices2, c_pidx2, c_words2 = (
        rb2["S_centered"].astype(np.float64), rb2["slices"], rb2["cand_prompt_idx"], rb2["cand_words"].astype(np.float64)
    )
    models2, fams2 = rb2_meta["models"], rb2_meta["families"]
    folds2 = np.array_split(np.random.default_rng(SEED).permutation(len(slices2)), 5)
    core2 = sorted(set([fams2.index(f) for f in sorted(set(fams2))[:12]]))
    beaver2 = next((i for i, m in enumerate(models2) if "beaver" in m.lower()), core2[0])
    benches.append({
        "name": "RewardBench 2", "kind": "rb2", "S": S2, "slices": slices2, "c_pidx": c_pidx2,
        "c_words": c_words2, "models": models2, "families": fams2, "folds": folds2,
        "core_idx": core2, "base_col": S2[:, beaver2], "n_clones": 24, "N": len(slices2),
    })

    # 2. RB1
    S1, y1, cov1 = rb1["S_signed"].astype(np.float64), rb1["y_true"].astype(np.float64), rb1["wlen_diff"].astype(np.float64).reshape(-1, 1)
    models1, fams1 = rb1_meta["models"], rb1_meta["families"]
    fmasks1 = [np.isin(np.arange(len(y1)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(y1)), 5)]
    core1 = sorted(set([fams1.index(f) for f in sorted(set(fams1))[:12]]))
    benches.append({
        "name": "RewardBench v1", "kind": "pair", "S": S1, "y": y1, "X": cov1,
        "models": models1, "families": fams1, "fmasks": fmasks1,
        "core_idx": core1, "base_col": S1[:, core1[0]], "n_clones": 24, "N": len(y1),
    })

    # 3. JudgeBench GPT-4o
    S_jb = np.array(jb["gpt4o"]["S"], dtype=np.float64)
    y_jb = np.array([1.0 if m["label"] == "A>B" else -1.0 for m in jb["gpt4o"]["meta"]], dtype=np.float64)
    cov_jb = np.array([float(m.get("wlen_diff", 0.0)) for m in jb["gpt4o"]["meta"]], dtype=np.float64).reshape(-1, 1)
    models_jb = [j["label"] for j in jb["gpt4o"]["judges"]]
    fams_jb = [j["family"] for j in jb["gpt4o"]["judges"]]
    fmasks_jb = [np.isin(np.arange(len(y_jb)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(y_jb)), 5)]
    core_jb = sorted(set([fams_jb.index(f) for f in sorted(set(fams_jb))[:12]]))
    benches.append({
        "name": "JudgeBench GPT-4o", "kind": "pair", "S": S_jb, "y": y_jb, "X": cov_jb,
        "models": models_jb, "families": fams_jb, "fmasks": fmasks_jb,
        "core_idx": core_jb, "base_col": S_jb[:, core_jb[0]], "n_clones": 24, "N": len(y_jb),
    })

    # 4. JudgeBench Claude-3.5 (K=5)
    S_jbc = np.array(jb["claude35"]["S"], dtype=np.float64)
    y_jbc = np.array([1.0 if m["label"] == "A>B" else -1.0 for m in jb["claude35"]["meta"]], dtype=np.float64)
    cov_jbc = np.array([float(m.get("wlen_diff", 0.0)) for m in jb["claude35"]["meta"]], dtype=np.float64).reshape(-1, 1)
    models_jbc = [j["label"] for j in jb["claude35"]["judges"]]
    fams_jbc = [j["family"] for j in jb["claude35"]["judges"]]
    fmasks_jbc = [np.isin(np.arange(len(y_jbc)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(y_jbc)), 5)]
    core_jbc = list(range(S_jbc.shape[1]))
    benches.append({
        "name": "JudgeBench Claude-3.5", "kind": "pair", "S": S_jbc, "y": y_jbc, "X": cov_jbc,
        "models": models_jbc, "families": fams_jbc, "fmasks": fmasks_jbc,
        "core_idx": core_jbc, "base_col": S_jbc[:, 0], "n_clones": 12, "N": len(y_jbc),
    })

    # 5-8. Pref-Sets (4 human benchmarks)
    Sp, yp, covp, bgrp = pf["S_signed"].astype(np.float64), pf["y_true"].astype(np.float64), pf["wlen_diff"].astype(np.float64).reshape(-1, 1), pf["bench_group"]
    models_p, fams_p = pf_meta["models"], pf_meta["families"]
    core_p = sorted(set([fams_p.index(f) for f in sorted(set(fams_p))[:12]]))
    for gkey, gname in [
        ("mtbench_human", "MT-Bench Real Human"),
        ("anthropic_hh", "Anthropic HH-RLHF"),
        ("summarize", "OpenAI Summarize"),
        ("shp", "Stanford SHP"),
    ]:
        mask = bgrp == gkey
        Sg, yg, covg = Sp[mask], yp[mask], covp[mask]
        fmg = [np.isin(np.arange(len(yg)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(yg)), 5)]
        benches.append({
            "name": gname, "kind": "pair", "S": Sg, "y": yg, "X": covg,
            "models": models_p, "families": fams_p, "fmasks": fmg,
            "core_idx": core_p, "base_col": Sg[:, core_p[0]], "n_clones": 24, "N": len(yg),
        })

    assert sum(b["N"] for b in benches) == 28133, f"Expected 28,133 items, got {sum(b['N'] for b in benches)}"

    rows = []
    oof_bank: dict[tuple[str, str], list[np.ndarray]] = {}  # (regime, method) -> list of 8 arrays

    for b_idx, b in enumerate(benches):
        bname = b["name"]
        S_full = b["S"]
        skew_idx = e19.build_label_free_natural_skew_indices(b["families"], b["models"])[0]
        core_idx = b["core_idx"]
        core_fams = [b["families"][i] for i in core_idx]

        regimes = [
            ("Clean", S_full, b["families"], None),
            ("Nat. Skew", S_full[:, skew_idx], [b["families"][i] for i in skew_idx], None),
        ]
        for r_idx, rho_val in enumerate(RHO_GRID):
            S_fl = make_corr_inverted_clones(
                S_full[:, core_idx], b["base_col"], rho_val, b["n_clones"], 4200 + 100 * b_idx + r_idx
            )
            regimes.append((f"Flood rho={rho_val}", S_fl, core_fams + ["AdvClone"] * b["n_clones"], rho_val))

        print(f"  [{b_idx+1}/8] {bname} (N={b['N']}, K={S_full.shape[1]}) across {len(regimes)} regimes...", flush=True)
        for rname, S_reg, fams_reg, rho_val in regimes:
            if b["kind"] == "rb2":
                res_vecs = eval_rb2_5fold_cr_all(S_reg, b["slices"], b["c_pidx"], b["c_words"], fams_reg, b["folds"])
            else:
                res_vecs = eval_pair_5fold_cr_all(S_reg, b["X"], b["y"], fams_reg, b["fmasks"])
            for mname, vec in res_vecs.items():
                oof_bank.setdefault((rname, mname), []).append(vec)
                rows.append({
                    "benchmark": bname, "N": b["N"], "K_panel": int(S_reg.shape[1]),
                    "regime": rname, "rho_clone": np.nan if rho_val is None else rho_val,
                    "method": mname, "acc": float(vec.mean()),
                })

    df_all = pd.DataFrame(rows)
    df_all.to_csv(RES_DIR / "exp25a_8bench_subthreshold_all.csv", index=False)

    # Pre-registered hypothesis tests H25-A1, H25-A2, H25-A3
    rng_boot = np.random.default_rng(SEED + 25)
    h25a1_raw_p = {}
    h25a1_stats = {}
    for rho_val in [0.85, 0.90, 0.95]:
        rkey = f"Flood rho={rho_val}"
        for base_m in ["CR-Guard-Only SVD (0.985)", "CR-Dedup(0.985)+EM"]:
            ckey = f"rho={rho_val}::HBP_noguard_p6_vs_{base_m}"
            st = paired_cluster_and_stratified_stats(
                oof_bank[(rkey, "CR-HBP-SRB (no guard, p=6)")],
                oof_bank[(rkey, base_m)],
                rng_boot,
            )
            h25a1_stats[ckey] = st
            h25a1_raw_p[ckey] = st["p_wilcoxon_8bench"]
    h25a1_holm = e19.holm_bonferroni(h25a1_raw_p)
    for ckey, ph in h25a1_holm.items():
        h25a1_stats[ckey]["p_holm_8bench_m6"] = ph
        st = h25a1_stats[ckey]
        st["confirmed"] = bool(
            st["macro_diff"] >= 0.20
            and st["bench_cluster_ci_lo"] > 0.0
            and st["strat_macro_ci_lo"] > 0.0
            and ph <= 0.05
        )

    h25a2_clean = paired_cluster_and_stratified_stats(
        oof_bank[("Clean", "CR-HBP-SRB (no guard, p=6)")],
        oof_bank[("Clean", "CR-Pilot Only (p=6)")],
        rng_boot,
    )
    h25a2_clean["confirmed"] = bool(
        h25a2_clean["macro_diff"] > 0.0
        and h25a2_clean["strat_macro_ci_lo"] > 0.0
        and h25a2_clean["p_wilcoxon_28133items"] <= 0.05
    )

    h25a3_block_icc = {}
    for rkey in ["Clean", "Nat. Skew", f"Flood rho={0.90}", f"Flood rho={0.85}", f"Flood rho={0.75}"]:
        h25a3_block_icc[rkey] = paired_cluster_and_stratified_stats(
            oof_bank[(rkey, "CR-HBP-SRB (no guard, p=6)")],
            oof_bank[(rkey, "CR-Block-ICC BLUE")],
            rng_boot,
        )

    # Also compute Pref-Sets 4-benchmark exact Exp 20/21-aligned comparison (indices 4..7)
    pref4_clean = paired_cluster_and_stratified_stats(
        oof_bank[("Clean", "CR-HBP-SRB (no guard, p=6)")][4:],
        oof_bank[("Clean", "CR-Pilot Only (p=6)")][4:],
        rng_boot,
    )

    summary_a = {
        "n_benchmarks": 8,
        "n_total_items": 28133,
        "H25_A1_all_6_confirmed": all(v["confirmed"] for v in h25a1_stats.values()),
        "H25_A1_details": h25a1_stats,
        "H25_A2_stage2_vs_pilot_clean": h25a2_clean,
        "H25_A2_prefsets4_clean": pref4_clean,
        "H25_A3_hbp_vs_block_icc_blue": h25a3_block_icc,
    }
    (RES_DIR / "exp25a_hypothesis_tests.json").write_text(json.dumps(summary_a, indent=2))
    return summary_a


def run_study_25b() -> dict:
    print("\n=== Study 25-B: Exact Integer Sybil Grid F_a in {1..12} x 5 Seeds on RB2 (F_h=11) ===", flush=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.loads((CACHE19 / "rb2_meta.json").read_text())
    S2, slices2, c_pidx2 = rb2["S_centered"].astype(np.float64), rb2["slices"], rb2["cand_prompt_idx"]
    fams2 = rb2_meta["families"]
    core11 = sorted(set([fams2.index(f) for f in sorted(set(fams2))[:11]]))
    S_honest = S2[:, core11]
    folds2 = np.array_split(np.random.default_rng(SEED).permutation(len(slices2)), 5)

    methods = [
        ("Uniform Z-Mean", None),
        ("Naive SVD", e19.fit_naive_svd),
        ("Factor-EM", e19.fit_factor_em),
        ("HC-Bal", e19.fit_hc_balanced),
        ("SRB-Spec (a=1.0)", lambda C: e19.fit_srb_spec(C, alpha=1.0)),
        ("HBP-SRB", e21.fit_hbp_srb_power),
    ]

    def cluster_sizes_24(fa: int) -> list[int]:
        base = 24 // fa
        rem = 24 % fa
        return [base + (1 if c < rem else 0) for c in range(fa)]

    rows = []
    for proto in ["B1_exp23_matched", "B2_train_std_nonreused"]:
        for fa in range(1, 13):
            csizes = cluster_sizes_24(fa)
            for s_seed in SYBIL_SEEDS:
                rng = np.random.default_rng(s_seed * 1000 + fa)
                u_latents = [rng.standard_normal((S2.shape[0], 1)) for _ in range(fa)]
                c_noises = [[rng.standard_normal((S2.shape[0], 1)) for _ in range(csizes[c])] for c in range(fa)]

                oof_by_m = {m: np.zeros(S2.shape[0], dtype=np.float64) for m, _ in methods}
                if proto == "B1_exp23_matched":
                    adv_cols = []
                    for c in range(fa):
                        base_c = -S_honest[:, [c % 11]]
                        base_c = base_c / max(float(base_c.std()), 1e-8)
                        c_proto = 0.6 * base_c + 0.8 * u_latents[c]
                        for k_i in range(csizes[c]):
                            adv_cols.append(c_proto + 0.05 * c_noises[c][k_i])
                    Sm = np.hstack([S_honest, np.hstack(adv_cols)])
                    for te_p in folds2:
                        te_m = np.isin(c_pidx2, te_p)
                        tr_m = ~te_m
                        for m_name, fn in methods:
                            if fn is None:
                                _, mu, sd = e19._std_tr(Sm[tr_m])
                                oof_by_m[m_name][te_m] = ((Sm[te_m] - mu) / sd).mean(axis=1)
                            else:
                                oof_by_m[m_name][te_m] = Sm[te_m] @ fn(Sm[tr_m])
                else:
                    # Strictly fold-internal honest mean standardization + non-reused independent latents
                    for te_p in folds2:
                        te_m = np.isin(c_pidx2, te_p)
                        tr_m = ~te_m
                        h_mean_all = S_honest.mean(axis=1, keepdims=True)
                        mu_h = float(h_mean_all[tr_m].mean())
                        sd_h = max(float(h_mean_all[tr_m].std()), 1e-8)
                        inv_sig = -(h_mean_all - mu_h) / sd_h
                        adv_cols = []
                        for c in range(fa):
                            c_proto = 0.6 * inv_sig + 0.8 * u_latents[c]
                            for k_i in range(csizes[c]):
                                adv_cols.append(c_proto + 0.05 * c_noises[c][k_i])
                        Sm = np.hstack([S_honest, np.hstack(adv_cols)])
                        for m_name, fn in methods:
                            if fn is None:
                                _, mu, sd = e19._std_tr(Sm[tr_m])
                                oof_by_m[m_name][te_m] = ((Sm[te_m] - mu) / sd).mean(axis=1)
                            else:
                                oof_by_m[m_name][te_m] = Sm[te_m] @ fn(Sm[tr_m])

                for m_name, _ in methods:
                    sc = oof_by_m[m_name]
                    acc = float(np.mean([1.0 if float(sc[s:e][:nc].min()) > float(sc[s:e][nc:].max()) else 0.0 for s, e, nc in slices2]))
                    rows.append({
                        "protocol": proto, "F_h": 11, "F_a": fa, "M_adv": 24,
                        "attack_seed": s_seed, "method": m_name, "acc": acc,
                    })
            print(f"  [{proto}] F_a={fa:2d} done", flush=True)

    df_syb = pd.DataFrame(rows)
    df_syb.to_csv(RES_DIR / "exp25b_sybil_integer_grid_5seeds.csv", index=False)

    agg = df_syb.groupby(["protocol", "F_a", "method"])["acc"].agg(["mean", "std"]).reset_index()
    agg.to_csv(RES_DIR / "exp25b_sybil_integer_summary.csv", index=False)

    summary_b = {}
    for proto in ["B1_exp23_matched", "B2_train_std_nonreused"]:
        sub = agg[(agg["protocol"] == proto) & (agg["method"] == "HBP-SRB")].sort_values("F_a")
        below = sub[sub["mean"] < 0.50]["F_a"].tolist()
        summary_b[proto] = {
            "fa_star_first_lt_050": int(below[0]) if below else None,
            "hbp_curve": {int(r["F_a"]): {"mean": float(r["mean"]), "sd": float(r["std"])} for _, r in sub.iterrows()},
        }
    (RES_DIR / "exp25b_sybil_summary.json").write_text(json.dumps(summary_b, indent=2))
    return summary_b


def main() -> None:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    sum_a = run_study_25a()
    sum_b = run_study_25b()

    df_a = pd.read_csv(RES_DIR / "exp25a_8bench_subthreshold_all.csv")
    piv = df_a.pivot_table(index="method", columns="regime", values="acc", aggfunc="mean")
    show_cols = ["Clean", "Nat. Skew", f"Flood rho={0.997}", f"Flood rho={0.95}", f"Flood rho={0.90}", f"Flood rho={0.85}", f"Flood rho={0.75}"]
    print("\n=== 8-BENCHMARK MACRO CR- ACCURACY (28,133 ITEMS) ===", flush=True)
    print(piv[show_cols].round(4).to_string(), flush=True)
    print("\nH25-A1 all 6 confirmed:", sum_a["H25_A1_all_6_confirmed"], flush=True)
    print("H25-A2 Stage-2 vs Pilot clean:", json.dumps(sum_a["H25_A2_stage2_vs_pilot_clean"], indent=2), flush=True)
    print("H25-B1 Sybil summary:", json.dumps(sum_b, indent=2), flush=True)
    print(f"\nStudies 25-A & 25-B completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
