"""Experiment 20 Module A: Full 8-Benchmark x 24-Regime HBP-SRB & CR- Parity Suite (12-25-2026).

Evaluates parameter-free HBP-SRB (Hierarchical Block-Precision SRB, Theorems T6-T7)
against all 9 external unsupervised baselines + 3 Stage-1/2 variants + full CR-
length-residualized parity across:
  - 12 real multi-model regimes from RB2/RB1/JudgeBench (identical shared CV folds, seed=42):
      RewardBench 2 (K=174, N=1,753): Full, Label-Free Skew, WeakClone, PolarityFlood
      RewardBench v1 (K=52, N=2,985): Full, Label-Free Skew, AdvFlood
      JudgeBench GPT-4o (K=33, N=350): Clean, Label-Free Skew, WeakClone, AdvFlood
      JudgeBench Claude-3.5 (K=5, N=270): Clean
  - 12 Real Human Preference Regimes (Pref-Sets, K=58 real models, 22,775 pairs):
      MT-Bench Real Human (Full Natural, Label-Free Skew, AdvFlood)
      Anthropic HH-RLHF (Full Natural, Label-Free Skew, AdvFlood)
      OpenAI Summarize TL;DR (Full Natural, Label-Free Skew, AdvFlood)
      Stanford Human Preferences SHP (Full Natural, Label-Free Skew, AdvFlood)
Plus ablations over Bickel-Levina threshold constant thr_c, iteration count n_iter,
small-n stability, and runtime scaling.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import trim_mean
from sklearn.linear_model import LogisticRegression, RidgeCV

warnings.filterwarnings("ignore", category=RuntimeWarning)

EXP20_DIR = Path(__file__).resolve().parent
EXP19_DIR = (
    EXP20_DIR.parent
    / "19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
)
EXP13_DIR = (
    EXP20_DIR.parent
    / "13_real_llm_validation_hierarchical_rb_spectral_theory_and_lean_start_21Nov2026"
)
RESULTS_DIR = EXP20_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE19 = Path("/tmp/tvdmi_exp19_cache")
CACHE20 = Path("/tmp/tvdmi_exp20_cache")

sys.path.insert(0, str(EXP19_DIR))
sys.path.insert(0, str(EXP13_DIR))
import run_exp19_suite as e19  # noqa: E402
from mtbench_features import mtbench_features  # noqa: E402

SEED = 42
N_FOLDS = 5
N_BOOT = 2000


# =============================================================================
# Frozen Parameter-Free HBP-SRB (Theorems T6 & T7)
# =============================================================================


def fit_hbp_srb(
    C_tr: np.ndarray,
    power: float = 6.0,
    tau0: float = 0.10,
    n_iter: int = 6,
    thr_c: float = 2.5,
    alpha_prec: float = 0.75,
) -> np.ndarray:
    """Hierarchical Block-Precision SRB (HBP-SRB):
    Stage 1: flood-safe RB-Spec pilot z0 (Theorem T4 sign orientation).
    Stage 2: n_iter damped updates of Sherman-Morrison soft-thresholded block mass
             m_eff = max(1, 1 + sum_{j'!=j} T_lam(|R_res|), collinear_guard)
             with universal Bickel-Levina noise threshold lam = clip(thr_c*sqrt(log K / n), 0.15, 0.45)
             and z0 sign-anchor safeguard.
    """
    w0, z, a, C_std, R0, sd = e19._stage1_pilot(C_tr, power=power)
    n, K = C_std.shape
    if K <= 1:
        return w0
    z0_anchor = z.copy()
    col_guard = np.sum((np.abs(R0) > 0.985).astype(np.float64), axis=1)
    lam_univ = float(np.clip(thr_c * np.sqrt(np.log(max(K, 2)) / max(n, 1)), 0.15, 0.45))
    psi = np.maximum(1.0 - a ** 2, tau0)
    w_cur = w0 * sd

    for _ in range(n_iter):
        E = C_std - np.outer(z, a)
        e_sd = E.std(axis=0)
        valid = e_sd > 1e-8
        R_res = np.eye(K, dtype=np.float64)
        if int(valid.sum()) > 1:
            R_res[np.ix_(valid, valid)] = np.nan_to_num(
                np.corrcoef(E[:, valid], rowvar=False), nan=0.0
            )
        np.fill_diagonal(R_res, 1.0)
        R_thr = np.maximum(np.abs(R_res) - lam_univ, 0.0) / max(1.0 - lam_univ, 1e-6)
        np.fill_diagonal(R_thr, 1.0)
        m_eff = np.maximum.reduce([np.ones(K, dtype=np.float64), np.sum(R_thr, axis=1), col_guard])
        denom_j = (1.0 - alpha_prec) + alpha_prec * np.maximum(psi, tau0)
        w_cur = (a / denom_j) / m_eff
        if np.allclose(w_cur, 0.0):
            return w0
        Ez = C_std @ w_cur
        if float(np.dot(Ez, z0_anchor)) < 0:
            w_cur = -w_cur
            Ez = -Ez
        z_new = (Ez - Ez.mean()) / max(float(Ez.std()), 1e-8)
        z = 0.5 * z + 0.5 * z_new
        z = (z - z.mean()) / max(float(z.std()), 1e-8)
        a = np.clip((C_std.T @ z) / max(n, 1), -0.96, 0.96)
        psi = np.maximum(1.0 - a ** 2, tau0)

    return w_cur / sd


# =============================================================================
# Unified 5-Fold CV Evaluators (Exp 19 Baselines + HBP-SRB + Full CR- Parity)
# =============================================================================


def eval_best_of_n_cv_exp20(
    S_c: np.ndarray,
    slices: np.ndarray,
    c_pidx: np.ndarray,
    c_is_ch: np.ndarray,
    c_words: np.ndarray,
    subsets: np.ndarray,
    families: list[str],
    folds: list[np.ndarray],
    rng: np.random.Generator,
) -> dict:
    n_p = len(slices)
    K = S_c.shape[1]
    base_methods = [
        "Uniform Z-Mean",
        "Itemwise Median",
        "Trimmed Mean (20%)",
        "Naive SVD",
        "SML (Parisi)",
        "Factor-EM",
        "LW-GLS (1)",
        "LW-GLS (a_hat)",
        "HC-Bal",
        "Vanilla RB-Spec",
        "SRB-Spec (Auto)",
        "SRB-Spec (a=1.0)",
        "HBP-SRB",
    ]
    cr_methods = [
        "CR-Uniform Z-Mean",
        "CR-Naive SVD",
        "CR-SML (Parisi)",
        "CR-Factor-EM",
        "CR-LW-GLS (a_hat)",
        "CR-HC-Bal",
        "CR-Vanilla RB-Spec",
        "CR-SRB-Spec (a=1.0)",
        "CR-HBP-SRB",
    ]
    ref_methods = ["Oracle-Family Bal", "Supervised Ridge"]
    methods = base_methods + cr_methods + ref_methods
    oof = {m: np.zeros(len(c_pidx), dtype=np.float64) for m in methods}

    for fi, te_p in enumerate(folds):
        m_te_p = np.zeros(n_p, dtype=bool)
        m_te_p[te_p] = True
        tr_m = ~m_te_p[c_pidx]
        te_m = m_te_p[c_pidx]
        C_tr, C_te = S_c[tr_m], S_c[te_m]
        C_tr_s, mu_tr, sd_tr = e19._std_tr(C_tr)
        C_te_s = (C_te - mu_tr) / sd_tr

        oof["Uniform Z-Mean"][te_m] = C_te_s.mean(axis=1)
        oof["Itemwise Median"][te_m] = np.median(C_te_s, axis=1)
        oof["Trimmed Mean (20%)"][te_m] = trim_mean(C_te_s, proportiontocut=0.20, axis=1)
        oof["Naive SVD"][te_m] = C_te @ e19.fit_naive_svd(C_tr)
        oof["SML (Parisi)"][te_m] = C_te @ e19.fit_sml_parisi(C_tr)
        oof["Factor-EM"][te_m] = C_te @ e19.fit_factor_em(C_tr)
        oof["LW-GLS (1)"][te_m] = C_te @ e19.fit_lw_gls(C_tr, target="1")
        oof["LW-GLS (a_hat)"][te_m] = C_te @ e19.fit_lw_gls(C_tr, target="a_hat")
        oof["HC-Bal"][te_m] = C_te @ e19.fit_hc_balanced(C_tr)
        oof["Vanilla RB-Spec"][te_m] = C_te @ e19.fit_rb_spec(C_tr)
        w_auto, _ = e19.fit_srb_spec_auto(C_tr, group_ids=c_pidx[tr_m], seed=SEED + fi)
        oof["SRB-Spec (Auto)"][te_m] = C_te @ w_auto
        oof["SRB-Spec (a=1.0)"][te_m] = C_te @ e19.fit_srb_spec(C_tr, alpha=1.0)
        oof["HBP-SRB"][te_m] = C_te @ fit_hbp_srb(C_tr)

        # CR- parity
        X_len_tr = np.column_stack([np.ones(tr_m.sum()), c_words[tr_m]])
        X_len_te = np.column_stack([np.ones(te_m.sum()), c_words[te_m]])
        beta_l, _, _, _ = np.linalg.lstsq(X_len_tr, C_tr, rcond=None)
        R_tr = C_tr - X_len_tr @ beta_l
        R_te = C_te - X_len_te @ beta_l
        _, mu_r, sd_r = e19._std_tr(R_tr)
        oof["CR-Uniform Z-Mean"][te_m] = ((R_te - mu_r) / sd_r).mean(axis=1)
        oof["CR-Naive SVD"][te_m] = R_te @ e19.fit_naive_svd(R_tr)
        oof["CR-SML (Parisi)"][te_m] = R_te @ e19.fit_sml_parisi(R_tr)
        oof["CR-Factor-EM"][te_m] = R_te @ e19.fit_factor_em(R_tr)
        oof["CR-LW-GLS (a_hat)"][te_m] = R_te @ e19.fit_lw_gls(R_tr, target="a_hat")
        oof["CR-HC-Bal"][te_m] = R_te @ e19.fit_hc_balanced(R_tr)
        oof["CR-Vanilla RB-Spec"][te_m] = R_te @ e19.fit_rb_spec(R_tr)
        oof["CR-SRB-Spec (a=1.0)"][te_m] = R_te @ e19.fit_srb_spec(R_tr, alpha=1.0)
        oof["CR-HBP-SRB"][te_m] = R_te @ fit_hbp_srb(R_tr)

        oof["Oracle-Family Bal"][te_m] = C_te @ e19.fit_oracle_family_balanced(C_tr, families)
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(C_tr_s, c_is_ch[tr_m].astype(np.float64))
        oof["Supervised Ridge"][te_m] = ridge.predict(C_te_s)

    single_accs = np.array([
        float(np.mean([1.0 if float(S_c[s:e, j][:nc].min()) > float(S_c[s:e, j][nc:].max()) else 0.0 for s, e, nc in slices]))
        for j in range(K)
    ])
    p_acc = {
        m: np.array([1.0 if float(oof[m][s:e][:nc].min()) > float(oof[m][s:e][nc:].max()) else 0.0 for s, e, nc in slices], dtype=np.float64)
        for m in methods
    }
    cmp_raw = ["Uniform Z-Mean", "Naive SVD", "SML (Parisi)", "Factor-EM", "LW-GLS (1)", "LW-GLS (a_hat)", "HC-Bal", "Vanilla RB-Spec", "SRB-Spec (a=1.0)"]
    cmp_cr = ["CR-Uniform Z-Mean", "CR-Naive SVD", "CR-SML (Parisi)", "CR-Factor-EM", "CR-LW-GLS (a_hat)", "CR-HC-Bal", "CR-Vanilla RB-Spec", "CR-SRB-Spec (a=1.0)"]
    holm_raw = e19.holm_bonferroni({b: e19.safe_wilcoxon(p_acc["HBP-SRB"], p_acc[b]) for b in cmp_raw})
    holm_cr = e19.holm_bonferroni({b: e19.safe_wilcoxon(p_acc["CR-HBP-SRB"], p_acc[b]) for b in cmp_cr})

    summary = {}
    for m in methods:
        mean, lo, hi = e19.boot_ci(p_acc[m], rng, n_boot=N_BOOT)
        summary[m] = {
            "acc": mean,
            "ci_lo": lo,
            "ci_hi": hi,
            "p_holm_vs_hbp": holm_raw.get(m, 1.0),
            "p_holm_vs_crhbp": holm_cr.get(m, 1.0),
            "is_reference": m in set(ref_methods),
        }
    return {
        "n_items": int(n_p),
        "K": int(K),
        "n_families": len(set(families)),
        "median_single_acc": float(np.median(single_accs)),
        "best_single_acc": float(np.max(single_accs)),
        "summary": summary,
    }


def eval_pairwise_cv_exp20(
    S: np.ndarray,
    y_true: np.ndarray,
    covs: np.ndarray | None,
    families: list[str],
    fold_masks: list[np.ndarray],
    rng: np.random.Generator,
    use_dawid_skene: bool = False,
    group_ids: np.ndarray | None = None,
    custom_mt_frame: pd.DataFrame | None = None,
) -> dict:
    n_pairs, K = S.shape
    em_name = "Dawid-Skene EM" if use_dawid_skene else "Factor-EM"
    base_methods = [
        "Uniform Z-Mean",
        "Itemwise Median",
        "Trimmed Mean (20%)",
        "Naive SVD",
        "SML (Parisi)",
        em_name,
        "LW-GLS (1)",
        "LW-GLS (a_hat)",
        "HC-Bal",
        "Vanilla RB-Spec",
        "SRB-Spec (Auto)",
        "SRB-Spec (a=1.0)",
        "HBP-SRB",
    ]
    cr_methods = [
        "CR-Uniform Z-Mean",
        "CR-Naive SVD",
        "CR-SML (Parisi)",
        "CR-Factor-EM",
        "CR-LW-GLS (a_hat)",
        "CR-HC-Bal",
        "CR-Vanilla RB-Spec",
        "CR-SRB-Spec (a=1.0)",
        "CR-HBP-SRB",
    ]
    ref_methods = ["Oracle-Family Bal", "Supervised Logistic"]
    methods = base_methods + cr_methods + ref_methods
    oof = {m: np.zeros(n_pairs, dtype=np.float64) for m in methods}

    for fi, m_te in enumerate(fold_masks):
        m_tr = ~m_te
        if custom_mt_frame is not None:
            X_full, wlen_mt = mtbench_features(custom_mt_frame, m_tr, SEED)
            S_tr, S_te = X_full[m_tr], X_full[m_te]
            cov_tr = wlen_mt[m_tr].reshape(-1, 1)
            cov_te = wlen_mt[m_te].reshape(-1, 1)
        else:
            S_tr, S_te = S[m_tr], S[m_te]
            cov_tr = covs[m_tr] if covs is not None else None
            cov_te = covs[m_te] if covs is not None else None

        S_tr_s, mu_tr, sd_tr = e19._std_tr(S_tr)
        S_te_s = (S_te - mu_tr) / sd_tr

        oof["Uniform Z-Mean"][m_te] = S_te_s.mean(axis=1)
        oof["Itemwise Median"][m_te] = np.median(S_te_s, axis=1)
        oof["Trimmed Mean (20%)"][m_te] = trim_mean(S_te_s, proportiontocut=0.20, axis=1)
        oof["Naive SVD"][m_te] = S_te @ e19.fit_naive_svd(S_tr)
        oof["SML (Parisi)"][m_te] = S_te @ e19.fit_sml_parisi(S_tr)
        if use_dawid_skene:
            w_ds, _ = e19.fit_dawid_skene_em(S_tr)
            oof[em_name][m_te] = np.sign(S_te) @ w_ds
        else:
            oof[em_name][m_te] = S_te @ e19.fit_factor_em(S_tr)
        oof["LW-GLS (1)"][m_te] = S_te @ e19.fit_lw_gls(S_tr, target="1")
        oof["LW-GLS (a_hat)"][m_te] = S_te @ e19.fit_lw_gls(S_tr, target="a_hat")
        oof["HC-Bal"][m_te] = S_te @ e19.fit_hc_balanced(S_tr)
        oof["Vanilla RB-Spec"][m_te] = S_te @ e19.fit_rb_spec(S_tr)
        w_auto, _ = e19.fit_srb_spec_auto(
            S_tr, group_ids=(group_ids[m_tr] if group_ids is not None else None), seed=SEED + fi
        )
        oof["SRB-Spec (Auto)"][m_te] = S_te @ w_auto
        oof["SRB-Spec (a=1.0)"][m_te] = S_te @ e19.fit_srb_spec(S_tr, alpha=1.0)
        oof["HBP-SRB"][m_te] = S_te @ fit_hbp_srb(S_tr)

        # CR- parity
        if cov_tr is not None and cov_te is not None:
            X_tr = np.column_stack([np.ones(len(S_tr)), cov_tr])
            X_te = np.column_stack([np.ones(len(S_te)), cov_te])
            beta_c, _, _, _ = np.linalg.lstsq(X_tr, S_tr, rcond=None)
            R_tr = S_tr - X_tr @ beta_c
            R_te = S_te - X_te @ beta_c
        else:
            R_tr, R_te = S_tr, S_te
        _, mu_r, sd_r = e19._std_tr(R_tr)
        oof["CR-Uniform Z-Mean"][m_te] = ((R_te - mu_r) / sd_r).mean(axis=1)
        oof["CR-Naive SVD"][m_te] = R_te @ e19.fit_naive_svd(R_tr)
        oof["CR-SML (Parisi)"][m_te] = R_te @ e19.fit_sml_parisi(R_tr)
        oof["CR-Factor-EM"][m_te] = R_te @ e19.fit_factor_em(R_tr)
        oof["CR-LW-GLS (a_hat)"][m_te] = R_te @ e19.fit_lw_gls(R_tr, target="a_hat")
        oof["CR-HC-Bal"][m_te] = R_te @ e19.fit_hc_balanced(R_tr)
        oof["CR-Vanilla RB-Spec"][m_te] = R_te @ e19.fit_rb_spec(R_tr)
        oof["CR-SRB-Spec (a=1.0)"][m_te] = R_te @ e19.fit_srb_spec(R_tr, alpha=1.0)
        oof["CR-HBP-SRB"][m_te] = R_te @ fit_hbp_srb(R_tr)

        oof["Oracle-Family Bal"][m_te] = S_te @ e19.fit_oracle_family_balanced(S_tr, families)
        clf = LogisticRegression(C=0.5, max_iter=500, random_state=SEED + fi)
        clf.fit(S_tr_s, (y_true[m_tr] > 0).astype(int))
        oof["Supervised Logistic"][m_te] = clf.decision_function(S_te_s)

    if custom_mt_frame is None:
        single_accs = np.array([float(np.mean(e19.pair_acc_with_half_tie(S[:, j], y_true))) for j in range(K)])
    else:
        single_accs = np.array([0.0])

    p_acc = {m: e19.pair_acc_with_half_tie(oof[m], y_true) for m in methods}
    cmp_raw = ["Uniform Z-Mean", "Naive SVD", "SML (Parisi)", em_name, "LW-GLS (1)", "LW-GLS (a_hat)", "HC-Bal", "Vanilla RB-Spec", "SRB-Spec (a=1.0)"]
    cmp_cr = ["CR-Uniform Z-Mean", "CR-Naive SVD", "CR-SML (Parisi)", "CR-Factor-EM", "CR-LW-GLS (a_hat)", "CR-HC-Bal", "CR-Vanilla RB-Spec", "CR-SRB-Spec (a=1.0)"]
    holm_raw = e19.holm_bonferroni({b: e19.safe_wilcoxon(p_acc["HBP-SRB"], p_acc[b]) for b in cmp_raw})
    holm_cr = e19.holm_bonferroni({b: e19.safe_wilcoxon(p_acc["CR-HBP-SRB"], p_acc[b]) for b in cmp_cr})

    summary = {}
    for m in methods:
        if group_ids is not None:
            uniq_g = np.unique(group_ids)
            g_means = np.array([p_acc[m][group_ids == g].mean() for g in uniq_g])
            _, lo, hi = e19.boot_ci(g_means, rng, n_boot=N_BOOT)
            mean = float(p_acc[m].mean())
        else:
            mean, lo, hi = e19.boot_ci(p_acc[m], rng, n_boot=N_BOOT)
        summary[m] = {
            "acc": mean,
            "ci_lo": lo,
            "ci_hi": hi,
            "p_holm_vs_hbp": holm_raw.get(m, 1.0),
            "p_holm_vs_crhbp": holm_cr.get(m, 1.0),
            "is_reference": m in set(ref_methods),
        }
    return {
        "n_items": int(n_pairs),
        "K": int(K),
        "n_families": len(set(families)),
        "median_single_acc": float(np.median(single_accs)),
        "best_single_acc": float(np.max(single_accs)),
        "summary": summary,
    }


def flatten_rows(bench: str, regime: str, res: dict) -> list[dict]:
    rows = []
    for m, d in res["summary"].items():
        rows.append({
            "benchmark": bench,
            "regime": regime,
            "K": res["K"],
            "N": res["n_items"],
            "n_families": res["n_families"],
            "median_single_acc": res["median_single_acc"],
            "best_single_acc": res["best_single_acc"],
            "method": m,
            "acc": d["acc"],
            "ci_lo": d["ci_lo"],
            "ci_hi": d["ci_hi"],
            "p_holm_vs_hbp": d["p_holm_vs_hbp"],
            "p_holm_vs_crhbp": d["p_holm_vs_crhbp"],
            "is_reference": d["is_reference"],
        })
    return rows


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    all_rows: list[dict] = []

    # -------------------------------------------------------------------------
    # 1. RewardBench 2 (4 regimes — identical folds to Exp 19)
    # -------------------------------------------------------------------------
    print("[1/5] RewardBench 2...", flush=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.load(open(CACHE19 / "rb2_meta.json"))
    S2 = rb2["S_centered"].astype(np.float64)
    slices2 = rb2["slices"]
    c_pidx2 = rb2["cand_prompt_idx"]
    c_is_ch2 = rb2["cand_is_chosen"]
    c_words2 = rb2["cand_words"].astype(np.float64)
    subsets2 = np.array(rb2_meta["subsets"])
    models2 = rb2_meta["models"]
    fams2 = rb2_meta["families"]
    n_p2 = len(slices2)
    folds2 = np.array_split(np.random.default_rng(SEED).permutation(n_p2), N_FOLDS)

    # Full Natural
    r = eval_best_of_n_cv_exp20(S2, slices2, c_pidx2, c_is_ch2, c_words2, subsets2, fams2, folds2, rng)
    all_rows.extend(flatten_rows("RewardBench 2", "Full Natural (K=174)", r))
    print(f"  RB2 Full: SRB={r['summary']['SRB-Spec (a=1.0)']['acc']:.4f}, HBP={r['summary']['HBP-SRB']['acc']:.4f}, "
          f"CR-SRB={r['summary']['CR-SRB-Spec (a=1.0)']['acc']:.4f}, CR-HBP={r['summary']['CR-HBP-SRB']['acc']:.4f}", flush=True)

    # Label-Free Natural Skew
    skew2_idx, _, _ = e19.build_label_free_natural_skew_indices(fams2, models2)
    r = eval_best_of_n_cv_exp20(
        S2[:, skew2_idx], slices2, c_pidx2, c_is_ch2, c_words2, subsets2,
        [fams2[i] for i in skew2_idx], folds2, rng,
    )
    all_rows.extend(flatten_rows("RewardBench 2", f"Natural Skew (K={len(skew2_idx)})", r))

    # Controlled WeakClone & PolarityFlood (match Exp 19 construction)
    core_idx = sorted(set([fams2.index(f) for f in sorted(set(fams2))[:11]]))
    oasst_idx = next((i for i, m in enumerate(models2) if "oasst" in m.lower() or "pythia" in m.lower()), 0)
    beaver_idx = next((i for i, m in enumerate(models2) if "beaver" in m.lower()), 0)
    rng_fl = np.random.default_rng(SEED + 101)
    S2_wc = np.hstack([S2[:, core_idx], S2[:, [oasst_idx]] + 0.05 * rng_fl.standard_normal((S2.shape[0], 32))])
    f2_wc = [fams2[i] for i in core_idx] + ["WeakClone"] * 32
    r = eval_best_of_n_cv_exp20(S2_wc, slices2, c_pidx2, c_is_ch2, c_words2, subsets2, f2_wc, folds2, rng)
    all_rows.extend(flatten_rows("RewardBench 2", f"WeakClone (K={S2_wc.shape[1]})", r))
    print(f"  RB2 WeakClone: SVD={r['summary']['Naive SVD']['acc']:.4f}, SRB={r['summary']['SRB-Spec (a=1.0)']['acc']:.4f}, "
          f"HBP={r['summary']['HBP-SRB']['acc']:.4f}, CR-HBP={r['summary']['CR-HBP-SRB']['acc']:.4f}", flush=True)

    S2_pf = np.hstack([S2[:, core_idx[:10]], -S2[:, [beaver_idx]] + 0.05 * rng_fl.standard_normal((S2.shape[0], 20))])
    f2_pf = [fams2[i] for i in core_idx[:10]] + ["PolarityFlood"] * 20
    r = eval_best_of_n_cv_exp20(S2_pf, slices2, c_pidx2, c_is_ch2, c_words2, subsets2, f2_pf, folds2, rng)
    all_rows.extend(flatten_rows("RewardBench 2", f"PolarityFlood (K={S2_pf.shape[1]})", r))
    print(f"  RB2 PolarityFlood: SVD={r['summary']['Naive SVD']['acc']:.4f}, SRB={r['summary']['SRB-Spec (a=1.0)']['acc']:.4f}, "
          f"HBP={r['summary']['HBP-SRB']['acc']:.4f}, CR-HBP={r['summary']['CR-HBP-SRB']['acc']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # 2. RewardBench v1 (3 regimes)
    # -------------------------------------------------------------------------
    print("[2/5] RewardBench v1...", flush=True)
    rb1 = np.load(CACHE19 / "rb1_aligned.npz")
    rb1_meta = json.load(open(CACHE19 / "rb1_meta.json"))
    S1 = rb1["S_signed"].astype(np.float64)
    y1 = rb1["y_true"].astype(np.float64)
    cov1 = rb1["wlen_diff"].astype(np.float64).reshape(-1, 1)
    models1 = rb1_meta["models"]
    fams1 = rb1_meta["families"]
    folds1_idx = np.array_split(np.random.default_rng(SEED).permutation(len(y1)), N_FOLDS)
    fmasks1 = []
    for f in folds1_idx:
        m = np.zeros(len(y1), dtype=bool); m[f] = True; fmasks1.append(m)

    r = eval_pairwise_cv_exp20(S1, y1, cov1, fams1, fmasks1, rng)
    all_rows.extend(flatten_rows("RewardBench v1", f"Full Natural (K={S1.shape[1]})", r))
    print(f"  RB1 Full: EM={r['summary']['Factor-EM']['acc']:.4f}, SRB={r['summary']['SRB-Spec (a=1.0)']['acc']:.4f}, "
          f"HBP={r['summary']['HBP-SRB']['acc']:.4f}, CR-HBP={r['summary']['CR-HBP-SRB']['acc']:.4f}", flush=True)

    skew1_idx, _, _ = e19.build_label_free_natural_skew_indices(fams1, models1)
    r = eval_pairwise_cv_exp20(S1[:, skew1_idx], y1, cov1, [fams1[i] for i in skew1_idx], fmasks1, rng)
    all_rows.extend(flatten_rows("RewardBench v1", f"Natural Skew (K={len(skew1_idx)})", r))

    core1_idx = sorted(set([fams1.index(f) for f in sorted(set(fams1))[:12]]))
    S1_adv = np.hstack([S1[:, core1_idx], -S1[:, [core1_idx[0]]] + 0.05 * rng_fl.standard_normal((S1.shape[0], 20))])
    f1_adv = [fams1[i] for i in core1_idx] + ["AdvFlood"] * 20
    r = eval_pairwise_cv_exp20(S1_adv, y1, cov1, f1_adv, fmasks1, rng)
    all_rows.extend(flatten_rows("RewardBench v1", f"AdvFlood (K={S1_adv.shape[1]})", r))
    print(f"  RB1 AdvFlood: EM={r['summary']['Factor-EM']['acc']:.4f}, SRB={r['summary']['SRB-Spec (a=1.0)']['acc']:.4f}, "
          f"HBP={r['summary']['HBP-SRB']['acc']:.4f}, CR-HBP={r['summary']['CR-HBP-SRB']['acc']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # 3. JudgeBench GPT-4o (4 regimes) + Claude-3.5 (1 regime)
    # -------------------------------------------------------------------------
    print("[3/5] JudgeBench (GPT-4o & Claude-3.5)...", flush=True)
    jb = json.load(open(CACHE19 / "jb_aligned.json"))
    S_jb = np.array(jb["gpt4o"]["S"], dtype=np.float64)
    y_jb = np.array([1.0 if m["label"] == "A>B" else -1.0 for m in jb["gpt4o"]["meta"]], dtype=np.float64)
    cov_jb = np.array([float(m.get("wlen_diff", 0.0)) for m in jb["gpt4o"]["meta"]], dtype=np.float64).reshape(-1, 1)
    jnames_jb = [j["label"] for j in jb["gpt4o"]["judges"]]
    fams_jb = [j["family"] for j in jb["gpt4o"]["judges"]]
    folds_jb = np.array_split(np.random.default_rng(SEED).permutation(len(y_jb)), N_FOLDS)
    fmasks_jb = []
    for f in folds_jb:
        m = np.zeros(len(y_jb), dtype=bool); m[f] = True; fmasks_jb.append(m)

    r = eval_pairwise_cv_exp20(S_jb, y_jb, cov_jb, fams_jb, fmasks_jb, rng, use_dawid_skene=True)
    all_rows.extend(flatten_rows("JudgeBench GPT-4o", f"Clean (K={S_jb.shape[1]})", r))

    skew_jb_idx, _, _ = e19.build_label_free_natural_skew_indices(fams_jb, jnames_jb)
    r = eval_pairwise_cv_exp20(S_jb[:, skew_jb_idx], y_jb, cov_jb, [fams_jb[i] for i in skew_jb_idx], fmasks_jb, rng, use_dawid_skene=True)
    all_rows.extend(flatten_rows("JudgeBench GPT-4o", f"Natural Skew (K={len(skew_jb_idx)})", r))

    S_jb_wc = np.hstack([S_jb, S_jb[:, [0]] + 0.05 * rng_fl.standard_normal((S_jb.shape[0], 32))])
    r = eval_pairwise_cv_exp20(S_jb_wc, y_jb, cov_jb, fams_jb + ["WeakClone"] * 32, fmasks_jb, rng, use_dawid_skene=True)
    all_rows.extend(flatten_rows("JudgeBench GPT-4o", f"WeakClone (K={S_jb_wc.shape[1]})", r))

    S_jb_adv = np.hstack([S_jb, -S_jb[:, [0]] + 0.05 * rng_fl.standard_normal((S_jb.shape[0], 28))])
    r = eval_pairwise_cv_exp20(S_jb_adv, y_jb, cov_jb, fams_jb + ["AdvFlood"] * 28, fmasks_jb, rng, use_dawid_skene=True)
    all_rows.extend(flatten_rows("JudgeBench GPT-4o", f"AdvFlood (K={S_jb_adv.shape[1]})", r))
    print(f"  JB-GPT4o AdvFlood: SVD={r['summary']['Naive SVD']['acc']:.4f}, SRB={r['summary']['SRB-Spec (a=1.0)']['acc']:.4f}, "
          f"HBP={r['summary']['HBP-SRB']['acc']:.4f}, CR-HBP={r['summary']['CR-HBP-SRB']['acc']:.4f}", flush=True)

    # JudgeBench Claude-3.5
    S_jbc = np.array(jb["claude35"]["S"], dtype=np.float64)
    y_jbc = np.array([1.0 if m["label"] == "A>B" else -1.0 for m in jb["claude35"]["meta"]], dtype=np.float64)
    cov_jbc = np.array([float(m.get("wlen_diff", 0.0)) for m in jb["claude35"]["meta"]], dtype=np.float64).reshape(-1, 1)
    fams_jbc = [j["family"] for j in jb["claude35"]["judges"]]
    folds_jbc = np.array_split(np.random.default_rng(SEED).permutation(len(y_jbc)), N_FOLDS)
    fmasks_jbc = []
    for f in folds_jbc:
        m = np.zeros(len(y_jbc), dtype=bool); m[f] = True; fmasks_jbc.append(m)
    r = eval_pairwise_cv_exp20(S_jbc, y_jbc, cov_jbc, fams_jbc, fmasks_jbc, rng, use_dawid_skene=True)
    all_rows.extend(flatten_rows("JudgeBench Claude-3.5", f"Clean (K={S_jbc.shape[1]})", r))
    print(f"  JB-Claude35: SRB={r['summary']['SRB-Spec (a=1.0)']['acc']:.4f}, HBP={r['summary']['HBP-SRB']['acc']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # 4. NEW Real Human Preference Benchmarks (Pref-Sets: 4 benchmarks x 3 regimes = 12!)
    # -------------------------------------------------------------------------
    print("[4/5] Real Human Pref-Sets (MT-Bench Human, Anthropic HH, Summarize, SHP)...", flush=True)
    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    pf_meta = json.load(open(CACHE20 / "pref_sets_meta.json"))
    Sp = pf["S_signed"].astype(np.float64)
    yp = pf["y_true"].astype(np.float64)
    covp = pf["wlen_diff"].astype(np.float64).reshape(-1, 1)
    bgrp = pf["bench_group"]
    models_p = pf_meta["models"]
    fams_p = pf_meta["families"]
    skew_p_idx, _, _ = e19.build_label_free_natural_skew_indices(fams_p, models_p)

    pref_specs = [
        ("mtbench_human", "MT-Bench Real Human"),
        ("anthropic_hh", "Anthropic HH-RLHF"),
        ("summarize", "OpenAI Summarize"),
        ("shp", "Stanford SHP"),
    ]
    for gkey, gname in pref_specs:
        mask = bgrp == gkey
        Sg, yg, covg = Sp[mask], yp[mask], covp[mask]
        folds_g = np.array_split(np.random.default_rng(SEED).permutation(len(yg)), N_FOLDS)
        fmasks_g = []
        for f in folds_g:
            m = np.zeros(len(yg), dtype=bool); m[f] = True; fmasks_g.append(m)

        # Full Natural
        r_full = eval_pairwise_cv_exp20(Sg, yg, covg, fams_p, fmasks_g, rng)
        all_rows.extend(flatten_rows(gname, f"Full Natural (K={Sg.shape[1]})", r_full))

        # Label-Free Natural Skew
        r_skew = eval_pairwise_cv_exp20(
            Sg[:, skew_p_idx], yg, covg, [fams_p[i] for i in skew_p_idx], fmasks_g, rng
        )
        all_rows.extend(flatten_rows(gname, f"Natural Skew (K={len(skew_p_idx)})", r_skew))

        # AdvFlood (12 diverse real families + 25 inverted real-model clones)
        core_p = sorted(set([fams_p.index(f) for f in sorted(set(fams_p))[:12]]))
        Sg_adv = np.hstack([Sg[:, core_p], -Sg[:, [core_p[0]]] + 0.05 * rng_fl.standard_normal((Sg.shape[0], 25))])
        fg_adv = [fams_p[i] for i in core_p] + ["AdvFlood"] * 25
        r_adv = eval_pairwise_cv_exp20(Sg_adv, yg, covg, fg_adv, fmasks_g, rng)
        all_rows.extend(flatten_rows(gname, f"AdvFlood (K={Sg_adv.shape[1]})", r_adv))

        print(
            f"  {gname:20s} (N={len(yg):4d}, K={Sg.shape[1]}) | "
            f"Full: SVD={r_full['summary']['Naive SVD']['acc']:.4f} EM={r_full['summary']['Factor-EM']['acc']:.4f} "
            f"SRB={r_full['summary']['SRB-Spec (a=1.0)']['acc']:.4f} HBP={r_full['summary']['HBP-SRB']['acc']:.4f} "
            f"CR-HBP={r_full['summary']['CR-HBP-SRB']['acc']:.4f} | "
            f"Adv: SVD={r_adv['summary']['Naive SVD']['acc']:.4f} HBP={r_adv['summary']['HBP-SRB']['acc']:.4f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 5. Ablations (thr_c, n_iter, runtime)
    # -------------------------------------------------------------------------
    print("[5/5] HBP-SRB Ablations (thr_c, n_iter, runtime)...", flush=True)
    ab_rows = []
    # Quick ablation on RB2 Full, RB2 PolarityFlood, RB1 Full, RB1 AdvFlood, MT-Bench Real Human Full
    mt_mask = bgrp == "mtbench_human"
    S_mth, y_mth = Sp[mt_mask], yp[mt_mask]
    folds_mth = np.array_split(np.random.default_rng(SEED).permutation(len(y_mth)), N_FOLDS)
    fmasks_mth = []
    for f in folds_mth:
        m = np.zeros(len(y_mth), dtype=bool); m[f] = True; fmasks_mth.append(m)

    def _quick_rb2(S_mat, fn):
        oof = np.zeros(len(c_pidx2))
        for te_p in folds2:
            m_te_p = np.zeros(n_p2, dtype=bool); m_te_p[te_p] = True
            tr_m, te_m = ~m_te_p[c_pidx2], m_te_p[c_pidx2]
            oof[te_m] = S_mat[te_m] @ fn(S_mat[tr_m])
        return float(np.mean([1.0 if float(oof[s:e][:nc].min()) > float(oof[s:e][nc:].max()) else 0.0 for s, e, nc in slices2]))

    def _quick_pair(S_mat, y_vec, fmasks, fn):
        oof = np.zeros(len(y_vec))
        for m_te in fmasks:
            oof[m_te] = S_mat[m_te] @ fn(S_mat[~m_te])
        return float(np.mean(e19.pair_acc_with_half_tie(oof, y_vec)))

    for thr_c in [1.5, 2.0, 2.5, 3.0, 3.5]:
        fn = lambda C, c=thr_c: fit_hbp_srb(C, thr_c=c)
        ab_rows.append({
            "ablation": "thr_c",
            "param": thr_c,
            "rb2_full": _quick_rb2(S2, fn),
            "rb2_pol": _quick_rb2(S2_pf, fn),
            "rb1_full": _quick_pair(S1, y1, fmasks1, fn),
            "rb1_adv": _quick_pair(S1_adv, y1, fmasks1, fn),
            "mth_full": _quick_pair(S_mth, y_mth, fmasks_mth, fn),
        })
    for n_it in [1, 2, 4, 6, 10]:
        fn = lambda C, it=n_it: fit_hbp_srb(C, n_iter=it)
        ab_rows.append({
            "ablation": "n_iter",
            "param": n_it,
            "rb2_full": _quick_rb2(S2, fn),
            "rb2_pol": _quick_rb2(S2_pf, fn),
            "rb1_full": _quick_pair(S1, y1, fmasks1, fn),
            "rb1_adv": _quick_pair(S1_adv, y1, fmasks1, fn),
            "mth_full": _quick_pair(S_mth, y_mth, fmasks_mth, fn),
        })

    # Runtime scaling at K=174 (RB2 Full training fold)
    tr0 = ~np.isin(c_pidx2, folds2[0])
    C_bench = S2[tr0]
    rt_rows = []
    for name, fn in [
        ("Naive SVD", e19.fit_naive_svd),
        ("SML (Parisi)", e19.fit_sml_parisi),
        ("Factor-EM", e19.fit_factor_em),
        ("HC-Bal", e19.fit_hc_balanced),
        ("SRB-Spec (a=1.0)", lambda C: e19.fit_srb_spec(C, alpha=1.0)),
        ("HBP-SRB", fit_hbp_srb),
    ]:
        ts = []
        for _ in range(5):
            t_s = time.perf_counter()
            fn(C_bench)
            ts.append((time.perf_counter() - t_s) * 1000.0)
        rt_rows.append({"method": name, "K": int(C_bench.shape[1]), "n_rows": int(C_bench.shape[0]), "median_ms": float(np.median(ts))})

    df_main = pd.DataFrame(all_rows)
    df_main.to_csv(RESULTS_DIR / "exp20_all_benchmarks_24regimes.csv", index=False)
    pd.DataFrame(ab_rows).to_csv(RESULTS_DIR / "exp20_hbp_ablations.csv", index=False)
    pd.DataFrame(rt_rows).to_csv(RESULTS_DIR / "exp20_runtime_scaling.csv", index=False)
    print(f"Exp 20 main suite complete in {time.time() - t0:.1f}s! Saved {len(df_main)} rows.", flush=True)


if __name__ == "__main__":
    main()
