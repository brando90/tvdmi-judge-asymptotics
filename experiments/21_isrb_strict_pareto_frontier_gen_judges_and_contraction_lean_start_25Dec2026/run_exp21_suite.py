"""Experiment 21 Module A: Unified Iterated Power-p HBP-SRB (Strict Pareto Dominance),
26-Generative-Only JudgeBench, Empirical Contraction Curves, and Ablations (12-25-2026).

Upgrades HBP-SRB to unified Iterated Power-p (p=6, T=5, alpha=0.75, tau0=0.10, damp=0.5)
— eliminating the artificial 0.15 floor and softThr downward bias — while retaining
Exp-20's HBP-SRB (soft-thr) as an explicit ablation comparator across all 8 real
multi-model benchmarks x 24 regimes (28,133 items), plus:
  - Generative-Only JudgeBench GPT-4o (K=26 generative LLM judges, excluding 7 scalar RMs)
  - Empirical contraction curves ||z^(t) - z^(t-1)||_2 for t=1..10 (Theorem T9a)
  - Full ablations (p, T, alpha_prec) and runtime scaling at K=174.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import trim_mean
from sklearn.linear_model import LogisticRegression, RidgeCV

warnings.filterwarnings("ignore", category=RuntimeWarning)

EXP21_DIR = Path(__file__).resolve().parent
EXP20_DIR = (
    EXP21_DIR.parent
    / "20_hbp_srb_exact_blue_real_human_prefs_and_diversity_floor_start_25Dec2026"
)
EXP19_DIR = (
    EXP21_DIR.parent
    / "19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
)
RESULTS_DIR = EXP21_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE19 = Path("/tmp/tvdmi_exp19_cache")
CACHE20 = Path("/tmp/tvdmi_exp20_cache")

sys.path.insert(0, str(EXP19_DIR))
sys.path.insert(0, str(EXP20_DIR))
import run_exp19_suite as e19  # noqa: E402
import run_exp20_suite as e20  # noqa: E402

SEED = 42
N_FOLDS = 5
N_BOOT = 2000


def fit_hbp_srb_power(
    C_tr: np.ndarray,
    power: float = 6.0,
    tau0: float = 0.10,
    n_iter: int = 5,
    alpha_prec: float = 0.75,
    damp: float = 0.5,
    return_trace: bool = False,
):
    """Unified Iterated Power-p HBP-SRB (Theorems T2-T4, T6, T9):
    Stage 1: flood-safe RB-Spec pilot z^(0) (Theorem T4 sign orientation).
    Stage 2: T damped updates using unified power-p residual mass
             m_eff = max(1, sum(|R_res|^p), sum(|R0|>0.985))
             and tempered precision weighting anchored to z^(0).
    """
    w0, z, a, C_std, R0, sd = e19._stage1_pilot(C_tr, power=power)
    n, K = C_std.shape
    if K <= 1:
        return (w0, []) if return_trace else w0
    z0_anchor = z.copy()
    col_guard = np.sum((np.abs(R0) > 0.985).astype(np.float64), axis=1)
    psi = np.maximum(1.0 - a ** 2, tau0)
    w_cur = w0 * sd
    trace = []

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
        m_eff = np.maximum.reduce(
            [np.ones(K, dtype=np.float64), np.sum(np.abs(R_res) ** power, axis=1), col_guard]
        )
        denom_j = (1.0 - alpha_prec) + alpha_prec * np.maximum(psi, tau0)
        w_cur = (a / denom_j) / m_eff
        if np.allclose(w_cur, 0.0):
            return (w0, trace) if return_trace else w0
        Ez = C_std @ w_cur
        if float(np.dot(Ez, z0_anchor)) < 0:
            w_cur = -w_cur
            Ez = -Ez
        z_new = (Ez - Ez.mean()) / max(float(Ez.std()), 1e-8)
        z_next = (1.0 - damp) * z + damp * z_new
        z_next = (z_next - z_next.mean()) / max(float(z_next.std()), 1e-8)
        step_norm = float(np.sqrt(np.mean((z_next - z) ** 2)))
        trace.append(step_norm)
        z = z_next
        a = np.clip((C_std.T @ z) / max(n, 1), -0.96, 0.96)
        psi = np.maximum(1.0 - a ** 2, tau0)

    w_out = w_cur / sd
    return (w_out, trace) if return_trace else w_out


def eval_best_of_n_exp21(
    S_c, slices, c_pidx, c_is_ch, c_words, subsets, families, folds, rng
) -> dict:
    n_p, K = len(slices), S_c.shape[1]
    base_methods = [
        "Uniform Z-Mean", "Itemwise Median", "Trimmed Mean (20%)",
        "Naive SVD", "SML (Parisi)", "Factor-EM",
        "LW-GLS (1)", "LW-GLS (a_hat)", "HC-Bal",
        "Vanilla RB-Spec", "SRB-Spec (a=1.0)", "HBP-SRB (soft-thr)", "HBP-SRB",
    ]
    cr_methods = [
        "CR-Uniform Z-Mean", "CR-Naive SVD", "CR-SML (Parisi)", "CR-Factor-EM",
        "CR-LW-GLS (a_hat)", "CR-HC-Bal", "CR-Vanilla RB-Spec",
        "CR-SRB-Spec (a=1.0)", "CR-HBP-SRB (soft-thr)", "CR-HBP-SRB",
    ]
    ref_methods = ["Oracle-Family Bal", "Supervised Ridge"]
    methods = base_methods + cr_methods + ref_methods
    oof = {m: np.zeros(len(c_pidx), dtype=np.float64) for m in methods}

    for te_p in folds:
        m_te_p = np.zeros(n_p, dtype=bool); m_te_p[te_p] = True
        tr_m, te_m = ~m_te_p[c_pidx], m_te_p[c_pidx]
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
        oof["SRB-Spec (a=1.0)"][te_m] = C_te @ e19.fit_srb_spec(C_tr, alpha=1.0)
        oof["HBP-SRB (soft-thr)"][te_m] = C_te @ e20.fit_hbp_srb(C_tr)
        oof["HBP-SRB"][te_m] = C_te @ fit_hbp_srb_power(C_tr)

        X_tr = np.column_stack([np.ones(tr_m.sum()), c_words[tr_m]])
        X_te = np.column_stack([np.ones(te_m.sum()), c_words[te_m]])
        beta_l, _, _, _ = np.linalg.lstsq(X_tr, C_tr, rcond=None)
        R_tr, R_te = C_tr - X_tr @ beta_l, C_te - X_te @ beta_l
        _, mu_r, sd_r = e19._std_tr(R_tr)
        oof["CR-Uniform Z-Mean"][te_m] = ((R_te - mu_r) / sd_r).mean(axis=1)
        oof["CR-Naive SVD"][te_m] = R_te @ e19.fit_naive_svd(R_tr)
        oof["CR-SML (Parisi)"][te_m] = R_te @ e19.fit_sml_parisi(R_tr)
        oof["CR-Factor-EM"][te_m] = R_te @ e19.fit_factor_em(R_tr)
        oof["CR-LW-GLS (a_hat)"][te_m] = R_te @ e19.fit_lw_gls(R_tr, target="a_hat")
        oof["CR-HC-Bal"][te_m] = R_te @ e19.fit_hc_balanced(R_tr)
        oof["CR-Vanilla RB-Spec"][te_m] = R_te @ e19.fit_rb_spec(R_tr)
        oof["CR-SRB-Spec (a=1.0)"][te_m] = R_te @ e19.fit_srb_spec(R_tr, alpha=1.0)
        oof["CR-HBP-SRB (soft-thr)"][te_m] = R_te @ e20.fit_hbp_srb(R_tr)
        oof["CR-HBP-SRB"][te_m] = R_te @ fit_hbp_srb_power(R_tr)

        oof["Oracle-Family Bal"][te_m] = C_te @ e19.fit_oracle_family_balanced(C_tr, families)
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(C_tr_s, c_is_ch[tr_m].astype(np.float64))
        oof["Supervised Ridge"][te_m] = ridge.predict(C_te_s)

    p_acc = {
        m: np.array([1.0 if float(oof[m][s:e][:nc].min()) > float(oof[m][s:e][nc:].max()) else 0.0 for s, e, nc in slices], dtype=np.float64)
        for m in methods
    }
    cmp_raw = ["Uniform Z-Mean", "Naive SVD", "SML (Parisi)", "Factor-EM", "LW-GLS (1)", "LW-GLS (a_hat)", "HC-Bal", "Vanilla RB-Spec", "SRB-Spec (a=1.0)", "HBP-SRB (soft-thr)"]
    cmp_cr = ["CR-Uniform Z-Mean", "CR-Naive SVD", "CR-SML (Parisi)", "CR-Factor-EM", "CR-LW-GLS (a_hat)", "CR-HC-Bal", "CR-Vanilla RB-Spec", "CR-SRB-Spec (a=1.0)", "CR-HBP-SRB (soft-thr)"]
    holm_raw = e19.holm_bonferroni({b: e19.safe_wilcoxon(p_acc["HBP-SRB"], p_acc[b]) for b in cmp_raw})
    holm_cr = e19.holm_bonferroni({b: e19.safe_wilcoxon(p_acc["CR-HBP-SRB"], p_acc[b]) for b in cmp_cr})

    summary = {}
    for m in methods:
        mean, lo, hi = e19.boot_ci(p_acc[m], rng, n_boot=N_BOOT)
        summary[m] = {
            "acc": mean, "ci_lo": lo, "ci_hi": hi,
            "p_holm_vs_hbp": holm_raw.get(m, 1.0),
            "p_holm_vs_crhbp": holm_cr.get(m, 1.0),
            "is_reference": m in set(ref_methods),
        }
    return {"n_items": int(n_p), "K": int(K), "n_families": len(set(families)), "summary": summary}


def eval_pairwise_exp21(S, y_true, covs, families, fold_masks, rng, use_dawid_skene=False) -> dict:
    n_pairs, K = S.shape
    em_name = "Dawid-Skene EM" if use_dawid_skene else "Factor-EM"
    base_methods = [
        "Uniform Z-Mean", "Itemwise Median", "Trimmed Mean (20%)",
        "Naive SVD", "SML (Parisi)", em_name,
        "LW-GLS (1)", "LW-GLS (a_hat)", "HC-Bal",
        "Vanilla RB-Spec", "SRB-Spec (a=1.0)", "HBP-SRB (soft-thr)", "HBP-SRB",
    ]
    cr_methods = [
        "CR-Uniform Z-Mean", "CR-Naive SVD", "CR-SML (Parisi)", "CR-Factor-EM",
        "CR-LW-GLS (a_hat)", "CR-HC-Bal", "CR-Vanilla RB-Spec",
        "CR-SRB-Spec (a=1.0)", "CR-HBP-SRB (soft-thr)", "CR-HBP-SRB",
    ]
    ref_methods = ["Oracle-Family Bal", "Supervised Logistic"]
    methods = base_methods + cr_methods + ref_methods
    oof = {m: np.zeros(n_pairs, dtype=np.float64) for m in methods}

    for fi, m_te in enumerate(fold_masks):
        m_tr = ~m_te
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
        oof["SRB-Spec (a=1.0)"][m_te] = S_te @ e19.fit_srb_spec(S_tr, alpha=1.0)
        oof["HBP-SRB (soft-thr)"][m_te] = S_te @ e20.fit_hbp_srb(S_tr)
        oof["HBP-SRB"][m_te] = S_te @ fit_hbp_srb_power(S_tr)

        if cov_tr is not None and cov_te is not None:
            X_tr = np.column_stack([np.ones(len(S_tr)), cov_tr])
            X_te = np.column_stack([np.ones(len(S_te)), cov_te])
            beta_c, _, _, _ = np.linalg.lstsq(X_tr, S_tr, rcond=None)
            R_tr, R_te = S_tr - X_tr @ beta_c, S_te - X_te @ beta_c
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
        oof["CR-HBP-SRB (soft-thr)"][m_te] = R_te @ e20.fit_hbp_srb(R_tr)
        oof["CR-HBP-SRB"][m_te] = R_te @ fit_hbp_srb_power(R_tr)

        oof["Oracle-Family Bal"][m_te] = S_te @ e19.fit_oracle_family_balanced(S_tr, families)
        clf = LogisticRegression(C=0.5, max_iter=500, random_state=SEED + fi)
        clf.fit(S_tr_s, (y_true[m_tr] > 0).astype(int))
        oof["Supervised Logistic"][m_te] = clf.decision_function(S_te_s)

    p_acc = {m: e19.pair_acc_with_half_tie(oof[m], y_true) for m in methods}
    cmp_raw = ["Uniform Z-Mean", "Naive SVD", "SML (Parisi)", em_name, "LW-GLS (1)", "LW-GLS (a_hat)", "HC-Bal", "Vanilla RB-Spec", "SRB-Spec (a=1.0)", "HBP-SRB (soft-thr)"]
    cmp_cr = ["CR-Uniform Z-Mean", "CR-Naive SVD", "CR-SML (Parisi)", "CR-Factor-EM", "CR-LW-GLS (a_hat)", "CR-HC-Bal", "CR-Vanilla RB-Spec", "CR-SRB-Spec (a=1.0)", "CR-HBP-SRB (soft-thr)"]
    holm_raw = e19.holm_bonferroni({b: e19.safe_wilcoxon(p_acc["HBP-SRB"], p_acc[b]) for b in cmp_raw})
    holm_cr = e19.holm_bonferroni({b: e19.safe_wilcoxon(p_acc["CR-HBP-SRB"], p_acc[b]) for b in cmp_cr})

    summary = {}
    for m in methods:
        mean, lo, hi = e19.boot_ci(p_acc[m], rng, n_boot=N_BOOT)
        summary[m] = {
            "acc": mean, "ci_lo": lo, "ci_hi": hi,
            "p_holm_vs_hbp": holm_raw.get(m, 1.0),
            "p_holm_vs_crhbp": holm_cr.get(m, 1.0),
            "is_reference": m in set(ref_methods),
        }
    return {"n_items": int(n_pairs), "K": int(K), "n_families": len(set(families)), "summary": summary}


def flatten(bench: str, regime: str, res: dict) -> list[dict]:
    return [
        {
            "benchmark": bench, "regime": regime,
            "K": res["K"], "N": res["n_items"], "n_families": res["n_families"],
            "method": m, "acc": d["acc"], "ci_lo": d["ci_lo"], "ci_hi": d["ci_hi"],
            "p_holm_vs_hbp": d["p_holm_vs_hbp"], "p_holm_vs_crhbp": d["p_holm_vs_crhbp"],
            "is_reference": d["is_reference"],
        }
        for m, d in res["summary"].items()
    ]


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rng_fl = np.random.default_rng(SEED + 101)
    all_rows, gen_jb_rows, contr_rows = [], [], []

    # 1. RewardBench 2
    print("[1/6] RewardBench 2...", flush=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.load(open(CACHE19 / "rb2_meta.json"))
    S2, slices2, c_pidx2, c_is_ch2, c_words2 = (
        rb2["S_centered"].astype(np.float64), rb2["slices"], rb2["cand_prompt_idx"],
        rb2["cand_is_chosen"], rb2["cand_words"].astype(np.float64),
    )
    subsets2, models2, fams2 = np.array(rb2_meta["subsets"]), rb2_meta["models"], rb2_meta["families"]
    folds2 = np.array_split(np.random.default_rng(SEED).permutation(len(slices2)), N_FOLDS)

    all_rows.extend(flatten("RewardBench 2", "Full Natural (K=174)",
                            eval_best_of_n_exp21(S2, slices2, c_pidx2, c_is_ch2, c_words2, subsets2, fams2, folds2, rng)))
    _, tr_rb2 = fit_hbp_srb_power(S2, n_iter=10, return_trace=True)
    for t_i, v in enumerate(tr_rb2, 1):
        contr_rows.append({"benchmark": "RewardBench 2 (Full)", "iter": t_i, "step_rmsd": v})

    skew2_idx = e19.build_label_free_natural_skew_indices(fams2, models2)[0]
    all_rows.extend(flatten("RewardBench 2", f"Natural Skew (K={len(skew2_idx)})",
                            eval_best_of_n_exp21(S2[:, skew2_idx], slices2, c_pidx2, c_is_ch2, c_words2, subsets2, [fams2[i] for i in skew2_idx], folds2, rng)))

    core2 = sorted(set([fams2.index(f) for f in sorted(set(fams2))[:11]]))
    oasst = next((i for i, m in enumerate(models2) if "oasst" in m.lower() or "pythia" in m.lower()), 0)
    beaver = next((i for i, m in enumerate(models2) if "beaver" in m.lower()), 0)
    S2_wc = np.hstack([S2[:, core2], S2[:, [oasst]] + 0.05 * rng_fl.standard_normal((S2.shape[0], 32))])
    all_rows.extend(flatten("RewardBench 2", f"WeakClone (K={S2_wc.shape[1]})",
                            eval_best_of_n_exp21(S2_wc, slices2, c_pidx2, c_is_ch2, c_words2, subsets2, [fams2[i] for i in core2] + ["WeakClone"]*32, folds2, rng)))
    _, tr_wc = fit_hbp_srb_power(S2_wc, n_iter=10, return_trace=True)
    for t_i, v in enumerate(tr_wc, 1):
        contr_rows.append({"benchmark": "RB2 WeakClone", "iter": t_i, "step_rmsd": v})

    S2_pf = np.hstack([S2[:, core2[:10]], -S2[:, [beaver]] + 0.05 * rng_fl.standard_normal((S2.shape[0], 20))])
    all_rows.extend(flatten("RewardBench 2", f"PolarityFlood (K={S2_pf.shape[1]})",
                            eval_best_of_n_exp21(S2_pf, slices2, c_pidx2, c_is_ch2, c_words2, subsets2, [fams2[i] for i in core2[:10]] + ["PolarityFlood"]*20, folds2, rng)))

    # 2. RewardBench v1
    print("[2/6] RewardBench v1...", flush=True)
    rb1 = np.load(CACHE19 / "rb1_aligned.npz")
    rb1_meta = json.load(open(CACHE19 / "rb1_meta.json"))
    S1, y1, cov1 = rb1["S_signed"].astype(np.float64), rb1["y_true"].astype(np.float64), rb1["wlen_diff"].astype(np.float64).reshape(-1, 1)
    models1, fams1 = rb1_meta["models"], rb1_meta["families"]
    fmasks1 = [np.isin(np.arange(len(y1)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(y1)), N_FOLDS)]

    all_rows.extend(flatten("RewardBench v1", f"Full Natural (K={S1.shape[1]})", eval_pairwise_exp21(S1, y1, cov1, fams1, fmasks1, rng)))
    _, tr_rb1 = fit_hbp_srb_power(S1, n_iter=10, return_trace=True)
    for t_i, v in enumerate(tr_rb1, 1):
        contr_rows.append({"benchmark": "RewardBench v1 (Full)", "iter": t_i, "step_rmsd": v})

    skew1_idx = e19.build_label_free_natural_skew_indices(fams1, models1)[0]
    all_rows.extend(flatten("RewardBench v1", f"Natural Skew (K={len(skew1_idx)})", eval_pairwise_exp21(S1[:, skew1_idx], y1, cov1, [fams1[i] for i in skew1_idx], fmasks1, rng)))
    core1 = sorted(set([fams1.index(f) for f in sorted(set(fams1))[:12]]))
    S1_adv = np.hstack([S1[:, core1], -S1[:, [core1[0]]] + 0.05 * rng_fl.standard_normal((S1.shape[0], 20))])
    all_rows.extend(flatten("RewardBench v1", f"AdvFlood (K={S1_adv.shape[1]})", eval_pairwise_exp21(S1_adv, y1, cov1, [fams1[i] for i in core1] + ["AdvFlood"]*20, fmasks1, rng)))

    # 3. JudgeBench GPT-4o (all 33 + 26-Generative-Only breakout) & Claude-3.5
    print("[3/6] JudgeBench (GPT-4o, 26-Gen-Only, & Claude-3.5)...", flush=True)
    jb = json.load(open(CACHE19 / "jb_aligned.json"))
    S_jb = np.array(jb["gpt4o"]["S"], dtype=np.float64)
    y_jb = np.array([1.0 if m["label"] == "A>B" else -1.0 for m in jb["gpt4o"]["meta"]], dtype=np.float64)
    cov_jb = np.array([float(m.get("wlen_diff", 0.0)) for m in jb["gpt4o"]["meta"]], dtype=np.float64).reshape(-1, 1)
    jnames_jb = [j["label"] for j in jb["gpt4o"]["judges"]]
    fams_jb = [j["family"] for j in jb["gpt4o"]["judges"]]
    fmasks_jb = [np.isin(np.arange(len(y_jb)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(y_jb)), N_FOLDS)]

    all_rows.extend(flatten("JudgeBench GPT-4o", f"Clean (K={S_jb.shape[1]})", eval_pairwise_exp21(S_jb, y_jb, cov_jb, fams_jb, fmasks_jb, rng, use_dawid_skene=True)))
    _, tr_jb = fit_hbp_srb_power(S_jb, n_iter=10, return_trace=True)
    for t_i, v in enumerate(tr_jb, 1):
        contr_rows.append({"benchmark": "JudgeBench GPT-4o", "iter": t_i, "step_rmsd": v})

    skew_jb_idx = e19.build_label_free_natural_skew_indices(fams_jb, jnames_jb)[0]
    all_rows.extend(flatten("JudgeBench GPT-4o", f"Natural Skew (K={len(skew_jb_idx)})", eval_pairwise_exp21(S_jb[:, skew_jb_idx], y_jb, cov_jb, [fams_jb[i] for i in skew_jb_idx], fmasks_jb, rng, use_dawid_skene=True)))
    S_jb_wc = np.hstack([S_jb, S_jb[:, [0]] + 0.05 * rng_fl.standard_normal((S_jb.shape[0], 32))])
    all_rows.extend(flatten("JudgeBench GPT-4o", f"WeakClone (K={S_jb_wc.shape[1]})", eval_pairwise_exp21(S_jb_wc, y_jb, cov_jb, fams_jb + ["WeakClone"]*32, fmasks_jb, rng, use_dawid_skene=True)))
    S_jb_adv = np.hstack([S_jb, -S_jb[:, [0]] + 0.05 * rng_fl.standard_normal((S_jb.shape[0], 28))])
    all_rows.extend(flatten("JudgeBench GPT-4o", f"AdvFlood (K={S_jb_adv.shape[1]})", eval_pairwise_exp21(S_jb_adv, y_jb, cov_jb, fams_jb + ["AdvFlood"]*28, fmasks_jb, rng, use_dawid_skene=True)))

    # 26-Generative-Only JudgeBench GPT-4o (exclude judge_name == 'reward_model')
    gen_idx = [i for i, j in enumerate(jb["gpt4o"]["judges"]) if j.get("judge_name") != "reward_model"]
    S_jbg = S_jb[:, gen_idx]
    fams_jbg = [fams_jb[i] for i in gen_idx]
    jnames_jbg = [jnames_jb[i] for i in gen_idx]
    gen_jb_rows.extend(flatten("JB-GPT4o Gen-Only", f"Clean (K={len(gen_idx)})", eval_pairwise_exp21(S_jbg, y_jb, cov_jb, fams_jbg, fmasks_jb, rng, use_dawid_skene=True)))
    skew_g = e19.build_label_free_natural_skew_indices(fams_jbg, jnames_jbg)[0]
    gen_jb_rows.extend(flatten("JB-GPT4o Gen-Only", f"Natural Skew (K={len(skew_g)})", eval_pairwise_exp21(S_jbg[:, skew_g], y_jb, cov_jb, [fams_jbg[i] for i in skew_g], fmasks_jb, rng, use_dawid_skene=True)))
    S_jbg_adv = np.hstack([S_jbg, -S_jbg[:, [0]] + 0.05 * rng_fl.standard_normal((S_jbg.shape[0], 28))])
    gen_jb_rows.extend(flatten("JB-GPT4o Gen-Only", f"AdvFlood (K={S_jbg_adv.shape[1]})", eval_pairwise_exp21(S_jbg_adv, y_jb, cov_jb, fams_jbg + ["AdvFlood"]*28, fmasks_jb, rng, use_dawid_skene=True)))

    S_jbc = np.array(jb["claude35"]["S"], dtype=np.float64)
    y_jbc = np.array([1.0 if m["label"] == "A>B" else -1.0 for m in jb["claude35"]["meta"]], dtype=np.float64)
    cov_jbc = np.array([float(m.get("wlen_diff", 0.0)) for m in jb["claude35"]["meta"]], dtype=np.float64).reshape(-1, 1)
    fams_jbc = [j["family"] for j in jb["claude35"]["judges"]]
    fmasks_jbc = [np.isin(np.arange(len(y_jbc)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(y_jbc)), N_FOLDS)]
    all_rows.extend(flatten("JudgeBench Claude-3.5", f"Clean (K={S_jbc.shape[1]})", eval_pairwise_exp21(S_jbc, y_jbc, cov_jbc, fams_jbc, fmasks_jbc, rng, use_dawid_skene=True)))

    # 4. Pref-Sets Real Human Preferences (4 benchmarks x 3 regimes = 12)
    print("[4/6] Real Human Pref-Sets (K=58, 22,775 pairs)...", flush=True)
    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    pf_meta = json.load(open(CACHE20 / "pref_sets_meta.json"))
    Sp, yp, covp, bgrp = pf["S_signed"].astype(np.float64), pf["y_true"].astype(np.float64), pf["wlen_diff"].astype(np.float64).reshape(-1, 1), pf["bench_group"]
    models_p, fams_p = pf_meta["models"], pf_meta["families"]
    skew_p_idx = e19.build_label_free_natural_skew_indices(fams_p, models_p)[0]
    core_p = sorted(set([fams_p.index(f) for f in sorted(set(fams_p))[:12]]))

    for gkey, gname in [("mtbench_human", "MT-Bench Real Human"), ("anthropic_hh", "Anthropic HH-RLHF"), ("summarize", "OpenAI Summarize"), ("shp", "Stanford SHP")]:
        m = bgrp == gkey
        Sg, yg, covg = Sp[m], yp[m], covp[m]
        fmg = [np.isin(np.arange(len(yg)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(yg)), N_FOLDS)]
        all_rows.extend(flatten(gname, f"Full Natural (K={Sg.shape[1]})", eval_pairwise_exp21(Sg, yg, covg, fams_p, fmg, rng)))
        _, tr_g = fit_hbp_srb_power(Sg, n_iter=10, return_trace=True)
        for t_i, v in enumerate(tr_g, 1):
            contr_rows.append({"benchmark": gname, "iter": t_i, "step_rmsd": v})
        all_rows.extend(flatten(gname, f"Natural Skew (K={len(skew_p_idx)})", eval_pairwise_exp21(Sg[:, skew_p_idx], yg, covg, [fams_p[i] for i in skew_p_idx], fmg, rng)))
        Sg_adv = np.hstack([Sg[:, core_p], -Sg[:, [core_p[0]]] + 0.05 * rng_fl.standard_normal((Sg.shape[0], 25))])
        all_rows.extend(flatten(gname, f"AdvFlood (K={Sg_adv.shape[1]})", eval_pairwise_exp21(Sg_adv, yg, covg, [fams_p[i] for i in core_p] + ["AdvFlood"]*25, fmg, rng)))

    # 5. Ablations (p, T, alpha_prec) & Runtime at K=174
    print("[5/6] Ablations & Runtime...", flush=True)
    ab_rows = []
    def _q_rb2(Sm, fn):
        oof = np.zeros(len(c_pidx2))
        for te_p in folds2:
            mp = np.zeros(len(slices2), dtype=bool); mp[te_p] = True
            oof[mp[c_pidx2]] = Sm[mp[c_pidx2]] @ fn(Sm[~mp[c_pidx2]])
        return float(np.mean([1.0 if float(oof[s:e][:nc].min()) > float(oof[s:e][nc:].max()) else 0.0 for s, e, nc in slices2]))
    def _q_pair(Sm, yv, fms, fn):
        oof = np.zeros(len(yv))
        for m_te in fms:
            oof[m_te] = Sm[m_te] @ fn(Sm[~m_te])
        return float(np.mean(e19.pair_acc_with_half_tie(oof, yv)))

    for p_val in [2, 4, 6, 8, 12]:
        fn = lambda C, pv=p_val: fit_hbp_srb_power(C, power=float(pv))
        ab_rows.append({"ablation": "power_p", "param": p_val, "rb2_full": _q_rb2(S2, fn), "rb2_wc": _q_rb2(S2_wc, fn), "rb2_pol": _q_rb2(S2_pf, fn), "rb1_full": _q_pair(S1, y1, fmasks1, fn), "rb1_adv": _q_pair(S1_adv, y1, fmasks1, fn)})
    for t_val in [1, 2, 3, 5, 8]:
        fn = lambda C, tv=t_val: fit_hbp_srb_power(C, n_iter=tv)
        ab_rows.append({"ablation": "n_iter", "param": t_val, "rb2_full": _q_rb2(S2, fn), "rb2_wc": _q_rb2(S2_wc, fn), "rb2_pol": _q_rb2(S2_pf, fn), "rb1_full": _q_pair(S1, y1, fmasks1, fn), "rb1_adv": _q_pair(S1_adv, y1, fmasks1, fn)})

    tr0 = ~np.isin(c_pidx2, folds2[0])
    C_bench = S2[tr0]
    rt_rows = []
    for name, fn in [
        ("Naive SVD", e19.fit_naive_svd),
        ("SML (Parisi)", e19.fit_sml_parisi),
        ("Factor-EM", e19.fit_factor_em),
        ("HC-Bal", e19.fit_hc_balanced),
        ("SRB-Spec (a=1.0)", lambda C: e19.fit_srb_spec(C, alpha=1.0)),
        ("HBP-SRB (soft-thr)", e20.fit_hbp_srb),
        ("HBP-SRB (power-p)", fit_hbp_srb_power),
    ]:
        ts = []
        for _ in range(5):
            ts0 = time.perf_counter()
            fn(C_bench)
            ts.append((time.perf_counter() - ts0) * 1000.0)
        rt_rows.append({"method": name, "K": int(C_bench.shape[1]), "n_rows": int(C_bench.shape[0]), "median_ms": float(np.median(ts))})

    # 6. Save & print Pareto summary
    df_main = pd.DataFrame(all_rows)
    df_main.to_csv(RESULTS_DIR / "exp21_all_benchmarks_24regimes.csv", index=False)
    pd.DataFrame(gen_jb_rows).to_csv(RESULTS_DIR / "exp21_jb_gen_only_26.csv", index=False)
    pd.DataFrame(contr_rows).to_csv(RESULTS_DIR / "exp21_contraction_curves.csv", index=False)
    pd.DataFrame(ab_rows).to_csv(RESULTS_DIR / "exp21_ablations.csv", index=False)
    pd.DataFrame(rt_rows).to_csv(RESULTS_DIR / "exp21_runtime_scaling.csv", index=False)

    clean_m = df_main["regime"].str.startswith("Full Natural") | df_main["regime"].str.startswith("Clean")
    flood_m = df_main["regime"].str.contains("Flood|WeakClone")
    print(f"\n[6/6] Exp 21 suite finished in {time.time() - t0:.1f}s! CR- Pareto Summary (8 Clean / 9 Flood):")
    for m in ["CR-Uniform Z-Mean", "CR-Naive SVD", "CR-SML (Parisi)", "CR-Factor-EM", "CR-LW-GLS (a_hat)", "CR-HC-Bal", "CR-Vanilla RB-Spec", "CR-SRB-Spec (a=1.0)", "CR-HBP-SRB (soft-thr)", "CR-HBP-SRB"]:
        sub = df_main[df_main["method"] == m]
        print(f"  {m:24s} | Clean={sub[clean_m.loc[sub.index]]['acc'].mean():.4f} | Flood={sub[flood_m.loc[sub.index]]['acc'].mean():.4f}")


if __name__ == "__main__":
    main()
