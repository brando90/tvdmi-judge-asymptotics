"""Experiment 20 Module B: Real-LLM Diversity-Information Scaling Law & Floor Decomposition.

Directly verifies Experiment 18 / Theorem T8 on REAL LLM judge ecosystems:
  1. RewardBench 2 (K=174, N=1,753)
  2. RewardBench v1 (K=52, N=2,985)
  3. JudgeBench GPT-4o (K=33, N=350)
  4. Real Human Preference Sets (Pref-Sets, K~70-83 across MT-Bench Human, Anthropic HH,
     OpenAI Summarize, SHP)

Computes:
  - Empirical scaling curves E[err^2(K)] and accuracy(K) across 3 sampling orders:
    (a) Random panel sampling, (b) Within-family-first (clone-heavy), (c) Cross-family-diverse.
  - Exact two-term fit E[err^2(K)] = F + A / K, empirical effective panel size K_eff(K_max),
    within-family vs cross-family error correlation (rho_within, rho_across),
    dark-knowledge fraction (0% right) and near-dark fraction (<10% right).
  - Real-LLM human anchor calibration curves (m in {10, 25, 50, 100, 200} anchors, 200 draws)
    measuring median relative error in estimating the unidentifiable shared-error floor F.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

EXP20_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXP20_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE19 = Path("/tmp/tvdmi_exp19_cache")
CACHE20 = Path("/tmp/tvdmi_exp20_cache")
SEED = 42


def _family_round_robin_order(families: list[str], rng: np.random.Generator) -> np.ndarray:
    by_fam: dict[str, list[int]] = defaultdict(list)
    for idx, f in enumerate(families):
        by_fam[f].append(idx)
    fam_names = list(by_fam.keys())
    rng.shuffle(fam_names)
    for f in fam_names:
        rng.shuffle(by_fam[f])
    order = []
    max_len = max(len(v) for v in by_fam.values())
    for r in range(max_len):
        for f in fam_names:
            if r < len(by_fam[f]):
                order.append(by_fam[f][r])
    return np.array(order, dtype=int)


def _within_family_first_order(families: list[str], rng: np.random.Generator) -> np.ndarray:
    by_fam: dict[str, list[int]] = defaultdict(list)
    for idx, f in enumerate(families):
        by_fam[f].append(idx)
    # Largest families first, shuffled within each family
    fam_names = sorted(by_fam.keys(), key=lambda f: (-len(by_fam[f]), f))
    order = []
    for f in fam_names:
        idxs = list(by_fam[f])
        rng.shuffle(idxs)
        order.extend(idxs)
    return np.array(order, dtype=int)


def analyze_binary_panel(
    name: str,
    corr_mat: np.ndarray,  # (N, K) in {0, 0.5, 1}
    families: list[str],
    rng: np.random.Generator,
    n_draws: int = 200,
) -> tuple[dict, list[dict], list[dict]]:
    """Analyze error-indicator matrix E = 1 - corr_mat (N items x K judges)."""
    N, K = corr_mat.shape
    E = 1.0 - corr_mat  # error indicator in [0, 1]

    # Centered variance decomposition (so independent judges achieve K_eff_var = K!)
    E_c = E - E.mean(axis=0, keepdims=True)
    per_judge_var = float(np.mean(E_c ** 2))
    mean_ec = E_c.mean(axis=1)
    var_all = float(np.mean(mean_ec ** 2))
    F_var = float((K * var_all - per_judge_var) / max(K - 1, 1))
    A_var = float(per_judge_var - F_var)
    keff_var_max = float(per_judge_var / max(var_all, 1e-12))
    keff_var_asymp = float(per_judge_var / max(F_var, 1e-12))

    # Also retain uncentered MSE decomposition for reference
    per_judge_mse = float(np.mean(E ** 2))
    mean_err_per_item = E.mean(axis=1)
    mse_all = float(np.mean(mean_err_per_item ** 2))
    F_emp = float((K * mse_all - per_judge_mse) / max(K - 1, 1))
    A_emp = float(per_judge_mse - F_emp)
    keff_max = keff_var_max
    keff_asymp = keff_var_asymp

    # Centered pairwise error correlations: within-family vs across-family
    C_err = np.nan_to_num(np.corrcoef(E, rowvar=False), nan=0.0)
    within_vals, across_vals, all_vals = [], [], []
    for i in range(K):
        for j in range(i + 1, K):
            v = float(C_err[i, j])
            all_vals.append(v)
            if families[i] == families[j]:
                within_vals.append(v)
            else:
                across_vals.append(v)

    # Dark-knowledge fractions (based on strict correctness > 0.5)
    strict_right = (corr_mat > 0.5).astype(np.float64)
    frac_right = strict_right.mean(axis=1)
    dark_0 = float(np.mean(strict_right.sum(axis=1) == 0))
    near_dark_10 = float(np.mean(frac_right < 0.10))

    # Scaling curves across K_grid for 3 sampling orders
    K_grid = sorted(set([k for k in [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, K] if k <= K]))
    curve_rows = []
    for order_name in ["random", "within_family_first", "cross_family_diverse"]:
        mse_by_k = {k: [] for k in K_grid}
        acc_by_k = {k: [] for k in K_grid}
        for _ in range(n_draws):
            if order_name == "random":
                perm = rng.permutation(K)
            elif order_name == "within_family_first":
                perm = _within_family_first_order(families, rng)
            else:
                perm = _family_round_robin_order(families, rng)
            E_ord = E[:, perm]
            csum = np.cumsum(E_ord, axis=1)
            for k in K_grid:
                m_k = csum[:, k - 1] / float(k)
                mse_by_k[k].append(float(np.mean(m_k ** 2)))
                # Majority vote accuracy of soft error mean < 0.5
                acc_by_k[k].append(float(np.mean((m_k < 0.5) + 0.5 * (m_k == 0.5))))
        for k in K_grid:
            mse_mean = float(np.mean(mse_by_k[k]))
            mse_theory = F_emp + A_emp / float(k)
            curve_rows.append({
                "benchmark": name,
                "order": order_name,
                "K": int(k),
                "K_max": int(K),
                "N": int(N),
                "mse_mean": mse_mean,
                "mse_std": float(np.std(mse_by_k[k])),
                "mse_theory_two_term": mse_theory,
                "vote_acc": float(np.mean(acc_by_k[k])),
                "keff_emp": float(per_judge_mse / max(mse_mean, 1e-12)),
            })

    # Real-LLM anchor calibration curve: estimating F_emp from m random gold items
    anchor_rows = []
    # True itemwise contribution to off-diagonal second moment:
    # f_i = ( (sum_j E_{i,j})^2 - sum_j E_{i,j}^2 ) / (K * (K - 1))
    sum_e = E.sum(axis=1)
    sum_e2 = (E ** 2).sum(axis=1)
    f_item = (sum_e ** 2 - sum_e2) / max(K * (K - 1), 1)
    assert abs(float(f_item.mean()) - F_emp) < 1e-9
    for m in [10, 25, 50, 100, 200]:
        if m > N:
            continue
        rel_errs = []
        for _ in range(300):
            idx = rng.choice(N, size=m, replace=False)
            est = float(f_item[idx].mean())
            rel_errs.append(abs(est - F_emp) / max(abs(F_emp), 1e-12))
        anchor_rows.append({
            "benchmark": name,
            "m_anchors": int(m),
            "F_true": F_emp,
            "median_rel_err": float(np.median(rel_errs)),
            "iqr_lo": float(np.quantile(rel_errs, 0.25)),
            "iqr_hi": float(np.quantile(rel_errs, 0.75)),
            "clt_guide": float(0.6745 * np.std(f_item) / (max(abs(F_emp), 1e-12) * np.sqrt(m))),
        })

    summary = {
        "benchmark": name,
        "K": int(K),
        "N": int(N),
        "n_families": len(set(families)),
        "per_judge_mse": per_judge_mse,
        "mse_K_max": mse_all,
        "F_floor": F_emp,
        "A_idiosyncratic": A_emp,
        "K_eff_at_K_max": keff_max,
        "K_eff_asymp": keff_asymp,
        "rho_err_all": float(np.mean(all_vals)) if all_vals else 0.0,
        "rho_err_within": float(np.mean(within_vals)) if within_vals else float("nan"),
        "rho_err_across": float(np.mean(across_vals)) if across_vals else float("nan"),
        "dark_0pct": dark_0,
        "near_dark_10pct": near_dark_10,
    }
    return summary, curve_rows, anchor_rows


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    summaries, curves, anchors = [], [], []

    # 1. RewardBench 2 (K=174, N=1,753)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.load(open(CACHE19 / "rb2_meta.json"))
    S2, chosen2 = rb2["S_centered"], rb2["cand_is_chosen"].astype(bool)
    N2, K2 = len(chosen2) // 4, S2.shape[1]
    S2_4 = S2.reshape(N2, 4, K2)
    ch2_idx = np.argmax(chosen2.reshape(N2, 4), axis=1)
    corr2 = (np.argmax(S2_4, axis=1) == ch2_idx[:, None]).astype(np.float64)
    s, c, a = analyze_binary_panel("RewardBench 2", corr2, rb2_meta["families"], rng)
    summaries.append(s); curves.extend(c); anchors.extend(a)

    # 2. RewardBench v1 (K=52, N=2,985)
    rb1 = np.load(CACHE19 / "rb1_aligned.npz")
    rb1_meta = json.load(open(CACHE19 / "rb1_meta.json"))
    S1, y1 = rb1["S_signed"], rb1["y_true"]
    p1 = S1 * y1[:, None]
    corr1 = np.where(p1 == 0, 0.5, (p1 > 0).astype(np.float64))
    s, c, a = analyze_binary_panel("RewardBench v1", corr1, rb1_meta["families"], rng)
    summaries.append(s); curves.extend(c); anchors.extend(a)

    # 3. JudgeBench GPT-4o (K=33, N=350)
    jb = json.load(open(CACHE19 / "jb_aligned.json"))
    S_jb = np.array(jb["gpt4o"]["S"], dtype=np.float64)
    y_jb = np.array([1.0 if m["label"] == "A>B" else -1.0 for m in jb["gpt4o"]["meta"]], dtype=np.float64)
    fams_jb = [j["family"] for j in jb["gpt4o"]["judges"]]
    p_jb = S_jb * y_jb[:, None]
    corr_jb = np.where(p_jb == 0, 0.5, (p_jb > 0).astype(np.float64))
    s, c, a = analyze_binary_panel("JudgeBench GPT-4o", corr_jb, fams_jb, rng)
    summaries.append(s); curves.extend(c); anchors.extend(a)

    # 4. Pref-Sets Real Human Preferences (overall + 4 subsets)
    pref_npz = CACHE20 / "pref_sets_aligned.npz"
    if pref_npz.exists():
        pf = np.load(pref_npz, allow_pickle=True)
        pf_meta = json.load(open(CACHE20 / "pref_sets_meta.json"))
        Sp, yp, bgrp = pf["S_signed"].astype(np.float64), pf["y_true"].astype(np.float64), pf["bench_group"]
        fams_p = pf_meta["families"]
        label_map = {
            "mtbench_human": "MT-Bench Human",
            "anthropic_hh": "Anthropic HH",
            "summarize": "OpenAI Summarize",
            "shp": "SHP",
        }
        for key, disp in label_map.items():
            mask = bgrp == key
            if int(mask.sum()) < 50:
                continue
            pp = Sp[mask] * yp[mask, None]
            corr_p = np.where(pp == 0, 0.5, (pp > 0).astype(np.float64))
            s, c, a = analyze_binary_panel(disp, corr_p, fams_p, rng)
            summaries.append(s); curves.extend(c); anchors.extend(a)

    pd.DataFrame(summaries).to_csv(RESULTS_DIR / "real_diversity_floor_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(RESULTS_DIR / "real_scaling_curves.csv", index=False)
    pd.DataFrame(anchors).to_csv(RESULTS_DIR / "real_anchor_floor_estimation.csv", index=False)

    print(f"Real diversity floor analysis completed in {time.time() - t0:.1f}s:")
    for s in summaries:
        print(
            f"  {s['benchmark']:18s} | K={s['K']:3d} N={s['N']:5d} | "
            f"F={s['F_floor']:.4f} K_eff={s['K_eff_at_K_max']:5.2f} (asymp {s['K_eff_asymp']:5.2f}) | "
            f"rho_in={s['rho_err_within']:.3f} rho_out={s['rho_err_across']:.3f} | "
            f"dark0={s['dark_0pct']:.4f} dark10={s['near_dark_10pct']:.4f}"
        )


if __name__ == "__main__":
    main()
