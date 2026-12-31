#!/usr/bin/env python3
"""Experiment 28: label-free switch between residual clustering and power-six refinement.

CPU only. $0.00 paid spend. Seed 42 for folds, seed 67 for bootstrap.
The switch rule is frozen in PREREG.md (commit 07111cb).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP19_DIR = REPO_ROOT / "experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
EXP21_DIR = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026"
EXP24_DIR = REPO_ROOT / "experiments/24_icml2027_audit_dual_family_qa_mega_report_and_hardening_start_28Dec2026"
EXP25_DIR = REPO_ROOT / "experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026"
EXP28_DIR = Path(__file__).resolve().parent
RES_DIR = EXP28_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

for d in (EXP19_DIR, EXP21_DIR, EXP24_DIR, EXP25_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import run_exp19_suite as e19
import run_exp24_decisive_ablations as e24
import run_exp25_8bench_subthreshold_and_sybil as e25

CACHE19 = Path("/tmp/tvdmi_exp19_cache")
CACHE20 = Path("/tmp/tvdmi_exp20_cache")
SEED = 42
BOOT_SEED = 67
N_BOOT = 2000
K_MAX_CUT = 8
RHO_MAX_CUT = 0.80
DIST_THRESH = 0.50
# Full Study 25-A clone grid. Score only the four registered correlations,
# but keep the original r_idx so clone seeds match 25-A exactly.
RHO_GRID_25A = [0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.997]
RHO_GRID = [0.75, 0.85, 0.90, 0.95]
HBP_NAME = "CR-HBP-SRB (no guard, p=6)"
BLUE_NAME = "CR-Block-ICC BLUE"
SWITCH_NAME = "CR-Switch"


def residual_cluster_stats(C_tr: np.ndarray) -> tuple[int, float]:
    """Training-fold K_max and rho_max after the Stage-1 power-six pilot."""
    _, z0, a_hat, C_std, _, _ = e19._stage1_pilot(C_tr, power=6.0)
    K = C_std.shape[1]
    if K <= 1:
        return 1, 0.0
    E_res = C_std - np.outer(z0, a_hat)
    e_sd = E_res.std(axis=0)
    valid = e_sd > 1e-8
    R_res = np.eye(K, dtype=np.float64)
    if int(valid.sum()) > 1:
        R_res[np.ix_(valid, valid)] = np.nan_to_num(np.corrcoef(E_res[:, valid], rowvar=False), nan=0.0)
    np.fill_diagonal(R_res, 1.0)
    off = np.abs(R_res.copy())
    np.fill_diagonal(off, 0.0)
    rho_max = float(off.max()) if K > 1 else 0.0
    dist = np.clip(1.0 - np.abs(R_res), 0.0, 1.0)
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    clusters = fcluster(linkage(squareform(dist, checks=False), method="average"), t=DIST_THRESH, criterion="distance")
    counts = np.bincount(clusters)
    k_max = int(counts.max()) if counts.size else 1
    return k_max, rho_max


def choose_switch(k_max: int, rho_max: float) -> str:
    if k_max >= K_MAX_CUT and rho_max >= RHO_MAX_CUT:
        return BLUE_NAME
    return HBP_NAME


def fit_hbp(C_tr: np.ndarray) -> np.ndarray:
    return e24.fit_hbp_no_guard(C_tr, p=6)


def fit_blue(C_tr: np.ndarray) -> np.ndarray:
    return e25.fit_block_icc_blue(C_tr)


def eval_rb2_5fold(S_mat, slices, c_pidx, c_words, folds):
    n_p = len(slices)
    names = [HBP_NAME, BLUE_NAME, SWITCH_NAME]
    oof = {m: np.zeros(len(c_pidx), dtype=np.float64) for m in names}
    fold_rows = []
    for fold_id, te_p in enumerate(folds):
        m_te_p = np.zeros(n_p, dtype=bool)
        m_te_p[te_p] = True
        tr_m, te_m = ~m_te_p[c_pidx], m_te_p[c_pidx]
        C_tr, C_te = S_mat[tr_m], S_mat[te_m]
        X_tr = np.column_stack([np.ones(tr_m.sum()), c_words[tr_m]])
        X_te = np.column_stack([np.ones(te_m.sum()), c_words[te_m]])
        beta, *_ = np.linalg.lstsq(X_tr, C_tr, rcond=None)
        R_tr, R_te = C_tr - X_tr @ beta, C_te - X_te @ beta
        k_max, rho_max = residual_cluster_stats(R_tr)
        choice = choose_switch(k_max, rho_max)
        w_hbp = fit_hbp(R_tr)
        w_blue = fit_blue(R_tr)
        oof[HBP_NAME][te_m] = R_te @ w_hbp
        oof[BLUE_NAME][te_m] = R_te @ w_blue
        oof[SWITCH_NAME][te_m] = R_te @ (w_blue if choice == BLUE_NAME else w_hbp)
        fold_rows.append({"fold": fold_id, "k_max": k_max, "rho_max": rho_max, "choice": choice})
    out = {}
    for mname, sc in oof.items():
        out[mname] = np.array(
            [1.0 if float(sc[s:e][:nc].min()) > float(sc[s:e][nc:].max()) else 0.0 for s, e, nc in slices],
            dtype=np.float64,
        )
    return out, fold_rows


def eval_pair_5fold(D_mat, X_cov, y_true, fold_masks):
    n = len(y_true)
    names = [HBP_NAME, BLUE_NAME, SWITCH_NAME]
    oof = {m: np.zeros(n, dtype=np.float64) for m in names}
    fold_rows = []
    for fold_id, m_te in enumerate(fold_masks):
        m_tr = ~m_te
        C_tr, C_te = D_mat[m_tr], D_mat[m_te]
        X_tr = np.column_stack([np.ones(m_tr.sum()), X_cov[m_tr]])
        X_te = np.column_stack([np.ones(m_te.sum()), X_cov[m_te]])
        beta, *_ = np.linalg.lstsq(X_tr, C_tr, rcond=None)
        R_tr, R_te = C_tr - X_tr @ beta, C_te - X_te @ beta
        k_max, rho_max = residual_cluster_stats(R_tr)
        choice = choose_switch(k_max, rho_max)
        w_hbp = fit_hbp(R_tr)
        w_blue = fit_blue(R_tr)
        oof[HBP_NAME][m_te] = R_te @ w_hbp
        oof[BLUE_NAME][m_te] = R_te @ w_blue
        oof[SWITCH_NAME][m_te] = R_te @ (w_blue if choice == BLUE_NAME else w_hbp)
        fold_rows.append({"fold": fold_id, "k_max": k_max, "rho_max": rho_max, "choice": choice})
    out = {mname: e19.pair_acc_with_half_tie(oof[mname], y_true) for mname in names}
    return out, fold_rows


def load_benches():
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.loads((CACHE19 / "rb2_meta.json").read_text())
    rb1 = np.load(CACHE19 / "rb1_aligned.npz")
    rb1_meta = json.loads((CACHE19 / "rb1_meta.json").read_text())
    jb = json.loads((CACHE19 / "jb_aligned.json").read_text())
    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    pf_meta = json.loads((CACHE20 / "pref_sets_meta.json").read_text())

    benches = []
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

    S1, y1, cov1 = rb1["S_signed"].astype(np.float64), rb1["y_true"].astype(np.float64), rb1["wlen_diff"].astype(np.float64).reshape(-1, 1)
    models1, fams1 = rb1_meta["models"], rb1_meta["families"]
    fmasks1 = [np.isin(np.arange(len(y1)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(y1)), 5)]
    core1 = sorted(set([fams1.index(f) for f in sorted(set(fams1))[:12]]))
    benches.append({
        "name": "RewardBench v1", "kind": "pair", "S": S1, "y": y1, "X": cov1,
        "models": models1, "families": fams1, "fmasks": fmasks1,
        "core_idx": core1, "base_col": S1[:, core1[0]], "n_clones": 24, "N": len(y1),
    })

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

    S_jbc = np.array(jb["claude35"]["S"], dtype=np.float64)
    y_jbc = np.array([1.0 if m["label"] == "A>B" else -1.0 for m in jb["claude35"]["meta"]], dtype=np.float64)
    cov_jbc = np.array([float(m.get("wlen_diff", 0.0)) for m in jb["claude35"]["meta"]], dtype=np.float64).reshape(-1, 1)
    models_jbc = [j["label"] for j in jb["claude35"]["judges"]]
    fams_jbc = [j["family"] for j in jb["claude35"]["judges"]]
    fmasks_jbc = [np.isin(np.arange(len(y_jbc)), f) for f in np.array_split(np.random.default_rng(SEED).permutation(len(y_jbc)), 5)]
    benches.append({
        "name": "JudgeBench Claude-3.5", "kind": "pair", "S": S_jbc, "y": y_jbc, "X": cov_jbc,
        "models": models_jbc, "families": fams_jbc, "fmasks": fmasks_jbc,
        "core_idx": list(range(S_jbc.shape[1])), "base_col": S_jbc[:, 0], "n_clones": 12, "N": len(y_jbc),
    })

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

    total = sum(b["N"] for b in benches)
    if total != 28133:
        raise RuntimeError(f"Expected 28,133 items, got {total}")
    return benches


def main() -> dict:
    print("=== Experiment 28: label-free CR-Switch on eight panels ===", flush=True)
    benches = load_benches()
    rows = []
    fold_log = []
    oof_bank: dict[tuple[str, str], list[np.ndarray]] = {}

    for b_idx, b in enumerate(benches):
        S_full = b["S"]
        skew_idx = e19.build_label_free_natural_skew_indices(b["families"], b["models"])[0]
        core_idx = b["core_idx"]
        core_fams = [b["families"][i] for i in core_idx]
        regimes = [
            ("Clean", S_full, b["families"], None),
            ("Nat. Skew", S_full[:, skew_idx], [b["families"][i] for i in skew_idx], None),
        ]
        for r_idx, rho_val in enumerate(RHO_GRID_25A):
            if rho_val not in RHO_GRID:
                continue
            S_fl = e25.make_corr_inverted_clones(
                S_full[:, core_idx], b["base_col"], rho_val, b["n_clones"], 4200 + 100 * b_idx + r_idx
            )
            regimes.append((f"Flood rho={rho_val}", S_fl, core_fams + ["AdvClone"] * b["n_clones"], rho_val))

        print(f"  [{b_idx + 1}/8] {b['name']} (N={b['N']}, K={S_full.shape[1]})", flush=True)
        for rname, S_reg, fams_reg, rho_val in regimes:
            if b["kind"] == "rb2":
                res_vecs, fold_rows = eval_rb2_5fold(S_reg, b["slices"], b["c_pidx"], b["c_words"], b["folds"])
            else:
                res_vecs, fold_rows = eval_pair_5fold(S_reg, b["X"], b["y"], b["fmasks"])
            n_blue = sum(1 for fr in fold_rows if fr["choice"] == BLUE_NAME)
            for fr in fold_rows:
                fold_log.append({
                    "benchmark": b["name"], "regime": rname, "fold": fr["fold"],
                    "k_max": fr["k_max"], "rho_max": fr["rho_max"], "choice": fr["choice"],
                })
            for mname, vec in res_vecs.items():
                oof_bank.setdefault((rname, mname), []).append(vec)
                rows.append({
                    "benchmark": b["name"], "N": b["N"], "K_panel": int(S_reg.shape[1]),
                    "regime": rname, "rho_clone": np.nan if rho_val is None else rho_val,
                    "method": mname, "acc": float(vec.mean()),
                    "n_folds_choose_blue": n_blue, "n_folds": len(fold_rows),
                })

    df_all = pd.DataFrame(rows)
    df_all.to_csv(RES_DIR / "exp28_selector_all.csv", index=False)
    pd.DataFrame(fold_log).to_csv(RES_DIR / "exp28_fold_choices.csv", index=False)

    rng_boot = np.random.default_rng(BOOT_SEED)
    tests = {}
    raw_p = {}

    r085 = f"Flood rho={0.85}"
    st_h1 = e25.paired_cluster_and_stratified_stats(
        oof_bank[(r085, SWITCH_NAME)],
        oof_bank[(r085, HBP_NAME)],
        rng_boot,
    )
    tests["H28-1"] = st_h1
    raw_p["H28-1"] = st_h1["p_wilcoxon_8bench"]

    st_h2 = e25.paired_cluster_and_stratified_stats(
        oof_bank[("Clean", SWITCH_NAME)],
        oof_bank[("Clean", HBP_NAME)],
        rng_boot,
    )
    tests["H28-2"] = st_h2
    raw_p["H28-2"] = st_h2["p_wilcoxon_8bench"]

    st_h3 = e25.paired_cluster_and_stratified_stats(
        oof_bank[(r085, SWITCH_NAME)],
        oof_bank[(r085, BLUE_NAME)],
        rng_boot,
    )
    tests["H28-3"] = st_h3
    raw_p["H28-3"] = st_h3["p_wilcoxon_8bench"]

    holm = e19.holm_bonferroni(raw_p)
    tests["H28-1"]["p_holm_m3"] = holm["H28-1"]
    tests["H28-1"]["confirmed"] = bool(
        tests["H28-1"]["macro_diff"] > 0.0
        and tests["H28-1"]["bench_cluster_ci_lo"] > 0.0
        and holm["H28-1"] <= 0.05
    )
    tests["H28-2"]["p_holm_m3"] = holm["H28-2"]
    tests["H28-2"]["confirmed"] = bool(tests["H28-2"]["bench_cluster_ci_lo"] > -0.005)
    tests["H28-3"]["p_holm_m3"] = holm["H28-3"]
    tests["H28-3"]["confirmed"] = bool(tests["H28-3"]["macro_a"] >= tests["H28-3"]["macro_b"] - 0.005)

    descriptive = {}
    for rkey in ["Clean", "Nat. Skew"] + [f"Flood rho={rho}" for rho in RHO_GRID]:
        descriptive[rkey] = {
            "switch_vs_hbp": e25.paired_cluster_and_stratified_stats(
                oof_bank[(rkey, SWITCH_NAME)], oof_bank[(rkey, HBP_NAME)], rng_boot
            ),
            "switch_vs_blue": e25.paired_cluster_and_stratified_stats(
                oof_bank[(rkey, SWITCH_NAME)], oof_bank[(rkey, BLUE_NAME)], rng_boot
            ),
            "hbp_macro": float(np.mean([v.mean() for v in oof_bank[(rkey, HBP_NAME)]])),
            "blue_macro": float(np.mean([v.mean() for v in oof_bank[(rkey, BLUE_NAME)]])),
            "switch_macro": float(np.mean([v.mean() for v in oof_bank[(rkey, SWITCH_NAME)]])),
        }

    fold_df = pd.DataFrame(fold_log)
    choice_share = (
        fold_df.assign(chose_blue=fold_df["choice"].eq(BLUE_NAME))
        .groupby("regime")["chose_blue"]
        .mean()
        .to_dict()
    )

    summary = {
        "n_benchmarks": 8,
        "n_total_items": 28133,
        "prereg_commit": "07111cb143ebde4ea3da3d1ad605ef0dfabb5e73",
        "selector": {"k_max_cut": K_MAX_CUT, "rho_max_cut": RHO_MAX_CUT, "dist_thresh": DIST_THRESH},
        "H28": tests,
        "descriptive": descriptive,
        "fold_share_choose_blue": choice_share,
        "n_folds_total": int(len(fold_df)),
    }
    (RES_DIR / "exp28_hypothesis_tests.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        "H28-1": tests["H28-1"]["confirmed"],
        "H28-2": tests["H28-2"]["confirmed"],
        "H28-3": tests["H28-3"]["confirmed"],
        "macros_rho085": {
            "switch": descriptive[r085]["switch_macro"],
            "hbp": descriptive[r085]["hbp_macro"],
            "blue": descriptive[r085]["blue_macro"],
        },
        "clean": {
            "switch": descriptive["Clean"]["switch_macro"],
            "hbp": descriptive["Clean"]["hbp_macro"],
        },
        "choice_share": choice_share,
    }, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    main()
