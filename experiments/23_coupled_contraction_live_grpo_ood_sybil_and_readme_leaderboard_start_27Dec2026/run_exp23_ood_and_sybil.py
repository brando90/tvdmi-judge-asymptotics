#!/usr/bin/env python3
"""Experiment 23 — Module B: Fully Coupled Full-State (z, a, m_eff) Jacobians, OOD Zero-Shot Weight Transfer
(RB2 5-Domain LODO + 4x4 Pref-Sets), and Multi-Cluster Sybil Breakdown Curves (Theorem T4).
Zero paid API calls; deterministic seed=42.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/Users/brandomiranda/tvdmi-judge-asymptotics")
EXP19_DIR = REPO_ROOT / "experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
EXP21_DIR = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026"
EXP23_DIR = REPO_ROOT / "experiments/23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard_start_27Dec2026"
RES_DIR = EXP23_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
CACHE19 = Path("/tmp/tvdmi_exp19_cache")
CACHE20 = Path("/tmp/tvdmi_exp20_cache")

sys.path.insert(0, str(EXP19_DIR))
sys.path.insert(0, str(EXP21_DIR))
import run_exp19_suite as e19
import run_exp21_suite as e21

SEED = 42


def exact_coupled_jacobian(C: np.ndarray, eps: float = 1e-6) -> dict[str, float]:
    """Exact full-state (z, a, m_eff) Jacobian of the undamped Stage-2 HBP-SRB operator
    restricted to col(C_std) (orthonormal basis Q), with ZERO frozen state variables,
    plus asymptotic full-coupled damped step ratio ||z^(20)-z^(19)|| / ||z^(19)-z^(18)||."""
    n, K = C.shape
    C_std, _, _ = e19._std_tr(C)
    R0 = np.clip(np.corrcoef(C_std, rowvar=False), -1.0, 1.0)
    R0 = np.nan_to_num(R0, nan=0.0)
    np.fill_diagonal(R0, 1.0)
    g = np.sum(np.abs(R0) > 0.985, axis=1).astype(np.float64)

    _, tr20 = e21.fit_hbp_srb_power(C, n_iter=20, return_trace=True)
    damped_ratio = float(tr20[-1] / max(tr20[-2], 1e-15))

    # Converge to exact fixed point (n_iter=120) so Jacobian is evaluated at true z_fp
    w_fp = e21.fit_hbp_srb_power(C, n_iter=120)
    z_fp = C @ w_fp
    z_fp = (z_fp - z_fp.mean()) / max(float(z_fp.std()), 1e-12)

    # Orthonormal basis Q of col(C_std)
    U, svals, _ = np.linalg.svd(C_std, full_matrices=False)
    r = int(np.sum(svals > 1e-10 * svals[0]))
    Q = U[:, :r]
    c_fp = Q.T @ z_fp

    def phi_full_state(c_in: np.ndarray) -> np.ndarray:
        z = Q @ c_in
        s0 = float(z.std())
        if s0 < 1e-12:
            return c_in
        z = (z - z.mean()) / s0
        a_cur = np.clip((C_std.T @ z) / n, -0.96, 0.96)
        E = C_std - np.outer(z, a_cur)
        Rr = np.clip(np.corrcoef(E, rowvar=False), -1.0, 1.0)
        Rr = np.nan_to_num(Rr, nan=0.0)
        np.fill_diagonal(Rr, 1.0)
        m_eff = np.maximum(1.0, np.maximum(np.sum(np.abs(Rr) ** 6, axis=1), g))
        d = 0.25 + 0.75 * np.maximum(1.0 - a_cur ** 2, 0.10)
        v = a_cur / (d * m_eff)
        z_new = C_std @ v
        s = float(z_new.std())
        if s < 1e-12:
            return c_in
        z_new = (z_new - z_new.mean()) / s
        if float(z_new @ z_fp) < 0:
            z_new = -z_new
        return Q.T @ z_new

    fp_res = float(np.linalg.norm(phi_full_state(c_fp) - c_fp))
    J = np.zeros((r, r), dtype=np.float64)
    for j in range(r):
        ej = np.zeros(r, dtype=np.float64)
        ej[j] = eps
        J[:, j] = (phi_full_state(c_fp + ej) - phi_full_state(c_fp - ej)) / (2.0 * eps)
    return {
        "rho_coupled": float(np.max(np.abs(np.linalg.eigvals(J)))),
        "norm2_coupled": float(np.linalg.norm(J, ord=2)),
        "norminf_coupled": float(np.linalg.norm(J, ord=np.inf)),
        "damped_step_ratio": damped_ratio,
        "fp_residual": fp_res,
    }


def run_coupled_jacobians() -> None:
    print("[1/3] Exact Fully Coupled Jacobians on 8 Real Benchmarks...", flush=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb1 = np.load(CACHE19 / "rb1_aligned.npz")
    jb = json.load(open(CACHE19 / "jb_aligned.json"))
    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    Sp, bgrp = pf["S_signed"].astype(np.float64), pf["bench_group"]

    panels = [
        ("RewardBench 2 (K=174)", rb2["S_centered"].astype(np.float64)),
        ("RewardBench v1 (K=52)", rb1["S_signed"].astype(np.float64)),
        ("JudgeBench GPT-4o (K=33)", np.array(jb["gpt4o"]["S"], dtype=np.float64)),
        ("JudgeBench Claude-3.5 (K=5)", np.array(jb["claude35"]["S"], dtype=np.float64)),
        ("MT-Bench Human (K=58)", Sp[bgrp == "mtbench_human"]),
        ("Anthropic HH (K=58)", Sp[bgrp == "anthropic_hh"]),
        ("OpenAI Summarize (K=58)", Sp[bgrp == "summarize"]),
        ("Stanford SHP (K=58)", Sp[bgrp == "shp"]),
    ]
    rows = []
    for name, mat in panels:
        res = exact_coupled_jacobian(mat)
        rows.append({"benchmark": name, "K": int(mat.shape[1]), "n_rows": int(mat.shape[0]), **res})
    pd.DataFrame(rows).to_csv(RES_DIR / "exp23_coupled_jacobians_8bench.csv", index=False)
    print("  Saved exp23_coupled_jacobians_8bench.csv", flush=True)


def run_ood_transfer() -> None:
    print("[2/3] OOD Zero-Shot Weight Transfer (RB2 5-Domain LODO + 4x4 Pref-Sets)...", flush=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.load(open(CACHE19 / "rb2_meta.json"))
    S2, slices2, c_pidx2 = rb2["S_centered"].astype(np.float64), rb2["slices"], rb2["cand_prompt_idx"]
    subsets2 = np.array(rb2_meta["subsets"])
    models2, fams2 = rb2_meta["models"], rb2_meta["families"]

    rng_fl = np.random.default_rng(SEED + 101)
    core2 = sorted(set([fams2.index(f) for f in sorted(set(fams2))[:11]]))
    beaver = next((i for i, m in enumerate(models2) if "beaver" in m.lower()), 0)
    S2_pf = np.hstack([S2[:, core2[:10]], -S2[:, [beaver]] + 0.05 * rng_fl.standard_normal((S2.shape[0], 20))])

    methods = [
        ("Uniform Z-Mean", None),
        ("Naive SVD", e19.fit_naive_svd),
        ("SML (Parisi)", e19.fit_sml_parisi),
        ("Factor-EM", e19.fit_factor_em),
        ("HC-Bal", e19.fit_hc_balanced),
        ("SRB-Spec (a=1.0)", lambda C: e19.fit_srb_spec(C, alpha=1.0)),
        ("HBP-SRB", e21.fit_hbp_srb_power),
    ]

    lodo_rows = []
    domains = sorted(set(subsets2.tolist()))
    for reg_name, Sm in [("Clean (K=174)", S2), ("PolarityFlood (K=30)", S2_pf)]:
        for dom in domains:
            te_p = np.where(subsets2 == dom)[0]
            te_m = np.isin(c_pidx2, te_p)
            tr_m = ~te_m
            for m_name, fn in methods:
                if fn is None:
                    _, mu, sd = e19._std_tr(Sm[tr_m])
                    sc = ((Sm[te_m] - mu) / sd).mean(axis=1)
                else:
                    sc = Sm[te_m] @ fn(Sm[tr_m])
                # Map back to full array for easy slice indexing
                full_sc = np.zeros(Sm.shape[0])
                full_sc[te_m] = sc
                acc = float(np.mean([
                    1.0 if float(full_sc[s:e][:nc].min()) > float(full_sc[s:e][nc:].max()) else 0.0
                    for pi, (s, e, nc) in enumerate(slices2) if subsets2[pi] == dom
                ]))
                lodo_rows.append({"regime": reg_name, "heldout_domain": dom, "N_prompts": int(len(te_p)), "method": m_name, "acc": acc})
    pd.DataFrame(lodo_rows).to_csv(RES_DIR / "exp23_ood_rb2_lodo.csv", index=False)

    # 4x4 Pref-Sets Cross-Benchmark Zero-Shot Transfer
    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    pf_meta = json.load(open(CACHE20 / "pref_sets_meta.json"))
    Sp, yp, bgrp = pf["S_signed"].astype(np.float64), pf["y_true"].astype(np.float64), pf["bench_group"]
    fams_p = pf_meta["families"]
    core_p = sorted(set([fams_p.index(f) for f in sorted(set(fams_p))[:12]]))
    rng_p = np.random.default_rng(SEED + 505)
    Sp_adv = np.hstack([Sp[:, core_p], -Sp[:, [core_p[0]]] + 0.05 * rng_p.standard_normal((Sp.shape[0], 20))])

    benches = [("mtbench_human", "MT-Bench Human"), ("anthropic_hh", "Anthropic HH"),
               ("summarize", "OpenAI Summarize"), ("shp", "Stanford SHP")]
    x_rows = []
    for reg_name, Smat in [("Clean (K=58)", Sp), ("AdvFlood (K=32)", Sp_adv)]:
        for tr_k, tr_n in benches:
            S_tr = Smat[bgrp == tr_k]
            for m_name, fn in methods:
                if fn is None:
                    _, mu, sd = e19._std_tr(S_tr)
                    w = None
                else:
                    w = fn(S_tr)
                for te_k, te_n in benches:
                    S_te, y_te = Smat[bgrp == te_k], yp[bgrp == te_k]
                    sc = ((S_te - mu) / sd).mean(axis=1) if w is None else (S_te @ w)
                    acc = float(np.mean(e19.pair_acc_with_half_tie(sc, y_te)))
                    x_rows.append({
                        "regime": reg_name, "train_bench": tr_n, "test_bench": te_n,
                        "is_ood": tr_k != te_k, "method": m_name, "acc": acc,
                    })
    pd.DataFrame(x_rows).to_csv(RES_DIR / "exp23_ood_prefsets_4x4.csv", index=False)
    print("  Saved exp23_ood_rb2_lodo.csv & exp23_ood_prefsets_4x4.csv", flush=True)


def run_sybil_breakdown() -> None:
    print("[3/3] Single-Cluster Clone Fraction & Multi-Cluster Sybil Breakdown (RB2, F_h=11)...", flush=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.load(open(CACHE19 / "rb2_meta.json"))
    S2, slices2, c_pidx2 = rb2["S_centered"].astype(np.float64), rb2["slices"], rb2["cand_prompt_idx"]
    models2, fams2 = rb2_meta["models"], rb2_meta["families"]

    core2 = sorted(set([fams2.index(f) for f in sorted(set(fams2))[:11]]))
    S_honest = S2[:, core2]  # F_h = 11 honest diverse families
    beaver = next((i for i, m in enumerate(models2) if "beaver" in m.lower()), 0)
    adv_base = -S2[:, [beaver]]
    folds2 = np.array_split(np.random.default_rng(SEED).permutation(len(slices2)), 5)

    methods = [
        ("Uniform Z-Mean", None),
        ("Naive SVD", e19.fit_naive_svd),
        ("Factor-EM", e19.fit_factor_em),
        ("HC-Bal", e19.fit_hc_balanced),
        ("SRB-Spec (a=1.0)", lambda C: e19.fit_srb_spec(C, alpha=1.0)),
        ("HBP-SRB", e21.fit_hbp_srb_power),
    ]

    def eval_panel(Sm: np.ndarray, fn) -> float:
        oof = np.zeros(Sm.shape[0])
        for te_p in folds2:
            te_m = np.isin(c_pidx2, te_p)
            tr_m = ~te_m
            if fn is None:
                _, mu, sd = e19._std_tr(Sm[tr_m])
                oof[te_m] = ((Sm[te_m] - mu) / sd).mean(axis=1)
            else:
                oof[te_m] = Sm[te_m] @ fn(Sm[tr_m])
        return float(np.mean([1.0 if float(oof[s:e][:nc].min()) > float(oof[s:e][nc:].max()) else 0.0 for s, e, nc in slices2]))

    rows = []
    rng = np.random.default_rng(SEED + 777)
    # Part 1: Single-cluster clone fraction sweep (F_a = 1, delta from 0% to 80%)
    for M_adv in [0, 3, 7, 11, 17, 26, 44]:
        delta = M_adv / (11.0 + M_adv)
        if M_adv == 0:
            Sm = S_honest
        else:
            clones = adv_base + 0.05 * rng.standard_normal((S2.shape[0], M_adv))
            Sm = np.hstack([S_honest, clones])
        for m_name, fn in methods:
            rows.append({
                "sweep": "single_cluster_fraction", "F_h": 11, "F_a": 1 if M_adv > 0 else 0,
                "M_adv": M_adv, "adv_frac": delta, "method": m_name, "acc": eval_panel(Sm, fn),
            })

    # Part 2: Multi-cluster Sybil splitting (24 total inverted judges split across F_a independent clusters)
    # Each adversarial cluster uses a DIFFERENT inverted honest judge (or independent noise latent) so cross-cluster corr is low!
    # Specifically, cluster c in 0..F_a-1 = -S_honest[:, c % 11] + independent cluster noise (std 0.6) + clone noise (std 0.05)
    for F_a in [1, 2, 3, 4, 6, 8, 12]:
        per_c = max(2, 24 // F_a)
        adv_cols = []
        for c in range(F_a):
            # Shared latent per adversarial cluster c (independent across clusters c!)
            u_c = rng.standard_normal((S2.shape[0], 1))
            base_c = -S_honest[:, [c % 11]]
            base_c = base_c / max(float(base_c.std()), 1e-8)
            cluster_proto = 0.6 * base_c + 0.8 * u_c  # negatively aligned with truth, mutually decorrelated across clusters!
            for _ in range(per_c):
                adv_cols.append(cluster_proto + 0.05 * rng.standard_normal((S2.shape[0], 1)))
        Sm = np.hstack([S_honest, np.hstack(adv_cols)])
        M_tot = len(adv_cols)
        for m_name, fn in methods:
            rows.append({
                "sweep": "multi_cluster_sybil", "F_h": 11, "F_a": F_a,
                "M_adv": M_tot, "adv_frac": M_tot / (11.0 + M_tot), "method": m_name, "acc": eval_panel(Sm, fn),
            })

    pd.DataFrame(rows).to_csv(RES_DIR / "exp23_sybil_breakdown.csv", index=False)
    print("  Saved exp23_sybil_breakdown.csv", flush=True)


def main() -> None:
    t0 = time.time()
    run_coupled_jacobians()
    run_ood_transfer()
    run_sybil_breakdown()
    print(f"Exp 23 OOD/Sybil/Coupled suite complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
