#!/usr/bin/env python3
"""Deterministic geometric verification of Lean 4 Module #10 (SphereContractionAndSign.lean)
on all 8 real multi-model benchmarks (Clean and Sub-Threshold Flood rho_clone=0.90):
  1. Measures actual unit-sphere chordal distance e_0 = ||z^(0) - z*||_2 between Stage-1 pilot z^(0)
     and converged Stage-2 fixed point z* (T=120), comparing e_0 against the machine-checked
     forward-invariant sphere-contraction trust-ball threshold e_max* = sqrt(2 * gamma * (1 - L_col))
     from theorem `sphere_projected_damped_step_contraction` (at gamma = 0.5, L_col = rho(J_col)).
  2. Verifies monotonic decrease of ||z^(t) - z*||_2 across t = 0..10 under Algorithm 1's actual
     post-damping sphere re-standardization.
  3. Measures balanced rank-1 signal norm squared ||b||_2^2 = sum_j a_j^2 / m_{0,j} vs. balanced
     residual covariance spectral norm ||D_0 Sigma_E D_0||_2 (Theorem `spectral_sign_orientation_certified`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP19_DIR = REPO_ROOT / "experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
EXP21_DIR = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026"
EXP23_DIR = REPO_ROOT / "experiments/23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard_start_27Dec2026"
EXP25_DIR = Path(__file__).resolve().parent
RES_DIR = EXP25_DIR / "results"

for d in (EXP19_DIR, EXP21_DIR, EXP23_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import run_exp19_suite as e19
import run_exp21_suite as e21
import run_exp23_ood_and_sybil as e23

CACHE19 = Path("/tmp/tvdmi_exp19_cache")
CACHE20 = Path("/tmp/tvdmi_exp20_cache")


def unit_sphere_vec(v: np.ndarray) -> np.ndarray:
    vc = v - v.mean()
    nrm = float(np.linalg.norm(vc))
    return vc / max(nrm, 1e-12)


def analyze_panel_geometry(name: str, regime: str, C: np.ndarray, gamma: float = 0.5) -> dict:
    C_std, _, _ = e19._std_tr(C)
    n, K = C_std.shape
    R0 = np.nan_to_num(np.corrcoef(C_std, rowvar=False), nan=0.0)
    np.fill_diagonal(R0, 1.0)
    col_guard = np.sum((np.abs(R0) > 0.985).astype(np.float64), axis=1)

    # Stage 1 pilot on unit sphere (||z||_2 = 1)
    _, z0_std, a0, _, _, _ = e19._stage1_pilot(C, power=6.0)
    z0_u = unit_sphere_vec(z0_std)

    # Converged fixed point (T=120)
    w_fp = e21.fit_hbp_srb_power(C, n_iter=120)
    z_fp_u = unit_sphere_vec(C @ w_fp)
    if float(z_fp_u @ z0_u) < 0:
        z_fp_u = -z_fp_u

    # Track actual post-standardization trajectory errors e_t = ||z^(t) - z*||_2 on unit sphere
    z = z0_std.copy()
    z0_anchor = z.copy()
    a = a0.copy()
    psi = np.maximum(1.0 - a ** 2, 0.10)
    errs = [float(np.linalg.norm(unit_sphere_vec(z) - z_fp_u))]
    for _ in range(10):
        E = C_std - np.outer(z, a)
        e_sd = E.std(axis=0)
        valid = e_sd > 1e-8
        R_res = np.eye(K, dtype=np.float64)
        if int(valid.sum()) > 1:
            R_res[np.ix_(valid, valid)] = np.nan_to_num(np.corrcoef(E[:, valid], rowvar=False), nan=0.0)
        np.fill_diagonal(R_res, 1.0)
        m_eff = np.maximum.reduce([np.ones(K), np.sum(np.abs(R_res) ** 6.0, axis=1), col_guard])
        denom = 0.25 + 0.75 * np.maximum(psi, 0.10)
        w_cur = (a / denom) / m_eff
        Ez = C_std @ w_cur
        if float(np.dot(Ez, z0_anchor)) < 0:
            Ez = -Ez
        z_new = (Ez - Ez.mean()) / max(float(Ez.std()), 1e-8)
        z_next = (1.0 - gamma) * z + gamma * z_new
        z = (z_next - z_next.mean()) / max(float(z_next.std()), 1e-8)
        a = np.clip((C_std.T @ z) / max(n, 1), -0.96, 0.96)
        psi = np.maximum(1.0 - a ** 2, 0.10)
        zu = unit_sphere_vec(z)
        if float(zu @ z_fp_u) < 0:
            zu = -zu
        errs.append(float(np.linalg.norm(zu - z_fp_u)))

    jac = e23.exact_coupled_jacobian(C)
    rho_col = float(jac["rho_coupled"])
    e_max_thresh = float(np.sqrt(max(2.0 * gamma * (1.0 - rho_col), 0.0)))
    e0 = errs[0]
    inside_ball = bool(e0 < e_max_thresh)
    kappa_s = float((1.0 - gamma * (1.0 - rho_col)) / max(1.0 - 0.5 * (e0 ** 2), 1e-8)) if inside_ball else np.nan
    monotone_dec = bool(all(errs[t + 1] <= errs[t] + 1e-10 for t in range(len(errs) - 1)))

    # Spectral sign orientation diagnostic at fixed point loadings a_fp
    z_fp_std = z_fp_u * np.sqrt(n)
    a_fp = np.clip((C_std.T @ z_fp_std) / max(n, 1), -0.99, 0.99)
    m0 = np.maximum(np.sum(np.abs(R0) ** 6.0, axis=1), 1.0)
    d0 = 1.0 / np.sqrt(m0)
    b_norm_sq = float(np.sum((a_fp ** 2) / m0))
    E_fp = C_std - np.outer(z_fp_std, a_fp)
    Sigma_E = (E_fp.T @ E_fp) / max(n, 1)
    bal_resid_op = float(np.linalg.eigvalsh(Sigma_E * np.outer(d0, d0))[-1])
    t4_sum = float(np.sum(a_fp / m0))
    pilot_align = float(a_fp @ (z0_std @ C_std / max(n, 1) / m0))

    return {
        "benchmark": name,
        "regime": regime,
        "K": int(K),
        "n_rows": int(n),
        "rho_coupled": rho_col,
        "norm2_coupled": float(jac["norm2_coupled"]),
        "e0_pilot_to_fp": e0,
        "e5_iter5_to_fp": errs[5],
        "e10_iter10_to_fp": errs[10],
        "trust_ball_radius_sqrt_2gamma_1mL": e_max_thresh,
        "inside_lean_trust_ball": inside_ball,
        "kappa_sphere_at_e0": kappa_s,
        "monotone_contraction_10steps": monotone_dec,
        "signal_eig_b_norm_sq": b_norm_sq,
        "resid_bal_op_norm": bal_resid_op,
        "signal_over_resid_ratio": b_norm_sq / max(bal_resid_op, 1e-12),
        "t4_weighted_loading_sum": t4_sum,
    }


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.loads((CACHE19 / "rb2_meta.json").read_text())
    rb1 = np.load(CACHE19 / "rb1_aligned.npz")
    rb1_meta = json.loads((CACHE19 / "rb1_meta.json").read_text())
    jb = json.loads((CACHE19 / "jb_aligned.json").read_text())
    pf = np.load(CACHE20 / "pref_sets_aligned.npz", allow_pickle=True)
    pf_meta = json.loads((CACHE20 / "pref_sets_meta.json").read_text())

    Sp, bgrp = pf["S_signed"].astype(np.float64), pf["bench_group"]
    S2 = rb2["S_centered"].astype(np.float64)
    fams2, models2 = rb2_meta["families"], rb2_meta["models"]
    core2 = sorted(set([fams2.index(f) for f in sorted(set(fams2))[:12]]))
    beaver2 = next((i for i, m in enumerate(models2) if "beaver" in m.lower()), core2[0])

    S1 = rb1["S_signed"].astype(np.float64)
    fams1 = rb1_meta["families"]
    core1 = sorted(set([fams1.index(f) for f in sorted(set(fams1))[:12]]))

    S_jb = np.array(jb["gpt4o"]["S"], dtype=np.float64)
    fams_jb = [j["family"] for j in jb["gpt4o"]["judges"]]
    core_jb = sorted(set([fams_jb.index(f) for f in sorted(set(fams_jb))[:12]]))

    S_jbc = np.array(jb["claude35"]["S"], dtype=np.float64)
    fams_p = pf_meta["families"]
    core_p = sorted(set([fams_p.index(f) for f in sorted(set(fams_p))[:12]]))

    def flood90(Sh, bcol, n_clones, seed):
        rng = np.random.default_rng(seed)
        b = -bcol.astype(np.float64)
        b = (b - b.mean()) / max(float(b.std()), 1e-8)
        sd = np.sqrt((1.0 - 0.90) / 0.90)
        return np.hstack([Sh, b[:, None] + sd * rng.standard_normal((Sh.shape[0], n_clones))])

    specs = [
        ("RewardBench 2", S2, flood90(S2[:, core2], S2[:, beaver2], 24, 5100)),
        ("RewardBench v1", S1, flood90(S1[:, core1], S1[:, core1[0]], 24, 5101)),
        ("JudgeBench GPT-4o", S_jb, flood90(S_jb[:, core_jb], S_jb[:, core_jb[0]], 24, 5102)),
        ("JudgeBench Claude-3.5", S_jbc, flood90(S_jbc, S_jbc[:, 0], 12, 5103)),
        ("MT-Bench Real Human", Sp[bgrp == "mtbench_human"], flood90(Sp[bgrp == "mtbench_human"][:, core_p], Sp[bgrp == "mtbench_human"][:, core_p[0]], 24, 5104)),
        ("Anthropic HH-RLHF", Sp[bgrp == "anthropic_hh"], flood90(Sp[bgrp == "anthropic_hh"][:, core_p], Sp[bgrp == "anthropic_hh"][:, core_p[0]], 24, 5105)),
        ("OpenAI Summarize", Sp[bgrp == "summarize"], flood90(Sp[bgrp == "summarize"][:, core_p], Sp[bgrp == "summarize"][:, core_p[0]], 24, 5106)),
        ("Stanford SHP", Sp[bgrp == "shp"], flood90(Sp[bgrp == "shp"][:, core_p], Sp[bgrp == "shp"][:, core_p[0]], 24, 5107)),
    ]

    rows = []
    for name, C_clean, C_fl in specs:
        rows.append(analyze_panel_geometry(name, "Clean", C_clean))
        rows.append(analyze_panel_geometry(name, "Flood rho=0.90", C_fl))

    df = pd.DataFrame(rows)
    df.to_csv(RES_DIR / "exp25d_sphere_trustball_and_sign_16panels.csv", index=False)
    summary = {
        "n_panels": int(len(df)),
        "n_inside_lean_trust_ball": int(df["inside_lean_trust_ball"].sum()),
        "n_monotone_contraction_10steps": int(df["monotone_contraction_10steps"].sum()),
        "max_e0_clean": float(df[df["regime"] == "Clean"]["e0_pilot_to_fp"].max()),
        "min_trust_radius_clean": float(df[df["regime"] == "Clean"]["trust_ball_radius_sqrt_2gamma_1mL"].min()),
        "max_e0_flood90": float(df[df["regime"] == "Flood rho=0.90"]["e0_pilot_to_fp"].max()),
        "min_trust_radius_flood90": float(df[df["regime"] == "Flood rho=0.90"]["trust_ball_radius_sqrt_2gamma_1mL"].min()),
        "max_e5_across_16": float(df["e5_iter5_to_fp"].max()),
        "min_signal_over_resid_ratio": float(df["signal_over_resid_ratio"].min()),
    }
    (RES_DIR / "exp25d_sphere_trustball_summary.json").write_text(json.dumps(summary, indent=2))
    print(df[["benchmark", "regime", "rho_coupled", "e0_pilot_to_fp", "trust_ball_radius_sqrt_2gamma_1mL", "inside_lean_trust_ball", "e5_iter5_to_fp", "signal_over_resid_ratio"]].round(4).to_string(index=False))
    print("\nSummary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
