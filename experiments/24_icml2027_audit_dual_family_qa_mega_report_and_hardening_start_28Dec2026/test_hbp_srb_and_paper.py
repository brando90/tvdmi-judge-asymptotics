#!/usr/bin/env python3
"""Deterministic pytest suite verifying HBP-SRB, BLUE dominance, clone immunity, and paper invariants."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP19_DIR = REPO_ROOT / "experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
EXP21_DIR = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026"
EXP24_DIR = Path(__file__).resolve().parent

for d in (EXP19_DIR, EXP21_DIR, EXP24_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import run_exp19_suite as e19
import run_exp21_suite as e21
import verify_numbers as vn


def test_blue_exact_dominance_over_em_and_hard_bal():
    """Verify Theorem T6: exact hierarchical BLUE strictly beats Factor-EM and 1/K_f balancing."""
    # F=2 families: family 1 has K1=20, rho1=0.8; family 2 has K2=1, rho2=0.0; equal a_f=1, psi_f=1
    K1, rho1, K2, rho2 = 20, 0.8, 1, 0.0
    m1 = 1.0 + (K1 - 1) * rho1
    m2 = 1.0 + (K2 - 1) * rho2
    # Exact BLUE variance
    var_blue = 1.0 / (K1 / m1 + K2 / m2)
    # Factor-EM (assumes rho=0 -> w_j = 1 / (K1 + K2))
    w_em1 = 1.0 / (K1 + K2)
    var_em = (K1 * w_em1) ** 2 * (m1 / K1) + (K2 * w_em1) ** 2 * (m2 / K2)
    # Hard 1/K_f balancing (family weights 1/2 each)
    var_bal = 0.25 * (m1 / K1) + 0.25 * (m2 / K2)
    assert var_blue < var_em, f"Expected BLUE {var_blue} < EM {var_em}"
    assert var_blue < var_bal, f"Expected BLUE {var_blue} < Bal {var_bal}"


def test_hbp_srb_adversarial_clone_flood_immunity():
    """Verify HBP-SRB recovers true latent z under an 80% inverted clone flood where SVD/Uniform flip."""
    rng = np.random.default_rng(123)
    n = 600
    z = rng.standard_normal(n)
    # 5 independent honest families + 20 noisy inverted clones of a single adversary
    honest = [0.75 * z + 0.65 * rng.standard_normal(n) for _ in range(5)]
    adv_base = -0.8 * z + 0.4 * rng.standard_normal(n)
    clones = [adv_base + 0.08 * rng.standard_normal(n) for _ in range(20)]
    S = np.column_stack(honest + clones)

    w_hbp = e21.fit_hbp_srb_power(S)
    w_svd = e19.fit_naive_svd(S)
    w_unif = np.ones(S.shape[1]) / S.shape[1]

    r_hbp = float(np.corrcoef(S @ w_hbp, z)[0, 1])
    r_svd = float(np.corrcoef(S @ w_svd, z)[0, 1])
    r_unif = float(np.corrcoef(S @ w_unif, z)[0, 1])

    assert r_hbp > 0.85, f"HBP-SRB should recover z strongly under flood, got r={r_hbp:.4f}"
    assert r_svd < -0.5, f"Naive SVD should be hijacked under 80% flood, got r={r_svd:.4f}"
    assert r_unif < -0.5, f"Uniform should be hijacked under 80% flood, got r={r_unif:.4f}"


def test_hbp_srb_scale_invariance():
    """Verify HBP-SRB predictions are invariant to positive per-judge rescaling."""
    rng = np.random.default_rng(7)
    n, K = 300, 12
    z = rng.standard_normal(n)
    S = np.column_stack([0.6 * z + 0.8 * rng.standard_normal(n) for _ in range(K)])
    scales = rng.uniform(0.1, 50.0, size=K)
    S_scaled = S * scales[None, :]
    y1 = S @ e21.fit_hbp_srb_power(S)
    y2 = S_scaled @ e21.fit_hbp_srb_power(S_scaled)
    corr = float(np.corrcoef(y1, y2)[0, 1])
    assert corr > 0.999999, f"Expected scale invariance, got corr={corr}"


def test_verify_numbers_lean_and_csvs():
    """Verify Lean 4 theorem counts/cleanliness and all Exp 21-23 CSV invariants."""
    checks: list[tuple[str, bool, str]] = []
    vn.check_lean(checks)
    vn.check_exp21_23_csvs(checks)
    failed = [(n, m) for n, ok, m in checks if not ok]
    assert not failed, f"Failed Lean/CSV checks: {failed}"
