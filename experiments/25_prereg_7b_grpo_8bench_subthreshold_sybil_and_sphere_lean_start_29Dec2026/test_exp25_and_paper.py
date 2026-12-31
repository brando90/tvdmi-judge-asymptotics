#!/usr/bin/env python3
"""Deterministic pytest suite verifying Exp 25 theorems, estimators, pre-registration, and paper gates."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP19_DIR = REPO_ROOT / "experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
EXP21_DIR = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026"
EXP24_DIR = REPO_ROOT / "experiments/24_icml2027_audit_dual_family_qa_mega_report_and_hardening_start_28Dec2026"
EXP25_DIR = Path(__file__).resolve().parent

for d in (EXP19_DIR, EXP21_DIR, EXP24_DIR, EXP25_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import run_exp19_suite as e19
import run_exp24_decisive_ablations as e24
import run_exp25_8bench_subthreshold_and_sybil as e25
# Avoid reusing Experiment 24's module of the same name in a joint pytest run.
from importlib.util import module_from_spec, spec_from_file_location
_spec = spec_from_file_location("exp25_verify_numbers", EXP25_DIR / "verify_numbers.py")
vn = module_from_spec(_spec)
_spec.loader.exec_module(vn)


def test_variational_linear_bridge_bound_and_scheffe_attainment():
    """Numerically verify SphereContractionAndSign Section A across 200 random finite PMF pairs."""
    rng = np.random.default_rng(2026)
    for _ in range(200):
        p = rng.dirichlet(np.ones(12))
        q = rng.dirichlet(np.ones(12))
        tv = 0.5 * float(np.sum(np.abs(p - q)))
        S = rng.uniform(-1.0, 1.0, size=(7, 12))
        w = rng.dirichlet(np.ones(7))
        contrasts = (S @ p) - (S @ q)
        assert np.all(0.5 * np.abs(contrasts) <= tv + 1e-12)
        assert float(np.sum(w * (contrasts ** 2))) <= 4.0 * (tv ** 2) + 1e-12
        S_star = np.where(p >= q, 1.0, -1.0)
        assert abs(0.5 * float((p - q) @ S_star) - tv) < 1e-12


def test_sphere_projected_damped_contraction_and_trust_ball():
    """Numerically verify SphereContractionAndSign Section B across 500 random unit-sphere pairs."""
    rng = np.random.default_rng(2027)
    N = 32
    gamma, L = 0.5, 0.55
    e_max = 0.92 * np.sqrt(2.0 * gamma * (1.0 - L))
    kappa_s = (1.0 - gamma * (1.0 - L)) / (1.0 - 0.5 * (e_max ** 2))
    assert 0.0 <= kappa_s < 1.0

    for _ in range(500):
        z_star = rng.standard_normal(N)
        z_star /= np.linalg.norm(z_star)
        # Construct unit vector z inside trust ball ||z - z_star||_2 <= e_max
        tangent = rng.standard_normal(N)
        tangent -= (tangent @ z_star) * z_star
        tangent /= np.linalg.norm(tangent)
        theta = rng.uniform(0.01, 2.0 * np.arcsin(e_max / 2.0))
        z = np.cos(theta) * z_star + np.sin(theta) * tangent
        e = float(np.linalg.norm(z - z_star))
        assert e <= e_max + 1e-12
        # Construct unit phi with ||phi - z_star||_2 <= L * e
        t2 = rng.standard_normal(N)
        t2 -= (t2 @ z_star) * z_star
        t2 /= np.linalg.norm(t2)
        th_phi = 2.0 * np.arcsin(min(0.5 * L * e, 0.99))
        phi = np.cos(th_phi) * z_star + np.sin(th_phi) * t2
        assert float(np.linalg.norm(phi - z_star)) <= L * e + 1e-12

        u = (1.0 - gamma) * z + gamma * phi
        z_next = u / np.linalg.norm(u)
        e_next = float(np.linalg.norm(z_next - z_star))
        assert e_next <= kappa_s * e + 1e-12
        assert e_next <= e_max + 1e-12


def test_spectral_sign_orientation_certified_and_c2_boundary():
    """Verify SphereContractionAndSign Section C sufficient condition vs C2 boundary."""
    # Certified regime: 4 honest + 8 moderately noisy inverted clones where signal > residual op norm
    a = np.array([0.75, 0.72, 0.70, 0.68] + [-0.35] * 8)
    m = np.array([1.0, 1.0, 1.0, 1.0] + [5.5] * 8)
    b = a / np.sqrt(m)
    d = 1.0 / np.sqrt(m)
    B = float(np.linalg.norm(b))
    D = float(np.linalg.norm(d))
    eps_dk = 0.20
    assert eps_dk * B * D < float(b @ d)
    # Perturbed singular vector within eps_dk
    pert = np.array([0.1, -0.1, 0.05, -0.05] + [0.02] * 8)
    pert -= (pert @ (b / B)) * (b / B)
    pert = pert / np.linalg.norm(pert) * (0.8 * eps_dk)
    u = np.sqrt(1.0 - np.linalg.norm(pert) ** 2) * (b / B) + pert
    if float(u @ d) < 0:
        u = -u
    assert float(b @ u) >= (1.0 - eps_dk) * B - 1e-12

    # C2 boundary rational check
    c2 = e24.verify_c2_counterexample()
    assert c2["counterexample_confirmed"] is True


def test_subthreshold_clone_flood_guard_vs_noguard_and_block_icc():
    """Verify guard-free HBP-SRB and Block-ICC BLUE resist rho=0.88 sub-threshold flood where Guard-Only SVD flips."""
    rng = np.random.default_rng(99)
    n = 800
    z = rng.standard_normal(n)
    honest = [0.70 * z + 0.71 * rng.standard_normal(n) for _ in range(6)]
    adv_base = -0.75 * z + 0.66 * rng.standard_normal(n)
    adv_base = (adv_base - adv_base.mean()) / adv_base.std()
    sd_noise = np.sqrt((1.0 - 0.88) / 0.88)
    clones = [adv_base + sd_noise * rng.standard_normal(n) for _ in range(18)]
    S = np.column_stack(honest + clones)

    r_guard = float(np.corrcoef(S @ e24.fit_guard_only_svd(S, thr=0.985), z)[0, 1])
    r_hbp_ng = float(np.corrcoef(S @ e24.fit_hbp_no_guard(S, p=6), z)[0, 1])
    r_bicc = float(np.corrcoef(S @ e25.fit_block_icc_blue(S), z)[0, 1])
    assert r_guard < -0.4, f"Guard-Only SVD should flip on rho=0.88 < 0.985, got {r_guard:.4f}"
    assert r_hbp_ng > 0.75, f"Guard-free HBP-SRB should recover z on rho=0.88, got {r_hbp_ng:.4f}"
    assert r_bicc > 0.75, f"Block-ICC BLUE should recover z on rho=0.88, got {r_bicc:.4f}"


def test_all_deterministic_gates():
    """Run full verify_numbers suite (153 Lean theorems, pre-reg, CSV/JSONs, and PDFs)."""
    assert vn.main() == 0
