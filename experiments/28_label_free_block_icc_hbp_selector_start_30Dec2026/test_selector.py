"""Deterministic checks for the frozen Experiment 28 switch cuts."""
from __future__ import annotations

import sys
from pathlib import Path

EXP28 = Path(__file__).resolve().parent
if str(EXP28) not in sys.path:
    sys.path.insert(0, str(EXP28))

import run as exp28


def test_switch_requires_both_cuts():
    assert exp28.choose_switch(8, 0.80) == exp28.BLUE_NAME
    assert exp28.choose_switch(7, 0.99) == exp28.HBP_NAME
    assert exp28.choose_switch(12, 0.79) == exp28.HBP_NAME
    assert exp28.choose_switch(1, 0.0) == exp28.HBP_NAME


def test_cluster_stats_on_block_panel():
    rng = __import__("numpy").random.default_rng(0)
    n, k_h, n_clones = 200, 8, 24
    honest = rng.normal(size=(n, k_h))
    latent = rng.normal(size=n)
    clones = latent[:, None] + 0.2 * rng.normal(size=(n, n_clones))
    panel = __import__("numpy").hstack([honest, clones])
    k_max, rho_max = exp28.residual_cluster_stats(panel)
    assert k_max >= 8
    assert rho_max >= 0.80
    assert exp28.choose_switch(k_max, rho_max) == exp28.BLUE_NAME
