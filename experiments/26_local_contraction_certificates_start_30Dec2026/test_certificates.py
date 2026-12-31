"""Regression tests and independent checks of the analytic Jacobian."""
import json
from pathlib import Path

import numpy as np
import pytest
from flint import arb_mat
from certify import column, evaluate, verify_case
from panels import step
from rates import predictions, summarize

CASES = json.loads((Path(__file__).parent/"results/inputs.json").read_text())["cases"]


@pytest.mark.parametrize("case", CASES)
def test_derivative_against_independent_centered_differences(case):
    G, pilot, c = (np.array(case[k]) for k in ("G", "pilot", "center"))
    out, J = evaluate(arb_mat(G.tolist()), column(pilot.tolist()), column(c.tolist()))
    f = lambda x: step(G, pilot, x)[0]
    np.testing.assert_allclose(f(c), np.array(out.tolist(), float).ravel(), atol=1e-12, rtol=0)
    eps = 1e-6
    fd = np.column_stack([(f(c+h)-f(c-h))/(2*eps) for h in eps*np.eye(len(c))])
    np.testing.assert_allclose(fd, np.array(J.tolist(), float), atol=2e-8, rtol=1e-7)


@pytest.mark.parametrize("case,j", zip(CASES, (24, 24, 20, 20)))
def test_every_radius(case, j):
    rows = list(verify_case(case))
    assert len(rows) == 9
    assert min(r["j"] for r in rows if r["certified"]) == j
    assert all(r["pilot_out"] and not r["pilot_in"] for r in rows)
    for r in rows:
        if r["certified"]:
            assert r["q_upper"] < 1
            assert r["defect_upper"] < (1-r["q_upper"])*r["radius"]


def test_archived_prediction():
    rows = list(predictions())
    assert len(rows) == 128
    assert {r["benchmark"] for r in rows if r["rule"] == "original" and
            r["proxy"] == "rho_coupled" and r["violation"]} == {
                "MT-Bench Real Human", "OpenAI Summarize"}
    assert summarize(rows)["original_rho_coupled"]["windows"] == 2
