#!/usr/bin/env python3
"""Fixture and live-document tests for Study 25-C status consistency."""
from __future__ import annotations

import json
from pathlib import Path

from check_study25c_status import (
    CURRENT_STATUS_FILES,
    VERDICT_JSON,
    check_live_documents,
    check_registered_verdict,
    find_stale_claims,
)

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"


def test_stale_current_status_fixture_is_rejected():
    findings = find_stale_claims(FIXTURES / "stale_current_status.md")
    assert findings, "stale present-tense unrun claims must be detected"
    assert any("remains unrun" in item or "exists yet" in item for item in findings)


def test_dated_historical_snapshot_fixture_is_accepted():
    findings = find_stale_claims(FIXTURES / "dated_historical_snapshot.md")
    assert findings == []


def test_matching_registered_verdict_fixture_is_accepted():
    payload = json.loads((FIXTURES / "registered_verdict_ok.json").read_text(encoding="utf-8"))
    assert check_registered_verdict(payload) == []


def test_mismatched_registered_verdict_fixture_is_rejected():
    payload = json.loads(
        (FIXTURES / "registered_verdict_mismatch.json").read_text(encoding="utf-8")
    )
    errors = check_registered_verdict(payload)
    assert errors, "a mismatched registered verdict must fail"


def test_live_current_status_documents_have_no_stale_unrun_claims():
    for path in CURRENT_STATUS_FILES:
        assert path.is_file(), f"missing {path}"
        assert find_stale_claims(path) == []


def test_published_registered_verdict_is_zero_of_four():
    payload = json.loads(VERDICT_JSON.read_text(encoding="utf-8"))
    assert check_registered_verdict(payload) == []
    assert payload["n_total_test_generations"] == 4200
    assert payload["all_4_primary_hypotheses_confirmed"] is False
    confirmed = [
        row["confirmed"] for row in payload["primary_hypotheses_m4_holm"].values()
    ]
    assert confirmed == [False, False, False, False]


def test_live_consistency_check_passes():
    assert check_live_documents() == []
