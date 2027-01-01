#!/usr/bin/env python3
"""Offline regression tests using synthetic fixtures and the published summary."""
from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import check_study25c_status as checker

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SYNTHETIC_NOTE = Path("synthetic.md")
SNAPSHOT = "12-30-2026 capacity snapshot"
COMPLETE_NOTE = f"## {SNAPSHOT}\n\n{checker.EXPECTED_STATUS}\n"


class Study25cStatusTests(unittest.TestCase):
    def test_stale_current_status_fixture_is_rejected(self):
        findings = checker.find_stale_claims(FIXTURES / "stale_current_status.md")
        self.assertEqual(len(findings), 1)
        self.assertIn("remains unrun", findings[0])

    def test_dated_historical_snapshot_fixture_is_accepted(self):
        self.assertEqual(
            checker.find_stale_claims(FIXTURES / "dated_historical_snapshot.md"), []
        )

    def test_dated_historical_counts_are_accepted(self):
        note = (
            "## Earlier capacity snapshot · 12-30-2026\n"
            "| Outcomes | 0 of 4,200 |\n"
            "- As of 12-29-2026, no policy had been trained in Study 25-C.\n"
        )
        self.assertEqual(checker.find_stale_claims(SYNTHETIC_NOTE, note), [])

    def test_stale_claim_variants_are_rejected(self):
        for claim in (
            "**Status:** Study 25-C is unrun.",
            "# [Study 25-C](results.md) remains **unrun**",
            "Study 25-C has not been run.",
            "Study 25-C has no outcomes.",
            "No policies have been evaluated.",
            "| Current | 0 / 21 policy evaluations |",
            "Recorded outcomes: 0 out of 4200.",
        ):
            with self.subTest(claim=claim):
                self.assertEqual(len(checker.find_stale_claims(SYNTHETIC_NOTE, claim)), 1)

    def test_dates_do_not_hide_current_or_undated_claims(self):
        for claim in (
            "- 12-31-2026: Study 25-C remains unrun.",
            "## Historical snapshot · 12-31-2026\nStudy 25-C was unrun.",
            "## Earlier capacity snapshot · 12-30-2026\nStudy 25-C remains unrun.",
            "Since the 12-30-2026 snapshot, the 12-31-2026 status is 0/21 evaluations.",
            "## Capacity snapshot\nStudy 25-C was unrun.\nLater record: 12-30-2026.",
            "## Historical snapshot · 12-30-2026\n## Current status\n0/21 evaluations.",
        ):
            with self.subTest(claim=claim):
                self.assertEqual(len(checker.find_stale_claims(SYNTHETIC_NOTE, claim)), 1)

    def test_matching_registered_verdict_fixture_is_accepted(self):
        payload = json.loads((FIXTURES / "registered_verdict_ok.json").read_text())
        self.assertEqual(checker.check_registered_verdict(payload), [])

    def test_mismatched_registered_verdict_fixture_is_rejected(self):
        payload = json.loads((FIXTURES / "registered_verdict_mismatch.json").read_text())
        errors = checker.check_registered_verdict(payload)
        self.assertEqual(len(errors), 3)
        for field in ("n_total_test_generations", "all_4_primary_hypotheses_confirmed", "H25_C1"):
            with self.subTest(field=field):
                self.assertTrue(any(field in error for error in errors), errors)

    def test_unregistered_comparison_or_non_boolean_flag_is_rejected(self):
        payload = json.loads((FIXTURES / "registered_verdict_ok.json").read_text())
        primary = payload["primary_hypotheses_m4_holm"]
        primary["extra"] = {"confirmed": False}
        primary[checker.PRIMARY_KEYS[0]]["confirmed"] = 0
        del primary[checker.PRIMARY_KEYS[1]]
        self.assertEqual(len(checker.check_registered_verdict(payload)), 3)

    def test_note_requires_one_current_status(self):
        wrong_notes = (SNAPSHOT, COMPLETE_NOTE + checker.EXPECTED_STATUS)
        for note in wrong_notes:
            with self.subTest(note=note):
                errors = checker.check_status_note(SYNTHETIC_NOTE, note, SNAPSHOT)
                self.assertEqual(len(errors), 1)
                self.assertIn("expected one 12-31-2026 status", errors[0])

    def test_note_rejects_incorrect_registered_counts(self):
        for correct, wrong in (("21/21", "20/21"), ("4,200/4,200", "4,100/4,200"), ("0/4", "1/4")):
            with self.subTest(wrong=wrong):
                note = COMPLETE_NOTE.replace(correct, wrong)
                errors = checker.check_status_note(SYNTHETIC_NOTE, note, SNAPSHOT)
                self.assertEqual(len(errors), 1)
                self.assertIn("registered verdict", errors[0])

    def test_note_requires_the_dated_snapshot_marker(self):
        errors = checker.check_status_note(SYNTHETIC_NOTE, checker.EXPECTED_STATUS, SNAPSHOT)
        self.assertEqual(len(errors), 1)
        self.assertIn("missing dated snapshot marker", errors[0])

    def test_fixture_command_returns_failure_on_stale_claim(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            status = checker.main(["--fixture-md", str(FIXTURES / "stale_current_status.md")])
        self.assertEqual(status, 1)
        self.assertIn("remains unrun", output.getvalue())

    def test_missing_required_files_are_reported(self):
        with (
            patch.object(checker, "CURRENT_STATUS_FILES", {FIXTURES: SNAPSHOT}),
            patch.object(checker, "VERDICT_JSON", FIXTURES),
        ):
            errors = checker.check_live_documents()
        self.assertEqual(len(errors), 2)
        self.assertIn("cannot read current-status note", errors[0])
        self.assertIn("cannot read published verdict", errors[1])

    def test_published_notes_and_verdict_are_consistent(self):
        self.assertEqual(checker.check_live_documents(), [])


if __name__ == "__main__":
    unittest.main()
