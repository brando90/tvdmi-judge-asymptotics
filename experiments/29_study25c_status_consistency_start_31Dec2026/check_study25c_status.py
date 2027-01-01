#!/usr/bin/env python3
"""Offline Study 25-C status consistency check.

Reads published Markdown and the summary JSON only. Does not open prompt-level
CSVs, recompute tests, or call a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP25 = (
    REPO_ROOT
    / "experiments"
    / "25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026"
)
CURRENT_STATUS_FILES = {
    EXP25 / "README.md": "12-30-2026 capacity snapshot",
    EXP25 / "results.md": "12-30-2026 capacity snapshot",
    EXP25 / "RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md":
        "12-30-2026 capacity snapshot",
    EXP25 / "ROLLOUT_CHECKS_12-30-2026.md": "12-30-2026 implementation snapshot",
    EXP25 / "CKPT_wave4.md": "Earlier status at the Wave 4 cutoff · 12-30-2026",
}
VERDICT_JSON = EXP25 / "results" / "study25c" / "exp25c_hypothesis_tests.json"
PUBLISHED_VERDICT_SHA256 = (
    "84e1509591e5717b4af46896775bc3392955f754ab3d2c4de4b1dcbe8e6a2628"
)
PRIMARY_KEYS = (
    "H25_C1_vs_Uniform",
    "H25_C2_vs_NaiveSVD",
    "H25_C3_vs_GuardOnlySVD",
    "H25_C4_vs_BaseQwen7B",
)
ZERO_COUNT = r"\b0\s*(?:/|of\b|out of\b)\s*(?:21|4,?200)(?!\d|,\d)"
UNRUN_OR_ZERO = re.compile(
    r"\bunrun\b|\bnot (?:yet )?(?:been )?run\b|\byet to (?:be )?run\b|"
    r"\bno (?:study )?25-C outcomes?\b|\b25-C (?:has|had) no outcomes?\b|"
    r"\bno polic(?:y has|y had|ies have|ies had) (?:yet )?been (?:trained|evaluated)\b|"
    + ZERO_COUNT,
    re.I,
)
PRESENT_UNRUN = re.compile(
    r"\b(?:is|remains) (?:still )?unrun\b|(?<!was )\bstill unrun\b|"
    r"\b(?:is|has) not (?:yet )?(?:been )?run\b|\b(?:is|has) yet to (?:be )?run\b|"
    r"\bno (?:study )?25-C outcomes? exists?\b|\b25-C has no outcomes?\b|"
    r"\bno polic(?:y has|ies have) (?:yet )?been (?:trained|evaluated)\b|"
    r"\b(?:remains?|still at) " + ZERO_COUNT,
    re.I,
)
DATE_RE = re.compile(r"\b\d{2}-\d{2}-\d{4}\b")
EARLIER_DATES = {"12-29-2026", "12-30-2026"}
HISTORICAL_RE = re.compile(r"\b(?:as of|earlier|historical|snapshot|cutoff|freeze-time)\b", re.I)
STATUS_PREFIX = "**Study 25-C status · 12-31-2026.**"
EXPECTED_STATUS = (
    f"{STATUS_PREFIX} Complete at `54d09d7`. "
    "21/21 policy evaluations and 4,200/4,200 held-out outcomes. "
    "0/4 primary comparisons were confirmed."
)


def find_stale_claims(path: Path, text: str | None = None) -> list[str]:
    content = path.read_text(encoding="utf-8") if text is None else text
    findings: list[str] = []
    historical_section = False
    for number, line in enumerate(content.splitlines(), start=1):
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
        plain = plain.replace("*", "").replace("`", "").strip()
        dates = set(DATE_RE.findall(plain))
        historical_line = bool(dates and dates <= EARLIER_DATES and HISTORICAL_RE.search(plain))
        if plain.startswith("#"):
            historical_section = historical_line
        if not UNRUN_OR_ZERO.search(plain):
            continue
        historical = historical_line or (historical_section and not dates)
        if not historical or PRESENT_UNRUN.search(plain):
            findings.append(f"{path}:{number}: {line.strip()}")
    return findings


def check_status_note(path: Path, text: str, snapshot_marker: str) -> list[str]:
    errors = find_stale_claims(path, text)
    status_lines = [
        line.strip().removeprefix("> ").removesuffix(" See [results.md](results.md).")
        for line in text.splitlines()
        if STATUS_PREFIX in line
    ]
    if status_lines != [EXPECTED_STATUS]:
        errors.append(f"{path}: expected one 12-31-2026 status with the registered verdict")
    if snapshot_marker not in text:
        errors.append(f"{path}: missing dated snapshot marker: {snapshot_marker}")
    return errors


def check_registered_verdict(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return ["registered verdict must be a JSON object"]
    errors: list[str] = []
    total = payload.get("n_total_test_generations")
    if type(total) is not int or total != 4200:
        errors.append("n_total_test_generations is not the integer 4200")
    if payload.get("all_4_primary_hypotheses_confirmed") is not False:
        errors.append("all_4_primary_hypotheses_confirmed is not false")
    primary = payload.get("primary_hypotheses_m4_holm")
    if not isinstance(primary, dict):
        errors.append("primary_hypotheses_m4_holm missing")
        return errors
    for key in sorted(primary.keys() - set(PRIMARY_KEYS)):
        errors.append(f"unexpected primary comparison {key}")
    for key in PRIMARY_KEYS:
        row = primary.get(key)
        if not isinstance(row, dict):
            errors.append(f"missing primary comparison {key}")
        elif row.get("confirmed") is not False:
            errors.append(f"{key} confirmed flag is not boolean false")
    seeds = payload.get("seeds")
    table = payload.get("policy_table")
    if seeds != [42, 137, 2026]:
        errors.append("seeds are not [42, 137, 2026]")
    if not isinstance(table, list) or len(table) != 7:
        errors.append("policy_table does not contain 7 policies")
    return errors


def check_live_documents() -> list[str]:
    errors: list[str] = []
    for path, marker in CURRENT_STATUS_FILES.items():
        try:
            errors.extend(check_status_note(path, path.read_text(encoding="utf-8"), marker))
        except (OSError, UnicodeError) as error:
            errors.append(f"{path}: cannot read current-status note ({error})")
    try:
        verdict = VERDICT_JSON.read_bytes()
        if hashlib.sha256(verdict).hexdigest() != PUBLISHED_VERDICT_SHA256:
            errors.append("published hypothesis JSON hash does not match 54d09d7")
        errors.extend(check_registered_verdict(json.loads(verdict)))
    except (OSError, UnicodeError, ValueError) as error:
        errors.append(f"{VERDICT_JSON}: cannot read published verdict ({error})")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture-md",
        type=Path,
        help="Optional Markdown fixture to scan for stale claims.",
    )
    parser.add_argument(
        "--fixture-json",
        type=Path,
        help="Optional verdict JSON fixture to check instead of the published summary.",
    )
    args = parser.parse_args(argv)
    errors: list[str] = []
    try:
        if args.fixture_md is not None:
            errors.extend(find_stale_claims(args.fixture_md))
        if args.fixture_json is not None:
            payload = json.loads(args.fixture_json.read_text(encoding="utf-8"))
            errors.extend(check_registered_verdict(payload))
    except (OSError, UnicodeError, ValueError) as error:
        errors.append(f"cannot read fixture ({error})")
    if args.fixture_md is None and args.fixture_json is None:
        errors.extend(check_live_documents())
    if errors:
        for item in errors:
            print(item)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
