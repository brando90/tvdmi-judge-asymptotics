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
CURRENT_STATUS_FILES = (
    EXP25 / "README.md",
    EXP25 / "results.md",
    EXP25 / "RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md",
    EXP25 / "ROLLOUT_CHECKS_12-30-2026.md",
    EXP25 / "CKPT_wave4.md",
)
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
STALE_PATTERNS = (
    re.compile(r"remains unrun", re.I),
    re.compile(r"Study 25-C still unrun", re.I),
    re.compile(r"No 25-C outcome exists yet", re.I),
    re.compile(r"No policy has been trained or evaluated", re.I),
    re.compile(r"Evidence remains 0/21", re.I),
    re.compile(r"(?<!As of 12-30-2026: )0 of 21 evaluations and 0 of 4,200 outcomes", re.I),
)
DATE_RE = re.compile(r"\b\d{2}-\d{2}-\d{4}\b")
HISTORICAL_HEADING_RE = re.compile(
    r"earlier|historical|snapshot|cutoff|capacity", re.I
)
HISTORICAL_LINE_RE = re.compile(
    r"as of|at that cutoff|at this cutoff|snapshot|was unrun|had only|"
    r"existed at that cutoff|freeze-time",
    re.I,
)
REQUIRED_SNAPSHOT_MARKERS = (
    (EXP25 / "README.md", "12-30-2026 capacity snapshot"),
    (EXP25 / "results.md", "12-30-2026 capacity snapshot"),
    (EXP25 / "RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md", "12-30-2026 capacity snapshot"),
    (EXP25 / "ROLLOUT_CHECKS_12-30-2026.md", "12-30-2026 implementation snapshot"),
    (EXP25 / "CKPT_wave4.md", "Earlier status at the Wave 4 cutoff"),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    heading = ""
    body: list[str] = []
    for line in text.splitlines():
        if line.startswith("#"):
            if heading or body:
                sections.append((heading, "\n".join(body)))
            heading = line
            body = []
        else:
            body.append(line)
    sections.append((heading, "\n".join(body)))
    return sections


def line_is_historical(heading: str, section_text: str, line: str) -> bool:
    if DATE_RE.search(line) and HISTORICAL_LINE_RE.search(line):
        return True
    if DATE_RE.search(line) and line.lstrip().startswith("- "):
        return True
    if HISTORICAL_HEADING_RE.search(heading) and DATE_RE.search(heading + "\n" + section_text):
        return True
    return False


def find_stale_claims(path: Path, text: str | None = None) -> list[str]:
    content = path.read_text(encoding="utf-8") if text is None else text
    findings: list[str] = []
    for heading, section_text in split_sections(content):
        for line in section_text.splitlines():
            for pattern in STALE_PATTERNS:
                if pattern.search(line) and not line_is_historical(heading, section_text, line):
                    findings.append(f"{path}: {line.strip()}")
                    break
    return findings


def check_registered_verdict(payload: dict) -> list[str]:
    errors: list[str] = []
    if payload.get("n_total_test_generations") != 4200:
        errors.append("n_total_test_generations is not 4200")
    if payload.get("all_4_primary_hypotheses_confirmed") is not False:
        errors.append("all_4_primary_hypotheses_confirmed is not false")
    primary = payload.get("primary_hypotheses_m4_holm")
    if not isinstance(primary, dict):
        errors.append("primary_hypotheses_m4_holm missing")
        return errors
    confirmed = 0
    for key in PRIMARY_KEYS:
        row = primary.get(key)
        if not isinstance(row, dict):
            errors.append(f"missing primary comparison {key}")
            continue
        if row.get("confirmed") is True:
            confirmed += 1
        elif row.get("confirmed") is not False:
            errors.append(f"{key} confirmed flag is not boolean false")
    if confirmed != 0:
        errors.append(f"{confirmed}/4 primary comparisons confirmed")
    seeds = payload.get("seeds")
    table = payload.get("policy_table")
    if seeds != [42, 137, 2026]:
        errors.append("seeds are not [42, 137, 2026]")
    if not isinstance(table, list) or len(table) != 7:
        errors.append("policy_table does not contain 7 policies")
    elif isinstance(seeds, list) and len(table) * len(seeds) != 21:
        errors.append("policy-seed evaluations are not 21")
    return errors


def check_live_documents() -> list[str]:
    errors: list[str] = []
    for path in CURRENT_STATUS_FILES:
        if not path.is_file():
            errors.append(f"missing current-status file {path}")
            continue
        errors.extend(find_stale_claims(path))
    for path, marker in REQUIRED_SNAPSHOT_MARKERS:
        if path.is_file() and marker not in path.read_text(encoding="utf-8"):
            errors.append(f"{path} is missing dated snapshot marker: {marker}")
    if not VERDICT_JSON.is_file():
        errors.append(f"missing published verdict {VERDICT_JSON}")
        return errors
    digest = sha256_file(VERDICT_JSON)
    if digest != PUBLISHED_VERDICT_SHA256:
        errors.append("published hypothesis JSON hash does not match 54d09d7")
    payload = json.loads(VERDICT_JSON.read_text(encoding="utf-8"))
    errors.extend(check_registered_verdict(payload))
    ledger = (EXP25 / "results.md").read_text(encoding="utf-8")
    for needle in ("21/21", "4,200", "0/4"):
        if needle not in ledger:
            errors.append(f"ledger is missing registered count {needle}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture-md",
        type=Path,
        help="Optional Markdown fixture to scan instead of the live documents.",
    )
    parser.add_argument(
        "--fixture-json",
        type=Path,
        help="Optional verdict JSON fixture to check instead of the published summary.",
    )
    args = parser.parse_args(argv)
    errors: list[str] = []
    if args.fixture_md is not None:
        errors.extend(find_stale_claims(args.fixture_md))
    if args.fixture_json is not None:
        payload = json.loads(args.fixture_json.read_text(encoding="utf-8"))
        errors.extend(check_registered_verdict(payload))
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
