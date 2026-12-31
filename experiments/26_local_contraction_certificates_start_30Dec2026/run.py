"""Recheck archived inputs offline by default. Use --raw DIR to reconstruct them."""
import argparse
import csv
import json
from pathlib import Path

from certify import choose_basis, verify_case
from panels import prepare
from rates import read_archive, predictions, summarize

RESULTS = Path(__file__).resolve().parent / "results"


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out, raw=None):
    out.mkdir(exist_ok=True, parents=True)
    rates = list(predictions())
    save_csv(out/"windows.csv", rates)
    if raw:
        prepare(raw, out/"inputs.json")
    data = json.loads(((out if raw else RESULTS)/"inputs.json").read_text())
    archive = {(r["benchmark"], r["regime"]): float(r["e0_pilot_to_fp"]) for r in read_archive()}
    boxes, reports = [], []
    for case in data["cases"]:
        key = case["name"], case["regime"]
        if raw:
            case["basis"] = choose_basis(case)
        rows = list(verify_case(case))
        boxes.extend(rows)
        best = next((r for r in rows if r["certified"]), None)
        diff = abs(case["e0"]-archive[key])
        rec = dict(panel=key[0], regime=key[1], K=len(case["G"]), e0_diff=diff,
                   matches=diff <= 1e-5, largest=best)
        print(rec, flush=True)
        reports.append(rec)
    if raw:
        (out/"inputs.json").write_text(json.dumps(data, allow_nan=False)+"\n")
    save_csv(out/"boxes.csv", boxes)
    summary = dict(rates=summarize(rates), panels=reports)
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    run(args.out, args.raw)
