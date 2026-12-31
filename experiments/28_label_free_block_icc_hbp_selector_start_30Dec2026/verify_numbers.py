#!/usr/bin/env python3
"""Check Experiment 28 headline numbers against saved artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
RES = EXP / "results"
ROOT = EXP.parents[1]


def main() -> None:
    summary = json.loads((RES / "exp28_hypothesis_tests.json").read_text())
    df = pd.read_csv(RES / "exp28_selector_all.csv")
    old = pd.read_csv(
        ROOT / "experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results/exp25a_8bench_subthreshold_all.csv"
    )
    checks = []
    checks.append(("n_items", summary["n_total_items"] == 28133, str(summary["n_total_items"])))
    checks.append(("n_folds", summary["n_folds_total"] == 240, str(summary["n_folds_total"])))
    checks.append(("H28-1_not_confirmed", summary["H28"]["H28-1"]["confirmed"] is False, "H28-1"))
    checks.append(("H28-2_not_confirmed", summary["H28"]["H28-2"]["confirmed"] is False, "H28-2"))
    checks.append(("H28-3_not_confirmed", summary["H28"]["H28-3"]["confirmed"] is False, "H28-3"))
    checks.append(("H28-3_ci_lo", summary["H28"]["H28-3"]["bench_cluster_ci_lo"] < -0.005, f"{summary['H28']['H28-3']['bench_cluster_ci_lo']:.6f}"))
    h1 = summary["H28"]["H28-1"]
    checks.append(("H28-1_macros", abs(h1["macro_a"] - 0.6840205553797393) < 1e-12 and abs(h1["macro_b"] - 0.6483898069681606) < 1e-12, f"{h1['macro_a']:.4f} vs {h1['macro_b']:.4f}"))
    h2 = summary["H28"]["H28-2"]
    checks.append(("H28-2_macros", abs(h2["macro_a"] - 0.7152119344390282) < 1e-12 and abs(h2["macro_b"] - 0.7273085419701482) < 1e-12, f"{h2['macro_a']:.4f} vs {h2['macro_b']:.4f}"))
    for regime in ["Clean", "Nat. Skew", "Flood rho=0.75", "Flood rho=0.85", "Flood rho=0.9", "Flood rho=0.95"]:
        for method in ["CR-HBP-SRB (no guard, p=6)", "CR-Block-ICC BLUE"]:
            a = float(df[(df.regime == regime) & (df.method == method)].acc.mean())
            b = float(old[(old.regime == regime) & (old.method == method)].acc.mean())
            checks.append((f"replay:{regime}:{method}", abs(a - b) < 1e-12, f"{a:.6f} vs {b:.6f}"))
    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        print(("PASS" if ok else "FAIL"), name, detail)
    if failed:
        raise SystemExit(f"{len(failed)}/{len(checks)} checks failed")
    print(f"{len(checks)}/{len(checks)} PASS")


if __name__ == "__main__":
    main()
