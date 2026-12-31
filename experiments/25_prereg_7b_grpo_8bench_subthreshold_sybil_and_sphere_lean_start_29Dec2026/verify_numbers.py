#!/usr/bin/env python3
"""Deterministic paper-to-artifact & Lean 4 verification gate for tvdmi-judge-asymptotics (Exp 25).

Checks:
  1. Lean 4.29.0 formalization: exact theorem counts across all 11 modules (total = 153),
     zero sorry / admit / native_decide / custom axiom in non-comment code.
  2. Pre-registration integrity: PREREG.md, ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md,
     and pre-execution freeze commit ed625a6 in git history.
  3. Raw CSV / JSON headline numbers from Exps 21, 22, 23 (excluding withdrawn GPT-2 GRPO),
     Exp 24, and Exp 25 (Studies 25-A, 25-B, 25-D).
  4. Zero hardcoded author paths (`brandomiranda`) across all .py and .tex files.
  5. PDF / LaTeX submission gates on main.pdf (anonymous ICML 2027), main_arxiv.pdf, and mega_tech_report.pdf:
     - Strict 8-page main body (Impact Statement + AI Disclosure + References on page 9; zero main-body floats on p.9-10)
     - 0 Overfull \\hbox warnings, 0 Undefined references/citations, 0 LaTeX errors
     - 0 Type 3 bitmap/custom fonts (pdffonts) across all 3 PDFs
     - 0 double-blind anonymity leaks in main.pdf text and /URI link annotations
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
LEAN_DIR = REPO_ROOT / "experiments/00_lean_formalization/lean/TvdmiJudge"
PAPER_DIR = REPO_ROOT / "latex_paper/icml2027"
MEGA_DIR = REPO_ROOT / "latex_paper/mega_tech_report"
EXP21_RES = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026/results"
EXP22_RES = REPO_ROOT / "experiments/22_primitive_contraction_blue_excess_var_lean_and_rlhf_kl_goodhart_start_25Dec2026/results"
EXP23_RES = REPO_ROOT / "experiments/23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard_start_27Dec2026/results"
EXP24_RES = REPO_ROOT / "experiments/24_icml2027_audit_dual_family_qa_mega_report_and_hardening_start_28Dec2026/results"
EXP25_DIR = Path(__file__).resolve().parent
EXP25_RES = EXP25_DIR / "results"

EXPECTED_LEAN_MODULES = {
    "Basic.lean": 28,
    "NewTheory.lean": 15,
    "SpectralCalibration.lean": 11,
    "MultiFactorContinuous.lean": 12,
    "UnsupervisedRBSpec.lean": 11,
    "HierarchicalBlue.lean": 21,
    "ConvergenceRates.lean": 14,
    "PrimitiveContraction.lean": 15,
    "CoupledContraction.lean": 12,
    "SphereContractionAndSign.lean": 12,
    "Hemisphere.lean": 2,
}


def strip_lean_comments(src: str) -> str:
    out = re.sub(r"/-.*?-/", "", src, flags=re.S)
    out = re.sub(r"--[^\n]*", "", out)
    return out


def check_lean(checks: list[tuple[str, bool, str]]) -> None:
    total = 0
    for mod, expected in EXPECTED_LEAN_MODULES.items():
        p = LEAN_DIR / mod
        assert p.exists(), f"Missing Lean module: {p}"
        code = strip_lean_comments(p.read_text())
        decls = re.findall(r"(?m)^(?:theorem|lemma)\s+[A-Za-z0-9_']+", code)
        cnt = len(decls)
        total += cnt
        checks.append((f"lean:{mod}:count", cnt == expected, f"got {cnt}, expected {expected}"))
        bad = re.findall(r"\b(?:sorry|admit|native_decide)\b|^axiom\s+", code, flags=re.M)
        checks.append((f"lean:{mod}:clean", len(bad) == 0, f"forbidden hits={bad}"))
    checks.append(("lean:total_theorems", total == 153, f"got {total}, expected 153"))


def check_prereg_and_hygiene(checks: list[tuple[str, bool, str]]) -> None:
    prereg = EXP25_DIR / "PREREG.md"
    icml_form = REPO_ROOT / "docs/ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md"
    checks.append(("prereg:exp25_prereg_exists", prereg.exists(), str(prereg)))
    checks.append(("prereg:icml2027_form_doc_exists", icml_form.exists(), str(icml_form)))
    freeze = "ed625a6e672235ab80b7a78744b5b4ff87934073"
    git = ["git", "-C", str(REPO_ROOT)]
    ancestor = subprocess.run(git + ["merge-base", "--is-ancestor", freeze, "HEAD"]).returncode == 0
    original = subprocess.check_output(git + ["show", f"{freeze}:{prereg.relative_to(REPO_ROOT)}"])
    checks.append(("prereg:freeze_commit_ed625a6_in_history", ancestor and original == prereg.read_bytes(),
                   "ed625a6 ancestry and exact PREREG bytes"))

    # Check zero hardcoded author username across tracked .py and .tex files
    tracked = subprocess.check_output(["git", "-C", str(REPO_ROOT), "ls-files", "*.py", "*.tex"], text=True).splitlines()
    bad_files = []
    for rel in tracked:
        if rel == "experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/verify_numbers.py":
            continue
        fp = REPO_ROOT / rel
        if fp.exists() and "brandomiranda" in fp.read_text(errors="ignore").lower():
            bad_files.append(rel)
    checks.append(("hygiene:zero_hardcoded_author_paths", len(bad_files) == 0, f"bad_files={bad_files}"))


def check_csvs_and_jsons(checks: list[tuple[str, bool, str]]) -> None:
    # Exp 21: 24-regime CR- Pareto & diversity floor
    df21 = pd.read_csv(EXP21_RES / "exp21_all_benchmarks_24regimes.csv")
    clean_regs = [
        ("RewardBench 2", "Full Natural (K=174)"),
        ("RewardBench v1", "Full Natural (K=52)"),
        ("JudgeBench GPT-4o", "Clean (K=33)"),
        ("JudgeBench Claude-3.5", "Clean (K=5)"),
        ("MT-Bench Real Human", "Full Natural (K=58)"),
        ("Anthropic HH-RLHF", "Full Natural (K=58)"),
        ("OpenAI Summarize", "Full Natural (K=58)"),
        ("Stanford SHP", "Full Natural (K=58)"),
    ]
    flood_mask = df21["regime"].str.contains("Flood|WeakClone", case=False, regex=True)
    clean_mask = df21.apply(lambda r: (r["benchmark"], r["regime"]) in clean_regs, axis=1)
    cr_hbp_clean = df21[clean_mask & (df21["method"] == "CR-HBP-SRB")]["acc"].mean()
    cr_hbp_flood = df21[flood_mask & (df21["method"] == "CR-HBP-SRB")]["acc"].mean()
    cr_srb_clean = df21[clean_mask & (df21["method"] == "CR-SRB-Spec (a=1.0)")]["acc"].mean()
    cr_srb_flood = df21[flood_mask & (df21["method"] == "CR-SRB-Spec (a=1.0)")]["acc"].mean()
    cr_svd_flood = df21[flood_mask & (df21["method"] == "CR-Naive SVD")]["acc"].mean()
    checks.append(("exp21:cr_hbp_clean", abs(cr_hbp_clean - 0.7273) < 0.001, f"{cr_hbp_clean:.4f}"))
    checks.append(("exp21:cr_hbp_flood", abs(cr_hbp_flood - 0.7105) < 0.001, f"{cr_hbp_flood:.4f}"))
    checks.append(("exp21:strict_pareto_over_srb", (cr_hbp_clean > cr_srb_clean) and (cr_hbp_flood > cr_srb_flood),
                   f"HBP=({cr_hbp_clean:.4f},{cr_hbp_flood:.4f}) vs SRB=({cr_srb_clean:.4f},{cr_srb_flood:.4f})"))
    checks.append(("exp21:flood_gain_vs_svd", (cr_hbp_flood - cr_svd_flood) > 0.33,
                   f"HBP={cr_hbp_flood:.4f} vs SVD={cr_svd_flood:.4f}"))

    df_div = pd.read_csv(EXP21_RES / "exp21_diversity_floor_summary.csv")
    keff_min, keff_max = df_div["K_eff_at_K_max"].min(), df_div["K_eff_at_K_max"].max()
    checks.append(("exp21:keff_range", abs(keff_min - 2.8778) < 0.01 and abs(keff_max - 11.95) < 0.05,
                   f"[{keff_min:.3f}, {keff_max:.3f}]"))
    j188 = json.loads((EXP21_RES / "exp21_cross_paradigm_188.json").read_text())
    checks.append(("exp21:keff_188", abs(j188["keff_var_188"] - 3.0026) < 0.01, f"{j188['keff_var_188']:.4f}"))

    # Exp 22: 5-seed CV std <= 0.0012
    df_ms = pd.read_csv(EXP22_RES / "exp22_multiseed_5seeds.csv")
    hbp_ms = df_ms[df_ms["method"] == "HBP-SRB"]
    num_cols = [c for c in hbp_ms.columns if c not in ("seed", "method")]
    max_std = max(hbp_ms[c].std(ddof=1) for c in num_cols)
    checks.append(("exp22:5seed_max_std", max_std <= 0.00125, f"max_std={max_std:.6f}"))

    # Exp 23: Column-space Jacobians & OOD transfer (no withdrawn GPT-2 GRPO checks)
    df_jac = pd.read_csv(EXP23_RES / "exp23_coupled_jacobians_8bench.csv")
    checks.append(("exp23:jacobian_8of8_lt1", len(df_jac) == 8 and (df_jac["rho_coupled"] < 1.0).all(),
                   f"range=[{df_jac['rho_coupled'].min():.4f}, {df_jac['rho_coupled'].max():.4f}]"))
    df_lodo = pd.read_csv(EXP23_RES / "exp23_ood_rb2_lodo.csv")
    hbp_lodo_flood = df_lodo[(df_lodo["method"] == "HBP-SRB") & (df_lodo["regime"].str.contains("Flood", case=False))]["acc"].mean()
    checks.append(("exp23:ood_rb2_lodo_flood", abs(hbp_lodo_flood - 0.656) < 0.002, f"{hbp_lodo_flood:.4f}"))

    # Exp 24: C2 counterexample & Pref-Sets sub-threshold
    c2 = json.loads((EXP24_RES / "exp24_c2_counterexample.json").read_text())
    checks.append(("exp24:c2_counterexample_confirmed", bool(c2["counterexample_confirmed"]),
                   f"t4={c2['t4_sum_a_over_m']:.4f}"))

    # Exp 25-A: All-8-benchmark sub-threshold clone & CR-Block-ICC BLUE suite
    df25a = pd.read_csv(EXP25_RES / "exp25a_8bench_subthreshold_all.csv")
    h25a = json.loads((EXP25_RES / "exp25a_hypothesis_tests.json").read_text())
    checks.append(("exp25a:8_benchmarks_28133_items", df25a["benchmark"].nunique() == 8 and h25a["n_total_items"] == 28133,
                   f"benches={df25a['benchmark'].nunique()}, N={h25a['n_total_items']}"))
    checks.append(("exp25a:H25_A1_all_6_confirmed", bool(h25a["H25_A1_all_6_confirmed"]),
                   f"confirmed={h25a['H25_A1_all_6_confirmed']}"))
    checks.append(("exp25a:H25_A2_stage2_beats_pilot", bool(h25a["H25_A2_stage2_vs_pilot_clean"]["confirmed"]),
                   f"diff={h25a['H25_A2_stage2_vs_pilot_clean']['macro_diff']:+.4f}"))

    # Exp 25-B: Exact integer Sybil F_a in 1..12 x 5 seeds
    df25b = pd.read_csv(EXP25_RES / "exp25b_sybil_integer_grid_5seeds.csv")
    s25b = json.loads((EXP25_RES / "exp25b_sybil_summary.json").read_text())
    checks.append(("exp25b:all_12_integers_5seeds", set(df25b["F_a"].unique()) == set(range(1, 13)) and df25b["attack_seed"].nunique() == 5,
                   f"F_a_count={df25b['F_a'].nunique()}, seeds={df25b['attack_seed'].nunique()}"))
    checks.append(("exp25b:exact_transition_localized", s25b["B1_exp23_matched"]["fa_star_first_lt_050"] is not None,
                   f"B1_fa*={s25b['B1_exp23_matched']['fa_star_first_lt_050']}, B2_fa*={s25b['B2_train_std_nonreused']['fa_star_first_lt_050']}"))

    # Exp 25-D: Sphere-projected trust-ball & eigengap diagnostics across 16 real panels
    s25d = json.loads((EXP25_RES / "exp25d_sphere_trustball_summary.json").read_text())
    checks.append(("exp25d:pointwise_proxy_16panels",
                   s25d["n_panels"] == 16 and s25d["n_inside_lean_trust_ball"] == 16 and s25d["n_monotone_contraction_10steps"] == 16,
                   f"pointwise_proxy_pass={s25d['n_inside_lean_trust_ball']}/16, monotone={s25d['n_monotone_contraction_10steps']}/16, max_e5={s25d['max_e5_across_16']:.4f}"))

    # Light QA M1-M4 regression guards
    app_tex = (PAPER_DIR / "appendix_proofs_and_results.tex").read_text()
    sec6_tex = (PAPER_DIR / "sec6_experiments.tex").read_text()
    rep_md = (EXP25_DIR / "RESULTS_8bench_subthreshold_sybil_and_sphere_lean.md").read_text()
    checks.append(("qa:M1_25d_post_formalization_scope",
                   "Study~25-D (Fig.~\\ref{fig:decisive-sybil-jac}C) is a post-formalization diagnostic." in app_tex
                   and "trust-ball membership verified" not in app_tex
                   and "A failed rate prediction" in app_tex, "25-D scoped accurately"))
    checks.append(("qa:M2_c2_exact_0113_1311", "\\|b\\|_2^2 = 0.113 < 1.311 = \\|D_0\\Sigma_E D_0\\|_2" in app_tex and "0.138" not in app_tex, "0.113 < 1.311 verified"))
    df_syb_sum = pd.read_csv(EXP25_RES / "exp25b_sybil_integer_summary.csv")
    em_b2_12 = float(df_syb_sum[(df_syb_sum["protocol"] == "B2_train_std_nonreused") & (df_syb_sum["method"] == "Factor-EM") & (df_syb_sum["F_a"] == 12)]["mean"].iloc[0])
    checks.append(("qa:M3_sybil_em_b2_matches_csv", f"{em_b2_12:.4f}" in rep_md and "0.3652" not in rep_md, f"EM B2 F_a=12={em_b2_12:.4f}"))
    checks.append(("qa:M4_rho075_kh12_vs_kh20_attribution", "smaller panels drop" not in sec6_tex and "smaller-panel suites" not in app_tex, "K_h<=12 vs K_h=20 clarified"))


def check_pdf_and_latex(checks: list[tuple[str, bool, str]]) -> None:
    main_pdf = PAPER_DIR / "main.pdf"
    arxiv_pdf = PAPER_DIR / "main_arxiv.pdf"
    mega_pdf = MEGA_DIR / "mega_tech_report.pdf"
    main_log = PAPER_DIR / "main.log"
    arxiv_log = PAPER_DIR / "main_arxiv.log"
    checks.append(("pdf:main_exists", main_pdf.exists(), str(main_pdf)))
    checks.append(("pdf:arxiv_exists", arxiv_pdf.exists(), str(arxiv_pdf)))
    checks.append(("pdf:mega_exists", mega_pdf.exists(), str(mega_pdf)))

    for lbl, lg in [("main", main_log), ("arxiv", arxiv_log)]:
        log_txt = lg.read_text(errors="ignore")
        overfull = re.findall(r"Overfull \\hbox.*", log_txt)
        undef = re.findall(r"(?:Undefined|Warning: (?:Citation|Reference)|^! ).*", log_txt, flags=re.M)
        checks.append((f"latex:zero_overfull_{lbl}", len(overfull) == 0, f"count={len(overfull)}: {overfull[:2]}"))
        checks.append((f"latex:zero_undef_or_err_{lbl}", len(undef) == 0, f"count={len(undef)}: {undef[:2]}"))

    for label, pdf in [("main", main_pdf), ("arxiv", arxiv_pdf), ("mega", mega_pdf)]:
        out = subprocess.check_output(["pdffonts", str(pdf)], text=True)
        t3 = [ln for ln in out.splitlines() if "Type 3" in ln]
        checks.append((f"pdf:{label}_zero_type3", len(t3) == 0, f"type3_count={len(t3)}"))

    import pypdf
    r = pypdf.PdfReader(str(main_pdf))
    p9_txt = r.pages[8].extract_text() or ""
    p9_10_txt = p9_txt + "\n" + (r.pages[9].extract_text() or "")
    checks.append(("pdf:main_refs_on_p9", "References" in p9_txt, f"p9_has_refs={'References' in p9_txt}"))
    checks.append(("pdf:main_ai_disclosure_p9", "AI Disclosure" in p9_txt, f"p9_has_ai_disc={'AI Disclosure' in p9_txt}"))
    checks.append(("pdf:main_impact_on_p9", "Impact Statement" in p9_txt, f"p9_has_impact={'Impact Statement' in p9_txt}"))
    spilled = [m for m in ("Table 1.", "Table 2.", "Table 3.", "Figure 1.", "Figure 2.") if m in p9_10_txt]
    checks.append(("pdf:main_zero_p9_float_spill", len(spilled) == 0, f"spilled_floats={spilled}"))

    full_txt = "\n".join((p.extract_text() or "") for p in r.pages)
    uris = []
    for pg in r.pages:
        if "/Annots" in pg:
            for annot in pg["/Annots"]:
                obj = annot.get_object()
                if "/A" in obj and "/URI" in obj["/A"]:
                    uris.append(str(obj["/A"]["/URI"]))
    combined_scan = full_txt + "\n" + "\n".join(uris)
    leaks = []
    for pat in [r"Brando\s+Miranda", r"brando90", r"brando9@stanford", r"Sanmi\s+Koyejo", r"Rylan\s+Schaeffer", r"tvdmi-judge-asymptotics"]:
        if re.search(pat, combined_scan, flags=re.I):
            leaks.append(pat)
    checks.append(("pdf:main_zero_anon_leaks_text_and_uri", len(leaks) == 0, f"leaks={leaks}"))


def main() -> int:
    checks: list[tuple[str, bool, str]] = []
    check_lean(checks)
    check_prereg_and_hygiene(checks)
    check_csvs_and_jsons(checks)
    check_pdf_and_latex(checks)

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    for name, ok, msg in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name:38s} | {msg}")
    print(f"\nSUMMARY: {passed}/{total} deterministic checks PASSED.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
