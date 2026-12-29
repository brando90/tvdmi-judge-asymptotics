#!/usr/bin/env python3
"""Generate hardened Figure 5 (fig5_live_grpo_coupled_sybil.pdf -> fig5_subthreshold_sybil_jacobian.pdf)
with pdf.fonttype=42 (ZERO Type 3 fonts):
  (A) Exp 24 Decisive Sub-Threshold Clone Correlation Sweep (Pref-Sets 4 benchmarks, 22,775 pairs):
      CR-HBP-SRB (with and without 0.985 guard) vs CR-Guard-Only SVD vs CR-Dedup(0.985)+EM vs CR-Pilot vs CR-Naive SVD
  (B) Multi-Cluster Sybil Splitting (RB2, F_h=11, tested grid F_a in {1,2,3,4,6,8,12}, transition in (8,12])
  (C) Column-Space Empirical Coupled (z -> z') Jacobians on 8/8 real benchmarks (rho < 1, ||J||_2 < 1)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP23_RES = REPO_ROOT / "experiments/23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard_start_27Dec2026/results"
EXP24_DIR = Path(__file__).resolve().parent
EXP24_RES = EXP24_DIR / "results"
FIG_DIRS = [EXP24_DIR / "figures", REPO_ROOT / "latex_paper/icml2027/figures"]
for d in FIG_DIRS:
    d.mkdir(parents=True, exist_ok=True)


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    df_rho = pd.read_csv(EXP24_RES / "exp24_subthreshold_rho_sweep.csv")
    df_abl = pd.read_csv(EXP24_RES / "exp24_decisive_ablations_prefsets.csv")
    sybil = pd.read_csv(EXP23_RES / "exp23_sybil_breakdown.csv")
    jac = pd.read_csv(EXP23_RES / "exp23_coupled_jacobians_8bench.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.35), dpi=300)
    plt.subplots_adjust(wspace=0.28, left=0.055, right=0.985, top=0.88, bottom=0.14)

    # Panel (A): Exp 24 Sub-Threshold Clone Correlation Sweep (Pref-Sets 4 benchmarks, 22,775 pairs)
    ax = axes[0]
    piv = df_rho.pivot_table(index="rho_clone", columns="method", values="acc", aggfunc="mean").sort_index()
    rhos = piv.index.to_numpy(dtype=float)
    styles_a = [
        ("CR-HBP-SRB (no guard, p=6)", "#1b9e77", "-",  "o", 2.6, 5.5, "CR-HBP-SRB (no guard)"),
        ("CR-HBP-SRB (default, p=6+guard)", "#2b8cbe", "--", "^", 1.8, 4.5, "CR-HBP-SRB (default)"),
        ("CR-Pilot Only (p=6)", "#7570b3", ":",  "s", 1.7, 4.2, "CR-Pilot Only (p=6)"),
        ("CR-Dedup(0.985)+EM", "#d95f02", "-.", "D", 1.9, 4.6, "CR-Dedup(0.985)+EM"),
        ("CR-Guard-Only SVD", "#e41a1c", "-",  "x", 2.0, 5.2, "CR-Guard-Only SVD"),
        ("CR-Naive SVD", "#7f7f7f", ":",  "v", 1.5, 4.0, "CR-Naive SVD"),
    ]
    ax.axvline(0.985, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.text(0.981, 0.445, "0.985 guard\nthreshold", fontsize=7.0, color="#444444", ha="right", va="bottom")
    for col_name, color, ls, mk, lw, ms, lbl in styles_a:
        if col_name in piv.columns:
            ax.plot(rhos, piv[col_name].to_numpy(), color=color, linestyle=ls, marker=mk,
                    linewidth=lw, markersize=ms, label=lbl, zorder=5 if "no guard" in col_name else 3)
    ax.set_title("(A) Sub-Threshold Clone Attack (4 Pref-Sets)")
    ax.set_xlabel(r"Within-Clone Pairwise Correlation $\rho_{\mathrm{clone}}$")
    ax.set_ylabel("Macro 5-Fold CV Accuracy (CR-)")
    ax.set_xlim(0.585, 1.01)
    ax.set_ylim(0.35, 0.75)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.9)

    # Panel (B): Multi-Cluster Sybil Splitting (RB2, F_h=11; tested F_a in {1,2,3,4,6,8,12})
    ax = axes[1]
    sub_syb = sybil[sybil["sweep"] == "multi_cluster_sybil"].copy()
    styles_b = [
        ("HBP-SRB", "#1b9e77", "-", "o", 2.5, 5.5),
        ("SRB-Spec (a=1.0)", "#2b8cbe", "--", "^", 1.8, 4.8),
        ("HC-Bal", "#7570b3", "-.", "s", 1.7, 4.3),
        ("Factor-EM", "#e41a1c", "-", "x", 1.9, 5.0),
        ("Uniform Z-Mean", "#7f7f7f", ":", "d", 1.7, 4.2),
    ]
    ax.axvspan(8.0, 12.0, color="#ffe0e0", alpha=0.35, zorder=0)
    ax.axvline(11.0, color="#b2182b", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.text(10.8, 0.20, "T4 scale ref.\n$F_h=11$\n(flip in (8,12])", color="#b2182b",
            fontsize=7.2, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#e0b0b0", alpha=0.92))
    for m, col, ls, mk, lw, ms in styles_b:
        sm = sub_syb[sub_syb["method"] == m].sort_values("F_a")
        lbl = m.replace("SRB-Spec (a=1.0)", "SRB-Spec").replace("Uniform Z-Mean", "Uniform")
        ax.plot(sm["F_a"], sm["acc"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, label=lbl)
    ax.set_title("(B) Multi-Cluster Sybil Splitting (RB2, $F_h=11$)")
    ax.set_xlabel(r"Tested Adversarial Clusters $F_a \in \{1,2,3,4,6,8,12\}$")
    ax.set_ylabel("5-Fold CV Accuracy (Raw)")
    ax.set_xticks([1, 2, 3, 4, 6, 8, 12])
    ax.set_ylim(-0.02, 0.80)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=2, columnspacing=0.8)

    # Panel (C): Column-Space Empirical Coupled (z -> z') Jacobians on 8/8 real benchmarks
    ax = axes[2]
    jac_s = jac.sort_values("rho_coupled", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(jac_s))
    labels = [b.replace(" (K=", "\n(K=") for b in jac_s["benchmark"]]
    h = 0.36
    ax.barh(y_pos - h / 2, jac_s["rho_coupled"], height=h, color="#1b9e77", alpha=0.9, label=r"Spectral radius $\rho(J_{\mathrm{col}})$")
    ax.barh(y_pos + h / 2, jac_s["norm2_coupled"], height=h, color="#2b8cbe", alpha=0.8, label=r"Operator norm $\|J_{\mathrm{col}}\|_2$")
    ax.axvline(1.0, color="#b2182b", linestyle="--", linewidth=1.3)
    ax.text(0.985, 0.15, "Contraction\nboundary = 1", color="#b2182b", fontsize=7.4, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#e0b0b0", alpha=0.9))
    for i, r in jac_s.iterrows():
        ax.text(float(r["norm2_coupled"]) + 0.014, i, f"{r['rho_coupled']:.3f}", va="center", fontsize=7.4, color="#222222")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.3)
    ax.set_xlim(0.0, 1.07)
    ax.set_title(r"(C) Empirical Column-Space $(z \to z')$ Jacobians")
    ax.set_xlabel("Numerical Jacobian Magnitude (8/8 Suites < 1)")
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    for d in FIG_DIRS:
        fig.savefig(d / "fig5_subthreshold_sybil_jacobian.pdf", bbox_inches="tight")
        fig.savefig(d / "fig5_subthreshold_sybil_jacobian.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("Saved fig5_subthreshold_sybil_jacobian.{pdf,png} cleanly.")


if __name__ == "__main__":
    main()
