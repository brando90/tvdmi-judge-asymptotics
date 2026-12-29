#!/usr/bin/env python3
"""Generate publication-grade 300-DPI Figure 4 for Experiment 22."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP22_DIR = REPO_ROOT / "experiments/22_primitive_contraction_blue_excess_var_lean_and_rlhf_kl_goodhart_start_25Dec2026"
RES_DIR = EXP22_DIR / "results"
FIG_DIR = EXP22_DIR / "figures"
LATEX_FIG = REPO_ROOT / "latex_paper/icml2027/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LATEX_FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def main() -> None:
    df_c = pd.read_csv(RES_DIR / "exp22_primitive_contraction_F.csv")
    df_rb2 = pd.read_csv(RES_DIR / "exp22_rlhf_kl_rb2_gold.csv")
    df_alp = pd.read_csv(RES_DIR / "exp22_rlhf_kl_alpaca_tulu.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.15))

    # (A) Primitive O(1/F) Contraction Law (Exact Jacobian Spectral Radius rho(J))
    ax = axes[0]
    for M, col, mk, ls in [
        (1, "#1a237e", "o", "-"),
        (5, "#4285f4", "s", "-"),
        (20, "#2e7d32", "^", "--"),
        (50, "#f57c00", "D", ":"),
    ]:
        sub = df_c[df_c["M_clones"] == M].sort_values("F")
        ax.plot(sub["F"], sub["rho_J"], color=col, marker=mk, linestyle=ls,
                lw=1.45, markersize=3.8, label=f"$M={M}$ clones")
    F_ref = np.array([4.0, 8.0, 16.0, 32.0, 64.0])
    ax.plot(F_ref, 2.2 / F_ref, color="black", linestyle="-.", lw=1.0, alpha=0.75, label=r"Theory $O(1/F)$")
    ax.axhline(1.0, color="#c62828", linestyle="--", lw=0.9, alpha=0.7, label=r"$\rho=1$ boundary")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Independent families $F$")
    ax.set_ylabel(r"Exact Jacobian spectral radius $\rho(J)$")
    ax.set_title("(A) Exact $O(1/F)$ Contraction (T10b)")
    ax.set_ylim(0.015, 1.35)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, ncol=2, fontsize=6.0)

    # (B) Real Gold-Label RLHF KL-Goodhart Curve (RB2 PolarityFlood, 7,012 gens)
    ax = axes[1]
    sub_b = df_rb2[df_rb2["regime"] == "RB2 PolarityFlood (K=30)"]
    style_map = [
        ("HBP-SRB", "#1a237e", "-", "o", 1.7, "HBP-SRB (Ours)"),
        ("SRB-Spec (a=1.0)", "#2e7d32", "--", "s", 1.35, "SRB-Spec (1-step)"),
        ("HC-Bal", "#f9a825", ":", "^", 1.3, "HC-Bal"),
        ("Uniform Z-Mean", "#78909c", "-.", "v", 1.2, "Uniform"),
        ("Factor-EM", "#ea4335", "-", "x", 1.3, "Factor-EM"),
        ("Naive SVD", "#4285f4", "--", "D", 1.2, "Naive SVD"),
    ]
    for m_key, col, ls, mk, lw, lbl in style_map:
        sm = sub_b[sub_b["method"] == m_key].sort_values("sqrt_kl")
        ax.plot(sm["sqrt_kl"], sm["expected_gold"], color=col, linestyle=ls, marker=mk,
                lw=lw, markersize=3.0, markevery=2, label=lbl)
    ax.axhline(0.25, color="#888888", linestyle=":", lw=0.8)
    ax.set_xlabel(r"RLHF optimization $\sqrt{\mathrm{KL}(\pi^\star_\beta \| \pi_{\mathrm{ref}})}$")
    ax.set_ylabel(r"True Gold Win-Rate $\mathbb{E}_{\pi^\star_\beta}[\mathbf{1}(y=y^\star)]$")
    ax.set_title("(B) Real Gold RLHF Goodhart (RB2 PolFlood)")
    ax.set_ylim(0.14, 0.78)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0)

    # (C) Strictly Held-Out AlpacaEval/Tulu-13B RLHF Goodhart Curve (Cost-Clone Flood K=20)
    ax = axes[2]
    sub_c = df_alp[df_alp["regime"] == "Cost-Clone Flood (K=20)"]
    for m_key, col, ls, mk, lw, lbl in style_map:
        sm = sub_c[sub_c["method"] == m_key].sort_values("sqrt_kl")
        ax.plot(sm["sqrt_kl"], sm["expected_gold"], color=col, linestyle=ls, marker=mk,
                lw=lw, markersize=3.0, markevery=2, label=lbl)
    ax.axhline(0.0, color="#888888", linestyle=":", lw=0.8)
    ax.set_xlabel(r"RLHF optimization $\sqrt{\mathrm{KL}(\pi^\star_\beta \| \pi_{\mathrm{ref}})}$")
    ax.set_ylabel(r"Held-Out UltraRM-13B $z$-Score")
    ax.set_title("(C) AlpacaEval RLHF Goodhart (CostFlood)")
    ax.set_ylim(-0.24, 0.52)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.0)

    fig.tight_layout()
    for out in [
        FIG_DIR / "fig4_rlhf_goodhart_and_primitive_contraction.pdf",
        FIG_DIR / "fig4_rlhf_goodhart_and_primitive_contraction.png",
        LATEX_FIG / "fig4_rlhf_goodhart_and_primitive_contraction.pdf",
    ]:
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig4_rlhf_goodhart_and_primitive_contraction.{pdf,png} cleanly!")


if __name__ == "__main__":
    main()
