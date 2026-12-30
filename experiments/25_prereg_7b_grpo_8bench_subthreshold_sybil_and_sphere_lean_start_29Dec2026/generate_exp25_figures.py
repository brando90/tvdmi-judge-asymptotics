#!/usr/bin/env python3
"""Generate Experiment 25 publication vector figures (pdf.fonttype=42, ZERO Type 3 fonts):
  fig5_subthreshold_sybil_jacobian.pdf (upgraded 4-panel figure for Appendix B & E):
    (A) All-8-Benchmark Sub-Threshold Clone Sweep (N=28,133 items, rho_clone in [0.60, 0.997])
    (B) Exact Integer Sybil Transition Grid F_a in {1..12} (5 attack seeds mean +/- SD, Protocols B1 & B2)
    (C) Lean 4 Sphere-Contraction Trust-Ball & Monotone Decay across 16 Real Panels (8 Clean + 8 Flood rho=0.90)
    (D) Empirical Column-Space (z -> z') Jacobians on 8/8 real benchmarks (< 1)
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
EXP25_DIR = Path(__file__).resolve().parent
EXP25_RES = EXP25_DIR / "results"
FIG_DIRS = [EXP25_DIR / "figures", REPO_ROOT / "latex_paper/icml2027/figures"]


def main() -> None:
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    df_a = pd.read_csv(EXP25_RES / "exp25a_8bench_subthreshold_all.csv")
    df_syb = pd.read_csv(EXP25_RES / "exp25b_sybil_integer_summary.csv")
    df_sph = pd.read_csv(EXP25_RES / "exp25d_sphere_trustball_and_sign_16panels.csv")
    jac = pd.read_csv(EXP23_RES / "exp23_coupled_jacobians_8bench.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.4), dpi=300)
    plt.subplots_adjust(wspace=0.26, hspace=0.33, left=0.065, right=0.985, top=0.93, bottom=0.08)

    # Panel (A): All-8-Benchmark Sub-Threshold Clone Sweep (28,133 items)
    ax = axes[0, 0]
    sub_rho = df_a[df_a["rho_clone"].notna()].copy()
    piv = sub_rho.pivot_table(index="rho_clone", columns="method", values="acc", aggfunc="mean").sort_index()
    rhos = piv.index.to_numpy(dtype=float)
    styles_a = [
        ("CR-HBP-SRB (no guard, p=6)", "#1b9e77", "-", "o", 2.5, 5.2, "CR-HBP-SRB (no guard, p=6)"),
        ("CR-HBP-SRB (no guard, p=4)", "#2b8cbe", "--", "^", 1.8, 4.3, "CR-HBP-SRB (no guard, p=4)"),
        ("CR-Block-ICC BLUE", "#66a61e", "-.", "P", 1.8, 4.6, "CR-Block-ICC BLUE"),
        ("CR-Pilot Only (p=6)", "#7570b3", ":", "s", 1.7, 4.0, "CR-Pilot Only (p=6)"),
        ("CR-Dedup(0.985)+EM", "#d95f02", "-.", "D", 1.8, 4.4, "CR-Dedup(0.985)+EM"),
        ("CR-Guard-Only SVD (0.985)", "#e41a1c", "-", "x", 2.0, 5.0, "CR-Guard-Only SVD (0.985)"),
        ("CR-Naive SVD", "#7f7f7f", ":", "v", 1.4, 3.8, "CR-Naive SVD"),
    ]
    ax.axvline(0.985, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.text(0.981, 0.36, "0.985 guard\nthreshold", fontsize=7.0, color="#444444", ha="right", va="bottom")
    for col_name, color, ls, mk, lw, ms, lbl in styles_a:
        if col_name in piv.columns:
            ax.plot(rhos, piv[col_name].to_numpy(), color=color, linestyle=ls, marker=mk,
                    linewidth=lw, markersize=ms, label=lbl, zorder=5 if "no guard, p=6" in col_name else 3)
    ax.set_title("(A) All-8-Benchmark Sub-Threshold Clone Sweep (28,133 Items)")
    ax.set_xlabel(r"Within-Clone Pairwise Correlation $\rho_{\mathrm{clone}}$")
    ax.set_ylabel("8-Benchmark Macro 5-Fold CV Acc (CR-)")
    ax.set_xlim(0.585, 1.01)
    ax.set_ylim(0.30, 0.78)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1, fontsize=6.5)

    # Panel (B): Exact Integer Sybil Grid F_a in {1..12} (5 seeds mean +/- SD)
    ax = axes[0, 1]
    b2 = df_syb[df_syb["protocol"] == "B2_train_std_nonreused"].copy()
    b1_hbp = df_syb[(df_syb["protocol"] == "B1_exp23_matched") & (df_syb["method"] == "HBP-SRB")].sort_values("F_a")
    styles_b = [
        ("HBP-SRB", "#1b9e77", "-", "o", 2.4, 5.0, "HBP-SRB (B2 non-reused)"),
        ("SRB-Spec (a=1.0)", "#2b8cbe", "--", "^", 1.7, 4.4, "SRB-Spec (B2)"),
        ("HC-Bal", "#7570b3", "-.", "s", 1.6, 4.0, "HC-Bal (B2)"),
        ("Factor-EM", "#e41a1c", "-", "x", 1.8, 4.6, "Factor-EM (B2)"),
        ("Uniform Z-Mean", "#7f7f7f", ":", "d", 1.5, 3.8, "Uniform (B2)"),
    ]
    ax.axvline(11.0, color="#b2182b", linestyle="--", linewidth=1.1, alpha=0.8)
    for m, col, ls, mk, lw, ms, lbl in styles_b:
        sm = b2[b2["method"] == m].sort_values("F_a")
        xs = sm["F_a"].to_numpy()
        ys = sm["mean"].to_numpy()
        sds = sm["std"].fillna(0.0).to_numpy()
        ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, label=lbl)
        if m == "HBP-SRB":
            ax.fill_between(xs, np.clip(ys - sds, 0, 1), np.clip(ys + sds, 0, 1), color=col, alpha=0.16)
    ax.plot(b1_hbp["F_a"], b1_hbp["mean"], color="#006d2c", linestyle=":", marker="o",
            linewidth=1.6, markersize=3.8, label="HBP-SRB (B1 Exp-23 grid)")
    ax.set_title("(B) Exact Integer Sybil Grid $F_a \in \{1..12\}$ (RB2, $F_h=11$, 5 Seeds)")
    ax.set_xlabel("Adversarial Clusters $F_a$ (24 Total Inverted Judges)")
    ax.set_ylabel("5-Fold CV Accuracy (Mean ± SD)")
    ax.set_xticks(list(range(1, 13)))
    ax.set_ylim(-0.02, 0.80)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.46), frameon=True, framealpha=0.92, ncol=1, fontsize=6.6)

    # Panel (C): Lean 4 Sphere-Contraction Trust-Ball & Monotone Decay across 16 Real Panels
    ax = axes[1, 0]
    short_b = {
        "RewardBench 2": "RB2",
        "RewardBench v1": "RB1",
        "JudgeBench GPT-4o": "JB-4o",
        "JudgeBench Claude-3.5": "JB-3.5",
        "MT-Bench Real Human": "MT-Hum",
        "Anthropic HH-RLHF": "HH",
        "OpenAI Summarize": "Summ",
        "Stanford SHP": "SHP",
    }
    sph = df_sph.copy()
    sph["margin"] = sph["trust_ball_radius_sqrt_2gamma_1mL"] - sph["e0_pilot_to_fp"]
    sph = sph.sort_values(["regime", "e0_pilot_to_fp"], ascending=[True, True]).reset_index(drop=True)
    y_idx = np.arange(len(sph))
    p_labels = [
        f"{short_b.get(r['benchmark'], r['benchmark'])} ({'Clean' if r['regime']=='Clean' else 'ρ=0.90'})"
        for _, r in sph.iterrows()
    ]
    r_ball = sph["trust_ball_radius_sqrt_2gamma_1mL"].to_numpy()
    e0 = sph["e0_pilot_to_fp"].to_numpy()
    e5 = sph["e5_iter5_to_fp"].to_numpy()
    e10 = sph["e10_iter10_to_fp"].to_numpy()

    ax.barh(y_idx, r_ball, height=0.68, color="#d9f0d3", edgecolor="#1b7837", linewidth=0.9,
            label=r"Lean trust ball $\sqrt{2\gamma(1-\rho(J_{\mathrm{col}}))}$")
    ax.scatter(e0, y_idx, color="#d95f02", marker="o", s=26, zorder=5, label=r"Pilot error $e_0 = \|z^{(0)}-z^\star\|_2$")
    ax.scatter(e5, y_idx, color="#2b8cbe", marker="s", s=22, zorder=6, label=r"Default $T=5$ error $e_5$")
    ax.scatter(e10, y_idx, color="#7570b3", marker="^", s=22, zorder=7, label=r"Step $T=10$ error $e_{10}$")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(p_labels, fontsize=6.7)
    ax.set_xlim(0.0, 1.38)
    ax.set_title("(C) Sphere-Contraction Trust Ball & Decay (16/16 Inside)")
    ax.set_xlabel(r"Unit-Sphere Chordal Distance $\|z^{(t)} - z^\star\|_2$ ($\sqrt{N}$-normalized)")
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.4)

    # Panel (D): Empirical Column-Space Coupled Jacobians on 8/8 Real Benchmarks
    ax = axes[1, 1]
    jac_s = jac.sort_values("rho_coupled", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(jac_s))
    jlabels = [b.replace(" (K=", " (") for b in jac_s["benchmark"]]
    h = 0.36
    ax.barh(y_pos - h / 2, jac_s["rho_coupled"], height=h, color="#1b9e77", alpha=0.9, label=r"Spectral radius $\rho(J_{\mathrm{col}})$")
    ax.barh(y_pos + h / 2, jac_s["norm2_coupled"], height=h, color="#2b8cbe", alpha=0.8, label=r"Operator norm $\|J_{\mathrm{col}}\|_2$")
    ax.axvline(1.0, color="#b2182b", linestyle="--", linewidth=1.3)
    for i, r in jac_s.iterrows():
        ax.text(float(r["norm2_coupled"]) + 0.014, i, f"{r['rho_coupled']:.3f}", va="center", fontsize=7.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(jlabels, fontsize=7.4)
    ax.set_xlim(0.0, 1.08)
    ax.set_title(r"(D) Empirical Column-Space $(z \to z')$ Jacobians (8/8 < 1)")
    ax.set_xlabel("Numerical Jacobian Magnitude at Fixed Point")
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.2)

    for d in FIG_DIRS:
        fig.savefig(d / "fig5_subthreshold_sybil_jacobian.pdf", bbox_inches="tight")
        fig.savefig(d / "fig5_subthreshold_sybil_jacobian.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("Saved upgraded 4-panel fig5_subthreshold_sybil_jacobian.{pdf,png} cleanly.")


if __name__ == "__main__":
    main()
