#!/usr/bin/env python3
"""Generate Figure 5 (fig5_live_grpo_coupled_sybil.{pdf,png}) for Experiment 23 / ICML 2027.

3-panel publication-grade figure:
  (A) Live Online GRPO Policy Training on Real GPT-2 (K=20 Flood, held-out RoBERTa-Large gold eval)
  (B) Multi-Cluster Sybil Splitting Phase Transition on Real RewardBench 2 (F_h=11, Theorem T4 boundary)
  (C) Fully Coupled Exact Stage-2 Jacobian Contraction (rho(J_coupled) & ||J_coupled||_2 < 1 on 8/8 real benchmarks)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP23_DIR = REPO_ROOT / "experiments/23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard_start_27Dec2026"
RES_DIR = EXP23_DIR / "results"
FIG_DIRS = [
    EXP23_DIR / "figures",
    REPO_ROOT / "latex_paper/icml2027/figures",
]
for d in FIG_DIRS:
    d.mkdir(parents=True, exist_ok=True)


def main() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    curves = pd.read_csv(RES_DIR / "exp23_live_grpo_curves.csv")
    eval200 = pd.read_csv(RES_DIR / "exp23_live_grpo_eval200.csv")
    sybil = pd.read_csv(RES_DIR / "exp23_sybil_breakdown.csv")
    jac = pd.read_csv(RES_DIR / "exp23_coupled_jacobians_8bench.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.45), dpi=300)
    plt.subplots_adjust(wspace=0.28, left=0.055, right=0.985, top=0.88, bottom=0.14)

    # ------------------------------------------------------------------
    # Panel (A): Live Online GRPO Policy Training on Real GPT-2
    # ------------------------------------------------------------------
    ax = axes[0]
    styles_a = [
        ("Oracle Gold",      "#222222", "--", "s", 1.8, 4.2),
        ("HBP-SRB",          "#1b9e77", "-",  "o", 2.5, 5.5),
        ("SRB-Spec (a=1.0)", "#2b8cbe", "-",  "^", 1.9, 4.8),
        ("Uniform Z-Mean",   "#7f7f7f", ":",  "d", 1.7, 4.2),
        ("Naive SVD",        "#d95f02", "-.", "v", 1.9, 4.5),
        ("Factor-EM",        "#e41a1c", "-",  "x", 1.9, 5.0),
    ]
    base_val = float(curves.loc[curves["step"] == 0, "val_gold_winrate"].iloc[0])
    ax.axhline(base_val, color="#999999", linestyle=":", linewidth=1.1, zorder=1)
    for pol, col, ls, mk, lw, ms in styles_a:
        sub = curves[curves["policy"] == pol].sort_values("step")
        if len(sub) == 0:
            continue
        lbl = pol.replace("SRB-Spec (a=1.0)", "SRB-Spec").replace("Uniform Z-Mean", "Uniform")
        ax.plot(sub["step"], sub["val_gold_winrate"], color=col, linestyle=ls,
                marker=mk, linewidth=lw, markersize=ms, label=lbl, zorder=4 if pol == "HBP-SRB" else 3)

    # Compact test200 callout
    e_map = {r["policy"]: float(r["gold_winrate"]) for _, r in eval200.iterrows()}
    box_txt = (
        f"Held-out 200-prompt test:\n"
        f"Oracle: {e_map.get('Oracle Gold', 0):.3f} | Base: {e_map.get('Base GPT-2', 0):.3f}\n"
        f"HBP-SRB: {e_map.get('HBP-SRB', 0):.3f} | SRB: {e_map.get('SRB-Spec (a=1.0)', 0):.3f}\n"
        f"SVD: {e_map.get('Naive SVD', 0):.3f} | EM: {e_map.get('Factor-EM', 0):.3f}"
    )
    ax.text(0.03, 0.04, box_txt, transform=ax.transAxes, fontsize=7.4,
            verticalalignment="bottom", bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.92))
    ax.set_title("(A) Live Online GRPO on Real GPT-2 (K=20 Flood)")
    ax.set_xlabel("Online GRPO Update Step (G=4 live rollouts/prompt)")
    ax.set_ylabel("Held-Out Gold Win-Rate (RoBERTa-Large)")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2, columnspacing=0.8, borderpad=0.3)

    # ------------------------------------------------------------------
    # Panel (B): Multi-Cluster Sybil Splitting Phase Transition (RB2, F_h=11)
    # ------------------------------------------------------------------
    ax = axes[1]
    sub_syb = sybil[sybil["sweep"] == "multi_cluster_sybil"].copy()
    styles_b = [
        ("HBP-SRB",          "#1b9e77", "-",  "o", 2.5, 5.5),
        ("SRB-Spec (a=1.0)", "#2b8cbe", "--", "^", 1.8, 4.8),
        ("HC-Bal",           "#7570b3", "-.", "s", 1.7, 4.3),
        ("Factor-EM",        "#e41a1c", "-",  "x", 1.9, 5.0),
        ("Uniform Z-Mean",   "#7f7f7f", ":",  "d", 1.7, 4.2),
        ("Naive SVD",        "#d95f02", "-.", "v", 1.8, 4.5),
    ]
    for m, col, ls, mk, lw, ms in styles_b:
        d = sub_syb[sub_syb["method"] == m].sort_values("F_a")
        lbl = m.replace("SRB-Spec (a=1.0)", "SRB-Spec").replace("Uniform Z-Mean", "Uniform")
        ax.plot(d["F_a"], d["acc"], color=col, linestyle=ls, marker=mk,
                linewidth=lw, markersize=ms, label=lbl, zorder=4 if m == "HBP-SRB" else 3)

    ax.axvline(11.0, color="#c0392b", linestyle="--", linewidth=1.5, zorder=2)
    ax.text(9.35, 0.22, "Theorem T4\nboundary\n$F_a = F_h = 11$", color="#c0392b",
            fontsize=7.6, ha="right", va="center", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff5f5", edgecolor="#e6b0aa", alpha=0.92))
    ax.text(0.03, 0.43, "Single-cluster (0%→80%):\nHBP-SRB flat at 0.706\nSVD/EM collapse @ 38.9%",
            transform=ax.transAxes, fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#cccccc", alpha=0.92))
    ax.set_title("(B) Multi-Cluster Sybil Splitting (RB2, $F_h{=}11$, 68.6% Adv)")
    ax.set_xlabel("Independent Adversarial Clusters $F_a$ (24 total adversaries)")
    ax.set_ylabel("Best-of-4 Accuracy on RewardBench 2")
    ax.set_xticks([1, 2, 3, 4, 6, 8, 11, 12])
    ax.set_ylim(-0.02, 0.92)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=3, columnspacing=0.6, fontsize=7.4, borderpad=0.3)

    # ------------------------------------------------------------------
    # Panel (C): Fully Coupled Exact Stage-2 Jacobian Contraction (8/8 Real)
    # ------------------------------------------------------------------
    ax = axes[2]
    jac_s = jac.sort_values("rho_coupled", ascending=True).reset_index(drop=True)
    short_names = []
    for b in jac_s["benchmark"]:
        b = b.replace("RewardBench 2", "RB2").replace("RewardBench v1", "RB1")
        b = b.replace("JudgeBench GPT-4o", "JB GPT-4o").replace("JudgeBench Claude-3.5", "JB Cl-3.5")
        b = b.replace("MT-Bench Human", "MT-Bench").replace("Anthropic HH", "Anth. HH")
        b = b.replace("OpenAI Summarize", "Summarize").replace("Stanford SHP", "SHP")
        short_names.append(b)
    y = np.arange(len(jac_s))
    h = 0.36
    ax.barh(y + h / 2, jac_s["rho_coupled"], height=h, color="#1b9e77", label=r"$\rho(J_{\mathrm{coupled}})$ (spectral radius)")
    ax.barh(y - h / 2, jac_s["norm2_coupled"], height=h, color="#6baed6", alpha=0.9, label=r"$\|J_{\mathrm{coupled}}\|_2$ (spectral norm)")
    ax.axvline(1.0, color="#c0392b", linestyle="--", linewidth=1.6, label="Contraction boundary (= 1.0)")
    for yi, (rv, nv) in enumerate(zip(jac_s["rho_coupled"], jac_s["norm2_coupled"])):
        ax.text(max(rv, nv) + 0.015, yi, f"{rv:.2f} / {nv:.2f}", va="center", ha="left", fontsize=7.5, color="#333333")
    ax.set_yticks(y)
    ax.set_yticklabels(short_names)
    ax.set_xlim(0.0, 1.38)
    ax.set_title("(C) Full-State Coupled Jacobian (8/8 Real $\\rho < 1$)")
    ax.set_xlabel("Full-State $(z, a, m_{\\mathrm{eff}})$ Local Contraction Factor")
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4, borderpad=0.3)

    for d in FIG_DIRS:
        fig.savefig(d / "fig5_live_grpo_coupled_sybil.pdf", dpi=300)
        fig.savefig(d / "fig5_live_grpo_coupled_sybil.png", dpi=300)
    plt.close(fig)
    print("Saved fig5_live_grpo_coupled_sybil.{pdf,png} cleanly.")


if __name__ == "__main__":
    main()
