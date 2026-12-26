"""Generate Exp 20 300-DPI publication figures and programmatic LaTeX table rows.

Produces:
  1. figures/fig1_hbp_srb_showdown.pdf/.png (and copied to latex_paper/icml2027/figures/)
  2. figures/fig2_real_diversity_floor_keff_pareto.pdf/.png
  3. figures/fig3_ablations_and_elite_minority.pdf/.png
  4. latex_paper/icml2027/generated/:
     - table_exp20_raw_rows.tex (core benchmarks: RB2, RB1, JB-GPT4o, JB-Claude35)
     - table_exp20_prefsets_rows.tex (4 real human preference benchmarks: MT-Bench Human, Anthropic HH, Summarize, SHP)
     - table_exp20_cr_rows.tex (full CR- length-residualized parity across all 24 regimes)
     - table_exp20_diversity_floor.tex (real-LLM Exp 18 scaling & K_eff saturation summary)
     - table_exp20_ablations.tex (thr_c, n_iter, runtime scaling)
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP20_DIR = Path(__file__).resolve().parent
EXP19_DIR = (
    EXP20_DIR.parent
    / "19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
)
RES20 = EXP20_DIR / "results"
FIG20 = EXP20_DIR / "figures"
FIG20.mkdir(parents=True, exist_ok=True)
LATEX_DIR = EXP20_DIR.parent.parent / "latex_paper" / "icml2027"
LATEX_GEN = LATEX_DIR / "generated"
LATEX_FIG = LATEX_DIR / "figures"
LATEX_GEN.mkdir(parents=True, exist_ok=True)
LATEX_FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def fmt_p(p: float) -> str:
    if p <= 1e-300:
        return "$<10^{-300}$"
    if p >= 0.05:
        return f"{p:.2f}"
    if p >= 1e-3:
        return f"{p:.3f}"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10.0 ** exp)
    return f"${mant:.1f}\\!\\times\\!10^{{{exp}}}$"


def make_fig1_showdown(df: pd.DataFrame) -> None:
    """Multi-benchmark showdown: Clean/Natural vs Flooded across RB2, RB1, JB-GPT4o, and Real Human Pref-Sets."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.15), sharey=False)

    panels = [
        (
            "RewardBench 2 (K=174, N=1,753)\n& RewardBench v1 (K=52, N=2,985)",
            [
                ("RewardBench 2", "Full Natural (K=174)", "RB2\nFull"),
                ("RewardBench 2", "WeakClone (K=43)", "RB2\nWeakClone"),
                ("RewardBench 2", "PolarityFlood (K=30)", "RB2\nPolFlood"),
                ("RewardBench v1", "Full Natural (K=52)", "RB1\nFull"),
                ("RewardBench v1", "AdvFlood (K=32)", "RB1\nAdvFlood"),
            ],
        ),
        (
            "Real Human Preferences (Pref-Sets)\nMT-Bench Human, HH, Summarize, SHP",
            [
                ("MT-Bench Real Human", None, "MT-Bench\nHuman"),
                ("Anthropic HH-RLHF", None, "Anthropic\nHH"),
                ("OpenAI Summarize", None, "Summarize\nTL;DR"),
                ("Stanford SHP", None, "Stanford\nSHP"),
            ],
        ),
        (
            "Real Human Preferences: AdvFlood\n& JudgeBench GPT-4o (K=33, N=350)",
            [
                ("MT-Bench Real Human", "AdvFlood", "MT-Bench\nAdvFlood"),
                ("Anthropic HH-RLHF", "AdvFlood", "Anthropic\nAdvFlood"),
                ("JudgeBench GPT-4o", "Clean (K=33)", "JB-GPT4o\nClean"),
                ("JudgeBench GPT-4o", "AdvFlood (K=61)", "JB-GPT4o\nAdvFlood"),
            ],
        ),
    ]

    methods = [
        ("Uniform Z-Mean", "#9aa0a6", "Unif."),
        ("Naive SVD", "#4285f4", "SVD"),
        ("Factor-EM", "#ea4335", "EM/DS"),
        ("HC-Bal", "#fbbc04", "HC-Bal"),
        ("SRB-Spec (a=1.0)", "#34a853", "SRB-Spec"),
        ("HBP-SRB", "#673ab7", "HBP-SRB (Ours)"),
    ]

    for ax, (title, specs) in zip(axes, panels):
        x = np.arange(len(specs))
        w = 0.13
        for mi, (m_key, col, m_lbl) in enumerate(methods):
            vals, lo_e, hi_e = [], [], []
            for bench, reg_pat, _ in specs:
                sub = df[df["benchmark"] == bench]
                if reg_pat is None:
                    sub = sub[sub["regime"].str.startswith("Full Natural")]
                elif reg_pat == "AdvFlood":
                    sub = sub[sub["regime"].str.startswith("AdvFlood")]
                else:
                    sub = sub[sub["regime"] == reg_pat]
                m_use = "Dawid-Skene EM" if (m_key == "Factor-EM" and "JudgeBench" in bench) else m_key
                row = sub[sub["method"] == m_use]
                if len(row) == 0:
                    vals.append(0.0); lo_e.append(0.0); hi_e.append(0.0)
                else:
                    r = row.iloc[0]
                    vals.append(float(r["acc"]))
                    lo_e.append(max(0.0, float(r["acc"] - r["ci_lo"])))
                    hi_e.append(max(0.0, float(r["ci_hi"] - r["acc"])))
            offset = (mi - (len(methods) - 1) / 2.0) * w
            ax.bar(
                x + offset, vals, width=w, color=col, label=m_lbl,
                edgecolor="black" if m_key == "HBP-SRB" else "none",
                linewidth=0.7 if m_key == "HBP-SRB" else 0.0,
                yerr=[lo_e, hi_e], capsize=1.5, error_kw={"lw": 0.6},
            )
        ax.set_xticks(x)
        ax.set_xticklabels([s[2] for s in specs])
        ax.set_ylim(0.0, 1.02)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    axes[0].set_ylabel("5-Fold Held-Out Accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    for out in [FIG20 / "fig1_hbp_srb_showdown.pdf", FIG20 / "fig1_hbp_srb_showdown.png",
                LATEX_FIG / "fig1_hbp_srb_showdown.pdf"]:
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def make_fig2_diversity_and_pareto(df_main: pd.DataFrame, df_div: pd.DataFrame, df_cur: pd.DataFrame) -> None:
    """Signature 3-panel figure: (A) Real-LLM scaling & floor, (B) Raw K vs K_eff saturation, (C) Clean-vs-Flood Pareto."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2))

    # (A) RB2 (K=174) real scaling curves: within-family vs random vs cross-family + two-term fit
    ax = axes[0]
    sub = df_cur[df_cur["benchmark"] == "RewardBench 2"]
    styles = [
        ("within_family_first", "#ea4335", "--", "o", "Within-family first (clones)"),
        ("random", "#4285f4", "-", "s", "Random panel sampling"),
        ("cross_family_diverse", "#34a853", "-", "^", "Cross-family diverse"),
    ]
    for ord_key, col, ls, mk, lbl in styles:
        s_o = sub[sub["order"] == ord_key].sort_values("K")
        ax.plot(s_o["K"], s_o["mse_mean"], color=col, linestyle=ls, marker=mk, markersize=3.5, lw=1.4, label=lbl)
    s_rand = sub[sub["order"] == "random"].sort_values("K")
    ax.plot(s_rand["K"], s_rand["mse_theory_two_term"], color="black", linestyle=":", lw=1.2, label=r"Theory $F + A/K$")
    F_rb2 = float(df_div[df_div["benchmark"] == "RewardBench 2"]["F_floor"].iloc[0])
    ax.axhline(F_rb2, color="#666666", linestyle="-.", lw=1.0, label=f"Irreducible floor $F={F_rb2:.3f}$")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Number of real judges $K$ (RewardBench 2)")
    ax.set_ylabel(r"Ensemble error MSE $\mathbb{E}[\bar{E}_K^2]$")
    ax.set_title("(A) Real-LLM Diversity Floor (RB2, $K=174$)")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.88, fontsize=6.6)

    # (B) Raw K vs Effective K_eff across real LLM ecosystems
    ax = axes[1]
    order_b = ["RewardBench 2", "MT-Bench Human", "Anthropic HH", "OpenAI Summarize", "SHP", "RewardBench v1", "JudgeBench GPT-4o"]
    sub_d = df_div[df_div["benchmark"].isin(order_b)].copy()
    sub_d["ord"] = sub_d["benchmark"].apply(lambda b: order_b.index(b))
    sub_d = sub_d.sort_values("ord")
    y_pos = np.arange(len(sub_d))
    ax.barh(y_pos + 0.18, sub_d["K"], height=0.34, color="#cfd8dc", edgecolor="#607d8b", lw=0.6, label="Raw panel size $K$")
    ax.barh(y_pos - 0.18, sub_d["K_eff_at_K_max"], height=0.34, color="#673ab7", label=r"Effective $K_{\mathrm{eff}}(K)$")
    for idx, (_, row) in enumerate(sub_d.iterrows()):
        ax.text(float(row["K"]) + 2.5, idx + 0.18, f"{int(row['K'])}", va="center", fontsize=6.8, color="#455a64")
        ax.text(float(row["K_eff_at_K_max"]) + 2.5, idx - 0.18, f"{row['K_eff_at_K_max']:.1f}", va="center", fontsize=6.8, color="#4a148c", fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([b.replace("OpenAI ", "").replace("RewardBench ", "RB").replace("JudgeBench ", "JB ") for b in sub_d["benchmark"]])
    ax.set_xlim(0, float(sub_d["K"].max()) * 1.18)
    ax.set_xlabel(r"Judge count (Raw $K$ vs. Centered $K_{\mathrm{eff}}^{\mathrm{var}}$)")
    ax.set_title(r"(B) Real-LLM $K_{\mathrm{eff}}^{\mathrm{var}}$ Saturation")
    ax.grid(True, axis="x", alpha=0.3, linestyle="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.8)

    # (C) Apples-to-apples CR- Clean-vs-Flood Pareto Frontier across all 8 clean vs 9 flood regimes
    ax = axes[2]
    clean_mask = df_main["regime"].str.startswith("Full Natural") | df_main["regime"].str.startswith("Clean")
    flood_mask = df_main["regime"].str.contains("Flood|WeakClone")
    pareto_methods = [
        ("CR-Uniform Z-Mean", "#9aa0a6", "o", "CR-Uniform"),
        ("CR-Naive SVD", "#4285f4", "s", "CR-SVD"),
        ("CR-SML (Parisi)", "#00acc1", "D", "CR-SML"),
        ("CR-Factor-EM", "#ea4335", "v", "CR-EM"),
        ("CR-LW-GLS (a_hat)", "#8d6e63", "P", "CR-LW($\\hat a$)"),
        ("CR-HC-Bal", "#fbbc04", "^", "CR-HC-Bal"),
        ("CR-Vanilla RB-Spec", "#ff7043", "<", "CR-Van. RB"),
        ("CR-SRB-Spec (a=1.0)", "#34a853", "p", "CR-SRB"),
        ("CR-HBP-SRB", "#1a237e", "*", "CR-HBP-SRB"),
    ]
    offsets = {
        "CR-Uniform": (6, 2),
        "CR-SVD": (6, 5),
        "CR-SML": (6, -9),
        "CR-EM": (-46, -11),
        "CR-LW($\\hat a$)": (6, -13),
        "CR-HC-Bal": (6, 3),
        "CR-Van. RB": (-48, -11),
        "CR-SRB": (-34, 9),
        "CR-HBP-SRB": (-46, -15),
    }
    for m_key, col, mk, lbl in pareto_methods:
        m_sub = df_main[df_main["method"] == m_key]
        x_clean = float(m_sub[clean_mask.loc[m_sub.index]]["acc"].mean())
        y_flood = float(m_sub[flood_mask.loc[m_sub.index]]["acc"].mean())
        ms = 120 if "HBP" in m_key else 48
        ax.scatter(x_clean, y_flood, c=col, marker=mk, s=ms, edgecolors="black", linewidths=0.5, zorder=5 if "HBP" in m_key else 3)
        dx, dy = offsets.get(lbl, (4, 4))
        ax.annotate(lbl, (x_clean, y_flood), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.6, fontweight="bold" if "HBP" in m_key else "normal", color=col,
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.5, "alpha": 0.6} if abs(dx) > 15 or abs(dy) > 8 else None)
    ax.set_xlabel("Mean CR- Clean Accuracy (8 benchmarks)")
    ax.set_ylabel("Mean CR- Flood Accuracy (9 flood regimes)")
    ax.set_title("(C) Apples-to-Apples CR- Pareto Frontier")
    ax.set_xlim(0.696, 0.742)
    ax.set_ylim(0.32, 0.76)
    ax.grid(True, alpha=0.3, linestyle="--")

    fig.tight_layout()
    for out in [FIG20 / "fig2_real_diversity_floor_keff_pareto.pdf", FIG20 / "fig2_real_diversity_floor_keff_pareto.png",
                LATEX_FIG / "fig2_real_diversity_floor_keff_pareto.pdf"]:
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def make_fig3_ablations_and_elite(df_ab: pd.DataFrame, df_anc: pd.DataFrame) -> None:
    """3-panel: (A) HBP-SRB thr_c sensitivity, (B) Real-LLM anchor floor estimation, (C) JudgeBench elite-minority."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.0))

    # (A) n_iter convergence ablation
    ax = axes[0]
    sub_c = df_ab[df_ab["ablation"] == "n_iter"].sort_values("param")
    ax.plot(sub_c["param"], sub_c["rb2_full"], "o-", color="#4285f4", lw=1.4, label="RB2 Full")
    ax.plot(sub_c["param"], sub_c["rb2_pol"], "s--", color="#673ab7", lw=1.4, label="RB2 PolarityFlood")
    ax.plot(sub_c["param"], sub_c["rb1_full"], "^-", color="#34a853", lw=1.4, label="RB1 Full")
    ax.plot(sub_c["param"], sub_c["rb1_adv"], "v--", color="#ea4335", lw=1.4, label="RB1 AdvFlood")
    ax.plot(sub_c["param"], sub_c["mth_full"], "d-", color="#fbbc04", lw=1.4, label="MT-Bench Human")
    ax.axvline(6, color="black", linestyle=":", lw=1.0, alpha=0.7)
    ax.set_xlabel("Stage-2 damped iterations $T$ (default $T=6$)")
    ax.set_ylabel("5-Fold Held-Out Accuracy")
    ax.set_title("(A) HBP-SRB Iteration Convergence")
    ax.set_ylim(0.62, 0.94)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="lower right", ncol=2, fontsize=6.2, frameon=True, framealpha=0.88)

    # (B) Real-LLM anchor floor estimation (m anchors -> median relative error)
    ax = axes[1]
    for bname, col, mk in [
        ("RewardBench 2", "#4285f4", "o"),
        ("MT-Bench Human", "#673ab7", "s"),
        ("Anthropic HH", "#34a853", "^"),
        ("OpenAI Summarize", "#ea4335", "v"),
    ]:
        sa = df_anc[df_anc["benchmark"] == bname].sort_values("m_anchors")
        if len(sa) > 0:
            ax.plot(sa["m_anchors"], sa["median_rel_err"], marker=mk, color=col, lw=1.4, label=bname)
    ax.set_xscale("log")
    ax.set_xlabel("Gold anchor items $m$")
    ax.set_ylabel("Median relative error in floor $\\hat{F}$")
    ax.set_title("(B) Real-LLM Anchor Floor Estimation")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.88)

    # (C) JudgeBench elite-minority diagnostic (from Exp 19 diagnostic CSV, clean margins!)
    ax = axes[2]
    jb_diag = pd.read_csv(EXP19_DIR / "results" / "judgebench_elite_minority_diagnostic.csv")
    ax.scatter(jb_diag["mean_corr_with_others"], jb_diag["accuracy"], s=28, color="#5c6bc0", alpha=0.8, edgecolors="black", lw=0.4)
    panel_mean_c = float(jb_diag["mean_corr_with_others"].mean())
    ax.axvline(panel_mean_c, color="#666666", linestyle="--", lw=1.0, label=f"Panel mean corr ({panel_mean_c:.3f})")
    o1 = jb_diag[jb_diag["judge"].str.contains("o1-preview", case=False)].iloc[0]
    sky = jb_diag[jb_diag["judge"].str.contains("Skywork-Reward-Gemma", case=False)].iloc[0]
    ax.scatter([o1["mean_corr_with_others"]], [o1["accuracy"]], s=75, color="#d32f2f", marker="*", zorder=6)
    ax.annotate(
        f"o1-preview ({o1['accuracy']*100:.1f}%)",
        (o1["mean_corr_with_others"], o1["accuracy"]),
        xytext=(-110, -3), textcoords="offset points",
        fontsize=7.2, fontweight="bold", color="#b71c1c",
        arrowprops={"arrowstyle": "->", "color": "#b71c1c", "lw": 0.8},
    )
    ax.scatter([sky["mean_corr_with_others"]], [sky["accuracy"]], s=55, color="#2e7d32", marker="D", zorder=6)
    ax.annotate(
        "Skywork-27B",
        (sky["mean_corr_with_others"], sky["accuracy"]),
        xytext=(-90, -28), textcoords="offset points",
        fontsize=6.8, color="#1b5e20",
        arrowprops={"arrowstyle": "->", "color": "#1b5e20", "lw": 0.8},
    )
    ax.set_xlim(float(jb_diag["mean_corr_with_others"].min()) - 0.03, float(jb_diag["mean_corr_with_others"].max()) + 0.04)
    ax.set_ylim(0.45, 0.89)
    ax.set_xlabel("Mean correlation with other 32 judges")
    ax.set_ylabel("Single-judge accuracy (half-tie)")
    ax.set_title("(C) JudgeBench Elite-Minority Limit (T5)")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.88)

    fig.tight_layout()
    for out in [FIG20 / "fig3_ablations_and_elite_minority.pdf", FIG20 / "fig3_ablations_and_elite_minority.png",
                LATEX_FIG / "fig3_ablations_and_elite_minority.pdf"]:
        fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def write_latex_tables(df_main: pd.DataFrame, df_div: pd.DataFrame, df_ab: pd.DataFrame, df_rt: pd.DataFrame) -> None:
    short_bench = {
        "RewardBench 2": "RB2",
        "RewardBench v1": "RB1",
        "JudgeBench GPT-4o": "JB-4o",
        "JudgeBench Claude-3.5": "JB-C35",
        "MT-Bench Real Human": "MT-Hum",
        "Anthropic HH-RLHF": "Anth-HH",
        "OpenAI Summarize": "Summ.",
        "Stanford SHP": "SHP",
    }

    def build_raw_rows(benches: list[str], out_path: Path) -> None:
        cols = ["Uniform Z-Mean", "Naive SVD", "SML (Parisi)", "EM", "LW-GLS (a_hat)", "HC-Bal", "SRB-Spec (a=1.0)", "HBP-SRB"]
        lines = []
        for bi, bench in enumerate(benches):
            sub_b = df_main[df_main["benchmark"] == bench]
            regs = list(dict.fromkeys(sub_b["regime"].tolist()))
            if bi > 0:
                lines.append("\\midrule")
            for reg in regs:
                sr = sub_b[sub_b["regime"] == reg]
                N = int(sr["N"].iloc[0])
                vals = {}
                for c in cols:
                    m_use = "Dawid-Skene EM" if (c == "EM" and "JudgeBench" in bench) else ("Factor-EM" if c == "EM" else c)
                    r = sr[sr["method"] == m_use]
                    vals[c] = float(r["acc"].iloc[0]) if len(r) else float("nan")
                best_str = f"{max(v for v in vals.values() if np.isfinite(v)):.3f}"
                cells = []
                for c in cols:
                    v = vals[c]
                    s = f"{v:.3f}"
                    if s == best_str:
                        s = f"\\textbf{{{s}}}"
                    cells.append(s)
                of_r = sr[sr["method"] == "Oracle-Family Bal"]
                sup_r = sr[sr["method"].isin(["Supervised Ridge", "Supervised Logistic"])]
                ref_s = f"{of_r['acc'].iloc[0]:.3f} / {sup_r['acc'].iloc[0]:.3f}"
                reg_short = reg.replace("Full Natural ", "Full ").replace("Natural Skew ", "Nat. Skew ")
                lines.append(f"{short_bench[bench]} & {reg_short}, $N={N:,}$ & " + " & ".join(cells) + f" & {ref_s} \\\\")
        out_path.write_text("\n".join(lines) + "\n")

    build_raw_rows(["RewardBench 2", "RewardBench v1", "JudgeBench GPT-4o", "JudgeBench Claude-3.5"], LATEX_GEN / "table_exp20_raw_rows.tex")
    build_raw_rows(["MT-Bench Real Human", "Anthropic HH-RLHF", "OpenAI Summarize", "Stanford SHP"], LATEX_GEN / "table_exp20_prefsets_rows.tex")

    # Full CR- parity table across all 24 regimes
    cr_cols = ["CR-Uniform Z-Mean", "CR-Naive SVD", "CR-SML (Parisi)", "CR-Factor-EM", "CR-LW-GLS (a_hat)", "CR-HC-Bal", "CR-SRB-Spec (a=1.0)", "CR-HBP-SRB"]
    cr_lines = []
    all_benches = ["RewardBench 2", "RewardBench v1", "JudgeBench GPT-4o", "JudgeBench Claude-3.5",
                   "MT-Bench Real Human", "Anthropic HH-RLHF", "OpenAI Summarize", "Stanford SHP"]
    for bi, bench in enumerate(all_benches):
        sub_b = df_main[df_main["benchmark"] == bench]
        regs = list(dict.fromkeys(sub_b["regime"].tolist()))
        if bi > 0:
            cr_lines.append("\\midrule")
        for reg in regs:
            sr = sub_b[sub_b["regime"] == reg]
            vals = {c: float(sr[sr["method"] == c]["acc"].iloc[0]) for c in cr_cols}
            best_str = f"{max(vals.values()):.3f}"
            cells = [f"\\textbf{{{vals[c]:.3f}}}" if f"{vals[c]:.3f}" == best_str else f"{vals[c]:.3f}" for c in cr_cols]
            p_svd = float(sr[sr["method"] == "CR-Naive SVD"]["p_holm_vs_crhbp"].iloc[0])
            p_em = float(sr[sr["method"] == "CR-Factor-EM"]["p_holm_vs_crhbp"].iloc[0])
            d_svd = "$^\\dagger$" if (vals["CR-Naive SVD"] > vals["CR-HBP-SRB"] and p_svd < 0.05) else ""
            d_em = "$^\\dagger$" if (vals["CR-Factor-EM"] > vals["CR-HBP-SRB"] and p_em < 0.05) else ""
            reg_short = reg.replace("Full Natural ", "Full ").replace("Natural Skew ", "Nat. Skew ")
            cr_lines.append(f"{short_bench[bench]} & {reg_short} & " + " & ".join(cells) + f" & {fmt_p(p_svd)}{d_svd} / {fmt_p(p_em)}{d_em} \\\\")
    (LATEX_GEN / "table_exp20_cr_rows.tex").write_text("\n".join(cr_lines) + "\n")

    # Real Diversity Floor table
    div_lines = []
    for _, row in df_div.iterrows():
        div_lines.append(
            f"{row['benchmark']} & {int(row['K'])} & {int(row['N']):,} & {int(row['n_families'])} & "
            f"{row['F_floor']:.3f} & \\textbf{{{row['K_eff_at_K_max']:.2f}}} & "
            f"{row['rho_err_within']:.3f} & {row['rho_err_across']:.3f} & "
            f"{row['dark_0pct']*100:.2f}\\% / {row['near_dark_10pct']*100:.1f}\\% \\\\"
        )
    (LATEX_GEN / "table_exp20_diversity_floor.tex").write_text("\n".join(div_lines) + "\n")

    # Runtime + Ablation summary table
    rt_lines = []
    for _, row in df_rt.iterrows():
        rt_lines.append(f"{row['method']} & {int(row['K'])} & {int(row['n_rows']):,} & {row['median_ms']:.2f} ms \\\\")
    (LATEX_GEN / "table_exp20_runtime.tex").write_text("\n".join(rt_lines) + "\n")


def main() -> None:
    df_main = pd.read_csv(RES20 / "exp20_all_benchmarks_24regimes.csv")
    df_div = pd.read_csv(RES20 / "real_diversity_floor_summary.csv")
    df_cur = pd.read_csv(RES20 / "real_scaling_curves.csv")
    df_ab = pd.read_csv(RES20 / "exp20_hbp_ablations.csv")
    df_anc = pd.read_csv(RES20 / "real_anchor_floor_estimation.csv")
    df_rt = pd.read_csv(RES20 / "exp20_runtime_scaling.csv")

    make_fig1_showdown(df_main)
    make_fig2_diversity_and_pareto(df_main, df_div, df_cur)
    make_fig3_ablations_and_elite(df_ab, df_anc)
    write_latex_tables(df_main, df_div, df_ab, df_rt)
    print("Generated all 3 Exp 20 300-DPI figures and 5 LaTeX tables cleanly!")


if __name__ == "__main__":
    main()
