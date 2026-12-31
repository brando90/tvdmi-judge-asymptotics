"""Appendix figure. Only plot existing receipts. No model fitting or inference."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/"latex_paper/icml2027/figures/clone_and_convergence.pdf"
OLD = next(HERE.parent.glob("25_*/results"))
NEW = next(HERE.parent.glob("26_*/results"))
teal, blue, terra, gray = "#00786E", "#29558D", "#B6401D", "#565970"
mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.fontsize": 8.1,
                     "axes.titleweight": "bold", "axes.titlesize": 11})
fig, axs = plt.subplots(2, 2, figsize=(11.8, 7.25), layout="constrained")
a, b, c, d = axs.flat
for ax in axs.flat:
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=.45, color="#CCD4DD")
    ax.spines[["left", "bottom"]].set_color("#8C97A1")

df = pd.read_csv(OLD/"exp25a_8bench_subthreshold_all.csv")
curves = df.groupby(["rho_clone", "method"]).acc.mean().unstack()
a.axvline(.985, linestyle=":", color=gray, lw=1.3)
for method, text, col, mk in [
    ("CR-HBP-SRB (no guard, p=6)", "Guard-free, p = 6", teal, "o"),
    ("CR-HBP-SRB (no guard, p=4)", "Guard-free, p = 4", blue, "s"),
    ("CR-Block-ICC BLUE", "Block-ICC", gray, "^"),
    ("CR-Dedup(0.985)+EM", "Deduplication + EM", terra, "D")]:
    a.plot(curves.index, curves[method], color=col, marker=mk, ms=4, lw=1.7, label=text)
a.set(xlabel="Target clone correlation", ylabel="Macro accuracy", ylim=(.3, .83), xlim=(.59, 1.01))
a.set_title("A   Correlated copies across eight benchmarks", loc="left")
a.legend(ncol=2, loc="upper left", frameon=False)

sybil = pd.read_csv(OLD/"exp25b_sybil_integer_summary.csv")
for protocol, lab, col, mk in [("B1_exp23_matched", "Original prototypes", blue, "o"),
                               ("B2_train_std_nonreused", "Independent latent draws", teal, "s")]:
    f = sybil[(sybil.method == "HBP-SRB") & (sybil.protocol == protocol)]
    b.errorbar(f.F_a, f["mean"], yerr=f["std"], color=col, marker=mk, ms=4,
               label=lab, lw=1.7, capsize=3)
b.axhline(.5, ls=":", color=gray)
b.set(xlabel="Adversarial families sharing 24 votes", ylabel="RewardBench 2 accuracy",
      xticks=range(1, 13), ylim=(0, .79))
b.set_title("B   The first drop below 50% depends on the attack", loc="left")
b.legend(loc="lower left", frameon=False)

rates = pd.read_csv(NEW/"windows.csv")
rates = rates[(rates.rule == "original") & (rates.proxy == "rho_coupled")]
c.plot([.00025, 1], [.00025, 1], linestyle=":", color=gray)
for t, col, marker in [(0, blue, "o"), (5, teal, "^")]:
    subset = rates[rates.start_step == t]
    c.scatter(subset.predicted_max, subset.observed, color=col, marker=marker,
              s=32, label=f"Steps {t}–{t+5}", edgecolors="white", linewidths=.5)
for r in rates[rates.violation].itertuples():
    xy = (r.predicted_max, r.observed)
    c.scatter(*xy, edgecolors=terra, facecolors="none", s=85, linewidths=1.5)
    label = "MT-Bench" if "MT-" in r.benchmark else "Summarize"
    c.annotate(label, xy, xytext=(-22, 8), textcoords="offset points", ha="right",
               color=terra, arrowprops={"arrowstyle":"-", "color":terra, "lw":.8})
c.set(xscale="log", yscale="log", xlabel="Predicted upper bound on distance",
      ylabel="Observed distance", xlim=(.00025, 1), ylim=(.00025, 1))
c.set_title("C   Two of 32 windows exceed the predicted bound", loc="left")
c.legend(loc="lower right", frameon=False)

trace = pd.read_csv(HERE/"results/trajectory.csv")
for r, col in zip(json.loads((HERE/"results/entry.json").read_text()), (blue, blue, teal, teal)):
    subset = trace[(trace.panel == r["panel"]) & (trace.regime == r["regime"])]
    clean = r["regime"] == "Clean"
    name = r["panel"].replace("JudgeBench ", "") + (" clean" if clean else " flooded")
    ratio = subset.upper/r["radius"]
    d.plot(subset.t, ratio, "-" if clean else "--", color=col, lw=1.9,
           label=f'{name} ({r["entry"]["t"]})')
    d.scatter(subset.t.iloc[-1], ratio.iloc[-1], s=23, color=col)
d.axhline(1, color=gray, linestyle=":", lw=1.1)
d.set(yscale="log", xlabel="Damped update", ylabel="Distance bound / box radius",
      ylim=(.33, 2e7), xlim=(-1, 92))
d.legend(loc="upper right", frameon=False)
d.set_title("D   Certified entry from the stored pilot", loc="left")
fig.savefig(OUT, metadata={"CreationDate": None})
