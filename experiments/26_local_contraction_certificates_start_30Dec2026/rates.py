"""Replay the prespecified inequalities. No resampling or refitting."""
import csv
import hashlib
from pathlib import Path

SOURCE = next(Path(__file__).resolve().parents[1].glob("25_*/results/exp25d_*16panels.csv"))
HASH = "ba34faf060352469f482eb4fdf73a256359d244adfebd071bc501df74e680a46"


def read_archive():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != HASH:
        raise ValueError("Study 25-D input changed")
    with SOURCE.open() as f:
        return list(csv.DictReader(f))


def predictions():
    for row in read_archive():
        e = [float(row[k]) for k in ("e0_pilot_to_fp", "e5_iter5_to_fp", "e10_iter10_to_fp")]
        for key in ("rho_coupled", "norm2_coupled"):
            L = float(row[key])
            for rule, power, factor in [("original", 1, (.5+.5*L)/(1-e[0]**2/2)),
                                         ("hemisphere", 2, .5+.5*L**2)]:
                for t in (0, 1):
                    bound, observed = factor**5 * e[t]**power, e[t+1]**power
                    yield dict(benchmark=row["benchmark"], regime=row["regime"], proxy=key,
                               rule=rule, start_step=5*t, factor=factor, predicted_max=bound,
                               observed=observed, excess=observed-bound,
                               violation=factor >= 1 or observed-bound > 1e-8)


def summarize(rows):
    result = {}
    for rule, key in sorted(set((r["rule"], r["proxy"]) for r in rows)):
        group = [r for r in rows if (r["rule"], r["proxy"]) == (rule, key)]
        bad = [r for r in group if r["violation"]]
        result[rule+"_"+key] = dict(panels=len({(r["benchmark"], r["regime"]) for r in bad}),
                                    windows=len(bad), worst=max(group, key=lambda r: r["excess"]))
    return result
