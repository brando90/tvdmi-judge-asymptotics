"""Propagate the exact real recurrence from the pilot using rigorous Arb enclosures."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

from flint import arb, arb_mat, ctx

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parent / "26_local_contraction_certificates_start_30Dec2026"
sys.path.insert(0, str(LOCAL))
from certify import Unresolved, column, norm_inf, require, upper, verify_case

INPUT = LOCAL / "results/inputs.json"
# The freeze rendered the same integer with one extra leading zero (65 hex digits).
# Compare the canonical 64-digit SHA-256 of the exact dbf9da5 file.
SHA256 = "aa3eab9b2a81a8ec90b4bac5783ef9f33493568030332c768f353626879bf263"


def advance(G, anchor, w, first):
    """Direct value enclosure, independent of Experiment 26 derivative implementation."""
    def normalize(u):
        s = (u.transpose()*G*u)[0, 0]
        require(s > 0, "normalization")
        return u / s.sqrt()

    def larger(a, b):
        if a > b:
            return a
        require(b > a, "max branch")
        return b

    x = normalize(w)
    h = G*x
    bound = arb(19)/20 if first else arb(24)/25
    a = column([-larger(-bound, -larger(-bound, z)) for z in h.entries()])
    # Compute the full residual Gram matrix, including its diagonal.
    residual = G - h*a.transpose() - a*h.transpose() + a*a.transpose()
    idx = range(G.nrows())
    require(all(residual[i, i] > arb(1)/10**16 for i in idx), "residual variance")
    weights = []
    for i in idx:
        mass = 1 + sum((residual[i, j]**2/(residual[i, i]*residual[j, j]))**3
                       for j in idx if j != i)
        guard = sum(abs(G[i, j]) > arb(197)/200 for j in idx)
        if guard > 1:
            mass = larger(mass, arb(guard))
        precision_den = (1 + 3*larger(1-a[i, 0]**2, arb(1)/10))/4
        require(mass > 0 and precision_den > 0, "weight denominator")
        weights.append(a[i, 0]/(precision_den*mass))
    v = column(weights)
    alignment = (anchor.transpose()*G*v)[0, 0]
    require(abs(alignment) > 0, "orientation")
    return normalize(x + normalize(v if alignment > 0 else -v))


def propagate(case, j, bits, trace):
    with ctx.workprec(bits):
        G, pilot = arb_mat(case["G"]), column(case["pilot"])
        c, inv = column(case["center"]), arb_mat(case["basis"]).inv()
        r, w = arb(2)**(-j), pilot
        all_outside, prev = True, None
        for t in range(201):
            if t:
                w = advance(G, pilot, w, first=(t == 1))
            delta = inv*(w-c)
            lo = max(x.abs_lower() for x in delta.entries())
            hi = norm_inf(delta)
            low = math.nextafter(float(lo), -math.inf)
            require(arb(low) <= lo, "lower rounding")
            trace.append(dict(panel=case["name"], regime=case["regime"], bits=bits,
                              t=t, lower=low, upper=upper(hi), outside=lo > r, inside=hi < r))
            if hi < r:
                return dict(t=t, previous_lower=prev, entry_upper=upper(hi),
                            all_previous_outside=all_outside, by_five=t <= 5)
            all_outside = all_outside and lo > r
            prev = low
        raise Unresolved("200 updates without certified entry")


def run(out):
    require(hashlib.sha256(INPUT.read_bytes()).hexdigest() == SHA256, "input hash")
    cases = json.loads(INPUT.read_text())["cases"]
    trace, results = [], []
    for case, j in zip(cases, (24, 24, 20, 20), strict=True):
        boxes = list(verify_case(case))
        best = next(row for row in boxes if row["certified"])
        require(best["j"] == j and best["pilot_out"], "local certificate")
        row = dict(panel=case["name"], regime=case["regime"], radius=best["radius"],
                   q_upper=best["q_upper"], attempts=[], entry=None)
        for bits in (2048, 4096, 8192):
            try:
                row["entry"] = propagate(case, j, bits, trace)
                row["attempts"].append([bits, "entered"])
                break
            except Unresolved as error:
                row["attempts"].append([bits, str(error)])
        results.append(row)
        print(row, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"trajectory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=trace[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(trace)
    (out/"entry.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    return results


if __name__ == "__main__":
    if not all(r["entry"] for r in run(HERE/"results")):
        raise SystemExit("H27 unresolved")
