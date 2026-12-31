"""Check the frozen artifacts, their report and the ranked evidence index offline."""
import csv
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

ENTRY = Path(__file__).resolve().parent
LOCAL = next(ENTRY.parent.glob("26_*"))
ROOT = ENTRY.parents[1]
PAPER = ROOT / "latex_paper/icml2027"


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    for prefix, freeze in [(25, "ed625a6"), (26, "72e4cbf"), (27, "62edf44")]:
        p = next(ENTRY.parent.glob(f"{prefix}_*/PREREG.md"))
        git("merge-base", "--is-ancestor", freeze, "HEAD")
        assert git("show", f"{freeze}:{p.relative_to(ROOT)}") == p.read_bytes()
    source = LOCAL/"results/inputs.json"
    assert git("show", f"dbf9da5:{source.relative_to(ROOT)}") == source.read_bytes()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert f"SHA-256 0{digest}" in (ENTRY/"PREREG.md").read_text()
    summary = json.loads((LOCAL/"results/summary.json").read_text())
    assert all(p["e0_diff"] <= 2.2e-15 for p in summary["panels"])
    data = rows(LOCAL/"results/windows.csv")
    assert len(data) == 128
    primary = [r for r in data if (r["rule"], r["proxy"]) == ("original", "rho_coupled")]
    assert len(primary) == 32
    assert len({(r["benchmark"], r["regime"]) for r in primary}) == 16
    failures = [r for r in primary if r["violation"] == "True"]
    assert len(failures) == 2 and all(r["start_step"] == "0" for r in failures)
    for r in failures:
        for field in ("predicted_max", "observed"):
            assert f"{float(r[field]):.6f}" in (LOCAL/"results.md").read_text()
    boxes = rows(LOCAL/"results/boxes.csv")
    states = rows(ENTRY/"results/trajectory.csv")
    panels = json.loads((ENTRY/"results/entry.json").read_text())
    assert (len(boxes), len(states), len(panels)) == (36, 172, 4)
    supplement = (PAPER/"appendix_proofs_and_results.tex").read_text()
    report = next((ROOT/"latex_paper/mega_tech_report/results").glob("27_*.tex")).read_text()
    for panel, t, k, j in zip(panels, [30, 27, 89, 22], [33, 32, 5, 17], [24, 24, 20, 20], strict=True):
        def same(r):
            return (panel["panel"], panel["regime"]) == (r["panel"], r["regime"])
        trials = [b for b in boxes if same(b)]
        assert sorted(int(b["j"]) for b in trials) == list(range(12, 45, 4))
        best = max((b for b in trials if b["certified"] == "True"), key=lambda b: float(b["radius"]))
        q = float(best["q_upper"])
        rad = float(best["radius"])
        assert rad == panel["radius"] == 2**-j and q == panel["q_upper"] < 1
        assert float(best["defect_upper"]) < min((1-q)*rad, 4.2e-17)
        trace = [s for s in states if same(s)]
        assert [int(s["t"]) for s in trace] == list(range(t+1))
        assert all(float(s["lower"]) > rad for s in trace[:-1])
        assert float(trace[-1]["upper"]) < rad
        assert panel["entry"]["t"] == t and not panel["entry"]["by_five"]
        label = panel["panel"].removeprefix("JudgeBench ") + (" clean" if panel["regime"] == "Clean" else " flooded")
        line = f"{label} & {k} & $2^{{-{j}}}$ & {math.ceil(q*1000)/1000:.3f} & {t} "
        assert line in supplement and line in report, line
    readme = (ROOT/"README.md").read_text()
    index = re.findall(r"^\| (\d+) \| .*?\]\((experiments/(\d\d)_.*?)\) · .*?/commit/([0-9a-f]{40})\)", readme, re.M)
    assert [int(x[0]) for x in index] == list(range(1, 29))
    assert sorted(int(x[2]) for x in index) == list(range(28))
    for _, folder, _, commit in index:
        assert git("cat-file", "-t", f"{commit}:{folder}").strip() == b"tree"
    print("Verified three freezes, 128 rate checks, 36 boxes, 172 states, both tables and 28 ranked snapshots.")


if __name__ == "__main__":
    verify()
