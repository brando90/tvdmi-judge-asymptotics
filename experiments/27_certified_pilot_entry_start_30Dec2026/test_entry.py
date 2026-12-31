"""Check frozen provenance, replay the propagated enclosures, verify first entry."""
import csv
import json
import re
import subprocess

import entry


def test_inputs():
    digest = re.search(r"SHA-256 ([0-9a-f]+)", (entry.HERE/"PREREG.md").read_text())[1]
    assert len(digest) == 65 and digest == "0"+entry.SHA256
    root = entry.HERE.parents[1]
    frozen = subprocess.check_output(["git", "show", "dbf9da5:"+str(entry.INPUT.relative_to(root))], cwd=root)
    assert entry.INPUT.read_bytes() == frozen


def test_entry_replay(tmp_path):
    results = entry.run(tmp_path)
    assert [r["entry"]["t"] for r in results] == [30, 27, 89, 22]
    assert results == json.loads((entry.HERE/"results/entry.json").read_text())
    assert (tmp_path/"trajectory.csv").read_bytes() == (entry.HERE/"results/trajectory.csv").read_bytes()
    with (tmp_path/"trajectory.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in results:
        group = [x for x in rows if (x["panel"], x["regime"]) == (r["panel"], r["regime"])]
        assert [int(x["t"]) for x in group] == list(range(r["entry"]["t"]+1))
        assert all(float(x["lower"]) > r["radius"] for x in group[:-1])
        assert float(group[-1]["upper"]) < r["radius"]
        assert r["entry"]["all_previous_outside"] and not r["entry"]["by_five"]
