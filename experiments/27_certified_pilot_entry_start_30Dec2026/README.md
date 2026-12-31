# Can a certified neighborhood be reached from the pilot? · 12-30-2026

**Doc link:** [Experiment 27](https://github.com/brando90/tvdmi-judge-asymptotics/tree/main/experiments/27_certified_pilot_entry_start_30Dec2026)

**TLDR:** Follow the exact real update from the stored pilot to the first certified entry into a box from Experiment 26.

As of 12-30-2026. [Plan](PREREG.md) · [Results](results.md) · [Checkpoint](CKPT_entry.md)

The paper relies on this live path to reproduce its fixed-panel entry claims.

## Offline replay

From the repository root, with Python 3.11, NumPy, python-flint 0.9.0 and pytest, run

```bash
e=experiments/27_certified_pilot_entry_start_30Dec2026
python3 "$e/entry.py"
python3 -m pytest -q "$e"
```

The runner verifies the frozen input checksum, rechecks each local certificate, then encloses the trajectory using a separate implementation of the update. The tests compare every saved bound and the earlier Git object.

Run the paper checks from the repository root with Python 3.11. Full Git history is needed for the frozen-plan and ranked commit checks. The plot also requires pandas and matplotlib.

```bash
python3 "$e/verify_wave3.py"
python3 "$e/figure.py"
make -C latex_paper/icml2027 all
```
