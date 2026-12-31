# When does judge refinement converge? · 12-30-2026

**Doc link:** [Experiment 26](https://github.com/brando90/tvdmi-judge-asymptotics/tree/main/experiments/26_local_contraction_certificates_start_30Dec2026)

**TLDR:** A derivative at a late iterate need not bound earlier updates. We test the previous rate prediction and seek a checkable local guarantee for the actual damped iteration.

As of 12-30-2026. [Frozen plan](PREREG.md) · [Results](results.md) · [Checkpoint](CKPT_wave3.md)

The manuscript and its regression tests depend on the certificates at this path. Keep this folder live.

## Reproduce from the repository root

Use Python 3.11 with NumPy, pytest and python-flint 0.9.0. The default replay uses only stored inputs. Arb performs the interval checks at 192 bits.

```bash
d=experiments/26_local_contraction_certificates_start_30Dec2026
python3 "$d/run.py"
python3 -m pytest -q "$d"
```

To reconstruct the inputs, extract the outputs directory of [JudgeBench at the pinned revision](https://github.com/ScalerLab/JudgeBench/tree/e2c52c284e735e139b3daa61c206ee208f36c461/outputs) and run `python3 "$d/run.py" --raw /path/to/outputs --out /path/to/new-directory`. Compare all 38 file hashes against inputs.json. Floating point eigensolvers can choose different coordinate bases. The exact certificate concerns the stored binary64 problem. No external downloads occur in the default replay.
