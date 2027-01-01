# Experiment 30. Paired prompt changes in Study 25-C (01-01-2027)

Does the average classifier-positive rate hide offsetting changes on the same
prompt and seed under power-six weighting? This offline follow-up examines the
released numeric scores and uses the published metadata to check prompt alignment.

The [retrospective analysis plan](PREREG.md) records the inputs and methods.
See the [findings](results.md) and [aggregate results](aggregate.json).

## Reproduction

Run from this experiment directory with Python 3.10 or newer and Git
supporting `--no-lazy-fetch`. The pinned source commit and its release
objects must be present in the local repository. The script reads those
objects directly, including from a sparse checkout.

```sh
python3 -B analyze.py --check aggregate.json
python3 -B -m unittest -v test_analyze
```

Run `python3 -B analyze.py` to print the aggregate JSON. An input or
reconciliation failure exits with status 1 before emitting results.
