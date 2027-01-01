# Experiment 30 results. Paired prompt changes in Study 25-C (01-01-2027)

Yes. Power-six weighting gained classifier-positive decisions on some
prompt–seed pairs and lost them on others against all four registered
comparators. The strongest example of cancellation was against both singular
value decomposition (SVD) comparators. Each had 21 gains and 18 losses in 600
pairs, leaving a net gain of 3/600 (+0.50 percentage points). The frozen primary
result remains **0 of 4 confirmations**.

The source commit is `dbdc95ecf199aa1543307e2bb198ef8d7ea173d0` on `origin/main`.
The retrospective plan was frozen at `2376232655ba82408f9fff63ed66920287acd52b`.

[Study 25-C ledger](../25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/results.md) ·
[Analysis plan](PREREG.md) · [Aggregate results](aggregate.json)

## Scientific results

A gain means power six crossed above the classifier’s positive threshold
of 0.5 relative to the comparator on the same prompt and seed. A loss is the
reverse. The observed net rate is (gains − losses)/600. Probability differences
use the released SieBERT positive-class probability on the review prefix and
continuation. Each interval is a pointwise 95% percentile interval from 10,000
paired resamples of 200 prompt blocks, carrying all policies and all three
seeds together in each draw. Changes and interval endpoints are in percentage
points. Discordance is the percentage of pairs with a gain or loss.

| Comparator | Gains | Losses | Discordant % [95% interval] | Decision difference [95% interval] | Mean probability difference [95% interval] |
|---|---:|---:|---:|---:|---:|
| Uniform mean | 14 | 28 | 7.00 [4.83, 9.33] | −2.33 [−4.67, 0.00] | −2.29 [−4.59, −0.03] |
| Naive SVD | 21 | 18 | 6.50 [4.17, 9.00] | +0.50 [−1.33, +2.50] | +0.47 [−1.33, +2.42] |
| Guarded SVD | 21 | 18 | 6.50 [4.17, 9.00] | +0.50 [−1.33, +2.50] | +0.47 [−1.33, +2.42] |
| Base model | 18 | 51 | 11.50 [8.50, 14.67] | −5.50 [−8.50, −2.50] | −5.58 [−8.52, −2.68] |

Switching to mean probability preserves all four pooled directions and changes
the estimates by at most 0.08 points. The paired 95% intervals for the
probability contrast minus the decision contrast include zero in every case.
The uniform comparison’s probability interval ends just below zero while its
decision interval ends at zero. That endpoint sensitivity is descriptive.
The binary bootstrap here uses joint draws and 10,000 replicates. Its
endpoints can differ from the registered 2,000-draw intervals in the ledger.

### Changes by seed

Each entry reports gains/losses out of 200 and decision/probability deltas
in percentage points. For both SVD comparisons, seed 137 ties on decisions
and gives power six a +0.10 point mean probability advantage.

| Comparator | Seed 42 gains/losses | Decision / probability | Seed 137 gains/losses | Decision / probability | Seed 2026 gains/losses | Decision / probability |
|---|---:|---:|---:|---:|---:|---:|
| Uniform mean | 4/6 | −1.00 / −0.98 | 8/13 | −2.50 / −2.39 | 2/9 | −3.50 / −3.50 |
| Naive SVD | 10/8 | +1.00 / +0.83 | 8/8 | 0.00 / +0.10 | 3/2 | +0.50 / +0.49 |
| Guarded SVD | 10/8 | +1.00 / +0.83 | 8/8 | 0.00 / +0.10 | 3/2 | +0.50 / +0.49 |
| Base model | 6/16 | −5.00 / −5.18 | 7/17 | −5.00 / −4.86 | 5/18 | −6.50 / −6.71 |

### Agreement across seeds

Each row classifies all 200 prompts by the signs of the three paired
differences. Gain-only and loss-only allow ties in some seeds. The last two
columns count the subsets with that direction in all three seeds.

| Endpoint | Comparator | All tied | Gain-only | Loss-only | Mixed directions | All three gain | All three lose |
|---|---|---:|---:|---:|---:|---:|---:|
| Decision | Uniform mean | 164 | 12 | 23 | 1 | 0 | 0 |
| Decision | Naive SVD | 170 | 13 | 11 | 6 | 1 | 0 |
| Decision | Guarded SVD | 170 | 13 | 11 | 6 | 1 | 0 |
| Decision | Base model | 150 | 11 | 34 | 5 | 0 | 2 |
| Probability | Uniform mean | 1 | 33 | 72 | 94 | 6 | 17 |
| Probability | Naive SVD | 2 | 57 | 50 | 91 | 9 | 4 |
| Probability | Guarded SVD | 2 | 57 | 50 | 91 | 9 | 4 |
| Probability | Base model | 2 | 19 | 65 | 114 | 7 | 28 |

The high binary sign agreement includes many shared ties. For either SVD
comparator on seeds 42 and 137, 174/200 decision signs matched. Among the
six prompts that changed in both seeds, two moved in the same direction.
Probability differences reversed direction across seeds on 91–114 of 200
prompts, depending on the comparator. The [JSON](aggregate.json) gives both
agreement denominators for every seed pair and endpoint.

### Grid, alignment and frozen results

All 4,200 rows matched the 3 × 7 × 200 grid and the strict classifier threshold.
The released runner passes the same ordered test list to every policy at a
given seed and exports its position as the index. All three release metadata
receipts match for the digest of that ordered list. These two checks support
pairing policies and seeds by prompt. Direct text-level identity and possible
source-review clustering could not be checked from the release.

All 21 seed-policy rates matched exactly. All 21 seed-policy probability
means and seven pooled means for each endpoint matched within 10⁻¹² on the
0–1 scale. The four pooled and twelve per-seed primary contrasts matched the
frozen receipt at that tolerance. Combining the observed directions with the
saved adjusted p-values reproduced 0/4 confirmations.

| Policy | Seed 42 positive % | Seed 137 positive % | Seed 2026 positive % | Pooled positive % |
|---|---:|---:|---:|---:|
| Base model | 72.00 | 74.50 | 74.00 | 73.50 |
| Uniform mean | 68.00 | 72.00 | 71.00 | 70.33 |
| Naive SVD | 66.00 | 69.50 | 67.00 | 67.50 |
| Guarded SVD | 66.00 | 69.50 | 67.00 | 67.50 |
| Power six | 67.00 | 69.50 | 67.50 | 68.00 |
| Oracle probability | 76.00 | 77.00 | 77.50 | 76.83 |
| Oracle logit | 79.00 | 77.50 | 77.00 | 77.83 |

This is an exploratory analysis of reused classifier scores. The intervals
assume exchangeable prompt blocks and condition on these three trained seeds
and one scored continuation per policy, seed and prompt. Seed-population
variability, decoding variability and transfer to other classifiers or tasks
are unmeasured. Human preference was unmeasured.

## Implementation verification

The analyzer reproduced [aggregate.json](aggregate.json) byte for byte
from the pinned release. The standard-library suite passed 21/21 tests on
synthetic data. It covers input rejection, frozen table reconciliation, exact
threshold semantics, paired counts, sign agreement and joint resampling.
There is no remaining input gate for this offline calculation.

```sh
python3 -B analyze.py --check aggregate.json
python3 -B -m unittest -v test_analyze
```
