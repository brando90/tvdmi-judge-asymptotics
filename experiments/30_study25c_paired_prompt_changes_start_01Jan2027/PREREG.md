# Experiment 30 retrospective analysis plan (01-01-2027)

The primary Study 25-C results were already public when this plan was written.
Freeze this follow-up before computing paired changes. The diagnostic cannot
confirm a preregistered primary comparison of the original study.

## Eligibility and checks

- Use the combined 4,200 numeric observations in the Study 25-C release at
  `dbdc95ecf199aa1543307e2bb198ef8d7ea173d0` as the only outcome rows.
  Use the released seed metadata for alignment and the published summaries,
  policy table and primary hypothesis receipt for reconciliation.
- Require exactly one row per registered seed, policy and index. Seeds are
  42, 137 and 2026. The seven arms are the base model, uniform mean, naive
  singular value decomposition (SVD), guarded SVD, power six, oracle
  probability and oracle logit. Each cell has indices 0–199. Require
  finite probabilities in [0, 1], binary decisions equal to the strict
  threshold above 0.5 and finite per-token divergence values.
- Pair by index after verifying the export uses the same ordered evaluation
  prompt list for every policy within a seed and the three published
  ordered-list digests agree. The numeric table alone only proves index-set
  equality. The released runner supplies the within-seed linkage and digest
  semantics. Text-level verification is unavailable from these inputs.
- Match all 21 seed-policy threshold rates exactly and all 21 mean
  probabilities within absolute tolerance 10⁻¹². Match the seven pooled
  policy means for each endpoint to absolute tolerance 10⁻¹². Reconcile the
  four registered per-seed and pooled binary contrasts to the primary
  receipt at the same tolerance. Use its saved Holm-adjusted p-values and
  compare the frozen decision against the registered rule of all three seed
  gains positive and adjusted p ≤ 0.05. Any grid, alignment or receipt
  failure stops the analysis with an aggregate error.

## Estimands and interpretation

- Compare power six with each of the four registered comparators in the
  primary family: uniform mean, naive SVD, guarded SVD and the base model.
  Each contrast has 200 paired rows per seed, or 600 paired rows total.
  Define a gain as power six positive and comparator nonpositive, and a loss
  as the reverse. Report counts for gains, losses and both types of ties
  per seed and pooled. The net is (gains − losses)/600. Both gains and
  losses are evidence of offsetting changes, even when the net differs
  from zero. The discordant share is (gains + losses)/600.
- For each prompt and endpoint, take the sign of the power-six minus
  comparator difference in each seed. Count all ties, gain-only with at
  least one gain, loss-only with at least one loss, and mixed directions.
  Also report the subsets with three gains or three losses. For each seed
  pair, report equal sign counts over all 200 prompts and same-direction
  counts among prompts with nonzero changes in both seeds. Equality in
  released probability values is the only probability tie.
- For endpoint sensitivity, report per-seed and pooled mean differences
  using the released positive-class probabilities, and the pooled
  probability contrast minus the pooled binary contrast. Compare
  directions numerically, including a zero. Only the binary endpoint
  contributes to the frozen 0/4 confirmation count.
- Use 10,000 joint bootstrap replicates of 200 prompt blocks sampled with
  replacement, retaining all three seeds and all policies per sampled
  prompt. Use the same sampled indices for all comparators and endpoints
  in each replicate. Initialize the standard-library random generator
  with 250601 and draw indices as the integer part of a uniform random
  draw multiplied by the number of prompts. Report pointwise 95%
  percentile intervals with linear interpolation for the net decision
  difference, gain rate, loss rate, discordant share, mean probability
  difference and endpoint shift. Agreement counts describe the observed
  prompts. Intervals assume exchangeable prompt blocks and condition on
  the three fitted seeds. The release cannot check source-review
  clustering, quantify seed-population or decoding variability, recover
  human judgments, or evaluate transfer to another classifier or task.

The analyzer produces aggregate counts and rates only. There is no new
scoring, training, human preference estimate, or change to a primary result.
