# Experiment 27 analysis plan · 12-30-2026

**Doc link:** [Plan](https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/27_certified_pilot_entry_start_30Dec2026/PREREG.md)

**TLDR:** Test entry from the pilot on four exact, fixed coefficient problems. This new question arose from Experiment 26.

As of 12-30-2026. The local boxes and their exclusion of the initial pilots are known from dbf9da5. The earlier 400-step center estimates are known too. This is a prospective computational proof attempt motivated by those findings. It is neither independent corroboration nor an amendment of Experiment 26.

## Inputs and hypothesis

H27 predicts certified entry within 200 updates on **all four** rounded problems. Use Experiment 26 inputs.json (SHA-256 0aa3eab9b2a81a8ec90b4bac5783ef9f33493568030332c768f353626879bf263), the exact dyadic pilot, Gram matrix, orientation anchor, basis and center for each case. Reverify the largest passing box in each case, j = 24 for GPT-4o clean and flooded and j = 20 for Claude-3.5 clean and flooded. No other radius, alternate starts, omitted panels or tuning.

Apply the normalized map in Experiment 26 from step zero, using loading clip 0.95 in the first update only and 0.96 thereafter. Keep the same p = 6, guard >0.985, damping 1/2, variance floor 0.10 and precision mixing 0.75. Use outward-rounded Arb ball propagation from the stored pilot at 2048 bits. If inconclusive, restart from that same pilot at 4096 and then 8192 bits. Fail closed on indeterminate branches or denominators. At each step enclose the maximum absolute coordinate of the centered iterate in the stored basis. Report the first certified strict entry (upper bound below radius), the previous lower bound, and whether all earlier iterates are provably outside. Stop that panel upon entry. Unresolved panels at the limit count against H27. Report entry by step five separately, without inferring prediction accuracy.

## Scope and form

CPU, one math thread, no paid calls, no new judge scores, models, prompts, training, decoding, random draws, human subjects or samples. Exact deterministic inequalities on four named cases have no sampling p-values, confidence intervals or multiple-comparison correction. No claim about the binary64 trajectory, unrounded inputs, other panels or held-out performance. The paper's ICML 2027 p-hacking answer remains **Yes** because earlier studies use simulations, including clone attacks. This follow-up uses only frozen inputs. No public prospective registration claimed.
