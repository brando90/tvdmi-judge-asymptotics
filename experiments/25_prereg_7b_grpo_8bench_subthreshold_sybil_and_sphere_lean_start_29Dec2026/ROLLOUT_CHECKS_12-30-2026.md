# Study 25-C implementation checks · 12-30-2026

**Doc link:** [Plan at ed625a6](https://github.com/brando90/tvdmi-judge-asymptotics/blob/ed625a6/experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/PREREG.md)

**Study 25-C status · 12-31-2026.** Complete at `54d09d7`. 21/21 policy evaluations and 4,200/4,200 held-out outcomes. 0/4 primary comparisons were confirmed. See [results.md](results.md).

**TLDR:** As of 12-30-2026, the runner overrode a sampling penalty and masked both stop tokens. At that snapshot, no policy had been trained or evaluated in the three-seed study. The earlier hardware smoke check used the older code.

The [published Qwen configuration](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/generation_config.json) sets repetition penalty 1.05 and lists stop tokens 151645 and 151643. The original runner set temperature, top-p and top-k while leaving that penalty implicit. It also masked completions only after the tokenizer's single end token. A penalty would change the sampling distribution relative to the logits used in the loss. Finishing with the second stop token could count subsequent batch padding in the loss. The launch procedure required verifying the cached configuration on the allocated host.

The [runner](run_exp25_qwen7b_grpo.py) sets the neutral penalty 1.0 on every path. It uses the loaded model's complete stop list for generation and masking, retains the sampled stop in the loss, removes it from classifier text and records the settings per seed. Masked preflight passes now use explicit positions. Analysis checks all 4,200 distinct seed, policy and prompt keys, matched test ordering across seeds and consistency of saved classifier decisions. For binary outcomes it ranks exact win counts, equal to the specified prompt means times three, to preserve signed-rank ties. Effect sizes and bootstrap intervals still use means. No change to the plan, policy arms, endpoints, seeds or stopping rule.

The table below is the 12-30-2026 implementation snapshot.

| Check | Expected | Observed | Status | Evidence |
|---|---|---|---|---|
| Qwen sampling | Unmodified, one beam, 28-token limit | Explicit 1.0 penalty and both stop IDs | Pass | Configuration fixture |
| Loss and text | Include only the first stop in the loss, none in the text | Both stops, immediate stop and length limit covered | Pass | Literal token fixtures |
| Pairing | Reject missing or repeated seeds, missing prompts, misaligned summaries and prefix order | Invalid fixtures rejected | Pass | Constant placeholders, no significance tests |
| Base and adapter | Left-padding TV below 0.03 and equal base/reset logits | Pending at the 12-30-2026 snapshot | Skip | No eligible idle GPU |
| Training and evaluation | 3 seeds, 7 policies, 200 held-out prompts | As of 12-30-2026: 0 of 21 evaluations and 0 of 4,200 outcomes | Skip | No GPU launch |

The 12-30-2026 launch procedure called for one run per seed (42, 137, 2026) on an eligible, preflighted host, a shared fresh output directory, and the approved policy and auxiliary caches. The `--aggregate-only` step required all three receipts. The [completed run record](results.md#reproduction-and-limits) gives the scorer revision and released artifacts. The endpoint is limited to the sentiment classifier's preference for positive text.

**Inference limit.** The 200-prompt signed-rank tests and prompt bootstrap intervals condition on the three fitted policies per arm. The design does not estimate the distribution of outcomes over fresh training seeds. Report all three seed differences and their spread alongside prompt-level uncertainty. Three positive seeds alone cannot establish significance.
