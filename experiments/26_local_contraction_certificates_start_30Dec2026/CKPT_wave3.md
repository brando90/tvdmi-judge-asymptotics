# Wave 3 checkpoint · 12-30-2026
Created: 12-30-2026 19:09 CST
Last updated: 12-30-2026 19:40 CST

## Goal
Check the reported rate and certify local convergence for fixed judge panels.
## What ran
Read Wave 2 (1471932), git and cluster state. Codex personal, sole writer and notifier. CPU only, one math thread, zero spend. Deadline 20:34 CST, cluster polling cutoff 19:49.
## Results
2 of 16 violations, 4 of 4 boxes, 0 of 4 pilots inside. See results.md.
## Stuck / blocked
0/24 direct 80 GB+ SNAP devices idle. All 71 A100 and 8 B200 scheduler slots allocated, no infolab account listed. Sherlock 16/16 visible H100 allocated. No TVDMI jobs or staged output. Smaller A4000s outside dispatch threshold. No server launched.
## Next steps
No live job, server, partial policy or harvest command. Experiments 26 and 27 complete.
[p 8/10] The only pending experiment is [Study 25-C](../25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/ROLLOUT_CHECKS_12-30-2026.md) on an eligible idle GPU with at least 80 GB. Use the corrected runner from b7a32ff or later. Recheck capacity and cached model settings. The old staged copy is obsolete.
## Brando to-do
None.
## Log
12-30-2026 19:09 CST -- Capacity inspected, CPU protocol ready for freeze.
12-30-2026 19:12 CST -- 72e4cbf frozen, both checks complete, 9/9 regression tests passed.
12-30-2026 19:17 CST -- Lean 4.29.0 compiled Hemisphere. Both declarations passed the axiom audit. See Experiment 27 for entry.
12-30-2026 19:27 CST -- Replay byte-identical. Figure 3 on page 8, Appendix C and technical report rebuilt.
12-30-2026 19:40 CST -- 38-input replay, 24/24 tests, 58/58 and 62/62 checks and the Wave 3 verifier passed. Stanford Claude Opus 5.5, 1 model, 1 stage, PASS. Four minor clarifications applied. All three PDFs rebuilt and verified on Drive. No active cluster jobs or paid calls.
