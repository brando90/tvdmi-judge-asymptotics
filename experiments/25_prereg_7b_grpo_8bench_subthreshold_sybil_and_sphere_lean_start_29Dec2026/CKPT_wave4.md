# Checkpoint: Study 25-C Wave 4 launch · 12-30-2026

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/CKPT_wave4.md>

- **Created:** 12-30-2026 23:26 PST
- **Last updated:** 12-30-2026 23:26 PST
- **Goal:** Run the frozen Study 25-C three-seed Qwen2.5-7B-Instruct online GRPO sweep with the corrected runner.
- **What ran:** Capacity audit only. No policy trained yet.
- **Results:** none yet. Wave 3 remains 0/21 evaluations and 0/4,200 held-out generations.
- **Stuck / blocked:** 0 idle GPUs with at least 80 GB. skampere2 GPU 5 holds an active rl-4-code-verification job at 0% utilization and is left untouched. mercury2 GPUs 1, 7 and 9 hold compel Experiment 10 and are left untouched.
- **Next steps:**
  1. Stage the corrected runner (`sha256 4bdebf13944219190088289d7b8f189d5d0d59675545e82c2a2bd59f31ce5fd4`) to `/dfs/scratch0/brando9/tvdmi_exp25_grpo/`.
  2. Warm auxiliary caches, then launch seeds 42, 137 and 2026 on mercury2 GPU pairs (0,2), (3,4) and (5,6).
  3. Harvest receipts and run `--aggregate-only` only after all three seeds finish.
- **Brando to-do:** none

## Capacity · 12-30-2026 23:26 PST

| Host | Idle eligible devices | Notes |
|---|---|---|
| skampere1 A100 80 GB | 0/8 | All occupied |
| skampere2 H200 | 0/8 | GPU 5 has 5,152 MiB and 0% util from `train_e29.py` seed 3; not idle |
| skampere3 B200 | 0/8 | All occupied |
| mercury1 A4000 | 0/10 | All occupied |
| mercury2 A4000 | 7/10 empty | GPUs 0,2,3,4,5,6,8 at 1 MiB. GPUs 1,7,9 held by compel |
| Sherlock | pending jobs | Existing `brando9` GPU jobs remain queued; no new Sherlock launch |

The original freeze named free SNAP mercury2 RTX A4000 GPUs. Wave 3 asked for an 80 GB card because those A4000s were busy. They are free now. The corrected runner is unchanged.

## Log

- 12-30-2026 23:26 PST -- Wave 4 started. Pulled origin/main at 8318cf7. Study 25-C still unrun. A4000 launch planned.
