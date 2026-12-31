# Checkpoint: Study 25-C Wave 4 launch · 12-30-2026

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/CKPT_wave4.md>

- **Created:** 12-30-2026 23:26 PST
- **Last updated:** 12-30-2026 23:35 PST
- **Goal:** Run the frozen Study 25-C three-seed Qwen2.5-7B-Instruct online GRPO sweep with the corrected runner.
- **What ran:** Capacity audit and a staged runner. Launch aborted before any training step.
- **Results:** none. Evidence remains 0/21 evaluations and 0/4,200 held-out generations.
- **Stuck / blocked:** At 12-30-2026 23:35 PST, mercury2 10/10 A4000s are occupied by Compel Experiment 10 at 15,626 MiB and 99–100% utilization. skampere1/2/3 have 0 idle 80 GB+ GPUs. mercury1 10/10 occupied. skampere2 GPU 5 still holds `train_e29.py` at 5,161 MiB and 0% utilization; left untouched. Corrected runner is staged on mercury2 (`sha256 4bdebf13944219190088289d7b8f189d5d0d59675545e82c2a2bd59f31ce5fd4`). No tvdmi GPU job is running.
- **Next steps:**
  1. Recheck SNAP occupancy. Launch only if at least six empty A4000s or one idle 80 GB+ GPU appear, without touching Compel or rl-4-code-verification jobs.
  2. Harvest with the Wave 4 worker only after all three seeds finish.
- **Brando to-do:** none

## Capacity · 12-30-2026 23:35 PST

| Host | Idle eligible devices | Notes |
|---|---|---|
| skampere1 A100 80 GB | 0/8 | All occupied |
| skampere2 H200 | 0/8 | GPU 5 has 5,161 MiB and 0% util from `train_e29.py`; not idle |
| skampere3 B200 | 0/8 | All occupied |
| mercury1 A4000 | 0/10 | All occupied |
| mercury2 A4000 | 0/10 | All 10 at 15,635 MiB from Compel Experiment 10 |
| Sherlock | pending jobs | No new Sherlock launch |

## Log

- 12-30-2026 23:26 PST -- Wave 4 started. Pulled origin/main at 8318cf7. Study 25-C still unrun. A4000 launch planned.
- 12-30-2026 23:27 PST -- Corrected runner staged. Launch aborted: Compel filled mercury2 GPUs 0–9.
- 12-30-2026 23:35 PST -- Rechecked all SNAP hosts. Still 0 eligible idle GPUs. CPU Experiment 28 started as the next derisk.
