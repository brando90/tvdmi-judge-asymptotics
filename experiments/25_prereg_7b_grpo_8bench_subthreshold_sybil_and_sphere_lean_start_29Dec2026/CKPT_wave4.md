# Checkpoint: Study 25-C Wave 4 launch · 12-30-2026

**Doc link:** <https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/CKPT_wave4.md>

## Completed · 12-31-2026 15:33 CST

**Study 25-C status · 12-31-2026.** Complete at `54d09d7`. 21/21 policy evaluations and 4,200/4,200 held-out outcomes. 0/4 primary comparisons were confirmed. See [results.md](results.md).

All three seeds finished. The classifier rated 68.00% of outputs positive with power-six weighting, 70.33% with equal weighting and 73.50% with the base model. The study did not establish superiority over all four comparators. The independent calculation reproduced the four adjusted comparisons and both secondary outcomes. No further dispatch. The first attempt and its logs remain separate.

The sections below record the launch and recovery in reverse chronological order.

## Training snapshot · 12-31-2026 15:14 CST

At 15:11 CST, mercury2 started supervisor 2925573 and seed workers 2926324, 2926325 and 2926326 from [01798c9](https://github.com/brando90/tvdmi-judge-asymptotics/commit/01798c9). The driver SHA-256 is `31ae86242caa2dec1c602608c379e13a5b049f043de59d62ebc181315a139496`. The recovery wrapper redirects output and records each exit code. Each seed passed calibration and the first ten optimizer steps. Memory was about 9 to 12 GiB per GPU in training. The first attempt stopped before the first optimizer step. No completed seed from that attempt was discarded or combined with this run. The analysis still requires exactly 4,200 distinct seed-policy-prompt rows.

## Study 25-C recovery · 12-31-2026 15:10 CST

The 15:04 CST run passed calibration for all three seeds. All failed on the first gradient forward pass in sequence scoring with CUDA out of memory before an optimizer update. That attempt produced no complete seed files. Original logs and the stopped supervisor remain under out/ and coord-1231/. No hypothesis tests ran.

The new scorer evaluates two rows at a time after generation. It recomputes activations during backpropagation and concatenates log probabilities in original order before the single 24-completion loss and optimizer step. This changes memory use and can affect floating-point rounding. It preserves the same sampled groups, model precision, reward calculation, seeds, full update size, objectives and analysis. The rollout suite passed 5/5, including a fixed toy comparison of scores and gradients against dense evaluation. This test does not establish identical 7B training trajectories.

The one recovery attempt uses the same device pairs, offline caches and 12-hour cap as below. The new session is `tvdmi-25c-1231b`. Under the original scratch directory, read `coord-1231b/status.json`, `coord-1231b/worker.log` and `coord-1231b/out/seed_*.log`. Stop with `tmux send-keys -t tvdmi-25c-1231b C-c`. No automatic retry. Each process owns one seed. Only the parent can aggregate after all three succeed.

## Coordinator recovery on 12-31-2026 15:03 CST

Compel released its devices. The frozen [plan](PREREG.md) is unchanged. The driver is the existing [three-seed runner](run_exp25_qwen7b_grpo.py) at d5e7561 with SHA-256 `4bdebf13944219190088289d7b8f189d5d0d59675545e82c2a2bd59f31ce5fd4`. The local rollout tests passed 4/4. On mercury2, the IMDB dataset and all six classifier caches loaded. The cached Qwen configuration lists both expected stops. SentencePiece 0.2.3 and protobuf 7.37.1 are in a private import directory. The existing environment has PyTorch 2.6.0+cu124, Transformers 5.24.1 and PEFT 0.22.0.

Codex owns recovery. This is a single bounded Python training run with three seeds, no billed calls and no model-agent retries. Mercury2 has ten RTX A4000s with 16 GiB each. The estimate is 9–16 GiB per card with intermittent generation and dense training. The policy alone takes about 14 GiB, so each seed needs two devices including classifiers and activations. Pairs 0/2, 3/4 and 5/6 serve 42, 137 and 2026 respectively. Wall time is uncertain, capped at 12 hours. Local and shared free space measured 224 and 363 GiB. The low percentage warnings were checked against the cached inputs and under 1 GiB expected output of tables, logs and metadata. The Claude configuration check is unrelated to this Python run.

The session is `tvdmi-25c-1231` in `/dfs/scratch0/brando9/tvdmi_exp25_grpo`. Read `coord-1231/status.json` and `coord-1231/worker.log` before taking any action. The supervisor checks the child process, time limit and final artifacts. Never start a second writer. The launch requires an empty output directory and six empty devices. Stop with `tmux send-keys -t tvdmi-25c-1231 C-c` on mercury2. The supervisor owns the completion email. No human decision required.

## Earlier status at the Wave 4 cutoff · 12-30-2026

- **Created:** 12-30-2026 23:26 PST
- **Last updated:** 12-30-2026 23:35 PST
- **Goal:** Run the frozen Study 25-C three-seed Qwen2.5-7B-Instruct online GRPO sweep with the corrected runner.
- **What ran:** Capacity audit and a staged runner. Launch aborted before any training step.
- **Results:** none at this cutoff. Evidence was 0/21 evaluations and 0/4,200 held-out generations as of 12-30-2026.
- **Capacity at the cutoff:** At 12-30-2026 23:35 PST, mercury2 10/10 A4000s were occupied by Compel Experiment 10 at 15,626 MiB and 99–100% utilization. skampere1/2/3 had 0 idle 80 GB+ GPUs. mercury1 had 10/10 occupied. skampere2 GPU 5 held `train_e29.py` at 5,161 MiB and 0% utilization and was left untouched. The corrected runner was staged on mercury2 (`sha256 4bdebf13944219190088289d7b8f189d5d0d59675545e82c2a2bd59f31ce5fd4`). No tvdmi GPU job was running at that cutoff.
- **Contingency plan at the cutoff:**
  1. Recheck SNAP occupancy. Launch only if at least six empty A4000s or one idle 80 GB+ GPU appear, without touching Compel or rl-4-code-verification jobs.
  2. Harvest with the Wave 4 worker only after all three seeds finish.
- **Brando to-do:** none

## Historical capacity · 12-30-2026 23:35 PST

| Host | Idle eligible devices | Notes |
|---|---|---|
| skampere1 A100 80 GB | 0/8 | All occupied |
| skampere2 H200 | 0/8 | GPU 5 has 5,161 MiB and 0% util from `train_e29.py`; not idle |
| skampere3 B200 | 0/8 | All occupied |
| mercury1 A4000 | 0/10 | All occupied |
| mercury2 A4000 | 0/10 | All 10 at 15,635 MiB from Compel Experiment 10 |
| Sherlock | pending jobs | No new Sherlock launch |

## Log

- 12-30-2026 23:26 PST -- Wave 4 started. Pulled origin/main at 8318cf7. Study 25-C was unrun at that snapshot. A4000 launch planned.
- 12-30-2026 23:27 PST -- Corrected runner staged. Launch aborted: Compel filled mercury2 GPUs 0–9.
- 12-30-2026 23:35 PST -- Rechecked all SNAP hosts. Still 0 eligible idle GPUs. CPU Experiment 28 started as the next derisk.
- 12-31-2026 15:03 CST -- Verified the frozen worker, dependencies, hardware and empty output directory. No new score yet.
