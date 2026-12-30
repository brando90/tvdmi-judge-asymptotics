# Experiment 25 Live Results Ledger

**Status:** RUNNING (started `12-29-2026 19:26 CST`; `$0.00` paid API spend)
**Last updated:** 12-29-2026 19:26 CST
**Companion Google Doc (Rule 92):** <https://docs.google.com/document/d/1No5yEhPoQYr3f-jQCng2O1orzcTIa5ztBlvEna7B_fM/edit>

## Phase Table

| Phase | Description | Status | Evidence / Numbers |
|---|---|---|---|
| P0 | Live SNAP + Sherlock GPU audit & `mercury2` hardware preflight | DONE | `0/24` empty 80 GB+ SNAP GPUs (`skampere1/2/3` 24/24 busy; `ilc` no `infolab` assoc + 20+ queued); Sherlock `64` job entries (~100 tasks) pending at `gpu` QOS cap. Found `8/10` empty RTX A4000 GPUs (`GPUs 2..9`, `128 GB` free VRAM) on free-GPU host `mercury2` with cached `Qwen/Qwen2.5-7B-Instruct` (`2.21s`/step on 2x A4000, peak `11.22 GB`/GPU, left-pad explicit `position_ids` `bf16` TV diff `0.0184` vs. `0.651–0.974` unaligned). |
| P1 | Pre-registration freeze (`PREREG.md` + `ICML2027_PREREGISTRATION_AND_FORM_ANSWERS.md`) & Lean 4 Module #10 (`SphereContractionAndSign.lean`) | IN PROGRESS | Committing `PREREG.md` to `origin/main` prior to Studies 25-A/B/C execution; verifying `151/151` Lean 4.29.0 theorems (`0 sorry`). |
| P2 | Study 25-A (All-8-Benchmark Sub-Threshold Clone & `CR-Block-ICC BLUE` Suite, `28,133` items) & Study 25-B (Exact Integer Sybil $F_a \in \{1..12\}$, 5 seeds) | PENDING | Awaits `PREREG.md` commit on `origin/main`. |
| P3 | Study 25-C (3-Seed `Qwen/Qwen2.5-7B-Instruct` Live Online GRPO Sweep on `mercury2` GPUs `2..7`, `21` policies, `4,200` held-out test gens) | PENDING | Awaits `PREREG.md` commit on `origin/main`. |
| P4 | Manuscript update (`main.pdf` strict 8p body + `main_arxiv.pdf`), Rule 93 `mega_tech_report.pdf`, Ranked `README.md`, Honest Venue/Award Assessment | PENDING | Awaits P2 + P3 verified CSV/JSON artifacts. |
| P5 | Deterministic verification (`verify_numbers.py` + `pytest` + `git diff --check`) + Light QA (`agy` `gemini-4-carbon-high`, `1 model, 1 stage`) + `agent-sync` + Companion Doc + `[RUN DONE]` email | PENDING | Awaits P4 build. |

**TLDR-end:** [tvdmi-judge-asymptotics: wave-2-derisking] Completed live cluster audit (`8` empty RTX A4000s on `mercury2` with cached `Qwen2.5-7B-Instruct`), wrote `SphereContractionAndSign.lean` (+12 theorems -> 151 total) and pre-registration protocol `PREREG.md` before running Studies 25-A/B/C.
