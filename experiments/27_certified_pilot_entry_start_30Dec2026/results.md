# Entry into local contraction boxes · 12-30-2026

**Doc link:** [Experiment 27](https://github.com/brando90/tvdmi-judge-asymptotics/blob/main/experiments/27_certified_pilot_entry_start_30Dec2026/results.md)

**Status:** RUNNING (started 12-30-2026 19:13 CST)

**Last updated:** 12-30-2026 19:16 CST

As of 12-30-2026, **all four trajectories enter a certified neighborhood, none by the default five updates**. This proves eventual convergence for the real recurrence from four stored pilots with fixed, rounded inputs. It does not bound label error.

| Phase | Status | Evidence |
|---|---|---|
| Local proof | DONE | [Experiment 26](../26_local_contraction_certificates_start_30Dec2026/results.md), four boxes reverified |
| Entry | DONE | [All 172 states](results/trajectory.csv) including the four pilots, [summary](results/entry.json) |
| Review | IN PROGRESS | [Procedure frozen at 62edf44](PREREG.md) |

| JudgeBench | Entry step | Previous distance ≥ | Radius | Entry distance ≤ |
|---|---:|---:|---:|---:|
| GPT-4o clean | 30 | 7.646 × 10⁻⁸ | 2⁻²⁴ | 4.951 × 10⁻⁸ |
| GPT-4o flooded | 27 | 8.606 × 10⁻⁸ | 2⁻²⁴ | 4.511 × 10⁻⁸ |
| Claude-3.5 clean | 89 | 1.076 × 10⁻⁶ | 2⁻²⁰ | 9.389 × 10⁻⁷ |
| Claude-3.5 flooded | 22 | 1.697 × 10⁻⁶ | 2⁻²⁰ | 8.955 × 10⁻⁷ |

Distances are maximum absolute coordinates relative to the stored center in each panel’s own basis. Arb interval arithmetic at 2,048 bits proved strict exclusion at every earlier step and strict inclusion at entry. No precision retries. Each subsequent iterate stays in the box and converges to its unique fixed point. Entry times depend on the selected boxes. Earlier iterates may already be accurate. These are deterministic results, so sampling intervals and p-values do not apply.

**Provenance.** The plan printed the input digest with an extra leading zero (65 hex digits). The first guard stopped before propagation. The runner uses the same integer in 64 digits and checks the unchanged file from dbf9da5. No data or analysis settings changed. This follow-up was motivated by the earlier local results. It uses no new labels, training or paid calls. Local CPU, $0.00.

**TLDR-end:** [tvdmi-judge-asymptotics: Wave 3] Four fixed-panel convergence certificates. No five-step guarantee.
