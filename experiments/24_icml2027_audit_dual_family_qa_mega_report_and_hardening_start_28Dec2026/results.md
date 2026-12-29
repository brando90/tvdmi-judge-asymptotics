# Experiment 24 Live Results Ledger

**Status:** COMPLETE (`12-28-2026 19:26 CST`, started `12-28-2026 18:45 CST`; `$0.00` paid API spend)
**Last updated:** 12-28-2026 19:26 CST
**Companion Google Doc (Rule 92):** <https://docs.google.com/document/d/1No5yEhPoQYr3f-jQCng2O1orzcTIa5ztBlvEna7B_fM/edit>

## Phase Table

| Phase | Description | Status | Evidence / Numbers |
|---|---|---|---|
| P0 | Live SNAP + Sherlock GPU availability audit | DONE | SNAP `0/44` empty GPUs (`0/24` empty 80 GB+: `skampere1` 8/8 A100, `skampere2` 8/8 H200, `skampere3` 8/8 B200; `mercury1/2` 20/20 A4000); Sherlock `gpu` QOS at `100/100` (~50+ sibling jobs queued). Optional 7B GPU sweep deferred per no-crowding guardrail. |
| P1 | Opposite-family independent ICML 2027 SAC QA (`personal-codex` `gpt-6.3-astra high`) | DONE | `qa_logs/codex_ac_qa_pre_12-28-2026.txt`: graded pre-fix `e9fad09` at `4.0/10` (ICML `2/6` Reject) and identified `8` critical blockers (`C1–C8`) + `12` major findings (`M1–M12`). |
| P2 | Decisive 11-method `Pref-Sets` sub-threshold clone ablation & C2 counterexample (`run_exp24_decisive_ablations.py`) | DONE | `22,775` pairs (`4` human benchmarks): `CR-Guard-Only SVD` (`0.6666`) & `CR-Dedup(0.985)+EM` (`0.6818`) match above $\rho=0.985$ but collapse (`0.381–0.413`) on sub-threshold clones ($\rho_{\mathrm{clone}}\in[0.75, 0.97]$), whereas **guard-free `CR-HBP-SRB (no guard, p=6)`** holds **`0.672–0.716` (`+28–32` pp)** and Stage 2 beats Stage-1 `CR-Pilot Only` by **`+2.03` pp clean** (`0.7025` vs `0.6821`). C2 counterexample confirmed ($\lambda_{\min}=0.15$, $\sum a_j/m_j=+0.1822>0$, $a^\top v_0=-0.6340$, $a^\top w=-1.4433$). |
| P3 | Reconcile `C1–C8` & `M1–M12` in ICML 2027 paper + PDF hardening | DONE | Withdrew buggy Exp 23 single-seed GPT-2 GRPO (`C6`); fixed all math/scope claims (`C1–C5`), captions/related work (`M1–M12`), added AI Disclosure (p. 9), regenerated `fig1`–`fig5` + `exp13`–`exp15` (`0` Type 3 fonts), removed negative `\vspace`, fixed Page-9 `Table 3` float spill (`Table 3` on p. 8, `Impact Statement` + `AI Disclosure` + `References` on p. 9), `0` Overfull hboxes, `0` undef refs, `0` anonymity leaks. |
| P4 | Rule 93 `mega_tech_report.pdf` + `verify_numbers.py` + `pytest` + Honest Assessment + Ranked `README.md` | DONE | `latex_paper/mega_tech_report/mega_tech_report.pdf` (`15` pp, `12` chronological results, `0` Type 3 fonts); `verify_numbers.py` **`54/54 PASS`** (incl. zero p.9 float spill & AI Disclosure); `pytest` **`4/4 PASS`**; `docs/HONEST_ICML2027_READINESS_AND_AWARD_ASSESSMENT_12-28-2026.md` (**ICML 2027 `6.0–6.5/10` ~40%–55% Accept; TMLR `8.0–8.5/10` ~85%–92% Accept; Best Paper Award NO `<0.1%`**). |
| P5 | Post-fix `agy` (`gemini-4-carbon-high`) QA + final reflow fix + Companion Doc + `origin/main` push + `agent-sync` + `[RUN DONE]` email | DONE | `qa_logs/agy_carbon_postfix_12-28-2026.txt` verified all scientific `C1–C7`/`M1–M12` fixes and caught Page-9 `Table 3` float spill (`C8`), which was immediately reflowed onto Page 8 and verified by `verify_numbers.py` (`54/54 PASS`). |

**TLDR-end:** [tvdmi-judge-asymptotics: exp24-hardening-and-dual-qa] Closed all 8 opposite-family Codex ICML 2027 SAC blockers (C1–C8) and post-fix `agy` Carbon High Page-9 float-spill catch, ran the decisive 22,775-pair sub-threshold clone ablation (+28–32 pp over Guard-Only SVD/Dedup+EM), verified `54/54` deterministic checks + `4/4` pytest + `139/139` Lean 4 theorems + `0` Type-3/overfull/leak PDFs, built the 15-page Mega Tech Report, synced Companion Doc, pushed to `origin/main`, logged to `agent-sync`, and emailed `[RUN DONE]`.
