# Honest ICML 2027 Readiness & Best-Paper Award Assessment (`12-28-2026`)

**Project:** `brando90/tvdmi-judge-asymptotics` (*Asymptotic Consistency of Reference-Free Evaluation with TVD-MI Judge Ensembles*)
**Date:** 12-28-2026
**Audit Basis:** Dual-family independent QA — opposite-family `personal-codex` (`gpt-6.3-astra`, `high`, pre-fix read-only SAC audit) + post-fix `agy` (`gemini-4-carbon-high`) + deterministic Lean 4.29.0 (`139/139` theorems) / Python (`verify_numbers.py` + `pytest`) / LaTeX / `pdffonts` verification (`$0.00` paid API spend).

---

## 1. Bottom Line (Direct Answer to Brando's Honesty Prompt)

> *"Honestly, what is the state of this project? Do you think it's ready to be submitted (given the results, knowing the manuscript might need more work) to ICML 2027 (or its true target venue)? Or to be an award paper? Be as honest as possible."*

1. **Prior `8.9/10` (same-family Gemini) was inflated.** When we ran our first true **opposite-family ICML 2027 Senior Area Chair audit (`personal-codex` `gpt-6.3-astra high`)** against commit `e9fad09`, Codex graded the pre-fix paper **`4.0/10` (ICML `2/6` Reject, 1%–3% Accept)** and uncovered **8 genuine critical blockers (C1–C8)** — including a real 4-judge counterexample to Algorithm 1's heuristic sign orientation (C2), a real `position_ids` bug on left-padded GPT-2 batches in Exp 23 GRPO (TV shift `0.651–0.974`, C6), a missing `CR-Guard-Only SVD` baseline (C7), and ICML 2027 format violations (`16` Type-3 fonts, missing AI Disclosure Statement, `-16pt` `\vspace` compression, C8).
2. **After Experiment 24's surgical fixes and decisive sub-threshold ablation (this commit):**
   - **ICML 2027 Main Track:** **Genuine Borderline / Weak Accept (`6.0–6.8 / 10`, ICML `3.5–4.5 / 6`; ~40%–60% Accept probability).** Every blocking mathematical overclaim (C1–C5), buggy GPT-2 GRPO claim (C6), missing near-duplicate guard ablation (C7), and format violation (C8: `0` Type-3 fonts, `0` overfull hboxes, `0` undefined refs, `0` anonymity leaks, AI Disclosure on p. 9, strict 8-page main body) has been closed or transparently scoped. **Most importantly**, Exp 24's decisive 11-method ablation across all 4 `Pref-Sets` human benchmarks (`22,775` pairs) proved that while `CR-Guard-Only SVD` (`0.6666`) and `CR-Dedup(0.985)+EM` (`0.6818`) match `CR-HBP-SRB` (`0.6708`) above $\rho=0.985$, **both collapse catastrophically (`0.390–0.413`) on realistic sub-threshold correlated clones ($\rho_{\mathrm{clone}} \in [0.75, 0.97]$)**, whereas **guard-free `CR-HBP-SRB (no guard, p=6)` holds `0.673–0.716` (`+28–32` pp)** and Stage 2 beats Stage-1 `CR-Pilot Only` by **`+2.04` pp clean (`0.7025` vs `0.6821`)**.
   - **TMLR (True Fallback / High-Confidence Target):** **Strong Accept (`7.8–8.5 / 10`, ~85%–92% Accept probability)** — TMLR's emphasis on formal soundness, negative/boundary results, and thorough real-benchmark characterization fits this paper like a glove.
   - **ICML 2027 Spotlight / Oral / Best Paper Award:**
     - **Spotlight:** **~5%–10%**
     - **Oral:** **~1%–2%**
     - **Best Paper Award:** **NO (`< 0.1%`).**

---

## 2. Why It Is NOT a Best-Paper Award Contender (Brutal Honesty)

1. **The theory-to-algorithm gap is now honest, but still a gap:** The 139 Lean 4 theorems cleanly verify finite algebraic/TVD identities, population equicorrelated BLUE (T6), and *conditional* local contraction inequalities (T9–T11), but do **not** prove end-to-end global convergence of Algorithm 1's re-standardized empirical iterate or sign-orientation guarantees under arbitrary adversarial residual blocks (C2).
2. **Conceptual novelty is synthesis + empirical diagnosis, not a breakthrough new theorem:** The exact equicorrelated BLUE formula is classical linear estimation; Parisi SML, Jaffe et al. (2016), and Ledoit–Wolf provide strong classical antecedents. The paper's strongest original contributions are (a) quantifying severe $K_{\mathrm{eff}}^{\mathrm{var}} \approx 2.9\text{--}11.9$ collapse across `28,133` real preference items (`174` RMs + `14` frontier 2025 LLMs = `3.00` fused) and (b) demonstrating smooth power-$p$ Stage-2 block-precision resilience across sub-threshold correlated clones where near-duplicate guards fail.
3. **No corrected large-scale online RLHF demonstration yet:** Exp 23's single-seed GPT-2 sentiment GRPO had to be withdrawn due to the C6 `position_ids` / RNG bug; live cluster checks on `12-28-2026` confirmed `0/24` empty 80 GB+ SNAP GPUs and a saturated `100/100` Sherlock GPU QOS queue, so a corrected multi-seed 7B+ instruction-following GRPO sweep was responsibly deferred.

---

## 3. Summary of Opposite-Family Audit Closures (Exp 24)

| Codex Finding | Pre-Fix Status (`e9fad09`) | Post-Fix Status (Exp 24) |
|---|---|---|
| **C1** TVD-MI bridge / copying / oriented peer | Overclaimed; missing symmetric channel hyp. | **FIXED:** Added symmetric class-conditional accuracy hyp. to Thm 2.2; reframed T1 as weighted squared linear peer-contrast Gram identity; clarified oriented peer contrasts (not double-centering alone) neutralize copying. |
| **C2** T4 vs `sign(sum v0)` counterexample | Unnoticed; claimed flood-safe orientation | **FIXED & VERIFIED:** Independently reproduced 4-judge counterexample ($\lambda_{\min}=0.15$, $\sum a_j/m_j=+0.182$, $a^\top v_0=-0.634$, $a^\top w=-1.443$); scoped T4 accurately in Sec 4 & App. E. |
| **C3–C4** Oracle BLUE & conditional T9–T11 | Blurred population theorem vs deployed Alg 1 | **FIXED:** Separated population BLUE (Thm 4.4) from practical Alg 1; scoped T9–T11 explicitly as conditional/unnormalized contraction bounds; aligned Alg 1 clips (`0.95`/`0.96`). |
| **C5** Unconditional Var in T2/T6 & nonlinear T8 | Counterexamples on $S_j=Z+e_j$ and $X_1 X_2$ | **FIXED:** Changed T2/T6 to conditional error variance $\Var(\hat Z - Z \mid Z)$; restricted T8(2) to linear aggregators (or measurable-function orthogonality). |
| **C6 / M10** GPT-2 GRPO `position_ids` & RNG bug | In main body + Fig 5 + Table 6 | **WITHDRAWN FROM ICML PAPER** and transparently disclosed in App. E, README, and Mega Tech Report. |
| **C7** Missing `Guard-Only SVD` / `Dedup+EM` | Untested | **RESOLVED DECISIVELY (Exp 24):** Guard-Only SVD & Dedup+EM match above $\rho=0.985$ but collapse (`0.390–0.413`) on $\rho\in[0.75,0.97]$ where guard-free `CR-HBP-SRB` holds `0.673–0.716` (`+28–32` pp) and Stage 2 beats Stage 1 by `+2.04` pp clean. |
| **C8** Missing AI Disclosure, 16 Type-3 fonts, `-16pt` vspace, 2 overfulls | Submission non-compliant | **FIXED:** Added AI Disclosure (p. 9), `0` Type-3 fonts (`main.pdf` & `main_arxiv.pdf`), `0` overfull hboxes, `0` undef refs, `0` leaks, negative `\vspace` removed, strict 8-page body preserved. |
| **M1–M12** Pareto scope, Summarize soft-thr winner, Sybil $(8,12]$ grid, RB2 intersection wording, related work | Overstated in captions/prose | **FIXED:** All disclosed candidly in Sec 6, Sec 7, Table captions, and App. B/E. |

---

## 4. Recommended Next Steps Before Submission

- **`[p 9/10]` Human editorial & narrative pass (Brando + Sanmi, ~2 hours):** Decide ICML 2027 (`~40%–60%` Accept, realistic shot with a tighter 8-page narrative trim) vs. TMLR (`~85%–92%` Accept, zero page-crunch). Confirm co-author list (including Rylan Schaeffer TODO) and build a clean anonymous source zip excluding hardcoded paths.
- **`[p 8/10]` Extend Exp 24 sub-threshold ablation to `RewardBench 2`, `RewardBench v1`, and `JudgeBench` (plus exact Sybil $F_a \in \{9, 10, 11\}$):** Re-cache `/tmp/tvdmi_exp19_cache` and verify the exact same sub-threshold `+25–35` pp guard-free advantage holds on all 8 benchmarks.
- **`[p 6/10]` Corrected multi-seed 7B+ online GRPO sweep:** Once an 80 GB+ SNAP/Sherlock GPU is idle and uncrowded, run a 3-seed instruction-following GRPO run with exact `position_ids`, matched RNG streams, and logit-scale Oracle control.
