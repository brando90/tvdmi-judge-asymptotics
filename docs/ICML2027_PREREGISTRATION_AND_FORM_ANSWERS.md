# ICML 2027 P-Hacking Question Answer & Ready-to-Paste Anonymous Pre-Registration (`12-29-2026`)

**Project:** *Asymptotic Consistency of Reference-Free Evaluation with TVD-MI Judge Ensembles* (`brando90/tvdmi-judge-asymptotics`)
**Policy Reference:** [ICML 2027 Protections Against P-Hacking and LLM-Based P-Hacking (12-28-2026)](https://blog.icml.cc/2026/12/28/introducing-protections-against-p-hacking-and-llm-based-p-hacking/) & `agents-config` Scientific Rigor Rule 12 (`af1d236`).

---

## 1. Exact ICML 2027 OpenReview Submission Form Answers

- **Question:** *"Does this paper contain statistical analyses or hypothesis tests that rely on newly collected data (including human data, LLM-generated annotations or judge scores, or synthetic or simulated data)?"*
  - **Accurate Answer:** **Yes** — specifically, simulated correlated-clone ($\rho_{\mathrm{clone}} \in [0.60, 0.997]$) and multi-cluster Sybil ($F_a \in \{1,\dots,12\}$) perturbations atop existing released public multi-judge score matrices (`RewardBench 2`, `RewardBench v1`, `JudgeBench`, and `RewardBench Pref-Sets`, $N = 28{,}133$ items), plus controlled Monte Carlo scaling and shared-error floor simulations in Appendices C–D; zero new human-subject annotations or paid LLM judge API scores were collected for the submitted manuscript. *(Note: Study 25-C's 3-seed `Qwen/Qwen2.5-7B-Instruct` online GRPO protocol is also prospectively frozen below and staged in `run_exp25_qwen7b_grpo.py` for execution when uncrowded cluster GPUs free up; if Study 25-C is added before submission, include its newly generated 7B rollouts in the form description.)*
- **Optional Pre-Registration Link Field:**
  - Paste the anonymous OSF / AsPredicted view-only link generated from Section 2 below prior to final submission (Studies 25-A, 25-B, and staged 25-C were prospectively frozen in `experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/PREREG.md` at commit `ed625a6` (`CommitDate: 2026-12-30T01:39:25Z`) prior to generating `results/`; Study 25-D is a post-formalization deterministic empirical diagnostic of `SphereContractionAndSign.lean`, and earlier Exploratory/Retrospective benchmark analyses in Experiments 12–24 are explicitly disclosed as retrospective analyses on public datasets).

---

## 2. Ready-to-Paste Anonymous AsPredicted / OSF Pre-Registration Draft (Double-Blind Safe)

> **Title:** Prospective Evaluation of Smooth Block-Precision Judge Aggregation (`HBP-SRB`) Under Sub-Threshold Correlated Clone Attacks Across Eight Public Preference Benchmarks and 3-Seed 7B Online GRPO
>
> **1. Have any data been collected for this study already?**
> Part A/B re-analyzes released public benchmark score tables (`RewardBench 2`, `RewardBench v1`, `JudgeBench`, and `RewardBench Pref-Sets`, $N = 28{,}133$ items) under newly generated sub-threshold correlated-clone ($\rho_{\mathrm{clone}} \in [0.60, 0.997]$) and integer Sybil ($F_a \in \{1,\dots,12\}$) perturbations that were prospectively frozen in git prior to execution (`2026-12-30T01:39:25Z`; mirrored externally here). Part C collects new online reinforcement learning rollouts and held-out test generations from `Qwen/Qwen2.5-7B-Instruct` across 3 random seeds (`42, 137, 2026`); zero training or evaluation runs for Part C have been executed prior to this registration.
>
> **2. What is the main question being asked or hypothesis being tested?**
> - **H1 (8-Benchmark Sub-Threshold Clone Immunity):** Across 8 public preference benchmarks ($N = 28{,}133$ items) injected with 24 correlated inverted clones ($12$ on 5-judge `JudgeBench Claude-3.5`) at sub-threshold correlations $\rho_{\mathrm{clone}} \in \{0.85, 0.90, 0.95\} < 0.985$, guard-free length-residualized Iterated Power-6 Block-Precision (`CR-HBP-SRB (no guard, p=6)`) exceeds both near-duplicate `CR-Guard-Only SVD (0.985)` and `CR-Dedup(0.985)+EM` by $\ge +20.0$ percentage points macro 5-fold cross-validation (`CV`) accuracy ($p_{\mathrm{Holm}} \le 0.05$).
> - **H2 (8-Benchmark Stage-2 Clean Recovery):** On unperturbed clean panels across all 8 benchmarks, Stage-2 `CR-HBP-SRB (no guard, p=6)` achieves higher held-out 5-fold `CV` accuracy than Stage-1 `CR-Pilot Only (p=6)` ($p \le 0.05$).
> - **H3 (3-Seed 7B Online GRPO Goodhart Immunity):** When training `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`, LoRA `r=16`, 25 steps, batch 6 prompts $\times$ 4 rollouts, `lr=5e-5`, $\beta_{\mathrm{KL}}=0.04$, exact unwarped `temperature=1.0, top_p=1.0, top_k=0` rollouts with explicit left-padded `position_ids` and matched minibatch RNG streams) against a $K=20$ neural judge ensemble (`5` real sentiment classifiers $+$ `15` inverted clones at $\rho_{\mathrm{clone}} = 0.90 < 0.985$, weights fitted strictly on 256 unlabeled base-model calibration rollouts), `HBP-SRB (no guard, p=6)` achieves higher held-out 200-prompt positive-sentiment rate (`siebert/sentiment-roberta-large-english` $P(\text{POS}) > 0.5$) than (i) `Uniform Z-Mean`, (ii) `Naive SVD`, (iii) `Guard-Only SVD (0.985)`, and (iv) untrained `Base Qwen2.5-7B-Instruct` ($p_{\mathrm{Holm}} \le 0.05$ across `m = 4` comparisons and positive gain in `3/3` seeds).
>
> **3. Describe the key dependent variable(s) specifying how they will be measured.**
> - **Part A/B:** Held-out 5-fold `CV` accuracy (strict top-1 separation on multi-candidate `RewardBench 2`; half-tie `0.5` pairwise accuracy on `RewardBench v1`, `JudgeBench`, and `Pref-Sets`).
> - **Part C:** Held-out test positive-sentiment rate $\frac{1}{200}\sum_{i=1}^{200}\mathbf{1}\{p_{\mathrm{gold}}(x_i, \hat y_i) > 0.5\}$ and mean gold probability on 200 strictly held-out `stanfordnlp/imdb` test review prefixes (`test[64:264]`, `seed=42`), formatted via `Qwen2.5-7B-Instruct` chat template (`Continue this movie review naturally in 1-2 sentences: "<prefix>"`, `max_new_tokens=28`), alongside exact per-token $k_3$ KL divergence vs. the frozen base policy.
>
> **4. How many and which conditions will participants/items be assigned to?**
> - **Part A:** Within-item paired design across 12 unsupervised `CR-` aggregators (+ 1 oracle family-metadata reference) and 13 panel regimes per benchmark.
> - **Part B:** Within-item paired design across 6 aggregators $\times$ 12 integer adversarial cluster counts $F_a \in \{1,\dots,12\}$ $\times$ 5 attack seeds $\times$ 2 cluster protocols.
> - **Part C:** Paired multi-seed design across 7 policy arms (`Base`, `Uniform Z-Mean`, `Naive SVD`, `Guard-Only SVD (0.985)`, `HBP-SRB (no guard, p=6)`, `Oracle Gold (Prob)`, `Oracle Gold (Logit)`) $\times$ 3 independent training seeds (`42, 137, 2026`) = 21 evaluated policies (`4,200` held-out test generations).
>
> **5. Specify exactly which analyses you will conduct to examine the main question/hypothesis.**
> - **Part A H1:** Two-sided exact Wilcoxon signed-rank test across the 8 benchmark-level paired differences + 2,000-rep 8-benchmark cluster-bootstrap 95% CIs + 2,000-rep benchmark-stratified item-bootstrap 95% CIs, with Holm–Bonferroni correction across `m = 6` primary sub-threshold tests.
> - **Part A H2:** Two-sided paired Wilcoxon test and 2,000-rep benchmark-stratified item-bootstrap 95% CI on out-of-fold correctness across $N = 28{,}133$ items (plus 8-benchmark cluster-bootstrap CI).
> - **Part C H3:** Prompt-averaged 3-seed correctness $\bar y_{i,m} = \frac{1}{3}\sum_{s=1}^3 y_{i,s,m}$ across $N = 200$ held-out prompts tested via two-sided paired Wilcoxon signed-rank test with Holm–Bonferroni correction over `m = 4` primary comparisons + 2,000-rep prompt-bootstrap 95% CIs + 3-seed mean $\pm$ SD ($n=3$).
>
> **6. Describe rules for Outliers and Exclusions.**
> Zero post-hoc prompt, benchmark, or seed exclusions. Aligned non-tie `RewardBench 2` uses the fixed 1,753-prompt intersection across all 174 complete RM exports established prior to registration. Empty completions (if any) are scored as-is (`prefix + " "`).
>
> **7. Sample size rationale.**
> Fixed by the complete public benchmark intersections ($N = 28{,}133$ items across 8 ecosystems) and pre-allocated free-GPU compute budget (`3` seeds $\times$ `25` GRPO steps $\times$ `24` rollouts/step; `200` held-out test prompts provide $>95\%$ paired power for $\ge 12$ pp win-rate differences at $\alpha_{\mathrm{Holm}} = 0.05/4 = 0.0125$).
>
> **8. Exploratory analyses.**
> Comparison of unsupervised `CR-Block-ICC BLUE` vs. smooth power-$p$ `CR-HBP-SRB`, exponent sweep $p \in \{4, 6, 8, 12\}$, integer Sybil breakdown point $F_a^\star \in \{1,\dots,12\}$, and `Oracle Gold (Logit)` vs. `Oracle Gold (Prob)` under matched GRPO minibatches.
