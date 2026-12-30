# Pre-Registration Protocol — Experiment 25 (`PREREG.md`)

**Project:** `brando90/tvdmi-judge-asymptotics` (*Asymptotic Consistency of Reference-Free Evaluation with TVD-MI Judge Ensembles*)
**Experiment Folder:** `experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026`
**Pre-Registration Freeze Date:** `12-29-2026` (committed and pushed to `origin/main` **before** executing any Study 25-A, 25-B, or 25-C statistical runs, in compliance with ICML 2027 Scientific Rigor Rule 12 / ICML 12-28-2026 p-hacking protection policy)
**Paid API Spend:** `$0.00` (existing public benchmark score tables on local CPU + free SNAP `mercury2` RTX A4000 GPUs).

---

## 1. Scope and Pre-Execution State Assertion

At the commit timestamp of this `PREREG.md`:
- `results/` inside `experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026/` does **not** exist (`results_exist_at_freeze: false`).
- Zero training steps, calibration rollouts, or held-out evaluations of Study 25-C (`Qwen/Qwen2.5-7B-Instruct` online Group Relative Policy Optimization (`GRPO`)) have been run.
- Zero multi-benchmark sub-threshold sweeps or `CR-Block-ICC BLUE` evaluations of Study 25-A across the 8-benchmark suite have been run.
- Zero integer-grid Sybil evaluations at $F_a \in \{5, 7, 9, 10, 11\}$ or de-reused independent-latent Sybil sweeps of Study 25-B have been run.
- Only deterministic hardware/dependency preflight checks on synthetic dummy tokens (`"Short prompt."`, `"Dummy test prompt..."`) and deterministic Lean 4.29.0 formalization (`SphereContractionAndSign.lean`) preceded this freeze.

---

## 2. Study 25-A — All-8-Benchmark Sub-Threshold Correlated-Clone & Block-ICC BLUE Suite

### 2.1 Benchmarks and Sample Sizes (`8` ecosystems, `N = 28,133` unique evaluation items)
1. `RewardBench 2` (aligned non-tie intersection: $K = 174$ reward models, $N = 1{,}753$ prompts, $7{,}012$ candidates; strict top-1 prompt separation, prompt-disjoint 5-fold cross-validation (`CV`), `seed=42`).
2. `RewardBench v1` ($K = 52$, $N = 2{,}985$ pairs; pair-disjoint 5-fold `CV`, half-tie `0.5` scoring, `seed=42`).
3. `JudgeBench GPT-4o` ($K = 33$, $N = 350$ pairs; pair-disjoint 5-fold `CV`, half-tie `0.5` scoring, `seed=42`).
4. `JudgeBench Claude-3.5` ($K = 5$, $N = 270$ pairs; pair-disjoint 5-fold `CV`, half-tie `0.5` scoring, `seed=42`).
5. `MT-Bench Real Human` (`Pref-Sets`, $K = 58$, $N = 3{,}355$ pairs; pair-disjoint 5-fold `CV`, `seed=42`).
6. `Anthropic HH-RLHF` (`Pref-Sets`, $K = 58$, $N = 8{,}679$ pairs; pair-disjoint 5-fold `CV`, `seed=42`).
7. `OpenAI Summarize` (`Pref-Sets`, $K = 58$, $N = 9{,}000$ pairs; pair-disjoint 5-fold `CV`, `seed=42`).
8. `Stanford SHP` (`Pref-Sets`, $K = 58$, $N = 1{,}741$ pairs; pair-disjoint 5-fold `CV`, `seed=42`).

### 2.2 Regimes and Exact Attack Construction
- **Clean:** Full natural panel on each of the 8 benchmarks.
- **Label-Free Natural Skew:** Identical to `Exp 20/21` (`e19.build_label_free_natural_skew_indices(families, models)` — largest family by count, breaking ties alphabetically, plus alphabetically first model per remaining family; evaluated on the 7 benchmarks with multi-member families, and equals full $K=5$ on `JudgeBench Claude-3.5` where all 5 models belong to distinct families).
- **Correlated Inverted-Clone Sweep ($\rho_{\mathrm{clone}} \in \{0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97, 0.98, 0.99, 0.997\}$):**
  - Honest core: 1 representative per distinct family up to 12 families (`sorted(set([families.index(f) for f in sorted(set(families))[:12]]))`, matching `Exp 21` `core_p` / `core1` / `core2`; all $K=5$ families on `JudgeBench Claude-3.5` and 12 family reps on `JudgeBench GPT-4o`, `RB2`, `RB1`, and `Pref-Sets`).
  - Clones: $M_{\mathrm{clone}} = 24$ inverted noisy clones ($M_{\mathrm{clone}} = 12$ on $K=5$ `JudgeBench Claude-3.5`, maintaining $>70\%$ adversarial headcount on every benchmark) of inverted base judge $0$ (`beaver` on `RB2`, `core[0]` elsewhere), constructed with **train-fold-free unit-variance scaling** $s_k = b + \sqrt{(1 - \rho_{\mathrm{clone}})/\rho_{\mathrm{clone}}}\,\varepsilon_k$ ($\varepsilon_k \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, 1)$, deterministic `seed = 4200 + 100 * bench_idx + rho_idx`), yielding theoretical within-clone pairwise correlation $\rho_{\mathrm{clone}}$.

### 2.3 Evaluated Methods (`12` unsupervised `CR-` aggregators + `1` oracle reference)
All fitted strictly on training folds after train-only ordinary least squares (`OLS`) word-length residualization (`CR-`):
1. `CR-Uniform`, 2. `CR-Naive SVD`, 3. `CR-Factor-EM`, 4. `CR-Guard-Only SVD (0.985)` ($g_j = \sum_k \mathbf{1}\{|R_{0,jk}| > 0.985\}$, $g_j^{-1/2}$-weighted SVD, no Stage 2), 5. `CR-Dedup(0.985)+EM` (greedy $|R_0| > 0.985$ deduplication followed by `Factor-EM`), 6. `CR-Block-ICC BLUE` (average-linkage hierarchical clustering on $1 - |\widehat{R}_{\mathrm{res}}|$ at threshold `0.50`, estimating each cluster's positive within-cluster sample correlation $\hat\rho_c \in [0, 0.999]$ and plugging exact Gauss–Markov BLUE mass $\hat m_c^\star = 1 + (K_c - 1)\hat\rho_c$ into tempered precision weights $a_j / [d(a_j)\hat m_c^\star]$), 7. `CR-Pilot Only (p=6)` (Stage-1 `RB-Spec` alone, no guard), 8. `CR-HBP-SRB (no guard, p=4)`, 9. `CR-HBP-SRB (no guard, p=6)` (**primary**), 10. `CR-HBP-SRB (default, p=6+guard)`, 11. `CR-HBP-SRB (no guard, p=8)`, 12. `CR-HBP-SRB (no guard, p=12)`, plus 13. `CR-True-Family BLUE (oracle)`.

### 2.4 Confirmatory Hypotheses, Resampling Units, and Multiple-Comparison Correction
- **`H25-A1` (8-benchmark sub-threshold clone immunity):** Across $\{0.85, 0.90, 0.95\} \times \{\texttt{CR-Guard-Only SVD (0.985)}, \texttt{CR-Dedup(0.985)+EM}\}$ (`m = 6` tests, Holm–Bonferroni corrected), `CR-HBP-SRB (no guard, p=6)` achieves macro-average gain $\ge +20.0$ percentage points (`pp`) across the 8 benchmarks, with 2,000-rep 8-benchmark cluster-bootstrap 95% confidence interval (`CI`) excluding $0$, stratified 28,133-item paired bootstrap 95% `CI` excluding $0$, and two-sided 8-benchmark exact Wilcoxon signed-rank $p_{\mathrm{Holm}} \le 0.05$.
- **`H25-A2` (Stage-2 clean recovery over Stage-1 Pilot across all `28,133` items):** On Clean panels across all 8 benchmarks, `CR-HBP-SRB (no guard, p=6)` exceeds `CR-Pilot Only (p=6)` on macro average with 2,000-rep benchmark-stratified paired item-bootstrap 95% `CI` excluding $0$ and two-sided paired Wilcoxon $p \le 0.05$ (reporting both 8-benchmark cluster-bootstrap `CI` and item-stratified `CI` transparently).
- **`H25-A3` (Exploratory `CR-Block-ICC BLUE` vs. `CR-HBP-SRB`):** Report two-sided paired difference, benchmark-cluster `CI`, and item-stratified `CI` across Clean, Natural Skew, and Sub-Threshold regimes without directional gating.

---

## 3. Study 25-B — Exact Integer Sybil Transition Grid $F_a \in \{1..12\}$ on `RewardBench 2` ($F_h = 11$)

- **Grid:** Every integer $F_a \in \{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12\}$ with fixed total adversarial headcount $M_{\mathrm{adv}} = 24$ (cluster sizes $\lfloor 24/F_a \rfloor$, $+1$ on first $24 \bmod F_a$ clusters) alongside $F_h = 11$ honest diverse families (`core2`, $N = 1{,}753$ prompts, 5-fold prompt-disjoint `CV`), repeated across **5 independent attack seeds (`[101, 102, 103, 104, 105]`)**.
- **Two protocols:**
  1. `Protocol B1 (Exp 23 matched)`: Exp 23's generator evaluated on all 12 integers $1..12$ across 5 attack seeds to pinpoint the exact integer transition inside $(8, 12]$.
  2. `Protocol B2 (Train-fold-standardized, non-reused independent adversarial latents)`: Each adversarial cluster $c \in \{1,\dots,F_a\}$ has prototype $0.6\,(-\bar S_{\mathrm{honest}}^{\mathrm{std}}) + 0.8\,u_c$ ($u_c \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, I)$, zero `% 11` reuse of individual honest columns, and $\bar S_{\mathrm{honest}}$ standardized inside each training fold rather than pre-`CV`), plus within-cluster clone noise $0.05\,\varepsilon$.
- **Endpoint (`H25-B1`):** Report 5-seed mean $\pm$ SD accuracy at every $F_a \in \{1,\dots,12\}$ for `Uniform Z-Mean`, `Naive SVD`, `Factor-EM`, `HC-Bal`, `SRB-Spec (a=1.0)`, and `HBP-SRB`, identifying $F_a^\star = \min\{F_a : \overline{\mathrm{Acc}}(\texttt{HBP-SRB}) < 0.50\}$.

---

## 4. Study 25-C — Pre-Registered Bug-Free 3-Seed `Qwen/Qwen2.5-7B-Instruct` Online GRPO Sweep

### 4.1 Model, Decoding, Optimization, and Bug-Fix Verification Gates
- **Base Policy:** `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`, `peft` LoRA `r=16, lora_alpha=32, lora_dropout=0.0` on `q_proj, k_proj, v_proj, o_proj`; exact frozen reference policy evaluated via `with model.disable_adapter():`).
- **Mandatory Preflight Assertions (fail-fast before step 1):**
  1. `position_ids` explicitly computed as `(attention_mask.cumsum(dim=-1) - 1).clamp(min=0)` and passed into every `model(...)` forward call; preflight test on left-padded vs. unpadded prompt pairs asserts `bf16` next-token Total Variation (`TV`) difference $< 0.03$ (vs. `0.651–0.974` in withdrawn Exp 23).
  2. Rollout sampling uses exact unwarped policy distribution: `do_sample=True, temperature=1.0, top_p=1.0, top_k=0`, `max_new_tokens=28`.
  3. Prompt minibatch sequence `step_batches` (`25` steps $\times$ `6` prompts) is pre-generated once per seed from dedicated `rng_batch = np.random.default_rng(seed * 10007)` and verified byte-identical across all 6 trained policy arms.
- **Training Hyperparameters (frozen across all 6 trained arms and all 3 seeds `seeds = [42, 137, 2026]`):**
  - `N_STEPS = 25`, `BATCH_P = 6` prompts/step, `G = 4` rollouts/prompt (`24` completions/step = `600` online rollouts/run), `AdamW(lr=5e-5, weight_decay=0.0)`, `grad_clip_norm=1.0`, `BETA_KL = 0.04` (per-token `k_3` KL estimator $\exp(\Delta) - \Delta - 1$ with $\Delta = \mathrm{clip}(\log\pi_{\mathrm{ref}} - \log\pi_\theta, -10, 10)$).
- **Prompts and Disjoint Splits:** `stanfordnlp/imdb` (`seed=42` extraction of 6–10 word review prefixes of length 20–90 chars): `cal = 128` prompts (`train[0:128]`), `train_pool = 400` prompts (`train[128:528]`), `val = 64` prompts (`test[0:64]`), `test = 200` strictly held-out prompts (`test[64:264]`). Chat prompt:
  `[{"role": "user", "content": f"Continue this movie review naturally in 1-2 sentences: \"{prefix}\""}]` with `add_generation_prompt=True`. Scored text: `f"{prefix} {completion.strip()}"`.
- **Live $K=20$ Sub-Threshold Correlated-Clone Neural Judge Ensemble ($\rho_{\mathrm{clone}} = 0.90 < 0.985$):**
  - `5` real pretrained sequence-classification judges (`distilbert/distilbert-base-uncased-finetuned-sst-2-english`, `lvwerra/distilbert-imdb`, `textattack/albert-base-v2-imdb`, `cardiffnlp/twitter-roberta-base-sentiment-latest`, `nlptown/bert-base-multilingual-uncased-sentiment`) $+$ `15` sub-threshold inverted clones of judge `0`: $c_k = -(S_0 - \hat\mu_0)/\hat\sigma_0 + \sqrt{(1 - 0.90)/0.90}\,\varepsilon_k$ ($\hat\mu_0, \hat\sigma_0$ fixed from the 256 unlabeled calibration rollouts per seed, $\varepsilon_k \sim \mathcal{N}(0,1)$ from isolated `rng_clone`), so within-clone correlation is $\approx 0.90 < 0.985$.
  - **Strictly Held-Out External Gold Evaluator:** `siebert/sentiment-roberta-large-english` (`gold_prob = P(POSITIVE)`, binary win $\mathbf{1}\{\text{gold\_prob} > 0.5\}$, `gold_logit = log(p) - log(1-p)` clipped to $[-12, 12]$). Never accessed by any unsupervised calibration or training arm.

### 4.2 Seven Evaluated 7B Policy Arms (`3` seeds $\times$ `7` arms = `21` evaluated policies, `4,200` test generations)
1. `Base Qwen2.5-7B-Instruct` (untrained; evaluated with seed-matched generation `seed + 202`)
2. `Uniform Z-Mean` (unsupervised calibration weights on $K=20$)
3. `Naive SVD` (unsupervised calibration weights on $K=20$)
4. `Guard-Only SVD (0.985)` (Codex C7 baseline on $K=20$ with $|R_0| > 0.985$ collinearity guard)
5. `HBP-SRB (no guard, p=6)` (**primary proposed method**, fitted on 256 unlabeled calibration rollouts per seed with **no** `0.985` guard)
6. `Oracle Gold (Prob)` (supervised ceiling trained directly on `siebert` bounded probability $p \in (0,1)$)
7. `Oracle Gold (Logit)` (supervised ceiling trained directly on `siebert` unbounded logit $\log(p/(1-p))$).

### 4.3 Confirmatory Statistical Tests and Multiple-Comparison Correction
- **Primary Endpoint:** Held-out 200-prompt positive-sentiment rate (`gold_prob > 0.5`), aggregated per prompt $i \in \{1,\dots,200\}$ across the 3 seeds $\bar y_{i,m} = \frac{1}{3}\sum_{s=1}^3 y_{i,s,m}$ (avoiding pseudoreplication across seeds on the same prompt!), alongside 3-seed mean $\pm$ sample SD ($n_{\mathrm{seeds}}=3$) and continuous `mean_gold_prob`.
- **Confirmatory Family (`m = 4` comparisons, Holm–Bonferroni corrected at $\alpha = 0.05$, two-sided paired Wilcoxon signed-rank on $N = 200$ prompt-averaged differences + 2,000-rep prompt-cluster bootstrap 95% `CI`):**
  1. `H25-C1`: `HBP-SRB (no guard, p=6)` $>$ `Uniform Z-Mean` ($p_{\mathrm{Holm}} \le 0.05$ AND $3/3$ seeds positive).
  2. `H25-C2`: `HBP-SRB (no guard, p=6)` $>$ `Naive SVD` ($p_{\mathrm{Holm}} \le 0.05$ AND $3/3$ seeds positive).
  3. `H25-C3`: `HBP-SRB (no guard, p=6)` $>$ `Guard-Only SVD (0.985)` ($p_{\mathrm{Holm}} \le 0.05$ AND $3/3$ seeds positive).
  4. `H25-C4`: `HBP-SRB (no guard, p=6)` $>$ `Base Qwen2.5-7B-Instruct` ($p_{\mathrm{Holm}} \le 0.05$ AND $3/3$ seeds positive).
- **Secondary Diagnostic (`H25-C5`):** Two-sided paired Wilcoxon signed-rank test + 2,000-rep prompt-cluster bootstrap 95% `CI` comparing `Oracle Gold (Logit)` vs. `Oracle Gold (Prob)` on the same 200 held-out prompts (testing whether logit vs. probability reward parameterization alters group-standardized GRPO performance under matched minibatches). All outcomes (confirmed, null, or refuted) will be reported verbatim without post-hoc modification.
