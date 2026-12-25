# Experiment 19: ICML 2027 Bulletproofing — Unsupervised `SRB-Spec` Theory, Lean 4 Formalization, 5-Benchmark × 12-Baseline Showdown, Natural Panels & Ablations (`12-25-2026`)

- **Date started:** `12-25-2026`
- **Target venue:** ICML 2027 (8-page two-column main body + Impact Statement + References + Core Appendix + Supplementary)
- **Cost:** `$0.00` paid LLM API spend (local CPU + public HuggingFace/GitHub benchmark artifacts + subscription CLI QA)

## Goals & Hypotheses
1. **Unify Part I (TVD-MI) and Part II (`RB-Spec`/`SRB-Spec`) in Lean 4 (`TvdmiJudge/UnsupervisedRBSpec.lean`):**
   - Prove variational equivalence of redundancy-balanced peer TVD-MI contrast and weighted Gram Rayleigh quotient (`T1`).
   - Prove unsupervised power-`p` redundancy mass `m_j(p) = \sum_{j'} |R_{jj'}|^p` sandwich recovery and explicit `O(1/F)` variance bound (`T2`), closing the gap between known-family `1/F` and empirical `RB-Spec`.
   - Prove finite-sample Lipschitz stability `|\hat{m}_j(p) - m_j(p)| \le p K \varepsilon_R` and inverse-mass stability (`T3`).
   - Prove unsupervised cloned-adversary sign-orientation recovery (`T4`).
   - Prove the elite-minority identifiability limit (`T5`) explaining why unsupervised panels cannot unconditionally beat an unidentifiable singleton elite (`o1-preview` on `JudgeBench`).
2. **Comprehensive 5-Benchmark × 12-Baseline Empirical Showdown (including 100% Real Natural Unbalanced Panels):**
   - Full `RewardBench 2` (`allenai/reward-bench-2-results`, all aligned real models out of 188; Natural Full, Natural Family-Skew with zero synthetic noise, Natural/Controlled Polarity & Clone floods).
   - Full `RewardBench v1` (`allenai/reward-bench-results`, all aligned real models out of 167; Natural Full, Natural Family-Skew with zero synthetic noise, Controlled Adv-Flood).
   - Expanded `JudgeBench` (`ScalerLab/JudgeBench`: `33` real judges on `gpt-4o-2024-05-13` × `350` pairs + `5` real judges on `claude-3-5-sonnet-20240620` × `270` pairs + Natural Framework-Skew + `o1-preview` elite-minority diagnostic).
   - `LMSYS MT-Bench` (explicitly labeled as Single-LLM + Heuristic Confounder Stress Test) and `SummEval` (re-evaluated if raw files download cleanly, else citing verified Exp 13–15 metrics).
   - 12 baselines (strictly train-only inside 5-fold disjoint CV): `Uniform Z-Mean`, `Itemwise Median`, `Trimmed Mean (20%)`, `Naive Rank-1 SVD`, `Spectral Meta-Learner (SML)`, `Latent-Factor EM` / `Dawid–Skene EM`, `Ledoit–Wolf GLS (LW-GLS)`, `Hierarchical Clustering Family-Balanced (HC-Bal)`, `Vanilla RB-Spec`, `SRB-Spec (Auto / α=1)`, `CR-SRB-Spec`, plus non-unsupervised reference ceilings (`Median Single`, `Best Single`, `Oracle-Family Balanced`, `Supervised Ridge/Logistic`).
3. **Essential ICML Ablations:** Power `p ∈ {1, 2, 4, 6, 8, 12, 16}`, `τ_0 ∈ {0.05, 0.15, 0.30, 0.50}` & collinear guard, finite-sample `n ∈ {25, 50, 100, 250, 500, 1000}` at high `K`, and runtime scaling.
4. **ICML 2027 Manuscript & 2-Stage `agy` QA:** Build strictly anonymous 8-page main-body `latex_paper/icml2027/main.pdf` + named `main_arxiv.pdf`, run 2-stage `agy` QA, fix all verified findings, and pass full deterministic verification.
