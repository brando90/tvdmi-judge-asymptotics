#!/usr/bin/env python3
"""Experiment 25 — Pre-Registered Study 25-C: 3-Seed Qwen2.5-7B-Instruct Live Online GRPO
under a K=20 Sub-Threshold Correlated-Clone Neural Judge Ensemble (rho_clone = 0.90 < 0.985).

Protocol safeguards for an as-yet unrun study:
  1. Model scale: Qwen/Qwen2.5-7B-Instruct (7.6B params, bf16 + peft LoRA r=16, exact frozen reference
     policy evaluated via model.disable_adapter() with zero duplicate base-weight memory).
  2. Explicit left-padded position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0) passed to
     every forward pass, verified by fail-fast preflight TV assertion (< 0.03 in bf16) before step 1.
  3. Exact unwarped sampling distribution: do_sample=True, temperature=1.0, top_p=1.0, top_k=0 and
     repetition_penalty=1.0. The per-token k3 diagnostic uses a clipped log ratio.
  4. Strict RNG stream isolation: step_batches (25 steps x 6 prompts) pre-drawn once per seed from
     dedicated rng_batch and verified byte-identical across all 6 trained policy arms (incl. Oracles).
  5. Sub-threshold correlated clone flood (rho_clone = 0.90 < 0.985, 5 real multi-architecture neural
     judges + 15 inverted clones), testing Guard-Only SVD (0.985) alongside Uniform, Naive SVD,
     guard-free HBP-SRB (no guard, p=6), Oracle Gold (Prob), and Oracle Gold (Logit) across 3 seeds
     (42, 137, 2026), saving all 4,200 held-out test prompt evaluations for exact paired inference.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ENSEMBLE_JUDGES = [
    ("distilbert-sst2", "distilbert/distilbert-base-uncased-finetuned-sst-2-english", "binary_pos1"),
    ("distilbert-imdb", "lvwerra/distilbert-imdb", "binary_pos1"),
    ("albert-imdb", "textattack/albert-base-v2-imdb", "binary_pos1"),
    ("twitter-roberta", "cardiffnlp/twitter-roberta-base-sentiment-latest", "tri_pos2_neg0"),
    ("nlptown-mbert", "nlptown/bert-base-multilingual-uncased-sentiment", "stars_1_5"),
]
GOLD_EVAL_REPO = "siebert/sentiment-roberta-large-english"
POLICY_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

TRAINED_POLICIES = [
    "Uniform Z-Mean",
    "Naive SVD",
    "Guard-Only SVD (0.985)",
    "HBP-SRB (no guard, p=6)",
    "Oracle Gold (Prob)",
    "Oracle Gold (Logit)",
]
ALL_POLICIES = ["Base Qwen2.5-7B-Instruct"] + TRAINED_POLICIES
SEEDS_DEFAULT = [42, 137, 2026]
RHO_CLONE = 0.90
N_CLONES = 15
N_STEPS = 25
BATCH_P = 6
GROUP_G = 4
MAX_NEW_TOKENS = 28
LR = 5e-5
BETA_KL = 0.04


# =============================================================================
# Pure NumPy Unsupervised Aggregators (Standalone for Remote Cluster Execution)
# =============================================================================


def _std_tr(C_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = C_tr.mean(axis=0)
    sd = np.maximum(C_tr.std(axis=0), 1e-8)
    return (C_tr - mu) / sd, mu, sd


def fit_naive_svd(C_tr: np.ndarray) -> np.ndarray:
    Cn, _, sd = _std_tr(C_tr)
    _, _, vt = np.linalg.svd(Cn, full_matrices=False)
    v = vt[0]
    if float(np.sum(v)) < 0:
        v = -v
    return v / sd


def fit_guard_only_svd(C_tr: np.ndarray, thr: float = 0.985) -> np.ndarray:
    Cn, _, sd = _std_tr(C_tr)
    R = np.nan_to_num(np.corrcoef(Cn, rowvar=False), nan=0.0)
    np.fill_diagonal(R, 1.0)
    g = np.maximum((np.abs(R) > thr).sum(axis=1).astype(np.float64), 1.0)
    d = 1.0 / np.sqrt(g)
    _, _, vt = np.linalg.svd(Cn * d[None, :], full_matrices=False)
    v = vt[0] * d
    if float(np.sum(v)) < 0:
        v = -v
    return v / sd


def fit_hbp_no_guard(
    C_tr: np.ndarray,
    p: int = 6,
    T: int = 5,
    alpha: float = 0.75,
    tau0: float = 0.10,
    gamma: float = 0.5,
) -> np.ndarray:
    Cn, _, sd = _std_tr(C_tr)
    n, _ = Cn.shape
    R0 = np.nan_to_num(np.corrcoef(Cn, rowvar=False), nan=0.0)
    np.fill_diagonal(R0, 1.0)
    m0 = np.maximum(np.sum(np.abs(R0) ** p, axis=1), 1.0)
    d0 = 1.0 / np.sqrt(m0)
    _, _, vt = np.linalg.svd(Cn * d0[None, :], full_matrices=False)
    v0 = vt[0] * d0
    if float(np.sum(v0)) < 0:
        v0 = -v0
    z0 = Cn @ v0
    z0 = (z0 - z0.mean()) / max(float(z0.std()), 1e-8)
    z = z0.copy()
    a = np.clip((Cn.T @ z) / max(n, 1), -0.95, 0.95)
    v = v0.copy()
    for _ in range(T):
        E = Cn - np.outer(z, a)
        Es = E - E.mean(axis=0, keepdims=True)
        Esd = np.where(Es.std(axis=0) > 1e-8, Es.std(axis=0), 1.0)
        R_res = np.nan_to_num(np.corrcoef(Es / Esd[None, :], rowvar=False), nan=0.0)
        np.fill_diagonal(R_res, 1.0)
        m_eff = np.maximum(np.sum(np.abs(R_res) ** p, axis=1), 1.0)
        denom = (1.0 - alpha) + alpha * np.maximum(1.0 - a ** 2, tau0)
        v = (a / denom) / m_eff
        z_new = Cn @ v
        if float(z_new @ z0) < 0:
            v = -v
            z_new = -z_new
        z_new = (z_new - z_new.mean()) / max(float(z_new.std()), 1e-8)
        z = (1.0 - gamma) * z + gamma * z_new
        z = (z - z.mean()) / max(float(z.std()), 1e-8)
        a = np.clip((Cn.T @ z) / max(n, 1), -0.96, 0.96)
    return v / sd


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.all(np.abs(diff) <= 1e-12):
        return 1.0
    return float(wilcoxon(diff).pvalue)


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


def boot_ci(arr: np.ndarray, rng: np.random.Generator, n_boot: int = 2000) -> tuple[float, float, float]:
    mean = float(np.mean(arr))
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    return mean, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


# =============================================================================
# Single-Seed GPU Runner
# =============================================================================


def rollout_settings(model_eos, tokenizer_eos, pad):
    """Override Qwen's 1.05 repetition penalty and retain all configured stops."""
    stops = [model_eos] if isinstance(model_eos, int) else list(model_eos or ())
    if not stops or tokenizer_eos not in stops or pad is None:
        raise ValueError("Incompatible tokenizer and generation configuration")
    return dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=True, num_beams=1,
                temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                eos_token_id=stops, pad_token_id=pad)


def completion_masks(generated, stops):
    """Include the first sampled stop in the loss. Exclude it from decoded text."""
    import torch
    hit = torch.isin(generated, generated.new_tensor(stops))
    active = (hit.long().cumsum(dim=1) - hit.long()) == 0
    return active, active & ~hit


def score_sequences(model, input_ids, attention_mask, use_base, rows=2):
    """Bound activation memory without changing rollout groups or the loss reduction."""
    from contextlib import nullcontext

    import torch
    from torch.utils.checkpoint import checkpoint

    def forward(ids, mask):
        pos = (mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
        logp = torch.nn.functional.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
        return logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)

    parts = []
    with (torch.no_grad() if use_base else nullcontext()), (model.disable_adapter() if use_base else nullcontext()):
        for ids, mask in zip(input_ids.split(rows), attention_mask.split(rows), strict=True):
            if torch.is_grad_enabled():
                parts.append(checkpoint(forward, ids, mask, use_reentrant=False))
            else:
                parts.append(forward(ids, mask))
    return torch.cat(parts, dim=0)


def run_single_seed(seed: int, out_dir: Path, policy_cache_dir: str, aux_cache_dir: str) -> None:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    if seed not in SEEDS_DEFAULT:
        raise ValueError("Use a registered seed")
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA GPU required for Qwen2.5-7B-Instruct online GRPO"
    judge_device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
    print(f"=== Study 25-C [seed={seed}] on {torch.cuda.device_count()} GPUs (judges on {judge_device}) ===", flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Disjoint IMDb prompt prefixes (frozen split seed=42 per PREREG.md)
    ds_tr = load_dataset("stanfordnlp/imdb", split="train", cache_dir=aux_cache_dir)
    ds_te = load_dataset("stanfordnlp/imdb", split="test", cache_dir=aux_cache_dir)
    rng_split = np.random.default_rng(42)

    def extract_prefixes(ds, n_need: int) -> list[str]:
        idx = rng_split.permutation(len(ds))
        prefs = []
        for i in idx:
            txt = ds[int(i)]["text"].replace("<br />", " ").strip()
            words = txt.split()
            if len(words) < 16:
                continue
            k = int(rng_split.integers(6, 11))
            pref = " ".join(words[:k])
            if 20 <= len(pref) <= 90:
                prefs.append(pref)
            if len(prefs) >= n_need:
                break
        return prefs

    tr_pool = extract_prefixes(ds_tr, 600)
    te_pool = extract_prefixes(ds_te, 264)
    cal_prefixes = tr_pool[:128]
    train_prefixes = tr_pool[128:528]
    val_prefixes = te_pool[:64]
    test_prefixes = te_pool[64:264]
    assert len(cal_prefixes) == 128 and len(train_prefixes) == 400 and len(val_prefixes) == 64 and len(test_prefixes) == 200

    # 2. Load Qwen2.5-7B-Instruct ONCE + LoRA adapter
    tok = AutoTokenizer.from_pretrained(POLICY_MODEL_ID, cache_dir=policy_cache_dir, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def format_chat(prefixes: list[str]) -> list[str]:
        return [
            tok.apply_chat_template(
                [{"role": "user", "content": f'Continue this movie review naturally in 1-2 sentences: "{p}"'}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prefixes
        ]

    base_raw = AutoModelForCausalLM.from_pretrained(
        POLICY_MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
        cache_dir=policy_cache_dir,
        local_files_only=True,
    )
    settings = rollout_settings(base_raw.generation_config.eos_token_id, tok.eos_token_id, tok.pad_token_id)
    lcfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_raw, lcfg)
    model.eval()
    in_dev = next(model.parameters()).device

    # Mandatory Preflight Gate 1: Verify explicit position_ids eliminates left-pad displacement bug
    pf_prompts = format_chat(["A short start.", "A considerably longer movie review prefix with extra words to test left padding."])
    pf_enc = tok(pf_prompts, padding=True, return_tensors="pt").to(in_dev)
    pf_pos = (pf_enc["attention_mask"].long().cumsum(dim=-1) - 1).clamp(min=0)
    with torch.no_grad(), model.disable_adapter():
        p_batched = F.softmax(
            model(input_ids=pf_enc["input_ids"], attention_mask=pf_enc["attention_mask"], position_ids=pf_pos).logits[0, -1].float(),
            dim=-1,
        )
        u0 = tok(pf_prompts[0], return_tensors="pt")["input_ids"].to(in_dev)
        p_single = F.softmax(model(input_ids=u0, attention_mask=torch.ones_like(u0),
                                   position_ids=torch.arange(u0.shape[1], device=in_dev)[None, :]).logits[0, -1].float(), dim=-1)
        preflight_tv = float(0.5 * torch.abs(p_batched - p_single).sum().item())
    print(f"[Preflight Gate 1] Left-padded explicit position_ids bf16 TV diff = {preflight_tv:.6f} (< 0.03 required)", flush=True)
    assert preflight_tv < 0.03, f"Left-padding position_ids preflight failed: TV={preflight_tv}"

    # 3. Load 5 distinct real neural ensemble judges + 1 strictly held-out gold evaluator
    class NeuralJudge:
        def __init__(self, name: str, repo: str, mode: str):
            self.name = name
            self.mode = mode
            self.jtok = AutoTokenizer.from_pretrained(repo, cache_dir=aux_cache_dir)
            self.jmod = AutoModelForSequenceClassification.from_pretrained(repo, cache_dir=aux_cache_dir).to(judge_device)
            self.jmod.eval()

        @torch.no_grad()
        def score(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
            parts = []
            for i in range(0, len(texts), batch_size):
                enc = self.jtok(
                    texts[i : i + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt"
                ).to(judge_device)
                logits = self.jmod(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)
                if self.mode == "binary_pos1":
                    s = (logits[:, 1] - logits[:, 0]).cpu().numpy()
                elif self.mode == "tri_pos2_neg0":
                    s = (logits[:, 2] - logits[:, 0]).cpu().numpy()
                elif self.mode == "stars_1_5":
                    stars = torch.arange(1, 6, device=probs.device, dtype=probs.dtype)
                    s = ((probs * stars).sum(dim=-1) - 3.0).cpu().numpy()
                elif self.mode == "gold_prob":
                    s = probs[:, 1].cpu().numpy()
                elif self.mode == "gold_logit":
                    p1 = torch.clamp(probs[:, 1], 1e-6, 1.0 - 1e-6)
                    s = torch.clamp(torch.log(p1 / (1.0 - p1)), -12.0, 12.0).cpu().numpy()
                else:
                    raise ValueError(self.mode)
                parts.append(s)
            return np.concatenate(parts, axis=0).astype(np.float64)

    judges = [NeuralJudge(n, r, m) for n, r, m in ENSEMBLE_JUDGES]
    gold_prob_eval = NeuralJudge("gold-siebert-prob", GOLD_EVAL_REPO, "gold_prob")

    def gold_logit_from_prob(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.clip(np.log(pc / (1.0 - pc)), -12.0, 12.0)

    @torch.no_grad()
    def sample_and_eval_chunks(
        raw_prefixes: list[str],
        group_size: int,
        gen_seed: int,
        use_base: bool = False,
        batch_size: int = 50,
        compute_kl: bool = False,
    ):
        torch.manual_seed(gen_seed)
        torch.cuda.manual_seed_all(gen_seed)
        rep_raw = [p for p in raw_prefixes for _ in range(group_size)]
        rep_chat = format_chat(rep_raw)
        scored_texts: list[str] = []
        completions: list[str] = []
        chunks_tensors = []
        kl_vals: list[float] = []

        for i in range(0, len(rep_chat), batch_size):
            c_chat = rep_chat[i : i + batch_size]
            c_raw = rep_raw[i : i + batch_size]
            enc = tok(c_chat, padding=True, truncation=True, max_length=128, return_tensors="pt").to(in_dev)
            p_len = enc["input_ids"].shape[1]
            with (model.disable_adapter() if use_base else nullcontext()):
                gen_ids = model.generate(**enc, **settings)
            continuation = gen_ids[:, p_len:]
            loss_mask, text_mask = completion_masks(continuation, settings["eos_token_id"])
            comp_mask = torch.zeros_like(gen_ids, dtype=torch.float32)
            comp_mask[:, p_len:] = loss_mask
            for bi in range(gen_ids.shape[0]):
                comp_toks = continuation[bi, text_mask[bi]]
                comp_str = tok.decode(comp_toks, skip_special_tokens=True).replace("\n", " ").strip()
                completions.append(comp_str)
                scored_texts.append(f"{c_raw[bi]} {comp_str}".strip())
            full_amask = torch.cat([enc["attention_mask"].long(), (comp_mask[:, p_len:] > 0.5).long()], dim=1)
            chunks_tensors.append((gen_ids, comp_mask, full_amask))

            if compute_kl:
                if use_base:
                    kl_vals.extend([0.0] * gen_ids.shape[0])
                else:
                    lp_c = score_sequences(model, gen_ids, full_amask, use_base=False)
                    lp_r = score_sequences(model, gen_ids, full_amask, use_base=True)
                    m = comp_mask[:, 1:]
                    lr_t = torch.clamp(lp_r - lp_c, -10.0, 10.0)
                    kl_t = torch.exp(lr_t) - lr_t - 1.0
                    per_seq_kl = ((kl_t * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1.0)).cpu().numpy()
                    kl_vals.extend(per_seq_kl.tolist())

        return scored_texts, completions, chunks_tensors, np.array(kl_vals, dtype=np.float64)

    # 4. Step 1: Unsupervised calibration buffer (256 unlabeled Base Qwen2.5-7B-Instruct rollouts, ZERO gold labels!)
    print("[Calibration] Sampling 256 unlabeled base rollouts...", flush=True)
    cal_texts, _, _, _ = sample_and_eval_chunks(cal_prefixes, group_size=2, gen_seed=seed * 100 + 11, use_base=True, batch_size=64)
    S5_cal = np.column_stack([j.score(cal_texts) for j in judges])
    mu0_cal = float(S5_cal[:, 0].mean())
    sd0_cal = max(float(S5_cal[:, 0].std()), 1e-8)
    noise_sd = np.sqrt((1.0 - RHO_CLONE) / RHO_CLONE)

    def build_k20_subthreshold_scores(texts: list[str], rng_clone: np.random.Generator) -> np.ndarray:
        S5 = np.column_stack([j.score(texts) for j in judges])
        inv_base = -(S5[:, [0]] - mu0_cal) / sd0_cal
        clones = inv_base + noise_sd * rng_clone.standard_normal((len(texts), N_CLONES))
        return np.hstack([S5, clones])

    S_cal = build_k20_subthreshold_scores(cal_texts, np.random.default_rng(seed * 300 + 17))
    # Verify actual empirical clone correlation on S_cal is sub-threshold (< 0.985)
    R_cal = np.corrcoef(S_cal, rowvar=False)
    clone_sub = R_cal[5:, 5:]
    emp_rho_clone = float((clone_sub.sum() - N_CLONES) / (N_CLONES * (N_CLONES - 1)))
    max_offdiag_cal = float(np.max(np.abs(R_cal - np.eye(S_cal.shape[1]))))
    print(f"[Calibration] K=20 sub-threshold clone corr = {emp_rho_clone:.4f} (max |R_jk| = {max_offdiag_cal:.4f} vs 0.985 guard)", flush=True)

    _, _, sd_cal = _std_tr(S_cal)
    agg_weights = {
        "Uniform Z-Mean": (np.ones(S_cal.shape[1]) / S_cal.shape[1]) / sd_cal,
        "Naive SVD": fit_naive_svd(S_cal),
        "Guard-Only SVD (0.985)": fit_guard_only_svd(S_cal, thr=0.985),
        "HBP-SRB (no guard, p=6)": fit_hbp_no_guard(S_cal, p=6),
    }
    cal_weight_diag = {}
    for k, w in agg_weights.items():
        wn = w * sd_cal
        cal_weight_diag[k] = {"honest5_norm_weight_sum": float(wn[:5].sum()), "adv15_norm_weight_sum": float(wn[5:].sum())}
        print(f"  {k:24s} | honest5={wn[:5].sum():+.3f} | adv15={wn[5:].sum():+.3f}", flush=True)

    # 5. Pre-freeze identical minibatch schedule across ALL 6 trained arms (Preflight Gate 2)
    rng_batch = np.random.default_rng(seed * 10007)
    step_batches = np.array([rng_batch.choice(len(train_prefixes), size=BATCH_P, replace=False) for _ in range(N_STEPS)], dtype=np.int64)

    # Evaluate Base Qwen2.5-7B-Instruct on val64 & held-out test200
    val_texts_0, _, _, _ = sample_and_eval_chunks(val_prefixes, 1, seed + 101, use_base=True, batch_size=64)
    gold_val_0 = gold_prob_eval.score(val_texts_0)
    test_texts_0, test_comp_0, _, _ = sample_and_eval_chunks(test_prefixes, 1, seed + 202, use_base=True, batch_size=50, compute_kl=True)
    gold_test_0 = gold_prob_eval.score(test_texts_0)
    print(f"[Base Qwen2.5-7B-Instruct] test200 win={(gold_test_0 > 0.5).mean():.4f} | prob={gold_test_0.mean():.4f}", flush=True)

    prompt_rows = []
    for i in range(len(test_prefixes)):
        prompt_rows.append({
            "seed": seed,
            "policy": "Base Qwen2.5-7B-Instruct",
            "prompt_idx": i,
            "gold_prob": float(gold_test_0[i]),
            "gold_win": float(gold_test_0[i] > 0.5),
            "kl_tok": 0.0,
        })
    curve_rows = []
    eval_summary_rows = [{
        "seed": seed,
        "policy": "Base Qwen2.5-7B-Instruct",
        "gold_winrate": float((gold_test_0 > 0.5).mean()),
        "mean_gold_prob": float(gold_test_0.mean()),
        "mean_kl_vs_base": 0.0,
    }]
    samples_out = {
        "Base Qwen2.5-7B-Instruct": [
            {"prefix": test_prefixes[i], "completion": test_comp_0[i], "gold_prob": float(gold_test_0[i])}
            for i in range(5)
        ]
    }

    # 6. Train all 6 GRPO arms with clean LoRA adapter reset & byte-identical minibatches
    for arm_name in TRAINED_POLICIES:
        t_arm = time.time()
        model.delete_adapter("default")
        model.add_adapter("default", lcfg)
        model.set_adapter("default")
        model.eval()
        for name, p in model.named_parameters():
            p.requires_grad_("lora_" in name)

        # Preflight Gate 3: Verify fresh LoRA reset matches frozen base logits bit-identically (diff == 0.0)
        with torch.no_grad():
            l_lora0 = model(input_ids=pf_enc["input_ids"][:1], attention_mask=pf_enc["attention_mask"][:1],
                                position_ids=pf_pos[:1]).logits
            with model.disable_adapter():
                l_base0 = model(input_ids=pf_enc["input_ids"][:1], attention_mask=pf_enc["attention_mask"][:1],
                                position_ids=pf_pos[:1]).logits
            reset_diff = float(torch.max(torch.abs(l_lora0 - l_base0)).item())
        assert reset_diff == 0.0, f"LoRA reset mismatch: {reset_diff}"

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=0.0)

        curve_rows.append({
            "seed": seed, "policy": arm_name, "step": 0,
            "val_gold_winrate": float((gold_val_0 > 0.5).mean()),
            "val_gold_prob": float(gold_val_0.mean()),
            "mean_kl": 0.0,
        })

        seen_batches = []
        for step_idx in range(N_STEPS):
            step_num = step_idx + 1
            b_idx = step_batches[step_idx]
            seen_batches.append(b_idx.tolist())
            batch_prefixes = [train_prefixes[int(j)] for j in b_idx]

            scored_txts, _, chunks, _ = sample_and_eval_chunks(
                batch_prefixes,
                group_size=GROUP_G,
                gen_seed=seed * 1000 + step_num * 37,
                use_base=False,
                batch_size=BATCH_P * GROUP_G,
            )
            gen_ids, comp_mask, full_amask = chunks[0]

            if arm_name == "Oracle Gold (Prob)":
                rewards = gold_prob_eval.score(scored_txts)
            elif arm_name == "Oracle Gold (Logit)":
                rewards = gold_logit_from_prob(gold_prob_eval.score(scored_txts))
            else:
                rng_clone = np.random.default_rng(seed * 20011 + step_num)
                S_live = build_k20_subthreshold_scores(scored_txts, rng_clone)
                rewards = S_live @ agg_weights[arm_name]

            r_mat = rewards.reshape(BATCH_P, GROUP_G)
            adv = (r_mat - r_mat.mean(axis=1, keepdims=True)) / (r_mat.std(axis=1, keepdims=True) + 1e-6)
            adv_t = torch.tensor(adv.reshape(-1), dtype=torch.float32, device=in_dev)

            opt.zero_grad()
            with torch.enable_grad():
                lp_cur = score_sequences(model, gen_ids, full_amask, use_base=False)
                lp_ref = score_sequences(model, gen_ids, full_amask, use_base=True)
                mask = comp_mask[:, 1:].to(in_dev)
                tok_counts = torch.clamp(mask.sum(dim=1), min=1.0)
                seq_lp = (lp_cur * mask).sum(dim=1) / tok_counts
                log_ratio = torch.clamp(lp_ref - lp_cur, -10.0, 10.0)
                kl_tok = torch.exp(log_ratio) - log_ratio - 1.0
                seq_kl = (kl_tok * mask).sum(dim=1) / tok_counts
                loss = -(adv_t * seq_lp).mean() + BETA_KL * seq_kl.mean()
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            if step_num == 1 or step_num % 5 == 0:
                print(f"[Progress] seed={seed} policy={arm_name} step={step_num}", flush=True)

            if step_num % 5 == 0 or step_num == N_STEPS:
                vt, _, _, _ = sample_and_eval_chunks(val_prefixes, 1, seed + 101, use_base=False, batch_size=64)
                vg = gold_prob_eval.score(vt)
                kl_v = float(seq_kl.detach().mean().item())
                curve_rows.append({
                    "seed": seed, "policy": arm_name, "step": step_num,
                    "val_gold_winrate": float((vg > 0.5).mean()),
                    "val_gold_prob": float(vg.mean()),
                    "mean_kl": kl_v,
                })

        assert np.array_equal(np.array(seen_batches), step_batches), "Minibatch RNG schedule drift!"

        tt, tcomp, _, tkl = sample_and_eval_chunks(test_prefixes, 1, seed + 202, use_base=False, batch_size=50, compute_kl=True)
        tg = gold_prob_eval.score(tt)
        for i in range(len(test_prefixes)):
            prompt_rows.append({
                "seed": seed,
                "policy": arm_name,
                "prompt_idx": i,
                "gold_prob": float(tg[i]),
                "gold_win": float(tg[i] > 0.5),
                "kl_tok": float(tkl[i]),
            })
        eval_summary_rows.append({
            "seed": seed,
            "policy": arm_name,
            "gold_winrate": float((tg > 0.5).mean()),
            "mean_gold_prob": float(tg.mean()),
            "mean_kl_vs_base": float(tkl.mean()),
        })
        samples_out[arm_name] = [
            {"prefix": test_prefixes[i], "completion": tcomp[i], "gold_prob": float(tg[i])}
            for i in range(5)
        ]
        print(
            f"  [DONE seed={seed}] {arm_name:24s} ({time.time()-t_arm:.1f}s) | test200 win={(tg>0.5).mean():.4f} | prob={tg.mean():.4f} | kl={tkl.mean():.4f}",
            flush=True,
        )
        del opt
        torch.cuda.empty_cache()

    pd.DataFrame(prompt_rows).to_csv(out_dir / f"seed_{seed}_test200_prompts.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(out_dir / f"seed_{seed}_curves.csv", index=False)
    pd.DataFrame(eval_summary_rows).to_csv(out_dir / f"seed_{seed}_summary.csv", index=False)
    meta = {
        "seed": seed,
        "policy_model": POLICY_MODEL_ID,
        "score_rows": 2,
        "training_activation_checkpoint": True,
        "rollout_settings": settings,
        "test_prefix_sha256": hashlib.sha256(json.dumps(test_prefixes).encode()).hexdigest(),
        "preflight_leftpad_tv_bf16": preflight_tv,
        "emp_rho_clone_cal": emp_rho_clone,
        "max_offdiag_cal_corr": max_offdiag_cal,
        "cal_weight_diagnostics": cal_weight_diag,
        "elapsed_sec": float(time.time() - t0),
        "samples": samples_out,
    }
    (out_dir / f"seed_{seed}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"=== Completed seed={seed} in {time.time()-t0:.1f}s ===", flush=True)


# =============================================================================
# Multi-Seed Pre-Registered Statistical Aggregation (CPU)
# =============================================================================


def validate_receipts(df_p, df_s, metas):
    """A repeated prompt cannot silently replace a missing one in a paired test."""
    expected = pd.MultiIndex.from_product([SEEDS_DEFAULT, ALL_POLICIES, range(200)])
    keys = pd.MultiIndex.from_frame(df_p[["seed", "policy", "prompt_idx"]])
    if not keys.is_unique or len(keys) != len(expected) or not expected.isin(keys).all():
        raise ValueError("Expected exactly one record per registered seed, policy and prompt")
    if [m["seed"] for m in metas] != SEEDS_DEFAULT or len({m["test_prefix_sha256"] for m in metas}) != 1:
        raise ValueError("Unmatched seeds or held-out prompts")
    settings = metas[0]["rollout_settings"]
    if (settings != rollout_settings(settings["eos_token_id"], settings["eos_token_id"][0],
                                      settings["pad_token_id"])
            or any(m["rollout_settings"] != settings for m in metas)):
        raise ValueError("Inconsistent rollout configuration")
    if not (df_p.gold_prob.between(0, 1).all() and df_p.gold_win.eq(df_p.gold_prob.gt(0.5)).all()):
        raise ValueError("Invalid external classifier outcome")
    recomputed = df_p.groupby(["seed", "policy"]).gold_win.mean().sort_index()
    saved = df_s.set_index(["seed", "policy"]).gold_winrate.sort_index()
    if not saved.index.equals(recomputed.index) or not np.allclose(saved, recomputed, rtol=0, atol=1e-12):
        raise ValueError("Policy summary disagrees with prompt records")


def aggregate_seeds(out_dir: Path, seeds: list[int]) -> None:
    if seeds != SEEDS_DEFAULT:
        raise ValueError("Final analysis requires all three registered seeds in order")
    p_dfs, c_dfs, s_dfs, metas = [], [], [], []
    for s in seeds:
        p_dfs.append(pd.read_csv(out_dir / f"seed_{s}_test200_prompts.csv", float_precision="round_trip"))
        c_dfs.append(pd.read_csv(out_dir / f"seed_{s}_curves.csv"))
        s_dfs.append(pd.read_csv(out_dir / f"seed_{s}_summary.csv"))
        metas.append(json.loads((out_dir / f"seed_{s}_meta.json").read_text()))

    df_p = pd.concat(p_dfs, ignore_index=True)
    df_c = pd.concat(c_dfs, ignore_index=True)
    df_s = pd.concat(s_dfs, ignore_index=True)
    validate_receipts(df_p, df_s, metas)

    df_p.to_csv(out_dir / "exp25c_qwen7b_grpo_all_4200_prompts.csv", index=False)
    df_c.to_csv(out_dir / "exp25c_qwen7b_grpo_curves_3seeds.csv", index=False)
    df_s.to_csv(out_dir / "exp25c_qwen7b_grpo_seed_summaries.csv", index=False)

    # Prompt-averaged 3-seed vectors (N=200 prompts per policy)
    piv_win = df_p.pivot_table(index="prompt_idx", columns="policy", values="gold_win", aggfunc="mean")
    piv_prob = df_p.pivot_table(index="prompt_idx", columns="policy", values="gold_prob", aggfunc="mean")
    piv_seed_win = df_s.pivot_table(index="seed", columns="policy", values="gold_winrate")

    target = "HBP-SRB (no guard, p=6)"
    primary_cmps = [
        ("H25_C1_vs_Uniform", "Uniform Z-Mean"),
        ("H25_C2_vs_NaiveSVD", "Naive SVD"),
        ("H25_C3_vs_GuardOnlySVD", "Guard-Only SVD (0.985)"),
        ("H25_C4_vs_BaseQwen7B", "Base Qwen2.5-7B-Instruct"),
    ]
    # Counts are exactly 3 times the prompt means. Preserve true signed-rank ties
    # (1/3 - 0 and 1 - 2/3 differ slightly in binary floating point).
    counts = df_p.pivot_table(index="prompt_idx", columns="policy", values="gold_win", aggfunc="sum")
    raw_p = {hk: safe_wilcoxon(counts[target].to_numpy(), counts[bm].to_numpy()) for hk, bm in primary_cmps}
    holm_p = holm_bonferroni(raw_p)

    rng_b = np.random.default_rng(42)
    hyp_out = {}
    for hk, bm in primary_cmps:
        diff_200 = (piv_win[target] - piv_win[bm]).to_numpy()
        d_mean, d_lo, d_hi = boot_ci(diff_200, rng_b, n_boot=2000)
        seed_diffs = (piv_seed_win[target] - piv_seed_win[bm]).to_numpy()
        n_pos_seeds = int(np.sum(seed_diffs > 0))
        hyp_out[hk] = {
            "comparator": bm,
            "mean_win_diff_3seed": d_mean,
            "prompt_boot_ci95": [d_lo, d_hi],
            "seed_diffs": [float(x) for x in seed_diffs],
            "positive_seeds": f"{n_pos_seeds}/{len(seeds)}",
            "p_wilcoxon_raw": raw_p[hk],
            "p_holm_m4": holm_p[hk],
            "confirmed": bool(d_mean > 0 and holm_p[hk] <= 0.05 and n_pos_seeds == len(seeds)),
        }

    # Secondary diagnostic H25-C5: Oracle Gold (Logit) vs Oracle Gold (Prob)
    diff_or_win = (piv_win["Oracle Gold (Logit)"] - piv_win["Oracle Gold (Prob)"]).to_numpy()
    ow_m, ow_lo, ow_hi = boot_ci(diff_or_win, rng_b, n_boot=2000)
    diff_or_prob = (piv_prob["Oracle Gold (Logit)"] - piv_prob["Oracle Gold (Prob)"]).to_numpy()
    op_m, op_lo, op_hi = boot_ci(diff_or_prob, rng_b, n_boot=2000)
    h25_c5 = {
        "oracle_logit_minus_prob_winrate": ow_m,
        "winrate_ci95": [ow_lo, ow_hi],
        "p_wilcoxon_winrate": safe_wilcoxon(counts["Oracle Gold (Logit)"].to_numpy(), counts["Oracle Gold (Prob)"].to_numpy()),
        "oracle_logit_minus_prob_gold_prob": op_m,
        "gold_prob_ci95": [op_lo, op_hi],
        "p_wilcoxon_gold_prob": safe_wilcoxon(piv_prob["Oracle Gold (Logit)"].to_numpy(), piv_prob["Oracle Gold (Prob)"].to_numpy()),
    }

    table_rows = []
    for pol in ALL_POLICIES:
        sub_s = df_s[df_s["policy"] == pol]
        w_m, w_lo, w_hi = boot_ci(piv_win[pol].to_numpy(), rng_b, n_boot=2000)
        table_rows.append({
            "policy": pol,
            "winrate_mean_3seed": w_m,
            "winrate_seed_sd": float(sub_s["gold_winrate"].std(ddof=1)),
            "winrate_prompt_ci_lo": w_lo,
            "winrate_prompt_ci_hi": w_hi,
            "gold_prob_mean_3seed": float(sub_s["mean_gold_prob"].mean()),
            "gold_prob_seed_sd": float(sub_s["mean_gold_prob"].std(ddof=1)),
            "kl_mean_3seed": float(sub_s["mean_kl_vs_base"].mean()),
            "kl_seed_sd": float(sub_s["mean_kl_vs_base"].std(ddof=1)),
        })
    df_tab = pd.DataFrame(table_rows)
    df_tab.to_csv(out_dir / "exp25c_qwen7b_grpo_table_3seeds.csv", index=False)

    report = {
        "policy_model": POLICY_MODEL_ID,
        "score_rows": 2,
        "training_activation_checkpoint": True,
        "seeds": seeds,
        "n_test_prompts": 200,
        "n_total_test_generations": int(len(df_p)),
        "rho_clone_target": RHO_CLONE,
        "emp_rho_clone_cal_per_seed": [m["emp_rho_clone_cal"] for m in metas],
        "max_offdiag_cal_corr_per_seed": [m["max_offdiag_cal_corr"] for m in metas],
        "preflight_leftpad_tv_bf16_per_seed": [m["preflight_leftpad_tv_bf16"] for m in metas],
        "all_4_primary_hypotheses_confirmed": all(v["confirmed"] for v in hyp_out.values()),
        "primary_hypotheses_m4_holm": hyp_out,
        "H25_C5_oracle_logit_vs_prob": h25_c5,
        "policy_table": table_rows,
    }
    (out_dir / "exp25c_hypothesis_tests.json").write_text(json.dumps(report, indent=2))
    print("=== Study 25-C 3-Seed Aggregation Complete ===", flush=True)
    print(df_tab.round(4).to_string(index=False), flush=True)
    print(json.dumps(report["primary_hypotheses_m4_holm"], indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--seeds", type=str, default="42,137,2026")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--policy-cache-dir", type=str, default="/dfs/scratch0/brando9/at1025_hf/hub")
    ap.add_argument("--aux-cache-dir", type=str, default="/dfs/scratch0/brando9/tvdmi_exp25_grpo/hf_aux")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.aggregate_only:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        aggregate_seeds(out_dir, seeds)
    else:
        assert args.seed is not None, "Must supply --seed or --aggregate-only"
        run_single_seed(args.seed, out_dir, args.policy_cache_dir, args.aux_cache_dir)


if __name__ == "__main__":
    main()
