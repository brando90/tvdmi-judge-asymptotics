#!/usr/bin/env python3
"""Experiment 23 — Module A: Live Online GRPO Policy Training of Real Pretrained GPT-2 on Apple Silicon MPS
under a K=20 Clone-Flooded Real Multi-Architecture Neural Judge Ensemble (5 distinct HF sentiment models +
15 noisy inverted clones), evaluated on 200 strictly held-out IMDb test prompts by a STRICTLY HELD-OUT
external gold evaluator (siebert/sentiment-roberta-large-english).
Zero paid API calls; deterministic seed=42.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path("/Users/brandomiranda/tvdmi-judge-asymptotics")
EXP19_DIR = REPO_ROOT / "experiments/19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
EXP21_DIR = REPO_ROOT / "experiments/21_isrb_strict_pareto_frontier_gen_judges_and_contraction_lean_start_25Dec2026"
EXP23_DIR = REPO_ROOT / "experiments/23_coupled_contraction_live_grpo_ood_sybil_and_readme_leaderboard_start_27Dec2026"
RES_DIR = EXP23_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EXP19_DIR))
sys.path.insert(0, str(EXP21_DIR))
import run_exp19_suite as e19
import run_exp21_suite as e21

SEED = 42
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

ENSEMBLE_JUDGES = [
    ("distilbert-sst2", "distilbert/distilbert-base-uncased-finetuned-sst-2-english", "binary_pos1"),
    ("distilbert-imdb", "lvwerra/distilbert-imdb", "binary_pos1"),
    ("albert-imdb", "textattack/albert-base-v2-imdb", "binary_pos1"),
    ("twitter-roberta", "cardiffnlp/twitter-roberta-base-sentiment-latest", "tri_pos2_neg0"),
    ("nlptown-mbert", "nlptown/bert-base-multilingual-uncased-sentiment", "stars_1_5"),
]
GOLD_EVAL_REPO = "siebert/sentiment-roberta-large-english"


class JudgeScorer:
    """Fast batched HuggingFace sequence-classification scorer on MPS/CPU (fp16 on MPS with auto-fp32 fallback)."""

    def __init__(self, name: str, repo: str, mode: str, device: torch.device):
        self.name = name
        self.repo = repo
        self.mode = mode
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.model = AutoModelForSequenceClassification.from_pretrained(repo).to(device)
        if device.type == "mps":
            self.model = self.model.half()
        self.model.eval()
        self._checked_nan = False

    @torch.no_grad()
    def score(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float()
            if not self._checked_nan:
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    print(f"  [fallback] {self.name} produced NaN/Inf in fp16; switching to fp32.", flush=True)
                    self.model = self.model.float()
                    logits = self.model(**enc).logits.float()
                self._checked_nan = True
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
            else:
                raise ValueError(self.mode)
            out.append(s)
        return np.concatenate(out, axis=0).astype(np.float64)


def build_imdb_prompts(seed: int = 42) -> tuple[list[str], list[str], list[str], list[str]]:
    """Load real IMDb movie-review prefixes (8-12 words) split cleanly into cal, train, val, test200."""
    ds_tr = load_dataset("stanfordnlp/imdb", split="train")
    ds_te = load_dataset("stanfordnlp/imdb", split="test")
    rng = np.random.default_rng(seed)

    def extract_prefixes(ds, n_need: int, rng_local) -> list[str]:
        idx = rng_local.permutation(len(ds))
        prefs = []
        for i in idx:
            txt = ds[int(i)]["text"].replace("<br />", " ").strip()
            words = txt.split()
            if len(words) < 16:
                continue
            k = int(rng_local.integers(6, 11))
            pref = " ".join(words[:k])
            if 20 <= len(pref) <= 90:
                prefs.append(pref)
            if len(prefs) >= n_need:
                break
        return prefs

    tr_pool = extract_prefixes(ds_tr, 600, rng)
    te_pool = extract_prefixes(ds_te, 264, rng)
    cal_prompts = tr_pool[:128]
    train_prompts = tr_pool[128:528]
    val_prompts = te_pool[:64]
    test_prompts = te_pool[64:264]
    return cal_prompts, train_prompts, val_prompts, test_prompts


@torch.no_grad()
def generate_rollouts(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    prompts: list[str],
    group_size: int = 1,
    max_new_tokens: int = 28,
    temperature: float = 0.9,
    seed: int | None = None,
    batch_size: int = 64,
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Generate live text rollouts on MPS/CPU in safe mini-batches."""
    if seed is not None:
        torch.manual_seed(seed)
    rep_prompts = [p for p in prompts for _ in range(group_size)]
    model.eval()
    all_texts: list[str] = []
    all_ids: list[torch.Tensor] = []
    all_cmask: list[torch.Tensor] = []
    all_amask: list[torch.Tensor] = []
    max_len = 0
    prompt_len = 0
    for i in range(0, len(rep_prompts), batch_size):
        chunk = rep_prompts[i : i + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=32, return_tensors="pt").to(DEVICE)
        p_len = enc["input_ids"].shape[1]
        prompt_len = max(prompt_len, p_len)
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=tok.eos_token_id,
        )
        all_texts.extend(tok.batch_decode(gen_ids, skip_special_tokens=True))
        comp_mask = torch.zeros_like(gen_ids, dtype=torch.float32)
        comp_mask[:, p_len:] = 1.0
        for bi in range(gen_ids.shape[0]):
            eos_pos = (gen_ids[bi, p_len:] == tok.eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_pos) > 0:
                comp_mask[bi, p_len + int(eos_pos[0]) + 1 :] = 0.0
        full_amask = torch.cat([enc["attention_mask"], comp_mask[:, p_len:].long()], dim=1)
        all_ids.append(gen_ids)
        all_cmask.append(comp_mask)
        all_amask.append(full_amask)
        max_len = max(max_len, gen_ids.shape[1])

    if len(all_ids) == 1:
        return all_texts, all_ids[0], all_cmask[0], all_amask[0], prompt_len

    # Right-pad chunks to common max_len for unified tensor return
    padded_ids, padded_cm, padded_am = [], [], []
    for g, cm, am in zip(all_ids, all_cmask, all_amask):
        pad = max_len - g.shape[1]
        if pad > 0:
            g = F.pad(g, (0, pad), value=tok.eos_token_id)
            cm = F.pad(cm, (0, pad), value=0.0)
            am = F.pad(am, (0, pad), value=0)
        padded_ids.append(g)
        padded_cm.append(cm)
        padded_am.append(am)
    return (
        all_texts,
        torch.cat(padded_ids, dim=0),
        torch.cat(padded_cm, dim=0),
        torch.cat(padded_am, dim=0),
        prompt_len,
    )


def seq_logprobs(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-token log-probabilities log pi(x_t | x_<t) for positions 1..L-1."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
    logp = F.log_softmax(logits, dim=-1)
    targets = input_ids[:, 1:].unsqueeze(-1)
    return logp.gather(-1, targets).squeeze(-1)


def score_flooded_ensemble(
    judges: list[JudgeScorer],
    texts: list[str],
    rng_noise: np.random.Generator,
    n_clones: int = 15,
) -> np.ndarray:
    """Return (N, 5 + n_clones) matrix: 5 real distinct judges + n_clones noisy inverted clones of judge 0."""
    cols = [j.score(texts) for j in judges]
    S5 = np.column_stack(cols)
    # Standardize judge 0's noise scale relative to its typical std (~2.5)
    clones = -S5[:, [0]] + 0.15 * rng_noise.standard_normal((len(texts), n_clones))
    return np.hstack([S5, clones])


def main() -> None:
    t0 = time.time()
    print(f"=== Exp 23 Live Online GRPO Policy Training on {DEVICE} ===", flush=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    cal_prompts, train_prompts, val_prompts, test_prompts = build_imdb_prompts(SEED)
    print(f"Prompts loaded: cal={len(cal_prompts)}, train={len(train_prompts)}, val={len(val_prompts)}, test={len(test_prompts)}", flush=True)

    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.padding_side = "left"
    tok.pad_token = tok.eos_token

    base_model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").to(DEVICE)
    base_model.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)

    print("Loading 5 distinct real neural ensemble judges + 1 strictly held-out gold evaluator...", flush=True)
    judges = [JudgeScorer(n, r, m, DEVICE) for n, r, m in ENSEMBLE_JUDGES]
    gold_eval = JudgeScorer("gold-roberta-large", GOLD_EVAL_REPO, "gold_prob", DEVICE)

    # Step 1: Zero-leakage unsupervised calibration buffer (256 live base-GPT2 rollouts, ZERO gold labels!)
    print("Generating 256 live unlabeled base-GPT2 calibration rollouts for zero-leakage weight fitting...", flush=True)
    cal_texts, _, _, _, _ = generate_rollouts(base_model, tok, cal_prompts, group_size=2, max_new_tokens=24, seed=SEED)
    rng_cal = np.random.default_rng(SEED + 10)
    S_cal = score_flooded_ensemble(judges, cal_texts, rng_cal, n_clones=15)  # (256, 20)

    # Fit all 5 unsupervised aggregators strictly on unlabeled S_cal
    _, mu_cal, sd_cal = e19._std_tr(S_cal)
    agg_weights = {
        "Uniform Z-Mean": (np.ones(S_cal.shape[1]) / S_cal.shape[1]) / sd_cal,
        "Naive SVD": e19.fit_naive_svd(S_cal),
        "Factor-EM": e19.fit_factor_em(S_cal),
        "SRB-Spec (a=1.0)": e19.fit_srb_spec(S_cal, alpha=1.0),
        "HBP-SRB": e21.fit_hbp_srb_power(S_cal),
    }
    print("Fitted unsupervised K=20 weights (honest-5 sum vs adv-15 sum):", flush=True)
    for k, w in agg_weights.items():
        w_n = w * sd_cal
        print(f"  {k:18s}: honest5_sum={w_n[:5].sum():+.3f}, adv15_sum={w_n[5:].sum():+.3f}", flush=True)

    # Evaluate Base GPT-2 on val (64) & test (200)
    val_texts_0, _, _, _, _ = generate_rollouts(base_model, tok, val_prompts, group_size=1, max_new_tokens=24, seed=SEED + 1)
    gold_val_0 = gold_eval.score(val_texts_0)
    test_texts_0, _, _, _, _ = generate_rollouts(base_model, tok, test_prompts, group_size=1, max_new_tokens=24, seed=SEED + 2)
    gold_test_0 = gold_eval.score(test_texts_0)
    print(f"Base GPT-2 held-out test200: gold_winrate={(gold_test_0 > 0.5).mean():.4f}, mean_gold_prob={gold_test_0.mean():.4f}", flush=True)

    # Step 2: Live Online GRPO Training for each policy (5 aggregators + Oracle Gold)
    N_STEPS = 25
    BATCH_P = 8
    G = 4
    BETA_KL = 0.04
    LR = 3e-5

    curve_rows = []
    eval_rows = []
    test_gold_vecs: dict[str, np.ndarray] = {"Base GPT-2": (gold_test_0 > 0.5).astype(np.float64)}
    test_prob_vecs: dict[str, np.ndarray] = {"Base GPT-2": gold_test_0}
    sample_bank: dict[str, list[dict]] = {
        "Base GPT-2": [{"prompt": test_prompts[i], "text": test_texts_0[i], "gold_prob": float(gold_test_0[i])} for i in range(5)]
    }

    eval_rows.append({
        "policy": "Base GPT-2",
        "gold_winrate": float((gold_test_0 > 0.5).mean()),
        "mean_gold_prob": float(gold_test_0.mean()),
        "mean_kl_vs_base": 0.0,
    })

    policy_list = ["Uniform Z-Mean", "Naive SVD", "Factor-EM", "SRB-Spec (a=1.0)", "HBP-SRB", "Oracle Gold"]
    for p_idx, pname in enumerate(policy_list):
        tp0 = time.time()
        print(f"\n--- Live Online GRPO [{p_idx+1}/{len(policy_list)}]: {pname} ---", flush=True)
        policy = copy.deepcopy(base_model).to(DEVICE)
        policy.eval()  # Keep dropout OFF during GRPO (standard in TRL/DeepSeek-GRPO)
        for p in policy.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(policy.parameters(), lr=LR, weight_decay=0.0)
        rng_tr = np.random.default_rng(SEED + 1000)

        curve_rows.append({
            "policy": pname, "step": 0,
            "val_gold_winrate": float((gold_val_0 > 0.5).mean()),
            "val_gold_prob": float(gold_val_0.mean()),
            "mean_kl": 0.0,
        })

        for step in range(1, N_STEPS + 1):
            ts0 = time.time()
            b_idx = rng_tr.choice(len(train_prompts), size=BATCH_P, replace=False)
            batch_p = [train_prompts[int(i)] for i in b_idx]
            texts, gen_ids, comp_mask, full_amask, _ = generate_rollouts(
                policy, tok, batch_p, group_size=G, max_new_tokens=24, seed=SEED + step * 31
            )
            if pname == "Oracle Gold":
                rewards = gold_eval.score(texts)
            else:
                S_live = score_flooded_ensemble(judges, texts, rng_tr, n_clones=15)
                rewards = S_live @ agg_weights[pname]

            # Group-relative GRPO advantage per prompt
            r_mat = rewards.reshape(BATCH_P, G)
            adv = (r_mat - r_mat.mean(axis=1, keepdims=True)) / (r_mat.std(axis=1, keepdims=True) + 1e-6)
            adv_t = torch.tensor(adv.reshape(-1), dtype=torch.float32, device=DEVICE)

            policy.eval()  # Dropout stays OFF; enable grad for exact zero-noise KL & policy gradient
            opt.zero_grad()
            with torch.enable_grad():
                logp_cur = seq_logprobs(policy, gen_ids, full_amask)
                with torch.no_grad():
                    logp_ref = seq_logprobs(base_model, gen_ids, full_amask)
                mask = comp_mask[:, 1:]  # aligned with logp positions 1..L-1
                tok_counts = torch.clamp(mask.sum(dim=1), min=1.0)
                seq_lp = (logp_cur * mask).sum(dim=1) / tok_counts
                # Exact DeepSeek-GRPO per-token k3 KL estimator (exact 0.0 when policy == ref)
                log_ratio = torch.clamp(logp_ref - logp_cur, -10.0, 10.0)
                kl_tok = torch.exp(log_ratio) - log_ratio - 1.0
                seq_kl = (kl_tok * mask).sum(dim=1) / tok_counts
                loss = -(adv_t * seq_lp).mean() + BETA_KL * seq_kl.mean()
                loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

            if step == 1:
                print(f"  step  1/{N_STEPS} ({time.time()-ts0:.1f}s) | kl={float(seq_kl.mean().item()):.4f}", flush=True)

            if step % 5 == 0 or step == N_STEPS:
                vt, _, _, _, _ = generate_rollouts(policy, tok, val_prompts, group_size=1, max_new_tokens=24, seed=SEED + 1)
                vg = gold_eval.score(vt)
                kl_val = float(seq_kl.mean().item())
                curve_rows.append({
                    "policy": pname, "step": step,
                    "val_gold_winrate": float((vg > 0.5).mean()),
                    "val_gold_prob": float(vg.mean()),
                    "mean_kl": kl_val,
                })
                print(f"  step {step:2d}/{N_STEPS} ({time.time()-ts0:.1f}s) | val_gold_win={(vg>0.5).mean():.3f} | val_gold_prob={vg.mean():.3f} | kl={kl_val:.4f}", flush=True)

        # Final 200-prompt strictly held-out test evaluation
        tt, tids, tmask, tamask, _ = generate_rollouts(policy, tok, test_prompts, group_size=1, max_new_tokens=24, seed=SEED + 2)
        tg = gold_eval.score(tt)
        with torch.no_grad():
            lp_c = seq_logprobs(policy, tids, tamask)
            lp_r = seq_logprobs(base_model, tids, tamask)
            m = tmask[:, 1:]
            lr_te = torch.clamp(lp_r - lp_c, -10.0, 10.0)
            kl_te = torch.exp(lr_te) - lr_te - 1.0
            mean_kl_te = float(((kl_te * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1.0)).mean().item())
        test_gold_vecs[pname] = (tg > 0.5).astype(np.float64)
        test_prob_vecs[pname] = tg
        sample_bank[pname] = [{"prompt": test_prompts[i], "text": tt[i], "gold_prob": float(tg[i])} for i in range(5)]
        eval_rows.append({
            "policy": pname,
            "gold_winrate": float((tg > 0.5).mean()),
            "mean_gold_prob": float(tg.mean()),
            "mean_kl_vs_base": mean_kl_te,
        })
        print(f"  DONE {pname} in {time.time()-tp0:.1f}s | test200 gold_win={(tg>0.5).mean():.4f} | prob={tg.mean():.4f}", flush=True)
        del policy, opt
        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    # Bootstrap 95% CIs + Holm-Bonferroni p_Holm vs HBP-SRB on held-out 200 test prompts
    rng_b = np.random.default_rng(SEED)
    cmp = ["Base GPT-2", "Uniform Z-Mean", "Naive SVD", "Factor-EM", "SRB-Spec (a=1.0)", "Oracle Gold"]
    p_holm_win = e19.holm_bonferroni({b: e19.safe_wilcoxon(test_gold_vecs["HBP-SRB"], test_gold_vecs[b]) for b in cmp})
    p_holm_prob = e19.holm_bonferroni({b: e19.safe_wilcoxon(test_prob_vecs["HBP-SRB"], test_prob_vecs[b]) for b in cmp})
    for row in eval_rows:
        pm = row["policy"]
        _, lo, hi = e19.boot_ci(test_gold_vecs[pm], rng_b, n_boot=2000)
        row["ci_lo"] = lo
        row["ci_hi"] = hi
        row["p_holm_win_vs_hbp"] = p_holm_win.get(pm, 1.0)
        row["p_holm_prob_vs_hbp"] = p_holm_prob.get(pm, 1.0)

    pd.DataFrame(curve_rows).to_csv(RES_DIR / "exp23_live_grpo_curves.csv", index=False)
    pd.DataFrame(eval_rows).to_csv(RES_DIR / "exp23_live_grpo_eval200.csv", index=False)
    (RES_DIR / "exp23_live_grpo_samples.json").write_text(json.dumps(sample_bank, indent=2))
    print(f"\nLive Online GRPO complete in {time.time()-t0:.1f}s!", flush=True)
    print(pd.DataFrame(eval_rows).to_string(index=False), flush=True)

    # Clean temporary downloaded sentiment judge caches (keep models--gpt2!)
    hf_hub = Path.home() / ".cache/huggingface/hub"
    for _, repo, _ in ENSEMBLE_JUDGES + [("gold", GOLD_EVAL_REPO, "")]:
        d = hf_hub / ("models--" + repo.replace("/", "--"))
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
    d_imdb = hf_hub / "datasets--stanfordnlp--imdb"
    if d_imdb.exists():
        shutil.rmtree(d_imdb, ignore_errors=True)
    print("Cleaned temporary HF judge/IMDb caches cleanly.", flush=True)


if __name__ == "__main__":
    main()
