"""Experiment 21 Module B: 14 Frontier 2025 Generative LLM Judges on RewardBench 2,
188-Judge Cross-Paradigm Fusion, and Downstream AlpacaEval Best-of-16 RLHF Selection.

At $0.00 paid API spend:
  1. Loads all 14 Frontier 2025 Generative LLM Judges (Claude Opus 4, Claude Sonnet 4,
     Claude 3.7/3.5 Sonnet, Claude 3 Opus/Haiku, Gemini 2.5 Pro/Flash, Gemini 1.5 Flash-8B,
     GPT-4.1/mini/nano, GPT-4o/mini) on RewardBench 2 (N=1,763), computing centered
     K_eff^var, within-provider vs cross-provider error correlation, dark knowledge,
     and real human anchor calibration curves.
  2. Aligns them with all 174 open-source RMs on common RewardBench 2 prompt IDs to
     measure 188-judge Cross-Paradigm K_eff^var and universal dark knowledge.
  3. Evaluates downstream AlpacaEval Best-of-16 RLHF selection (805 prompts x 16 candidates
     = 12,880 generations across 6 real RMs including naturally inverted
     PKU-Alignment/beaver-7b-v1.0-cost) under Natural and Cost-Clone Flood regimes.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

EXP21_DIR = Path(__file__).resolve().parent
EXP20_DIR = (
    EXP21_DIR.parent
    / "20_hbp_srb_exact_blue_real_human_prefs_and_diversity_floor_start_25Dec2026"
)
EXP19_DIR = (
    EXP21_DIR.parent
    / "19_icml2027_bulletproofing_theory_lean_baselines_natural_panels_start_25Dec2026"
)
RESULTS_DIR = EXP21_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE19 = Path("/tmp/tvdmi_exp19_cache")

sys.path.insert(0, str(EXP19_DIR))
sys.path.insert(0, str(EXP20_DIR))
sys.path.insert(0, str(EXP21_DIR))
import run_exp19_suite as e19  # noqa: E402
import run_exp20_real_diversity_floor as e20_div  # noqa: E402
import run_exp21_suite as e21  # noqa: E402

SEED = 42


def run_frontier_gen_rb2(rng: np.random.Generator) -> None:
    api = HfApi()
    rb2_files = api.list_repo_files("allenai/reward-bench-2-results", repo_type="dataset")
    gen_files = sorted(
        [f for f in rb2_files if f.startswith("eval-set-scores/") and any(k in f for k in ["anthropic/", "openai/", "google/"])]
    )
    res_list, names, fams = [], [], []
    ref_ids, ref_subs = None, None
    for fp in gen_files:
        p = hf_hub_download("allenai/reward-bench-2-results", fp, repo_type="dataset")
        d = json.load(open(p))
        ids = [str(x) for x in d.get("id", [])]
        subs = [str(x) for x in d.get("subset", [])]
        res = d.get("results", [])
        if ref_ids is None:
            ref_ids, ref_subs = ids, subs
        if ids == ref_ids and len(res) == len(ref_ids):
            arr = np.array([np.nan if x is None else float(x) for x in res], dtype=np.float64)
            res_list.append(arr)
            nm = fp.replace("eval-set-scores/", "").replace(".json", "")
            names.append(nm)
            fams.append(nm.split("/")[0].capitalize())

    R_all = np.column_stack(res_list)
    ok = np.all(~np.isnan(R_all), axis=1)
    R_gen = R_all[ok]
    gen_keys = [(ref_subs[i], ref_ids[i]) for i in range(len(ref_ids)) if ok[i]]

    # Analyze 14 Frontier 2025 Generative LLMs using exact Exp 20 centered variance analyzer
    s_gen, c_gen, a_gen = e20_div.analyze_binary_panel("RB2 Frontier Gen (14)", R_gen, fams, rng)

    # Cross-paradigm alignment with 174 open-source RMs on RB2
    rb2 = np.load(CACHE19 / "rb2_aligned.npz")
    rb2_meta = json.load(open(CACHE19 / "rb2_meta.json"))
    S2, chosen2 = rb2["S_centered"], rb2["cand_is_chosen"].astype(bool)
    N2, K2 = len(chosen2) // 4, S2.shape[1]
    R_rm = (np.argmax(S2.reshape(N2, 4, K2), axis=1) == np.argmax(chosen2.reshape(N2, 4), axis=1)[:, None]).astype(np.float64)
    rm_keys = list(zip(rb2_meta["subsets"], [str(x) for x in rb2_meta["prompt_ids"]]))

    gen_map = {}
    for idx, k in enumerate(gen_keys):
        if k not in gen_map:
            gen_map[k] = idx
    rm_idx, g_idx = [], []
    for ri, k in enumerate(rm_keys):
        if k in gen_map:
            rm_idx.append(ri)
            g_idx.append(gen_map[k])

    cross_info = {"n_aligned_188": len(rm_idx)}
    s_comb = None
    if len(rm_idx) >= 1500:
        R_comb = np.hstack([R_rm[rm_idx], R_gen[g_idx]])
        fams_comb = list(rb2_meta["families"]) + [f"Gen-{f}" for f in fams]
        s_comb, _, _ = e20_div.analyze_binary_panel("RB2 Combined (188)", R_comb, fams_comb, rng, n_draws=100)
        # Cross-paradigm correlation between 174 open-source RMs and 14 frontier generative LLMs
        E_comb = 1.0 - R_comb
        C_comb = np.nan_to_num(np.corrcoef(E_comb, rowvar=False), nan=0.0)
        cross_blk = C_comb[:K2, K2:]
        cross_info["rho_cross_paradigm_rm_vs_gen"] = float(np.mean(cross_blk))
        cross_info["keff_var_188"] = s_comb["K_eff_at_K_max"]
        cross_info["dark0_188"] = s_comb["dark_0pct"]
        cross_info["dark10_188"] = s_comb["near_dark_10pct"]

    # Merge with Exp 20 diversity summary + scaling curves + anchor curves
    df_div20 = pd.read_csv(EXP20_DIR / "results" / "real_diversity_floor_summary.csv")
    df_cur20 = pd.read_csv(EXP20_DIR / "results" / "real_scaling_curves.csv")
    df_anc20 = pd.read_csv(EXP20_DIR / "results" / "real_anchor_floor_estimation.csv")

    extra_sum = [s_gen] + ([s_comb] if s_comb is not None else [])
    pd.concat([df_div20, pd.DataFrame(extra_sum)], ignore_index=True).to_csv(RESULTS_DIR / "exp21_diversity_floor_summary.csv", index=False)
    pd.concat([df_cur20, pd.DataFrame(c_gen)], ignore_index=True).to_csv(RESULTS_DIR / "exp21_scaling_curves.csv", index=False)
    pd.concat([df_anc20, pd.DataFrame(a_gen)], ignore_index=True).to_csv(RESULTS_DIR / "exp21_anchor_floor_estimation.csv", index=False)
    (RESULTS_DIR / "exp21_cross_paradigm_188.json").write_text(json.dumps(cross_info, indent=2))

    print(
        f"14 Frontier Gen LLMs (N={s_gen['N']}): K_eff^var={s_gen['K_eff_at_K_max']:.2f} "
        f"(asymp {s_gen['K_eff_asymp']:.2f}), rho_in={s_gen['rho_err_within']:.3f}, "
        f"rho_out={s_gen['rho_err_across']:.3f}, dark0={s_gen['dark_0pct']:.4f}, dark10={s_gen['near_dark_10pct']:.4f}",
        flush=True,
    )
    print("188-Judge Cross-Paradigm:", cross_info, flush=True)


def _parse_multi_json(path: str) -> list[dict]:
    txt = open(path).read()
    dec = json.JSONDecoder()
    objs, idx, n = [], 0, len(txt)
    while idx < n:
        while idx < n and txt[idx].isspace():
            idx += 1
        if idx >= n:
            break
        obj, idx = dec.raw_decode(txt, idx)
        objs.append(obj)
    return objs


def run_alpaca_bon16(rng: np.random.Generator) -> None:
    rm_paths = [
        "best-of-n/alpaca_eval/tulu-13b/openbmb/UltraRM-13b.json",
        "best-of-n/alpaca_eval/tulu-13b/PKU-Alignment/beaver-7b-v1.0-reward.json",
        "best-of-n/alpaca_eval/tulu-13b/OpenAssistant/oasst-rm-2.1-pythia-1.4b-epoch-2.5.json",
        "best-of-n/alpaca_eval/tulu-13b/OpenAssistant/reward-model-deberta-v3-large-v2.json",
        "best-of-n/alpaca_eval/tulu-13b/weqweasdas/hh_rlhf_rm_open_llama_3b.json",
        "best-of-n/alpaca_eval/tulu-13b/PKU-Alignment/beaver-7b-v1.0-cost.json",  # naturally inverted!
    ]
    p_eval = hf_hub_download("allenai/reward-bench-results", "best-of-n/alpaca_eval/tulu-13b/bon_eval_results.json", repo_type="dataset")
    eval_res = json.load(open(p_eval))

    # Build (805 * 16, 6) candidate score matrix aligned by (prompt_id, cand_id)
    score_maps, names = [], []
    for rp in rm_paths:
        p = hf_hub_download("allenai/reward-bench-results", rp, repo_type="dataset")
        objs = _parse_multi_json(p)
        m = {
            (int(o["id"][0]), int(o["id"][1])): (float(o["scores"][0]) if isinstance(o["scores"], list) else float(o["scores"]))
            for o in objs
        }
        score_maps.append(m)
        names.append(rp.replace("best-of-n/alpaca_eval/tulu-13b/", "").replace(".json", ""))

    common = sorted(set.intersection(*(set(m.keys()) for m in score_maps)))
    # Group by prompt (16 candidates each)
    p_ids = sorted(set(k[0] for k in common))
    valid_p = [pid for pid in p_ids if all((pid, c) in score_maps[0] for c in range(16))]
    N_p = len(valid_p)
    S_raw = np.zeros((N_p, 16, len(names)), dtype=np.float64)
    for pi, pid in enumerate(valid_p):
        for ci in range(16):
            for ji, sm in enumerate(score_maps):
                S_raw[pi, ci, ji] = sm[(pid, ci)]
    # Within-prompt center each judge (double-centering removes prompt shift)
    S_c = (S_raw - S_raw.mean(axis=1, keepdims=True)).reshape(N_p * 16, len(names))

    # Strictly HELD-OUT target = UltraRM-13b (col 0, 49.1% AlpacaEval win-rate vs beaver-cost 35.8%!)
    # Exclude col 0 from ALL aggregator inputs (S_in has 5 RMs, with beaver-cost at index 4)
    ultra_scores = S_raw[:, :, 0]  # (N_p, 16)
    ultra_z = (ultra_scores - ultra_scores.mean(axis=1, keepdims=True)) / np.maximum(ultra_scores.std(axis=1, keepdims=True), 1e-8)
    ultra_top1 = np.argmax(ultra_scores, axis=1)
    cost_top1 = np.argmax(S_raw[:, :, 5], axis=1)

    S_in = S_c[:, 1:]  # strictly 5 input RMs (UltraRM-13b held out!)
    # 5-fold prompt-disjoint CV under: (1) Natural 5-RM panel (with real inverted beaver-cost), (2) Cost-Clone Flood (+15 noisy beaver-cost copies, K=20)
    folds = np.array_split(np.random.default_rng(SEED).permutation(N_p), 5)
    S_flood = np.hstack([S_in, S_in[:, [4]] + 0.05 * np.random.default_rng(SEED + 7).standard_normal((N_p * 16, 15))])

    bon_rows = []
    for reg_name, Sm in [("Natural 5-RM (UltraRM held out)", S_in), ("Cost-Clone Flood (K=20, UltraRM held out)", S_flood)]:
        for m_name, fn in [
            ("Uniform Z-Mean", None),
            ("Naive SVD", e19.fit_naive_svd),
            ("SML (Parisi)", e19.fit_sml_parisi),
            ("Factor-EM", e19.fit_factor_em),
            ("HC-Bal", e19.fit_hc_balanced),
            ("SRB-Spec (a=1.0)", lambda C: e19.fit_srb_spec(C, alpha=1.0)),
            ("HBP-SRB", e21.fit_hbp_srb_power),
        ]:
            oof = np.zeros(N_p * 16, dtype=np.float64)
            for te_p in folds:
                mp = np.zeros(N_p, dtype=bool); mp[te_p] = True
                tr_m, te_m = np.repeat(~mp, 16), np.repeat(mp, 16)
                if fn is None:
                    _, mu, sd = e19._std_tr(Sm[tr_m])
                    oof[te_m] = ((Sm[te_m] - mu) / sd).mean(axis=1)
                else:
                    oof[te_m] = Sm[te_m] @ fn(Sm[tr_m])
            oof_16 = oof.reshape(N_p, 16)
            pick = np.argmax(oof_16, axis=1)
            # Metrics: mean UltraRM-13b standardized score of chosen response, Top-1 match with UltraRM, avoidance of beaver-cost top-1
            mean_ultra_z = float(np.mean(ultra_z[np.arange(N_p), pick]))
            top1_ultra = float(np.mean(pick == ultra_top1))
            top1_cost = float(np.mean(pick == cost_top1))
            bon_rows.append({
                "regime": reg_name, "K": Sm.shape[1], "N_prompts": N_p, "method": m_name,
                "chosen_ultra_z": mean_ultra_z, "top1_match_ultra": top1_ultra, "top1_match_cost": top1_cost,
                "ultra_winrate_ref": float(eval_res["openbmb/UltraRM-13b"]["win_rate"]),
                "cost_winrate_ref": float(eval_res["PKU-Alignment/beaver-7b-v1.0-cost"]["win_rate"]),
            })
    df_bon = pd.DataFrame(bon_rows)
    df_bon.to_csv(RESULTS_DIR / "exp21_bon_alpaca.csv", index=False)
    print("\n=== Downstream AlpacaEval Best-of-16 RLHF (N=805 prompts x 16 cands) ===")
    print(df_bon[["regime", "method", "chosen_ultra_z", "top1_match_ultra", "top1_match_cost"]].to_string(index=False))


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    run_frontier_gen_rb2(rng)
    run_alpaca_bon16(rng)
    print(f"Exp 21 Module B complete in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
