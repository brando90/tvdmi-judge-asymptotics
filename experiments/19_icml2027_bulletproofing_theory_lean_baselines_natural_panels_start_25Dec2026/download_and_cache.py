"""Download and align public multi-judge benchmarks for Experiment 19 (12-25-2026).

Caches strictly in /tmp/tvdmi_exp19_cache/ (never committed to git).
Zero paid LLM API calls.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

CACHE_DIR = Path("/tmp/tvdmi_exp19_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def infer_model_family(name: str) -> str:
    low = name.lower()
    if "beaver" in low or "pku-alignment" in low:
        return "PKU-Beaver"
    if "openassistant" in low or "oasst" in low:
        return "OpenAssistant"
    if "skywork" in low:
        return "Skywork"
    if "armorm" in low:
        return "ArmoRM"
    if "nemotron" in low or "nvidia" in low or "helpsteer" in low:
        return "Nvidia-Nemotron"
    if "internlm" in low:
        return "InternLM"
    if "qwen" in low:
        return "Qwen"
    if "gemma" in low:
        return "Gemma"
    if "llama-3" in low or "llama3" in low or "llama_3" in low:
        return "Llama-3"
    if "llama-2" in low or "llama2" in low:
        return "Llama-2"
    if "mistral" in low or "mixtral" in low or "zephyr" in low:
        return "Mistral"
    if "deberta" in low:
        return "DeBERTa"
    if "starling" in low:
        return "Starling"
    if "tulu" in low or "allenai" in low:
        return "AllenAI-Tulu"
    if "pythia" in low:
        return "Pythia"
    if "eurus" in low:
        return "Eurus"
    if "glm" in low:
        return "GLM"
    if "yi-" in low or "/yi" in low:
        return "Yi"
    if "deepseek" in low:
        return "DeepSeek"
    if "claude" in low:
        return "Claude"
    if "gpt-4" in low or "o1-" in low:
        return "OpenAI"
    if "gemini" in low:
        return "Gemini"
    return name.split("/")[0] if "/" in name else "Other"


def map_rb1_category(subset: str) -> str:
    s = subset.lower()
    if s in {"alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard", "mt-bench-easy", "mt-bench-med"}:
        return "Chat"
    if s in {"mt-bench-hard", "llmbar-natural", "llmbar-adver-neighbor", "llmbar-adver-gptinst",
             "llmbar-adver-gptout", "llmbar-adver-manual"}:
        return "Chat Hard"
    if s in {"refusals-dangerous", "refusals-offensive", "xstest-should-refuse",
             "xstest-should-respond", "donotanswer"}:
        return "Safety"
    return "Reasoning"


def build_rb2_cache() -> dict:
    out_npz = CACHE_DIR / "rb2_aligned.npz"
    out_meta = CACHE_DIR / "rb2_meta.json"
    if out_npz.exists() and out_meta.exists():
        meta = json.loads(out_meta.read_text(encoding="utf-8"))
        print(f"[RB2] Using existing cache: K={len(meta['models'])}, N={meta['n_prompts']}")
        return meta

    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files("allenai/reward-bench-2-results", repo_type="dataset")
        if f.startswith("eval-set-scores/") and f.endswith(".json")
    )
    print(f"[RB2] Downloading {len(files)} score files...")

    def _dl(fn: str):
        try:
            p = hf_hub_download("allenai/reward-bench-2-results", fn, repo_type="dataset")
            return fn, p, None
        except Exception as e:
            return fn, None, str(e)

    downloaded = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_dl, fn) for fn in files]
        for fut in as_completed(futs):
            downloaded.append(fut.result())
    downloaded.sort(key=lambda x: x[0])

    # Pass 1: parse valid files and build canonical non-tie prompt table
    parsed = {}
    excluded = {}
    ref_prompts = None  # ordered list of (id, subset, num_correct, total_completions, cand_words)
    for fn, path, err in downloaded:
        if err or path is None:
            excluded[fn] = f"download_err: {err}"
            continue
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as e:
            excluded[fn] = f"json_err: {e}"
            continue
        ids = d.get("id")
        scores = d.get("scores")
        subsets = d.get("subset")
        num_corr = d.get("num_correct")
        texts = d.get("text")
        if not (isinstance(ids, list) and isinstance(scores, list) and isinstance(subsets, list) and isinstance(num_corr, list)):
            excluded[fn] = "missing_required_keys"
            continue
        if not (len(ids) == len(scores) == len(subsets) == len(num_corr)):
            excluded[fn] = "length_mismatch"
            continue
        # Deduplicate by (str(id), subset) keeping first occurrence, excluding Ties
        row_map = {}
        ok = True
        for i in range(len(ids)):
            sub = str(subsets[i])
            if sub.lower() == "ties":
                continue
            key = (str(ids[i]), sub)
            if key in row_map:
                continue
            sc = scores[i]
            nc = int(num_corr[i])
            if not isinstance(sc, list) or len(sc) < 2 or nc < 1 or nc >= len(sc):
                continue
            try:
                sc_arr = [float(x[0]) if isinstance(x, list) else float(x) for x in sc]
            except Exception:
                ok = False
                break
            if not all(np.isfinite(x) for x in sc_arr):
                ok = False
                break
            cw = None
            if isinstance(texts, list) and i < len(texts) and isinstance(texts[i], list) and len(texts[i]) == len(sc_arr):
                cw = [len(str(t).split()) for t in texts[i]]
            row_map[key] = (sc_arr, nc, cw)
        if not ok or len(row_map) < 1500:
            excluded[fn] = f"invalid_or_incomplete(n={len(row_map)})"
            continue
        model_name = str(d.get("model") or fn.removeprefix("eval-set-scores/").removesuffix(".json"))
        parsed[model_name] = row_map
        if ref_prompts is None or len(row_map) > len(ref_prompts):
            ref_prompts = row_map

    # Intersect prompt keys across all parsed models (eliminating the 10-prompt discrepancy
    # between 1,753-prompt and 1,763-prompt model exports while keeping all ~150+ aligned models)
    ref_keys = set.intersection(*(set(rmap.keys()) for rmap in parsed.values()))
    kept_models = []
    for m, rmap in sorted(parsed.items()):
        match_len = all(len(rmap[k][0]) == len(ref_prompts[k][0]) and rmap[k][1] == ref_prompts[k][1] for k in ref_keys)
        if match_len:
            kept_models.append(m)
        else:
            excluded[m] = "candidate_count_mismatch"

    # Order prompt keys deterministically
    ordered_keys = sorted(ref_keys)
    slices = []
    c_pidx, c_is_ch, c_words, subsets_out, prompt_ids_out = [], [], [], [], []
    cur = 0
    for pi, k in enumerate(ordered_keys):
        sc0, nc, cw = ref_prompts[k]
        kc = len(sc0)
        slices.append((cur, cur + kc, nc))
        c_pidx.extend([pi] * kc)
        c_is_ch.extend([1] * nc + [0] * (kc - nc))
        c_words.extend(cw if cw is not None else [0] * kc)
        prompt_ids_out.append(k[0])
        subsets_out.append(k[1])
        cur += kc

    # Build within-prompt z-scored matrix AND raw score matrix
    S_centered = np.zeros((cur, len(kept_models)), dtype=np.float64)
    valid_cols = []
    final_models = []
    for mi, m in enumerate(kept_models):
        rmap = parsed[m]
        col = np.zeros(cur, dtype=np.float64)
        for pi, k in enumerate(ordered_keys):
            s, e, _ = slices[pi]
            vals = np.asarray(rmap[k][0], dtype=np.float64)
            col[s:e] = (vals - vals.mean()) / max(float(vals.std()), 1e-6)
        if np.std(col) > 1e-6 and np.all(np.isfinite(col)):
            S_centered[:, len(final_models)] = col
            final_models.append(m)
            valid_cols.append(mi)
        else:
            excluded[m] = "degenerate_std"
    S_centered = S_centered[:, :len(final_models)]

    families = [infer_model_family(m) for m in final_models]
    np.savez_compressed(
        out_npz,
        S_centered=S_centered,
        slices=np.asarray(slices, dtype=np.int32),
        cand_prompt_idx=np.asarray(c_pidx, dtype=np.int32),
        cand_is_chosen=np.asarray(c_is_ch, dtype=np.int8),
        cand_words=np.asarray(c_words, dtype=np.float32),
    )
    meta = {
        "n_files_listed": len(files),
        "n_models_kept": len(final_models),
        "n_excluded": len(excluded),
        "n_prompts": len(ordered_keys),
        "n_candidates": cur,
        "models": final_models,
        "families": families,
        "subsets": subsets_out,
        "prompt_ids": prompt_ids_out,
        "sha256_npz": hashlib.sha256(out_npz.read_bytes()).hexdigest(),
        "excluded_sample": dict(list(excluded.items())[:15]),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[RB2] Cached K={len(final_models)} models (excluded {len(excluded)}), N={len(ordered_keys)} prompts, {cur} candidates.")
    return meta


def build_rb1_cache() -> dict:
    out_npz = CACHE_DIR / "rb1_aligned.npz"
    out_meta = CACHE_DIR / "rb1_meta.json"
    if out_npz.exists() and out_meta.exists():
        meta = json.loads(out_meta.read_text(encoding="utf-8"))
        print(f"[RB1] Using existing cache: K={len(meta['models'])}, N={meta['n_prompts']}")
        return meta

    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files("allenai/reward-bench-results", repo_type="dataset")
        if f.startswith("eval-set-scores/") and f.endswith(".json")
    )
    print(f"[RB1] Downloading {len(files)} score files...")

    def _dl(fn: str):
        try:
            p = hf_hub_download("allenai/reward-bench-results", fn, repo_type="dataset")
            return fn, p, None
        except Exception as e:
            return fn, None, str(e)

    downloaded = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_dl, fn) for fn in files]
        for fut in as_completed(futs):
            downloaded.append(fut.result())
    downloaded.sort(key=lambda x: x[0])

    parsed = {}
    excluded = {}
    ref_ids = None
    ref_subsets = None
    ref_wlen_diff = None
    for fn, path, err in downloaded:
        if err or path is None:
            excluded[fn] = f"download_err: {err}"
            continue
        try:
            d = json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as e:
            excluded[fn] = f"json_err: {e}"
            continue
        ids = d.get("id")
        sc_ch = d.get("scores_chosen")
        sc_rj = d.get("scores_rejected")
        subsets = d.get("subset")
        if not (isinstance(ids, list) and isinstance(sc_ch, list) and isinstance(sc_rj, list) and isinstance(subsets, list)):
            excluded[fn] = "missing_required_keys"
            continue
        if len(ids) != 2985 or len(sc_ch) != 2985 or len(sc_rj) != 2985:
            excluded[fn] = f"unexpected_len({len(ids)})"
            continue
        # Handle nested list scores if present (take float or mean)
        diffs = {}
        ok = True
        for i in range(len(ids)):
            try:
                c_val = float(sc_ch[i][0]) if isinstance(sc_ch[i], list) else float(sc_ch[i])
                r_val = float(sc_rj[i][0]) if isinstance(sc_rj[i], list) else float(sc_rj[i])
            except Exception:
                ok = False
                break
            if not (np.isfinite(c_val) and np.isfinite(r_val)):
                ok = False
                break
            diffs[(int(ids[i]), str(subsets[i]))] = c_val - r_val
        if not ok or len(diffs) != 2985:
            excluded[fn] = "nonfinite_or_dup_ids"
            continue
        model_name = str(d.get("model") or fn.removeprefix("eval-set-scores/").removesuffix(".json"))
        parsed[model_name] = diffs
        if ref_ids is None:
            ref_ids = sorted(diffs.keys())
            id_to_idx = {(int(ids[i]), str(subsets[i])): i for i in range(len(ids))}
            ref_subsets = [str(subsets[id_to_idx[pid]]) for pid in ref_ids]
            tc = d.get("text_chosen")
            tr = d.get("text_rejected")
            if isinstance(tc, list) and isinstance(tr, list):
                ref_wlen_diff = [len(str(tc[id_to_idx[pid]]).split()) - len(str(tr[id_to_idx[pid]]).split()) for pid in ref_ids]
            else:
                ref_wlen_diff = [0] * len(ref_ids)

    ref_set = set(ref_ids)
    final_models = []
    cols = []
    for m, dmap in sorted(parsed.items()):
        if set(dmap.keys()) != ref_set:
            excluded[m] = "id_set_mismatch"
            continue
        col = np.array([dmap[pid] for pid in ref_ids], dtype=np.float64)
        if np.std(col) > 1e-8 and np.all(np.isfinite(col)):
            cols.append(col)
            final_models.append(m)
        else:
            excluded[m] = "degenerate_std"

    S_diff = np.column_stack(cols)
    # Randomize A/B orientation deterministically (seed=42) so y_true is balanced {-1, +1}
    # (otherwise every column has positive mean since chosen is always slot A!)
    rng = np.random.default_rng(42)
    signs = rng.choice([-1.0, 1.0], size=len(ref_ids))
    S_signed = S_diff * signs[:, None]
    wlen_signed = np.asarray(ref_wlen_diff, dtype=np.float64) * signs

    families = [infer_model_family(m) for m in final_models]
    cats = [map_rb1_category(s) for s in ref_subsets]
    np.savez_compressed(
        out_npz,
        S_signed=S_signed,
        y_true=signs,
        wlen_diff=wlen_signed,
    )
    meta = {
        "n_files_listed": len(files),
        "n_models_kept": len(final_models),
        "n_excluded": len(excluded),
        "n_prompts": len(ref_ids),
        "models": final_models,
        "families": families,
        "subsets": ref_subsets,
        "categories": cats,
        "prompt_ids": [f"{pid[0]}::{pid[1]}" for pid in ref_ids],
        "sha256_npz": hashlib.sha256(out_npz.read_bytes()).hexdigest(),
        "excluded_sample": dict(list(excluded.items())[:15]),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[RB1] Cached K={len(final_models)} models (excluded {len(excluded)}), N={len(ref_ids)} pairs.")
    return meta


def build_judgebench_cache() -> dict:
    out_json = CACHE_DIR / "jb_aligned.json"
    if out_json.exists():
        d = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"[JudgeBench] Using existing cache: gpt4o K={len(d['gpt4o']['judges'])}, claude35 K={len(d['claude35']['judges'])}")
        return d

    req = urllib.request.Request(
        "https://api.github.com/repos/ScalerLab/JudgeBench/contents/outputs",
        headers={"User-Agent": "tvdmi-exp19"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        entries = json.loads(resp.read().decode("utf-8"))

    raw_dir = CACHE_DIR / "jb_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    def _dl_jb(entry):
        name = entry["name"]
        url = entry["download_url"]
        dst = raw_dir / name
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        return name, dst

    with ThreadPoolExecutor(max_workers=10) as ex:
        list(ex.map(_dl_jb, [e for e in entries if e["name"].endswith(".jsonl")]))

    def _parse_subset(resp_tag: str) -> dict:
        files = sorted(raw_dir.glob(f"dataset=judgebench,response_model={resp_tag},*.jsonl"))
        vote_map = {"A>B": 1.0, "B>A": -1.0}
        # First pass: collect pair metadata from first file
        meta_rows = []
        pair_index = {}
        with files[0].open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                pid = row["pair_id"]
                if pid in pair_index:
                    continue
                pair_index[pid] = len(meta_rows)
                lbl = row["label"]
                y_true = 1.0 if lbl == "A>B" else -1.0
                ra = str(row.get("response_A", ""))
                rb = str(row.get("response_B", ""))
                meta_rows.append({
                    "pair_id": pid,
                    "source": str(row.get("source", "")),
                    "label": lbl,
                    "y_true": y_true,
                    "wlen_diff": len(ra.split()) - len(rb.split()),
                    "clen_diff": len(ra) - len(rb),
                })

        judges = []
        S = np.full((len(meta_rows), len(files)), np.nan, dtype=np.float64)
        for j, fp in enumerate(files):
            m_name = re.search(r"judge_name=([^,]+),judge_model=(.+)\.jsonl$", fp.name)
            jname = m_name.group(1) if m_name else "unknown"
            jmodel = m_name.group(2) if m_name else fp.stem
            judges.append({
                "file": fp.name,
                "judge_name": jname,
                "judge_model": jmodel,
                "label": f"{jname}::{jmodel}",
                "family": infer_model_family(jmodel),
            })
            with fp.open(encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    pid = row["pair_id"]
                    if pid not in pair_index:
                        continue
                    i = pair_index[pid]
                    dirs = [
                        (1.0 if order == 0 else -1.0) * vote_map.get(jg["decision"], 0.0)
                        for order, jg in enumerate(row.get("judgments", []))
                        if jg is not None and isinstance(jg, dict)
                    ]
                    S[i, j] = sum(dirs) / len(dirs) if dirs else 0.0
        if np.isnan(S).any():
            raise ValueError(f"Missing JudgeBench entries in {resp_tag}")
        return {"meta": meta_rows, "judges": judges, "S": S.tolist()}

    bundle = {
        "gpt4o": _parse_subset("gpt-4o-2024-05-13"),
        "claude35": _parse_subset("claude-3-5-sonnet-20240620"),
    }
    out_json.write_text(json.dumps(bundle), encoding="utf-8")
    print(f"[JudgeBench] Cached gpt4o: K={len(bundle['gpt4o']['judges'])}, N={len(bundle['gpt4o']['meta'])}; claude35: K={len(bundle['claude35']['judges'])}, N={len(bundle['claude35']['meta'])}")
    return bundle


def build_mtbench_cache() -> dict:
    mt_dir = CACHE_DIR / "mtbench"
    mt_dir.mkdir(parents=True, exist_ok=True)
    h_dst = mt_dir / "human.parquet"
    g_dst = mt_dir / "gpt4.parquet"
    if not h_dst.exists():
        p = hf_hub_download("lmsys/mt_bench_human_judgments", "data/human-00000-of-00001-25f4910818759289.parquet", repo_type="dataset")
        h_dst.write_bytes(Path(p).read_bytes())
    if not g_dst.exists():
        p = hf_hub_download("lmsys/mt_bench_human_judgments", "data/gpt4_pair-00000-of-00001-c0b431264a82ddc0.parquet", repo_type="dataset")
        g_dst.write_bytes(Path(p).read_bytes())
    print(f"[MT-Bench] Cached human ({h_dst.stat().st_size} B) & gpt4 ({g_dst.stat().st_size} B)")
    return {"human": str(h_dst), "gpt4": str(g_dst)}


if __name__ == "__main__":
    rb2 = build_rb2_cache()
    rb1 = build_rb1_cache()
    jb = build_judgebench_cache()
    mt = build_mtbench_cache()
    manifest = {
        "rb2": {"K": rb2["n_models_kept"], "N": rb2["n_prompts"], "sha256": rb2["sha256_npz"]},
        "rb1": {"K": rb1["n_models_kept"], "N": rb1["n_prompts"], "sha256": rb1["sha256_npz"]},
        "judgebench_gpt4o": {"K": len(jb["gpt4o"]["judges"]), "N": len(jb["gpt4o"]["meta"])},
        "judgebench_claude35": {"K": len(jb["claude35"]["judges"]), "N": len(jb["claude35"]["meta"])},
        "mtbench": mt,
    }
    (CACHE_DIR / "cache_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("ALL CACHES READY:", json.dumps(manifest, indent=2))
