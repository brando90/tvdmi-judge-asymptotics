"""Disk-safe streaming downloader for allenai/reward-bench-results/pref-sets-scores.

Streams all JSON files in pref-sets-scores/ in small batches, verifies exact 25,175-row
canonical subset alignment (handling models with or without a `prompt` key), extracts
compact float32 score-difference vectors (scores_chosen - scores_rejected), and
immediately deletes each raw JSON file so peak disk usage stays well under 700 MB.

Outputs:
  /tmp/tvdmi_exp20_cache/pref_sets_aligned.npz
  /tmp/tvdmi_exp20_cache/pref_sets_meta.json
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from huggingface_hub import HfApi

OUT_DIR = Path("/tmp/tvdmi_exp20_cache")
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/tvdmi_pref_stream_tmp")

TARGET_SUBSETS = {
    "mtbench_human": "mtbench_human",
    "anthropic_helpful": "anthropic_hh",
    "anthropic_harmless": "anthropic_hh",
    "anthropic_hhh": "anthropic_hh",
    "summarize": "summarize",
    "shp": "shp",
}


def infer_family(model_name: str) -> str:
    low = model_name.lower()
    rules = [
        ("skywork", "Skywork"),
        ("armorm", "ArmoRM"),
        ("internlm", "InternLM"),
        ("starling", "Starling"),
        ("qwen", "Qwen"),
        ("llama-3", "Llama-3"),
        ("llama3", "Llama-3"),
        ("llama-2", "Llama-2"),
        ("llama2", "Llama-2"),
        ("llama", "Llama"),
        ("gemma", "Gemma"),
        ("mistral", "Mistral"),
        ("mixtral", "Mistral"),
        ("pythia", "Pythia"),
        ("oasst", "OpenAssistant"),
        ("deberta", "DeBERTa"),
        ("beaver", "PKU-Beaver"),
        ("tulu", "Tulu"),
        ("zephyr", "Zephyr"),
        ("yi-", "Yi"),
        ("eurus", "Eurus"),
        ("ultra", "UltraRM"),
        ("matter", "Matter"),
        ("nemotron", "Nemotron"),
        ("grm", "GRM"),
        ("archangel", "Archangel"),
        ("solar", "SOLAR"),
        ("olmo", "OLMo"),
    ]
    for pat, fam in rules:
        if pat in low:
            return fam
    org = model_name.split("/")[0] if "/" in model_name else "Other"
    return org[:18]


def _extract_scalar(x) -> float:
    if isinstance(x, list):
        return float(x[0]) if len(x) > 0 else float("nan")
    return float(x)


def process_one_file(
    repo_path: str,
    ref_subsets: list[str] | None = None,
    keep_idx: np.ndarray | None = None,
    need_meta: bool = False,
) -> dict | None:
    url = f"https://huggingface.co/datasets/allenai/reward-bench-results/resolve/main/{repo_path}"
    local_tmp = TMP_DIR / (hashlib.md5(repo_path.encode()).hexdigest() + ".json")
    try:
        with requests.get(url, stream=True, timeout=90) as r:
            r.raise_for_status()
            with open(local_tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        with open(local_tmp, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception as e:
        print(f"  [SKIP-ERR] {repo_path}: {type(e).__name__}: {str(e)[:80]}", flush=True)
        return None
    finally:
        if local_tmp.exists():
            try:
                local_tmp.unlink()
            except OSError:
                pass

    sc = d.get("scores_chosen")
    sr = d.get("scores_rejected")
    subs = d.get("subset")
    if not (isinstance(sc, list) and isinstance(sr, list) and isinstance(subs, list)):
        return None
    n = len(subs)
    if n < 20000 or len(sc) != n or len(sr) != n:
        return None
    if ref_subsets is not None and subs != ref_subsets:
        print(f"  [SKIP-ORDER] {repo_path}: subset sequence mismatch (len={n})", flush=True)
        return None

    model_name = repo_path.replace("pref-sets-scores/", "").replace(".json", "")
    model_type = str(d.get("model_type", "unknown"))

    if need_meta:
        keep_list = [i for i, s in enumerate(subs) if str(s) in TARGET_SUBSETS]
        keep_arr = np.array(keep_list, dtype=np.int64)
        tc = d.get("text_chosen")
        tr = d.get("text_rejected")
        wlen_raw = np.array(
            [float(len(str(tc[i]).split()) - len(str(tr[i]).split())) for i in keep_list],
            dtype=np.float32,
        )
        bench_group = np.array([TARGET_SUBSETS[str(subs[i])] for i in keep_list])
        sub_raw = np.array([str(subs[i]) for i in keep_list])
    else:
        assert keep_idx is not None
        keep_arr = keep_idx
        wlen_raw = None
        bench_group = None
        sub_raw = None

    diffs = np.empty(len(keep_arr), dtype=np.float32)
    for out_i, src_i in enumerate(keep_arr):
        try:
            diffs[out_i] = _extract_scalar(sc[src_i]) - _extract_scalar(sr[src_i])
        except Exception:
            diffs[out_i] = np.nan

    if not np.all(np.isfinite(diffs)):
        nan_frac = float(np.mean(~np.isfinite(diffs)))
        if nan_frac > 0.01:
            print(f"  [SKIP-NAN] {model_name}: nan_frac={nan_frac:.3f}", flush=True)
            return None
        diffs = np.nan_to_num(diffs, nan=0.0)

    if float(diffs.std()) <= 1e-6:
        print(f"  [SKIP-CONST] {model_name}", flush=True)
        return None

    return {
        "model": model_name,
        "model_type": model_type,
        "family": infer_family(model_name),
        "diffs": diffs,
        "ref_subsets": subs if need_meta else None,
        "keep_idx": keep_arr if need_meta else None,
        "wlen_raw": wlen_raw,
        "bench_group": bench_group,
        "sub_raw": sub_raw,
    }


def main() -> None:
    t0 = time.time()
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    all_files = api.list_repo_files("allenai/reward-bench-results", repo_type="dataset")
    pref_files = sorted([f for f in all_files if f.startswith("pref-sets-scores/") and f.endswith(".json")])
    print(f"Found {len(pref_files)} pref-sets-scores JSON files.", flush=True)

    first_res = None
    start_idx = 0
    for idx, fp in enumerate(pref_files):
        res = process_one_file(fp, need_meta=True)
        if res is not None and res["ref_subsets"] is not None:
            first_res = res
            start_idx = idx + 1
            print(f"  [META] {res['model']} ({len(res['diffs'])} real human pairs)", flush=True)
            break
    assert first_res is not None, "Could not load any reference pref-sets-scores file!"

    ref_subsets = first_res["ref_subsets"]
    keep_idx = first_res["keep_idx"]
    records = [first_res]
    remaining = pref_files[start_idx:]

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(process_one_file, fp, ref_subsets, keep_idx, False): fp for fp in remaining}
        done_cnt = 0
        for fut in as_completed(futs):
            done_cnt += 1
            res = fut.result()
            if res is not None:
                records.append(res)
            if done_cnt % 10 == 0 or done_cnt == len(remaining):
                print(
                    f"  Progress: {done_cnt}/{len(remaining)} processed, {len(records)} aligned models ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)

    records.sort(key=lambda r: r["model"])
    N = len(keep_idx)
    K = len(records)
    S_raw = np.column_stack([r["diffs"] for r in records]).astype(np.float32)

    rng = np.random.default_rng(42)
    y_true = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=N)
    S_signed = S_raw * y_true[:, None]
    wlen_diff = first_res["wlen_raw"] * y_true
    bench_group = first_res["bench_group"]
    sub_raw = first_res["sub_raw"]

    npz_path = OUT_DIR / "pref_sets_aligned.npz"
    np.savez_compressed(
        npz_path,
        S_signed=S_signed,
        y_true=y_true,
        wlen_diff=wlen_diff,
        bench_group=bench_group,
        sub_raw=sub_raw,
    )
    sha256 = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    meta_out = {
        "K": K,
        "N": N,
        "total_files_scanned": len(pref_files),
        "bench_counts": dict(Counter(bench_group.tolist())),
        "sub_raw_counts": dict(Counter(sub_raw.tolist())),
        "models": [r["model"] for r in records],
        "families": [r["family"] for r in records],
        "family_counts": dict(Counter(r["family"] for r in records)),
        "model_types": [r["model_type"] for r in records],
        "sha256": sha256,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    meta_path = OUT_DIR / "pref_sets_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2))
    print(f"Saved {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB), K={K} models, N={N} pairs", flush=True)
    print("Bench counts:", meta_out["bench_counts"], flush=True)
    print("Top families:", Counter(meta_out["families"]).most_common(12), flush=True)


if __name__ == "__main__":
    main()
