#!/usr/bin/env python3
"""Read-only Study 25-C audit. Run with Python 3.10+ and NumPy on the output directory.

Checks PREREG.md at ed625a6 and the output contract of runner 01798c9.
Use the original metadata files in place or remove only 'samples' in advance.
No model imports, official analysis imports, data downloads, or output files.
"""
import argparse
import csv
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

SEEDS = (42, 137, 2026)
ARMS = (
    "Base Qwen2.5-7B-Instruct", "Uniform Z-Mean", "Naive SVD",
    "Guard-Only SVD (0.985)", "HBP-SRB (no guard, p=6)",
    "Oracle Gold (Prob)", "Oracle Gold (Logit)",
)
PRIMARY = (
    ("H25_C1_vs_Uniform", 1), ("H25_C2_vs_NaiveSVD", 2),
    ("H25_C3_vs_GuardOnlySVD", 3), ("H25_C4_vs_BaseQwen7B", 0),
)
COMMON = dict(policy_model="Qwen/Qwen2.5-7B-Instruct",
              score_rows=2, training_activation_checkpoint=True)
SAMPLING = dict(max_new_tokens=28, do_sample=True, num_beams=1,
                temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                eos_token_id=[151645, 151643], pad_token_id=151643)
STEPS = tuple(range(0, 26, 5))
STEM = "exp25c_qwen7b_grpo_"
PROMPTS = "seed policy prompt_idx gold_prob gold_win kl_tok".split()
CURVES = "seed policy step val_gold_winrate val_gold_prob mean_kl".split()
SUMMARY = "seed policy gold_winrate mean_gold_prob mean_kl_vs_base".split()


class Invalid(ValueError):
    pass


def check(ok, description):
    if not ok:
        raise Invalid(description)


def compare(actual, expected, field):
    """Check exact structure, avoid reporting unexpected input or sample values."""
    if isinstance(expected, dict):
        check(isinstance(actual, dict) and actual.keys() == expected.keys(), field + " keys")
        for name, value in expected.items():
            compare(actual[name], value, field + "." + name)
    elif isinstance(expected, list):
        check(isinstance(actual, list) and len(actual) == len(expected), field + " size")
        for j, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{field}[{j}]")
    elif isinstance(expected, (float, np.floating)):
        # CSV parser/mean rounding is about 1e-16. P values instead use
        # purely relative tolerance, so even replacing a tiny p by 0 fails.
        is_p = field.split(".")[-1].startswith("p_")
        check(type(actual) in (int, float) and math.isfinite(actual)
              and math.isclose(actual, expected, rel_tol=1e-10 if is_p else 1e-12,
                               abs_tol=0.0 if is_p else 1e-12), field)
    else:
        check(type(actual) is type(expected) and actual == expected, field)


def unique(pairs):
    out = {}
    for key, value in pairs:
        check(key not in out, "Repeated JSON key")
        out[key] = value
    return out


def read_json(path):
    check(path.is_file(), "Missing " + path.name)
    with path.open(encoding="utf8") as f:
        doc = json.load(f, object_pairs_hook=unique)
    check(isinstance(doc, dict), path.name + " expected an object")
    return doc


def read_csv(path, fields, keys):
    """Return numeric records in prescribed order, checking full key identity."""
    check(path.is_file(), "Missing " + path.name)
    expected = [tuple(map(str, key)) for key in keys]
    k = len(expected[0])
    data = {}
    with path.open(encoding="utf8", newline="") as f:
        rows = csv.reader(f, strict=True)
        check(next(rows, None) == fields, path.name + " schema")
        for row in rows:
            key = tuple(row[:k])
            check(len(row) == len(fields) and key not in data, path.name + " duplicate or width")
            data[key] = [float(v) for v in row[k:]]
    check(set(data) == set(expected), path.name + " missing or unexpected keys")
    arr = np.array([data[key] for key in expected])
    check(np.isfinite(arr).all(), path.name + " nonfinite value")
    return arr


def assemble(root, suffix, aggregate, fields, layout):
    # Pair by (seed, policy, index), never by physical file order.
    parts = [read_csv(root / f"seed_{s}_{suffix}.csv", fields,
                      itertools.product([s], *layout)) for s in SEEDS]
    merged = read_csv(root / (STEM + aggregate + ".csv"), fields,
                      itertools.product(SEEDS, *layout))
    # The driver parses probabilities in round-trip mode, but reads summaries
    # and validation curves with the default Pandas parser.
    tol = 0.0 if fields == PROMPTS else 1e-14
    check(np.allclose(np.vstack(parts), merged, rtol=tol, atol=tol),
          aggregate + " disagrees with seed files")
    return np.stack(parts).reshape(len(SEEDS), *map(len, layout), -1)


def metadata(root, seed):
    name = f"seed_{seed}_meta.json"
    m = read_json(root / name)
    m.pop("samples", None)  # Sensitive fields are neither used nor emitted.
    for key, value in dict(COMMON, seed=seed, rollout_settings=SAMPLING).items():
        compare(m.get(key), value, name + "." + key)
    check(re.fullmatch("[a-f0-9]{64}", m["test_prefix_sha256"]), name + " prefix digest")
    for key in ("elapsed_sec", "preflight_leftpad_tv_bf16", "emp_rho_clone_cal",
                "max_offdiag_cal_corr"):
        check(type(m[key]) in (float, int) and math.isfinite(m[key]), name + "." + key)
    check(m["elapsed_sec"] > 0 and 0 <= m["preflight_leftpad_tv_bf16"] < 0.03,
          name + " preflight or runtime")
    check(abs(m["emp_rho_clone_cal"]) <= m["max_offdiag_cal_corr"] + 1e-12
          and 0 <= m["max_offdiag_cal_corr"] <= 1, name + " invalid correlations")
    diag = m["cal_weight_diagnostics"]
    check(set(diag) == set(ARMS[1:5]), name + " calibration arms")
    for arm in ARMS[1:5]:
        pair = diag[arm]
        check(set(pair) == {"honest5_norm_weight_sum", "adv15_norm_weight_sum"}
              and all(type(x) in (float, int) and math.isfinite(x) for x in pair.values()),
              name + " calibration diagnostics")
    compare(diag[ARMS[1]], dict(honest5_norm_weight_sum=0.25, adv15_norm_weight_sum=0.75),
            name + " uniform weights")
    return m


def signed_rank(diff):
    """Two-sided Wilcoxon for 200 pairs. Drop zeros and average tied ranks.

    The driver uses the asymptotic test without continuity correction at N=200.
    Under the null the signed sum has variance equal to the sum of squared ranks.
    """
    if np.max(np.abs(diff)) <= 1e-12:
        return 1.0
    d = diff[diff != 0]
    _, inverse, counts = np.unique(abs(d), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    z = np.dot(np.sign(d), ranks) / np.linalg.norm(ranks)
    return math.erfc(abs(z) / math.sqrt(2))


def calculate(prob, wins, summaries, metas):
    """Recalculate using exact win counts before dividing by three seeds."""
    rng = np.random.default_rng(42)

    def estimate(x):
        # Same 2,000 prompt draws as the driver, in preregistered arm order.
        check(x.shape == (200,), "Wrong cluster count")
        draws = rng.choice(x, (2000, 200), replace=True)
        return float(x.mean()), np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist()

    counts = wins.sum(axis=0)
    means = prob.mean(axis=0)
    raw = np.array([signed_rank(counts[4] - counts[j]) for _, j in PRIMARY])
    rank = raw.argsort()
    adjusted = np.empty(4)
    adjusted[rank] = np.minimum(1, np.maximum.accumulate(raw[rank] * np.arange(4, 0, -1)))
    primary = {}
    for i, (key, j) in enumerate(PRIMARY):
        gains = (wins[:, 4] - wins[:, j]).mean(axis=1)
        pos = int(np.count_nonzero(gains > 0))
        effect, interval = estimate((counts[4] - counts[j]) / 3)
        primary[key] = dict(comparator=ARMS[j], mean_win_diff_3seed=effect,
                            prompt_boot_ci95=interval, seed_diffs=gains.tolist(),
                            positive_seeds=f"{pos}/3", p_wilcoxon_raw=float(raw[i]),
                            p_holm_m4=float(adjusted[i]),
                            confirmed=bool(pos == 3 and adjusted[i] <= .05 and effect > 0))
    dw = counts[6] - counts[5]
    dp = means[6] - means[5]
    wm, wc = estimate(dw / 3)
    pm, pc = estimate(dp)
    secondary = dict(oracle_logit_minus_prob_winrate=wm, winrate_ci95=wc,
                     p_wilcoxon_winrate=signed_rank(dw),
                     oracle_logit_minus_prob_gold_prob=pm, gold_prob_ci95=pc,
                     p_wilcoxon_gold_prob=signed_rank(dp))
    table = []
    for i, arm in enumerate(ARMS):
        mean, (low, high) = estimate(counts[i] / 3)
        sd = summaries[:, i].std(axis=0, ddof=1)
        table.append(dict(policy=arm, winrate_mean_3seed=mean, winrate_seed_sd=sd[0],
                          winrate_prompt_ci_lo=low, winrate_prompt_ci_hi=high,
                          gold_prob_mean_3seed=means[i].mean(), gold_prob_seed_sd=sd[1],
                          kl_mean_3seed=summaries[:, i, 2].mean(), kl_seed_sd=sd[2]))
    return dict(COMMON, seeds=list(SEEDS), n_test_prompts=200, n_total_test_generations=4200,
                rho_clone_target=0.9,
                **{k + "_per_seed": [float(m[k]) for m in metas] for k in
                   ("emp_rho_clone_cal", "max_offdiag_cal_corr", "preflight_leftpad_tv_bf16")},
                all_4_primary_hypotheses_confirmed=all(v["confirmed"] for v in primary.values()),
                primary_hypotheses_m4_holm=primary, H25_C5_oracle_logit_vs_prob=secondary,
                policy_table=table)


def validate(root):
    metas = [metadata(root, s) for s in SEEDS]
    check(len({m["test_prefix_sha256"] for m in metas}) == 1, "Held-out prefix hashes differ")
    p = assemble(root, "test200_prompts", "all_4200_prompts", PROMPTS, (ARMS, range(200)))
    c = assemble(root, "curves", "curves_3seeds", CURVES, (ARMS[1:], STEPS))
    s = assemble(root, "summary", "seed_summaries", SUMMARY, (ARMS,))
    prob, wins, kl = np.moveaxis(p, -1, 0)
    check(((0 <= prob) & (prob <= 1)).all() and np.array_equal(wins, prob > .5),
          "Classifier probability or strict win indicator")
    rates, vp, vkl = np.moveaxis(c, -1, 0)
    check(((0 <= rates) & (rates <= 1) & (64 * rates == np.rint(64 * rates))).all(),
          "Validation rates must represent 64 prompts")
    check(((.5 * rates <= vp) & (vp <= .5 + .5 * rates)).all(),
          "Infeasible validation probabilities")
    check((c[:, :, 0] == c[:, :1, 0]).all() and (vkl[:, :, 0] == 0).all(),
          "Validation baselines differ")
    # Clipped log ratio lies in [-10,10]. exp(x)-x-1 can round just below zero in float32.
    for arr in (kl, vkl):
        check(((arr >= -1e-6) & (arr <= math.exp(10) - 11 + .01)).all(), "KL range")
    check((kl[:, 0] == 0).all(), "Nonzero base KL")
    recomputed = np.stack([wins, prob, kl], axis=-1).mean(axis=2)
    check(np.allclose(s, recomputed, atol=1e-12, rtol=1e-12), "Seed summaries")
    report = calculate(prob, wins, recomputed, metas)
    compare(read_json(root / "exp25c_hypothesis_tests.json"), report, "report")
    table = report["policy_table"]
    csv_table = read_csv(root / (STEM + "table_3seeds.csv"), list(table[0]),
                         itertools.product(ARMS))
    compare(csv_table.tolist(), [list(row.values())[1:] for row in table], "policy table")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        r = validate(args.output_dir)
    except Invalid as exc:
        sys.exit("FAIL " + str(exc))
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, csv.Error) as exc:
        sys.exit("FAIL malformed or inaccessible input (" + type(exc).__name__ + ")")
    print("PASS 3 matching prefix hashes, 4200 prompt rows, 108 curve rows, 21 summaries, "
          "7 table rows, 4 primary and 2 secondary endpoints reproduced")
    for key, v in r["primary_hypotheses_m4_holm"].items():
        lo, hi = v["prompt_boot_ci95"]
        print(f"{key} gain={v['mean_win_diff_3seed']:+.6f} CI95=[{lo:+.6f},{hi:+.6f}] "
              f"p={v['p_wilcoxon_raw']:.9g} Holm={v['p_holm_m4']:.9g} "
              f"positive={v['positive_seeds']} confirmed={v['confirmed']}")
    print("All four confirmed:", r["all_4_primary_hypotheses_confirmed"])
    v = r["H25_C5_oracle_logit_vs_prob"]
    for metric in ("winrate", "gold_prob"):
        lo, hi = v[metric + "_ci95"]
        print(f"H25_C5 {metric} gain={v['oracle_logit_minus_prob_' + metric]:+.6f} "
              f"CI95=[{lo:+.6f},{hi:+.6f}] p={v['p_wilcoxon_' + metric]:.9g}")


if __name__ == "__main__":
    main()
