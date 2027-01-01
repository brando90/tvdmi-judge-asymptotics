"""Reproduce the aggregate Study 25-C prompt diagnostic from local Git objects."""

import argparse
import csv
import io
import json
import math
import random
import re
import subprocess
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path


SOURCE = "dbdc95ecf199aa1543307e2bb198ef8d7ea173d0"
REPO = Path(__file__).resolve().parents[2]
RELEASE = (
    "experiments/25_prereg_7b_grpo_8bench_subthreshold_sybil_and_sphere_lean_start_29Dec2026"
    "/results/study25c"
)
STEM = "exp25c_qwen7b_grpo_"
SEEDS = (42, 137, 2026)
N_PROMPTS = 200
POWER_SIX = "HBP-SRB (no guard, p=6)"
COMPARATORS = {
    "H25_C1_vs_Uniform": "Uniform Z-Mean",
    "H25_C2_vs_NaiveSVD": "Naive SVD",
    "H25_C3_vs_GuardOnlySVD": "Guard-Only SVD (0.985)",
    "H25_C4_vs_BaseQwen7B": "Base Qwen2.5-7B-Instruct",
}
POLICIES = (*COMPARATORS.values(), POWER_SIX, "Oracle Gold (Prob)", "Oracle Gold (Logit)")
CELLS = tuple(product(SEEDS, POLICIES))

ROW_FIELDS = "seed policy prompt_idx gold_prob gold_win kl_tok".split()
SEED_FIELDS = "seed policy gold_winrate mean_gold_prob mean_kl_vs_base".split()
POLICY_FIELDS = (
    "policy winrate_mean_3seed winrate_seed_sd winrate_prompt_ci_lo winrate_prompt_ci_hi "
    "gold_prob_mean_3seed gold_prob_seed_sd kl_mean_3seed kl_seed_sd"
).split()
METRICS = (
    "win_rate_delta",
    "gain_rate",
    "loss_rate",
    "discordant_rate",
    "probability_delta",
    "probability_minus_win_rate_delta",
)
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 250601
TOLERANCE = 1e-12


class InvalidRelease(ValueError):
    pass


@dataclass(frozen=True)
class Score:
    win: int
    probability: float


def require(condition, message):
    if not condition:
        raise InvalidRelease(message)


def released_file(name):
    result = subprocess.run(
        ["git", "--no-lazy-fetch", "show", f"{SOURCE}:{RELEASE}/{name}"],
        cwd=REPO, capture_output=True, check=True, text=True, encoding="utf-8",
    )
    return result.stdout


def csv_rows(raw, fields, title):
    reader = csv.DictReader(io.StringIO(raw), strict=True)
    require(reader.fieldnames == fields, f"Unexpected {title} header")
    for row in reader:
        require(None not in row and None not in row.values(), f"Malformed {title} row")
        yield row


def read_grid(raw, n_prompts=N_PROMPTS):
    cells = set(CELLS)
    grid = {}
    for row in csv_rows(raw, ROW_FIELDS, "numeric release"):
        cell = int(row["seed"]), row["policy"]
        index = int(row["prompt_idx"])
        key = (*cell, index)
        require(cell in cells and 0 <= index < n_prompts, "Unexpected grid key")
        require(key not in grid, "Duplicate grid key")
        probability, win, kl = (float(row[name]) for name in ("gold_prob", "gold_win", "kl_tok"))
        require(0 <= probability <= 1 and math.isfinite(kl), "Invalid numeric release values")
        require(win == int(probability > 0.5), "Decision disagrees with strict probability threshold")
        grid[key] = Score(int(win), probability)
    require(len(grid) == len(cells) * n_prompts, "Incomplete seed-policy-prompt grid")
    return {
        (seed, policy): tuple(grid[seed, policy, i] for i in range(n_prompts))
        for seed, policy in CELLS
    }


def verify_alignment(metadata):
    require(len(metadata) == len(SEEDS), "Incomplete ordered-prompt metadata")
    digests = set()
    for seed, receipt in zip(SEEDS, metadata, strict=True):
        digest = receipt.get("test_prefix_sha256")
        require(
            type(receipt.get("seed")) is int and receipt["seed"] == seed
            and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
            "Invalid seed or ordered-prompt metadata",
        )
        digests.add(digest)
    require(len(digests) == 1, "Ordered-prompt alignment differs across seeds")


def mean(values):
    return math.fsum(values) / len(values)


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=0, abs_tol=TOLERANCE)


def check_policy_tables(grid, raw_seeds, raw_policies):
    seed_stats = {}
    for row in csv_rows(raw_seeds, SEED_FIELDS, "frozen seed summary"):
        cell = int(row["seed"]), row["policy"]
        require(cell in grid and cell not in seed_stats, "Unexpected or duplicate frozen seed cell")
        scores = grid[cell]
        wins = sum(score.win for score in scores)
        rate = wins / len(scores)
        probability = mean([score.probability for score in scores])
        require(rate == float(row["gold_winrate"]), "Frozen seed win rate mismatch")
        require(close(probability, float(row["mean_gold_prob"])), "Frozen seed probability mismatch")
        seed_stats[cell] = {"wins": wins, "win_rate": rate, "mean_probability": probability}
    require(len(seed_stats) == len(grid), "Incomplete frozen seed summary")

    seen = set()
    for row in csv_rows(raw_policies, POLICY_FIELDS, "frozen policy table"):
        policy = row["policy"]
        require(policy in POLICIES and policy not in seen, "Unexpected or duplicate frozen policy")
        seen.add(policy)
        rates = [seed_stats[seed, policy]["win_rate"] for seed in SEEDS]
        probabilities = [seed_stats[seed, policy]["mean_probability"] for seed in SEEDS]
        require(close(mean(rates), float(row["winrate_mean_3seed"])), "Frozen policy win rate mismatch")
        require(
            close(mean(probabilities), float(row["gold_prob_mean_3seed"])),
            "Frozen policy probability mismatch",
        )
    require(len(seen) == len(POLICIES), "Incomplete frozen policy table")
    return seed_stats


def check_primary_receipt(receipt, seed_stats, n_prompts):
    require(
        receipt["seeds"] == list(SEEDS) and receipt["n_test_prompts"] == n_prompts
        and receipt["n_total_test_generations"] == len(CELLS) * n_prompts,
        "Frozen primary receipt denominator mismatch",
    )
    family = receipt["primary_hypotheses_m4_holm"]
    require(set(family) == set(COMPARATORS), "Frozen primary family mismatch")
    confirmed = 0
    for key, policy in COMPARATORS.items():
        entry = family[key]
        require(entry["comparator"] == policy, "Frozen comparator mismatch")
        deltas = [
            (seed_stats[seed, POWER_SIX]["wins"] - seed_stats[seed, policy]["wins"]) / n_prompts
            for seed in SEEDS
        ]
        frozen_deltas = entry["seed_diffs"]
        require(
            len(frozen_deltas) == len(deltas)
            and all(close(a, b) for a, b in zip(deltas, frozen_deltas, strict=True))
            and close(mean(deltas), entry["mean_win_diff_3seed"]),
            "Frozen primary contrast mismatch",
        )
        positive = sum(delta > 0 for delta in deltas)
        adjusted_p = entry["p_holm_m4"]
        require(
            entry["positive_seeds"] == f"{positive}/{len(SEEDS)}" and 0 <= adjusted_p <= 1,
            "Frozen primary criteria mismatch",
        )
        passed = positive == len(SEEDS) and adjusted_p <= 0.05
        require(entry["confirmed"] is passed, "Frozen primary decision mismatch")
        confirmed += passed
    require(
        confirmed == 0 and receipt["all_4_primary_hypotheses_confirmed"] is False,
        "Expected the frozen 0-of-4 primary outcome",
    )
    return confirmed


def sign(value):
    return int(value > 0) - int(value < 0)


def sign_agreement(seed_signs):
    counts = dict(all_tied=0, gain_only=0, loss_only=0, mixed=0, all_gain=0, all_loss=0)
    for signs in zip(*seed_signs, strict=True):
        has_gain, has_loss = 1 in signs, -1 in signs
        if has_gain and has_loss:
            counts["mixed"] += 1
        elif has_gain:
            counts["gain_only"] += 1
            counts["all_gain"] += all(value == 1 for value in signs)
        elif has_loss:
            counts["loss_only"] += 1
            counts["all_loss"] += all(value == -1 for value in signs)
        else:
            counts["all_tied"] += 1

    pairs = {}
    for left, right in combinations(range(len(SEEDS)), 2):
        signs = list(zip(seed_signs[left], seed_signs[right], strict=True))
        pairs[f"{SEEDS[left]}/{SEEDS[right]}"] = {
            "both_changed": sum(a != 0 and b != 0 for a, b in signs),
            "same_nonzero_direction": sum(a == b != 0 for a, b in signs),
            "equal_sign_including_ties": sum(a == b for a, b in signs),
        }
    return {"prompt_counts": counts, "seed_pairs": pairs}


def paired_comparison(grid, policy):
    per_seed = {}
    binary_differences = []
    probability_differences = []
    categories = {
        (1, 0): "gained", (0, 1): "lost", (1, 1): "both_positive", (0, 0): "both_nonpositive",
    }
    for seed in SEEDS:
        pairs = list(zip(grid[seed, POWER_SIX], grid[seed, policy], strict=True))
        counts = dict.fromkeys(categories.values(), 0)
        decisions = []
        probabilities = []
        for power, comparator in pairs:
            counts[categories[power.win, comparator.win]] += 1
            decisions.append(power.win - comparator.win)
            probabilities.append(power.probability - comparator.probability)
        per_seed[str(seed)] = {
            **counts,
            "win_rate_delta": mean(decisions),
            "probability_delta": mean(probabilities),
        }
        binary_differences.append(decisions)
        probability_differences.append(probabilities)

    blocks = []
    for decisions, probabilities in zip(
        zip(*binary_differences, strict=True), zip(*probability_differences, strict=True), strict=True,
    ):
        binary = mean(decisions)
        probability = mean(probabilities)
        gain = mean([value == 1 for value in decisions])
        loss = mean([value == -1 for value in decisions])
        blocks.append((binary, gain, loss, gain + loss, probability, probability - binary))
    summary = {
        "per_seed": per_seed,
        "pooled_counts": {
            key: sum(row[key] for row in per_seed.values()) for key in categories.values()
        },
        "win_sign_agreement": sign_agreement(binary_differences),
        "probability_sign_agreement": sign_agreement([
            [sign(value) for value in differences] for differences in probability_differences
        ]),
    }
    return summary, list(zip(*blocks, strict=True))


def percentile(sorted_values, fraction):
    rank = (len(sorted_values) - 1) * fraction
    lower, upper = math.floor(rank), math.ceil(rank)
    return sorted_values[lower] + (rank - lower) * (sorted_values[upper] - sorted_values[lower])


def prompt_bootstrap(series, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Each input series has one seed-averaged value per aligned prompt."""
    n_prompts = len(series[0])
    generator = random.Random(seed)
    replicates = [[] for _ in series]
    for _ in range(draws):
        indices = [int(generator.random() * n_prompts) for _ in range(n_prompts)]
        for values, distribution in zip(series, replicates, strict=True):
            distribution.append(math.fsum(values[i] for i in indices) / n_prompts)
    estimates = []
    for values, distribution in zip(series, replicates, strict=True):
        distribution.sort()
        estimates.append({
            "estimate": mean(values),
            "interval_95": [percentile(distribution, 0.025), percentile(distribution, 0.975)],
        })
    return estimates


def analyze(read=released_file, n_prompts=N_PROMPTS, draws=BOOTSTRAP_DRAWS):
    grid = read_grid(read(STEM + "all_4200_prompts.csv"), n_prompts)
    verify_alignment([json.loads(read(f"seed_{seed}_meta.json")) for seed in SEEDS])
    seed_stats = check_policy_tables(
        grid, read(STEM + "seed_summaries.csv"), read(STEM + "table_3seeds.csv"),
    )
    confirmed = check_primary_receipt(
        json.loads(read("exp25c_hypothesis_tests.json")), seed_stats, n_prompts,
    )
    comparisons, series = {}, []
    for key, policy in COMPARATORS.items():
        summary, blocks = paired_comparison(grid, policy)
        comparisons[key] = {"comparator": policy, **summary}
        series.extend(blocks)
    estimates = iter(prompt_bootstrap(series, draws))
    for comparison in comparisons.values():
        comparison["prompt_block_estimates"] = {metric: next(estimates) for metric in METRICS}

    return {
        "source_commit": SOURCE,
        "grid": {
            "seeds": list(SEEDS),
            "policies": len(POLICIES),
            "aligned_prompts": n_prompts,
            "numeric_outcome_rows": len(grid) * n_prompts,
            "paired_rows_per_comparator": len(SEEDS) * n_prompts,
            "matching_ordered_prompt_receipts": len(SEEDS),
        },
        "reconciliation": {
            "seed_policy_cells": len(seed_stats),
            "pooled_policy_cells": len(POLICIES),
            "primary_comparisons": len(COMPARATORS),
            "primary_confirmed": confirmed,
            "per_seed_policy_rates": [
                {"seed": seed, "policy": policy, **seed_stats[seed, policy]} for seed, policy in CELLS
            ],
        },
        "bootstrap": {"draws": draws, "random_seed": BOOTSTRAP_SEED, "block": "prompt"},
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="Compare the reproduced JSON to a saved report")
    args = parser.parse_args()
    try:
        output = json.dumps(analyze(), indent=2, allow_nan=False) + "\n"
        if args.check:
            require(args.check.read_text(encoding="utf-8") == output, "Saved report differs")
            print("PASS: saved aggregate report reproduced from the pinned release")
        else:
            print(output, end="")
    except InvalidRelease as exc:
        parser.exit(1, f"FAIL: {exc}\n")
    except (OSError, subprocess.CalledProcessError):
        parser.exit(1, "FAIL: pinned release or saved report unavailable locally\n")
    except (ValueError, TypeError, KeyError, AttributeError, csv.Error, OverflowError):
        parser.exit(1, "FAIL: malformed release or saved report\n")


if __name__ == "__main__":
    main()
