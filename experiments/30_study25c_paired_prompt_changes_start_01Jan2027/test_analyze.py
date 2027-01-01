import csv
import io
import json
import unittest
from unittest.mock import patch

import analyze as study


P = 4
POWER = ((0.9, 0.1, 0.9, 0.25), (0.8, 0.8, 0.6, 0.25), (0.7, 0.4, 0.5, 0.25))
OTHER = ((0.1, 0.9, 0.8, 0.25), (0.2, 0.1, 0.55, 0.25), (0.3, 0.6, 0.5, 0.25))
OUTCOMES = study.STEM + "all_4200_prompts.csv"
SEED_TABLE = study.STEM + "seed_summaries.csv"
POLICY_TABLE = study.STEM + "table_3seeds.csv"
PRIMARY = "exp25c_hypothesis_tests.json"


def csv_text(fields, rows):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(fields)
    writer.writerows(rows)
    return output.getvalue()


def synthetic_release():
    """Use short, invented outcomes with positive, negative and tied changes."""
    outcomes, seeds, policies = [], [], []
    for policy in study.POLICIES:
        chosen = POWER if policy == study.POWER_SIX else OTHER
        rates, probabilities = [], []
        for seed, values in zip(study.SEEDS, chosen, strict=True):
            wins = [int(value > 0.5) for value in values]
            for i, (value, win) in enumerate(zip(values, wins, strict=True)):
                outcomes.append([seed, policy, i, value, win, 0])
            rate, average = sum(wins) / P, sum(values) / P
            rates.append(rate)
            probabilities.append(average)
            seeds.append([seed, policy, rate, average, 0])
        policies.append([policy, sum(rates) / 3, 0, 0, 0, sum(probabilities) / 3, 0, 0, 0])
    primary = {
        key: {
            "comparator": policy,
            "mean_win_diff_3seed": 1 / 6,
            "seed_diffs": [0.0, 0.5, 0.0],
            "positive_seeds": "1/3",
            "p_holm_m4": 0.01,
            "confirmed": False,
        }
        for key, policy in study.COMPARATORS.items()
    }
    return {
        OUTCOMES: csv_text(study.ROW_FIELDS, reversed(outcomes)),
        SEED_TABLE: csv_text(study.SEED_FIELDS, seeds),
        POLICY_TABLE: csv_text(study.POLICY_FIELDS, policies),
        PRIMARY: json.dumps({
            "seeds": list(study.SEEDS),
            "n_test_prompts": P,
            "n_total_test_generations": len(outcomes),
            "all_4_primary_hypotheses_confirmed": False,
            "primary_hypotheses_m4_holm": primary,
        }),
        **{
            f"seed_{seed}_meta.json": json.dumps({"seed": seed, "test_prefix_sha256": "a" * 64})
            for seed in study.SEEDS
        },
    }


class PairedAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.release = synthetic_release()

    def run_analysis(self):
        return study.analyze(self.release.__getitem__, n_prompts=P, draws=10)

    def edit_first_csv_row(self, name, field, value):
        rows = list(csv.reader(io.StringIO(self.release[name])))
        rows[1][rows[0].index(field)] = value
        self.release[name] = csv_text(rows[0], rows[1:])

    def test_complete_shuffled_release_reconciles_all_cells(self):
        report = self.run_analysis()
        self.assertEqual(report["grid"]["numeric_outcome_rows"], 84)
        self.assertEqual(report["grid"]["matching_ordered_prompt_receipts"], 3)
        self.assertEqual(report["reconciliation"]["seed_policy_cells"], 21)
        self.assertEqual(report["reconciliation"]["pooled_policy_cells"], 7)
        self.assertEqual(report["reconciliation"]["primary_comparisons"], 4)
        self.assertEqual(report["reconciliation"]["primary_confirmed"], 0)

    def test_gains_losses_and_both_ties_use_within_seed_pairs(self):
        comparison = self.run_analysis()["comparisons"]["H25_C1_vs_Uniform"]
        self.assertEqual(comparison["pooled_counts"], {
            "gained": 4, "lost": 2, "both_positive": 2, "both_nonpositive": 4,
        })
        self.assertEqual(comparison["per_seed"]["42"]["win_rate_delta"], 0)
        self.assertEqual(comparison["per_seed"]["137"]["win_rate_delta"], 0.5)
        self.assertEqual(comparison["per_seed"]["2026"]["win_rate_delta"], 0)
        metrics = comparison["prompt_block_estimates"]
        self.assertAlmostEqual(metrics["win_rate_delta"]["estimate"], 2 / 12)
        self.assertAlmostEqual(metrics["discordant_rate"]["estimate"], 6 / 12)

    def test_probability_sensitivity_uses_raw_probabilities(self):
        comparison = self.run_analysis()["comparisons"]["H25_C1_vs_Uniform"]
        metrics = comparison["prompt_block_estimates"]
        self.assertAlmostEqual(metrics["probability_delta"]["estimate"], 1.65 / 12)
        self.assertAlmostEqual(metrics["probability_minus_win_rate_delta"]["estimate"], -0.35 / 12)
        self.assertEqual(comparison["probability_sign_agreement"]["prompt_counts"]["gain_only"], 2)

    def test_sign_agreement_distinguishes_ties_and_mixed_directions(self):
        signs = ([0, 1, -1, 1, 1, -1], [0, 0, 0, -1, 1, -1], [0, 1, -1, 0, 1, -1])
        agreement = study.sign_agreement(signs)
        self.assertEqual(agreement["prompt_counts"], {
            "all_tied": 1, "gain_only": 2, "loss_only": 2, "mixed": 1, "all_gain": 1, "all_loss": 1,
        })
        self.assertEqual(agreement["seed_pairs"]["42/137"], {
            "both_changed": 3, "same_nonzero_direction": 2, "equal_sign_including_ties": 3,
        })

    def test_duplicate_replacing_missing_at_same_total_count_fails(self):
        header, *rows = self.release[OUTCOMES].splitlines()
        rows[1] = rows[0]
        self.release[OUTCOMES] = "\n".join([header, *rows])
        with self.assertRaisesRegex(study.InvalidRelease, "Duplicate"):
            self.run_analysis()

    def test_missing_row_fails(self):
        self.release[OUTCOMES] = "\n".join(self.release[OUTCOMES].splitlines()[:-1])
        with self.assertRaisesRegex(study.InvalidRelease, "Incomplete"):
            self.run_analysis()

    def test_shifted_prompt_index_fails(self):
        self.edit_first_csv_row(OUTCOMES, "prompt_idx", P)
        with self.assertRaisesRegex(study.InvalidRelease, "Unexpected grid key"):
            self.run_analysis()

    def test_unknown_policy_fails(self):
        self.edit_first_csv_row(OUTCOMES, "policy", "Synthetic extra policy")
        with self.assertRaisesRegex(study.InvalidRelease, "Unexpected grid key"):
            self.run_analysis()

    def test_threshold_is_strict_at_half(self):
        self.edit_first_csv_row(OUTCOMES, "gold_prob", 0.5)
        grid = study.read_grid(self.release[OUTCOMES], n_prompts=P)
        self.assertEqual(grid[2026, "Oracle Gold (Logit)"][3], study.Score(0, 0.5))
        self.edit_first_csv_row(OUTCOMES, "gold_win", 1)
        with self.assertRaisesRegex(study.InvalidRelease, "strict probability threshold"):
            study.read_grid(self.release[OUTCOMES], n_prompts=P)

    def test_nonfinite_probability_fails(self):
        self.edit_first_csv_row(OUTCOMES, "gold_prob", "nan")
        with self.assertRaisesRegex(study.InvalidRelease, "Invalid numeric"):
            self.run_analysis()

    def test_nonfinite_divergence_fails(self):
        self.edit_first_csv_row(OUTCOMES, "kl_tok", "inf")
        with self.assertRaisesRegex(study.InvalidRelease, "Invalid numeric"):
            self.run_analysis()

    def test_unexpected_text_column_fails(self):
        self.release[OUTCOMES] = self.release[OUTCOMES].replace("kl_tok", "kl_tok,extra", 1)
        with self.assertRaisesRegex(study.InvalidRelease, "header"):
            self.run_analysis()

    def test_different_ordered_prompt_receipt_prevents_resampling(self):
        self.release["seed_137_meta.json"] = json.dumps({
            "seed": 137, "test_prefix_sha256": "b" * 64,
        })
        with patch.object(study, "prompt_bootstrap") as bootstrap:
            with self.assertRaisesRegex(study.InvalidRelease, "alignment differs"):
                self.run_analysis()
            bootstrap.assert_not_called()

    def test_metadata_seed_mismatch_fails(self):
        self.release["seed_137_meta.json"] = self.release["seed_42_meta.json"]
        with self.assertRaisesRegex(study.InvalidRelease, "Invalid seed"):
            self.run_analysis()

    def test_frozen_seed_rate_mismatch_fails(self):
        self.edit_first_csv_row(SEED_TABLE, "gold_winrate", 0.75)
        with self.assertRaisesRegex(study.InvalidRelease, "Frozen seed win rate mismatch"):
            self.run_analysis()

    def test_frozen_seed_probability_mismatch_fails(self):
        self.edit_first_csv_row(SEED_TABLE, "mean_gold_prob", 0.75)
        with self.assertRaisesRegex(study.InvalidRelease, "Frozen seed probability mismatch"):
            self.run_analysis()

    def test_frozen_pooled_rate_mismatch_fails(self):
        self.edit_first_csv_row(POLICY_TABLE, "winrate_mean_3seed", 0.99)
        with self.assertRaisesRegex(study.InvalidRelease, "Frozen policy win rate mismatch"):
            self.run_analysis()

    def test_frozen_primary_direction_mismatch_fails(self):
        primary = json.loads(self.release[PRIMARY])
        primary["primary_hypotheses_m4_holm"]["H25_C1_vs_Uniform"]["seed_diffs"][0] = 0.1
        self.release[PRIMARY] = json.dumps(primary)
        with self.assertRaisesRegex(study.InvalidRelease, "Frozen primary contrast mismatch"):
            self.run_analysis()

    def test_frozen_primary_decision_requires_all_three_seeds(self):
        primary = json.loads(self.release[PRIMARY])
        primary["primary_hypotheses_m4_holm"]["H25_C1_vs_Uniform"]["confirmed"] = True
        self.release[PRIMARY] = json.dumps(primary)
        with self.assertRaisesRegex(study.InvalidRelease, "Frozen primary decision mismatch"):
            self.run_analysis()

    def test_bootstrap_reuses_one_prompt_draw_for_all_metrics(self):
        with patch.object(study.random, "Random") as random_factory:
            draw = random_factory.return_value.random
            draw.side_effect = [0.0, 0.0, 0.9, 0.9]
            a, b = study.prompt_bootstrap([(0.0, 2.0), (10.0, 14.0)], draws=2)
        self.assertEqual(draw.call_count, 4)
        self.assertEqual(a["estimate"], 1)
        self.assertEqual(b["estimate"], 12)
        for actual, expected in zip(a["interval_95"], [0.05, 1.95], strict=True):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(b["interval_95"], [10.1, 13.9], strict=True):
            self.assertAlmostEqual(actual, expected)

    def test_constant_prompt_blocks_have_point_intervals(self):
        (estimate,) = study.prompt_bootstrap([(2.0, 2.0, 2.0)], draws=10)
        self.assertEqual(estimate, {"estimate": 2.0, "interval_95": [2.0, 2.0]})


if __name__ == "__main__":
    unittest.main()
