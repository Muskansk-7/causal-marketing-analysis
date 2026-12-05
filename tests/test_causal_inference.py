"""Unit tests for the statistical utilities used in randomized ITT analysis."""

from __future__ import annotations

import unittest
from itertools import combinations
import math

import numpy as np
import pandas as pd

from src.causal_inference import (
    bootstrap_mean_difference,
    holm_adjust,
    pairwise_randomization_test,
    regularized_incomplete_beta,
    _pairwise_permutation_statistics,
    student_t_cdf,
    student_t_quantile,
    student_t_sf,
    two_proportion_difference,
    two_sided_normal_p,
    welch_mean_difference,
    wilson_interval,
)
from src.data_audit import EXPECTED_COLUMNS, GROUP_ORDER, validate_dataset


class InferenceUtilityTests(unittest.TestCase):
    def test_student_t_known_quantiles_and_cdf(self) -> None:
        self.assertAlmostEqual(student_t_quantile(0.975, 1), 12.706204736, places=6)
        self.assertAlmostEqual(student_t_quantile(0.975, 10), 2.228138852, places=6)
        self.assertAlmostEqual(student_t_cdf(0.0, 10), 0.5, places=14)
        self.assertAlmostEqual(student_t_cdf(2.228138852, 10), 0.975, places=7)

    def test_student_t_matches_nist_table_across_df_and_tails(self) -> None:
        # NIST's t table values are rounded to three decimals.
        # Source: https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm
        probabilities = [0.90, 0.95, 0.975, 0.99, 0.995, 0.999]
        reference = {
            1: [3.078, 6.314, 12.706, 31.821, 63.657, 318.309],
            2: [1.886, 2.920, 4.303, 6.965, 9.925, 22.327],
            5: [1.476, 2.015, 2.571, 3.365, 4.032, 5.893],
            10: [1.372, 1.812, 2.228, 2.764, 3.169, 4.144],
            30: [1.310, 1.697, 2.042, 2.457, 2.750, 3.385],
            60: [1.296, 1.671, 2.000, 2.390, 2.660, 3.232],
        }
        for df, quantiles in reference.items():
            for probability, expected in zip(probabilities, quantiles):
                with self.subTest(df=df, probability=probability):
                    self.assertAlmostEqual(
                        student_t_quantile(probability, df), expected, delta=0.00051
                    )
                    self.assertAlmostEqual(
                        student_t_cdf(expected, df), probability, delta=0.00012
                    )

    def test_student_t_direct_survival_retains_extreme_tail(self) -> None:
        statistic = 1.0e16
        expected_two_sided = 2.0 / math.pi * math.atan(1.0 / statistic)
        actual_two_sided = 2.0 * student_t_sf(statistic, 1.0)
        self.assertGreater(actual_two_sided, 0.0)
        self.assertAlmostEqual(actual_two_sided / expected_two_sided, 1.0, places=12)
        very_large_statistic = 1.0e200
        expected_extreme = 2.0 / math.pi * math.atan(1.0 / very_large_statistic)
        actual_extreme = 2.0 * student_t_sf(very_large_statistic, 1.0)
        self.assertGreater(actual_extreme, 0.0)
        self.assertAlmostEqual(actual_extreme / expected_extreme, 1.0, places=12)

    def test_holm_adjustment_preserves_input_order(self) -> None:
        self.assertEqual(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_holm_ordering_monotonicity_and_family_size(self) -> None:
        raw = [0.04, 0.01, 0.03, 0.90]
        adjusted = holm_adjust(raw)
        self.assertEqual(adjusted, [0.09, 0.04, 0.09, 0.90])
        ordered = sorted(zip(raw, adjusted))
        self.assertEqual([value for _, value in ordered], sorted(value for _, value in ordered))
        self.assertTrue(all(p_adj >= p_raw for p_raw, p_adj in zip(raw, adjusted)))

    def test_welch_interval_contains_observed_mean_difference(self) -> None:
        result = welch_mean_difference(np.array([2.0, 4.0, 7.0]), np.array([1.0, 1.0, 2.0]))
        self.assertAlmostEqual(result["estimate"], 3.0)
        self.assertGreater(result["standard_error"], 0.0)
        self.assertLess(result["ci95_lower"], result["estimate"])
        self.assertGreater(result["ci95_upper"], result["estimate"])
        self.assertGreaterEqual(result["p_value_raw"], 0.0)
        self.assertLessEqual(result["p_value_raw"], 1.0)

    def test_two_proportion_interval_and_score_test(self) -> None:
        result = two_proportion_difference(15, 1000, 8, 1000)
        self.assertAlmostEqual(result["estimate"], 0.007)
        self.assertGreater(result["ci95_lower"], -0.01)
        self.assertLess(result["ci95_lower"], result["estimate"])
        self.assertGreater(result["ci95_upper"], result["estimate"])
        self.assertGreater(result["standard_error"], 0.0)

    def test_newcombe_wilson_and_score_test_reference_case(self) -> None:
        # Direct reference calculation: Wilson bounds for 15/1000 and 8/1000,
        # combined with Newcombe's independent-score method and pooled score z test.
        result = two_proportion_difference(15, 1000, 8, 1000)
        self.assertAlmostEqual(result["estimate"], 0.007, places=14)
        self.assertAlmostEqual(result["standard_error"], 0.004765605942584846, places=14)
        self.assertAlmostEqual(result["ci95_lower"], -0.0026988742928936004, places=13)
        self.assertAlmostEqual(result["ci95_upper"], 0.01737827998974358, places=13)
        self.assertAlmostEqual(result["p_value_raw"], 0.14208610820510909, places=13)
        self.assertEqual(wilson_interval(0, 100)[0], 0.0)
        self.assertGreater(wilson_interval(0, 100)[1], 0.0)

    def test_bootstrap_and_randomization_are_seed_reproducible(self) -> None:
        treatment = np.array([0.0, 0.0, 1.0, 2.0])
        control = np.array([0.0, 0.0, 0.0, 1.0])
        first = bootstrap_mean_difference(treatment, control, 300, seed=11, chunk_size=25)
        second = bootstrap_mean_difference(treatment, control, 300, seed=11, chunk_size=25)
        self.assertEqual(first, second)
        p1 = pairwise_randomization_test(treatment, control, 499, seed=23)
        p2 = pairwise_randomization_test(treatment, control, 499, seed=23)
        self.assertEqual(p1, p2)
        self.assertGreaterEqual(p1, 1 / 500)
        self.assertLessEqual(p1, 1.0)

    def test_pairwise_permutations_preserve_treatment_arm_size(self) -> None:
        treatment = np.array([0.0, 10.0])
        control = np.array([1.0, 2.0, 3.0])
        observed_permutations = _pairwise_permutation_statistics(
            treatment, control, repetitions=250, seed=81
        )
        pooled = np.concatenate([treatment, control])
        allowed = {
            float(pooled[list(indexes)].mean() - np.delete(pooled, indexes).mean())
            for indexes in combinations(range(len(pooled)), len(treatment))
        }
        self.assertEqual(len(observed_permutations), 250)
        self.assertTrue(all(float(value) in allowed for value in observed_permutations))

    def test_randomization_plus_one_p_value_lower_bound(self) -> None:
        p_value = pairwise_randomization_test(
            np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0]), 199, seed=4
        )
        self.assertGreaterEqual(p_value, 1.0 / 200)
        self.assertAlmostEqual(p_value * 200, round(p_value * 200), places=12)


class InvalidInputTests(unittest.TestCase):
    def test_t_helpers_reject_invalid_scalars(self) -> None:
        invalid_calls = [
            lambda: student_t_cdf(float("nan"), 5),
            lambda: student_t_cdf(1, float("inf")),
            lambda: student_t_quantile(float("nan"), 5),
            lambda: student_t_quantile(0.975, float("nan")),
            lambda: student_t_quantile(1.0, 5),
            lambda: student_t_quantile(float("inf"), 5),
            lambda: student_t_quantile(0.975, float("inf")),
            lambda: student_t_sf(float("inf"), 5),
            lambda: two_sided_normal_p(float("nan")),
            lambda: regularized_incomplete_beta(float("nan"), 1.0, 1.0),
            lambda: regularized_incomplete_beta(0.5, float("inf"), 1.0),
            lambda: regularized_incomplete_beta(1.1, 1.0, 1.0),
        ]
        for call in invalid_calls:
            with self.subTest(call=call), self.assertRaises(ValueError):
                call()

    def test_analytic_helpers_reject_nonfinite_observations(self) -> None:
        for invalid_value in [float("nan"), float("inf"), float("-inf")]:
            bad = np.array([0.0, invalid_value])
            calls = [
                lambda: welch_mean_difference(bad, np.array([0.0, 1.0])),
                lambda: bootstrap_mean_difference(bad, np.array([0.0]), 10, 1),
                lambda: pairwise_randomization_test(bad, np.array([0.0]), 10, 1),
            ]
            for call in calls:
                with self.subTest(value=invalid_value, call=call), self.assertRaisesRegex(ValueError, "finite"):
                    call()

    def test_welch_degenerate_samples_are_explicit(self) -> None:
        equal = welch_mean_difference(np.ones(3), np.ones(4))
        self.assertEqual(equal["estimate"], 0.0)
        self.assertEqual(equal["standard_error"], 0.0)
        self.assertEqual(equal["p_value_raw"], 1.0)
        self.assertEqual((equal["ci95_lower"], equal["ci95_upper"]), (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "zero variance.*different means"):
            welch_mean_difference(np.ones(3), np.zeros(3))

    def test_binary_helpers_require_valid_integer_counts(self) -> None:
        invalid = [
            (0, 0, 0, 10),
            (11, 10, 0, 10),
            (-1, 10, 0, 10),
            (0.5, 10, 0, 10),
        ]
        for values in invalid:
            with self.subTest(values=values), self.assertRaises(ValueError):
                two_proportion_difference(*values)
        with self.assertRaises(ValueError):
            wilson_interval(1, 0)
        with self.assertRaises(ValueError):
            wilson_interval(1, 10, z_critical=float("inf"))

    def test_empty_resampling_arms_and_invalid_p_values_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 1"):
            bootstrap_mean_difference(np.array([]), np.array([1.0]), 10, 1)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            pairwise_randomization_test(np.array([1.0]), np.array([]), 10, 1)
        with self.assertRaises(ValueError):
            holm_adjust([0.1, float("nan")])
        with self.assertRaises(ValueError):
            holm_adjust([0.1, float("inf")])
        with self.assertRaises(ValueError):
            bootstrap_mean_difference(np.array([0.0]), np.array([1.0]), 0, 1)
        with self.assertRaises(ValueError):
            pairwise_randomization_test(np.array([0.0]), np.array([1.0]), 10, -1)


class DatasetValidationTests(unittest.TestCase):
    @staticmethod
    def valid_frame() -> pd.DataFrame:
        return pd.DataFrame({
            "recency": [1, 2, 3],
            "history_segment": ["a", "b", "c"],
            "history": [10.0, 20.0, 30.0],
            "mens": [0, 1, 0],
            "womens": [0, 0, 1],
            "zip_code": ["Urban", "Rural", "Surburban"],
            "newbie": [1, 0, 1],
            "channel": ["Web", "Phone", "Web"],
            "segment": GROUP_ORDER,
            "visit": [0, 1, 0],
            "conversion": [0, 0, 1],
            "spend": [0.0, 0.0, 5.0],
        }, columns=EXPECTED_COLUMNS)

    def test_valid_frame_passes(self) -> None:
        checks = validate_dataset(self.valid_frame())
        self.assertEqual(len(checks), 3)
        self.assertTrue(all(row["non_numeric"] == 0 for row in checks))

    def test_missing_required_column_has_clear_error(self) -> None:
        frame = self.valid_frame().drop(columns=["spend"])
        with self.assertRaisesRegex(ValueError, "missing required column.*spend"):
            validate_dataset(frame)

    def test_unexpected_treatment_label_has_clear_error(self) -> None:
        frame = self.valid_frame()
        frame.loc[0, "segment"] = "Unknown Campaign"
        with self.assertRaisesRegex(ValueError, "unexpected treatment label"):
            validate_dataset(frame)

    def test_invalid_outcome_has_clear_error(self) -> None:
        frame = self.valid_frame()
        frame.loc[0, "conversion"] = 2
        with self.assertRaisesRegex(ValueError, "conversion.*outside"):
            validate_dataset(frame)


if __name__ == "__main__":
    unittest.main()
