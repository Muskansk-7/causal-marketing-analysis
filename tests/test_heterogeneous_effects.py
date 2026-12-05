"""Tests for Phase 4 interaction models, declared test families, and bands."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.heterogeneous_effects import (
    apply_hte_multiplicity,
    benjamini_hochberg,
    build_design_matrix,
    continuous_difference_vector,
    create_design_spec,
    feature_contrast_vector,
    fit_ols_hc3,
    regularized_gamma_q,
    simultaneous_band,
    stratified_bootstrap_indices,
    bootstrap_model_curves,
    choose_references,
    _run_model,
    wald_block_test,
)


def sample_data(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(41)
    return pd.DataFrame({
        "recency": rng.integers(1, 13, n),
        "history_segment": rng.choice([f"segment_{i}" for i in range(1, 8)], n),
        "history": rng.gamma(2.0, 80.0, n),
        "newbie": rng.integers(0, 2, n),
        "mens": rng.integers(0, 2, n),
        "womens": rng.integers(0, 2, n),
        "zip_code": rng.choice(["Urban", "Rural", "Suburban"], n),
        "channel": rng.choice(["Web", "Phone", "Multichannel"], n),
    })


class HeterogeneousEffectTests(unittest.TestCase):
    def test_primary_and_sensitivity_design_do_not_duplicate_history(self) -> None:
        frame = sample_data()
        primary = create_design_spec(frame, "continuous")
        sensitivity = create_design_spec(frame, "segment")
        self.assertIn("history", primary.feature_order)
        self.assertNotIn("history_segment", primary.feature_order)
        self.assertIn("history_segment", sensitivity.feature_order)
        self.assertNotIn("history", sensitivity.feature_order)
        self.assertEqual(primary.continuous_means.keys(), {"recency", "history"})

    def test_design_interactions_are_treatment_times_pre_treatment_terms(self) -> None:
        frame = sample_data()
        spec = create_design_spec(frame, "continuous")
        treatment = np.tile([0, 1], len(frame) // 2)
        x = build_design_matrix(frame, treatment, spec)
        self.assertEqual(x.shape, (len(frame), len(spec.column_names)))
        for feature, indices in spec.feature_columns.items():
            interaction_indices = spec.interaction_columns[feature]
            np.testing.assert_allclose(x[treatment == 0][:, list(interaction_indices)], 0.0)
            np.testing.assert_allclose(
                x[treatment == 1][:, list(interaction_indices)],
                x[treatment == 1][:, list(indices)],
            )

    def test_hc3_fit_and_reference_contrast_match_known_interaction(self) -> None:
        rng = np.random.default_rng(5)
        treatment = np.tile([0.0, 1.0], 400)
        moderator = rng.normal(size=len(treatment))
        x = np.column_stack([np.ones(len(treatment)), treatment, moderator, treatment * moderator])
        y = 2.0 + treatment + 3.0 * treatment * moderator + rng.normal(0, 0.2, len(treatment))
        fit = fit_ols_hc3(x, y)
        self.assertAlmostEqual(float(fit.coefficients[3, 0]), 3.0, delta=0.03)
        block = wald_block_test(fit.coefficients[:, 0], fit.covariances[0], (3,))
        self.assertLess(block["p_value_raw"], 1e-10)

    def test_continuous_p90_p10_is_linear_interaction_contrast(self) -> None:
        frame = sample_data()
        spec = create_design_spec(frame, "continuous")
        low, high = np.quantile(frame["history"], [0.1, 0.9])
        vector = continuous_difference_vector(spec, "history", low, high)
        idx = spec.interaction_columns["history"][0]
        expected = (np.log1p(high) - np.log1p(low)) / spec.continuous_scales["history"]
        self.assertAlmostEqual(vector[idx], expected)
        self.assertEqual(np.count_nonzero(vector), 1)

    def test_categorical_reference_contrast_selects_the_correct_interaction(self) -> None:
        frame = sample_data()
        spec = create_design_spec(frame, "segment")
        level = next(x for x in spec.category_levels["history_segment"] if x != spec.references["history_segment"])
        contrast = feature_contrast_vector(spec, "history_segment", level)
        idx = spec.interaction_columns["history_segment"][
            [x for x in spec.category_levels["history_segment"] if x != spec.references["history_segment"]].index(level)
        ]
        self.assertEqual(contrast[idx], 1.0)
        self.assertEqual(np.count_nonzero(contrast), 1)

    def test_declared_family_sizes_and_multiplicity_methods(self) -> None:
        rows = []
        counts = {
            ("primary_log1p_history", "primary", "spend"): 28,
            ("primary_log1p_history", "secondary", "conversion"): 28,
            ("primary_log1p_history", "secondary", "visit"): 28,
            ("sensitivity_history_segment", "primary", "spend"): 14,
            ("sensitivity_history_segment", "secondary", "conversion"): 14,
            ("sensitivity_history_segment", "secondary", "visit"): 14,
        }
        # Family application expects 56 total primary-secondary tests and 28
        # sensitivity-secondary tests; construct exact approved totals.
        for (spec, role, outcome), count in counts.items():
            for _ in range(count):
                rows.append({"model_spec": spec, "outcome_role": role, "outcome": outcome,
                             "p_value_raw": 0.02, "adjustment_family": "", "p_value_adjusted": np.nan,
                             "adjustment_method": ""})
        result = apply_hte_multiplicity(pd.DataFrame(rows))
        self.assertEqual(result.groupby("adjustment_family").size().to_dict(), {
            "primary_spend": 28,
            "secondary_exploratory": 56,
            "sensitivity_spend": 14,
            "sensitivity_secondary": 28,
        })
        self.assertTrue((result.loc[result.adjustment_family == "primary_spend", "adjustment_method"] == "holm").all())
        self.assertTrue((result.loc[result.adjustment_family == "secondary_exploratory", "adjustment_method"] == "bh_0.10").all())

    def test_sensitivity_families_contain_only_history_segment_tests(self) -> None:
        frame = sample_data(420)
        rng = np.random.default_rng(903)
        labels = np.repeat(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], 140)
        rng.shuffle(labels)
        frame["segment"] = labels
        treatment = (labels != "No E-Mail").astype(int)
        frame["spend"] = np.where(rng.random(len(frame)) < 0.08 + 0.02 * treatment,
                                  rng.gamma(2, 12, len(frame)), 0.0)
        frame["conversion"] = (rng.random(len(frame)) < 0.04 + 0.01 * treatment).astype(int)
        frame["visit"] = (rng.random(len(frame)) < 0.12 + 0.025 * treatment).astype(int)
        references = choose_references(frame)
        outputs = []
        for comparison, treatment_label in [
            ("Mens Email vs No Email", "Mens E-Mail"),
            ("Womens Email vs No Email", "Womens E-Mail"),
        ]:
            outputs.extend(_run_model(
                frame, treatment_label, "No E-Mail", comparison, "segment",
                references, bootstrap_reps=4, bootstrap_seed=112,
            )["model_results"])

        # Supply a valid primary-family scaffold so this test exercises the
        # complete multiplicity dispatcher while inspecting sensitivity rows.
        for outcome, role, count in [("spend", "primary", 28), ("conversion", "secondary", 28), ("visit", "secondary", 28)]:
            for _ in range(count):
                outputs.append({
                    "model_spec": "primary_log1p_history",
                    "comparison": "primary family scaffold",
                    "outcome": outcome,
                    "outcome_role": role,
                    "feature": "scaffold",
                    "test_type": "omnibus_interaction_wald",
                    "p_value_raw": 0.5,
                    "adjustment_family": "",
                    "p_value_adjusted": np.nan,
                    "adjustment_method": "",
                })

        tests = pd.DataFrame(outputs)
        sensitivity = apply_hte_multiplicity(tests)
        sensitivity = sensitivity[sensitivity.adjustment_family.str.startswith("sensitivity")]
        spend = sensitivity[sensitivity.outcome.eq("spend")]
        secondary = sensitivity[sensitivity.outcome.isin(["conversion", "visit"])]
        self.assertEqual(len(spend), 14)
        self.assertEqual(len(secondary), 28)
        self.assertEqual(spend.groupby("test_type").size().to_dict(), {
            "omnibus_interaction_wald": 2,
            "reference_category_effect_contrast": 12,
        })
        self.assertEqual(secondary.groupby("test_type").size().to_dict(), {
            "omnibus_interaction_wald": 4,
            "reference_category_effect_contrast": 24,
        })
        self.assertEqual(set(sensitivity.feature), {"history_segment"})
        self.assertEqual(set(sensitivity.adjustment_method), {"holm", "bh_0.10"})
        omnibus = sensitivity[sensitivity.test_type.eq("omnibus_interaction_wald")]
        self.assertEqual(set(omnibus.outcome), {"spend", "conversion", "visit"})
        contrasts = sensitivity[sensitivity.test_type.eq("reference_category_effect_contrast")]
        self.assertTrue(contrasts.contrast.str.contains("vs").all())

    def test_bh_adjustment_is_monotone_and_within_unit_interval(self) -> None:
        values = [0.04, 0.001, 0.02, 0.5]
        adjusted = benjamini_hochberg(values)
        self.assertEqual(adjusted, [0.05333333333333334, 0.004, 0.04, 0.5])
        self.assertTrue(all(0 <= x <= 1 for x in adjusted))
        self.assertEqual(sorted(adjusted), [0.004, 0.04, 0.05333333333333334, 0.5])

    def test_gamma_q_chi_square_reference_values(self) -> None:
        self.assertAlmostEqual(regularized_gamma_q(0.5, 1.920729410347062), 0.05, places=10)
        self.assertAlmostEqual(regularized_gamma_q(1.0, 2.995732273553991), 0.05, places=10)

    def test_stratified_resampling_preserves_arm_sizes_and_seed(self) -> None:
        assignment = np.array([1] * 11 + [0] * 17)
        a = stratified_bootstrap_indices(assignment, np.random.default_rng(2026))
        b = stratified_bootstrap_indices(assignment, np.random.default_rng(2026))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(int(np.sum(assignment[a] == 1)), 11)
        self.assertEqual(int(np.sum(assignment[a] == 0)), 17)

    def test_bootstrap_curves_reproducible_and_simultaneous_band_values(self) -> None:
        rng = np.random.default_rng(20)
        treatment = np.array([0] * 50 + [1] * 50)
        z = rng.normal(size=100)
        x = np.column_stack([np.ones(100), treatment, z, treatment * z])
        y = (1 + treatment + treatment * z + rng.normal(0, 1, 100))[:, None]
        contrasts = {"z": np.column_stack([np.array([0, 1, v, 0]) for v in [-1.0, 0.0, 1.0]]).T}
        first, fails_a = bootstrap_model_curves(x, y, treatment, contrasts, 40, 77)
        second, fails_b = bootstrap_model_curves(x, y, treatment, contrasts, 40, 77)
        self.assertEqual(fails_a, fails_b)
        np.testing.assert_allclose(first[("z", 0)]["draws"], second[("z", 0)]["draws"])
        self.assertEqual(first[("z", 0)]["attempted"], 40)
        self.assertEqual(first[("z", 0)]["successful"] + first[("z", 0)]["failed"], 40)
        if first[("z", 0)]["status"] == "ok":
            self.assertTrue(np.isfinite(first[("z", 0)]["critical_value"]))
            self.assertTrue(np.all(first[("z", 0)]["bootstrap_se"] > 0))
            beta = np.linalg.solve(x.T @ x, x.T @ y)
            point = contrasts["z"] @ beta[:, 0]
            lower, upper = simultaneous_band(
                point, first[("z", 0)]["bootstrap_se"], first[("z", 0)]["critical_value"]
            )
            np.testing.assert_allclose(
                lower, point - first[("z", 0)]["critical_value"] * first[("z", 0)]["bootstrap_se"]
            )
            np.testing.assert_allclose(
                upper, point + first[("z", 0)]["critical_value"] * first[("z", 0)]["bootstrap_se"]
            )

    def test_simultaneous_band_rejects_degenerate_se(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            simultaneous_band(np.array([0.1, 0.2]), np.array([0.1, 0.0]), 2.0)

    def test_invalid_and_degenerate_inputs_raise_clear_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "one-dimensional 0/1"):
            stratified_bootstrap_indices(np.array([0.0, 0.5]), np.random.default_rng(1))
        with self.assertRaisesRegex(ValueError, "non-empty"):
            stratified_bootstrap_indices(np.zeros(5), np.random.default_rng(1))
        with self.assertRaisesRegex(ValueError, "finite a > 0"):
            regularized_gamma_q(float("nan"), 1.0)
        with self.assertRaisesRegex(ValueError, "finite a > 0"):
            regularized_gamma_q(1.0, float("inf"))
        with self.assertRaisesRegex(ValueError, "finite and lie"):
            benjamini_hochberg([float("nan")])


if __name__ == "__main__":
    unittest.main()
