"""Read and validate the generated analysis artifacts for the dashboard.

This module deliberately does not import or execute analysis code. The app is a
read-only presentation layer over the committed reports/tables outputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
REPORTS_DIR = PROJECT_ROOT / "reports"


class DashboardDataError(ValueError):
    """Raised when an expected dashboard source is missing or malformed."""


TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "assignment_counts.csv": ("segment", "n", "share"),
    "outcomes_by_group.csv": (
        "segment", "n", "spend_mean", "spend_sd", "spend_median",
        "spend_positive_share", "conversion_rate", "visit_rate",
    ),
    "data_schema.csv": ("column", "dtype", "non_missing", "missing", "unique_values"),
    "outcome_validation.csv": (
        "outcome", "non_numeric", "non_finite", "values_outside_0_1", "negative_values",
    ),
    "itt_estimates.csv": (
        "outcome_role", "outcome", "comparison", "n_treatment", "n_control",
        "estimate", "ci95_lower", "ci95_upper", "p_value_raw", "p_value_holm",
    ),
    "hte_hypothesis_tests.csv": (
        "model_spec", "comparison", "outcome", "outcome_role", "feature",
        "test_type", "contrast", "p_value_raw", "adjustment_family",
        "p_value_adjusted", "adjustment_method",
    ),
    "hte_continuous_effects.csv": (
        "model_spec", "comparison", "outcome", "feature", "p10_raw", "p90_raw",
        "estimate", "ci95_lower", "ci95_upper", "note",
    ),
    "hte_bootstrap_bands.csv": (
        "model_spec", "comparison", "outcome", "feature", "grid_index",
        "feature_value_raw", "cate_estimate", "simultaneous_95_lower",
        "simultaneous_95_upper", "band_status",
    ),
    "hte_bootstrap_status.csv": (
        "model_spec", "comparison", "outcome", "feature", "attempted_replicates",
        "successful_replicates", "failed_replicates", "status", "handling",
    ),
    "hte_subgroup_estimates.csv": (
        "model_spec", "comparison", "outcome", "feature", "level", "n_treatment",
        "n_control", "mean_treatment", "mean_control", "events_treatment",
        "events_control", "estimate", "ci95_lower", "ci95_upper", "support_flag",
    ),
    "hte_bootstrap_failures.csv": ("model_spec", "comparison", "replicate", "reason"),
}

REPORT_FILES = {
    "data_audit.md": "data_audit.md",
    "causal_estimation.md": "causal_estimation.md",
    "heterogeneous_effects.md": "heterogeneous_effects.md",
}


def _require_finite(frame: pd.DataFrame, columns: tuple[str, ...], filename: str) -> None:
    for column in columns:
        if column not in frame:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise DashboardDataError(
                f"{filename}: expected finite numeric values in '{column}'."
            )


def _validate_table(filename: str, frame: pd.DataFrame) -> None:
    missing = [column for column in TABLE_COLUMNS[filename] if column not in frame.columns]
    if missing:
        raise DashboardDataError(
            f"{filename}: missing required column(s): {', '.join(missing)}."
        )
    if frame.empty and filename != "hte_bootstrap_failures.csv":
        raise DashboardDataError(f"{filename}: the result table is empty.")

    numeric_columns = {
        "assignment_counts.csv": ("n", "share"),
        "outcomes_by_group.csv": (
            "n", "spend_mean", "spend_sd", "spend_median", "spend_positive_share",
            "conversion_rate", "visit_rate",
        ),
        "data_schema.csv": ("non_missing", "missing", "unique_values"),
        "outcome_validation.csv": ("non_numeric", "non_finite"),
        "itt_estimates.csv": (
            "n_treatment", "n_control", "estimate", "ci95_lower", "ci95_upper",
            "p_value_raw", "p_value_holm",
        ),
        "hte_hypothesis_tests.csv": ("p_value_raw", "p_value_adjusted"),
        "hte_continuous_effects.csv": (
            "p10_raw", "p90_raw", "estimate", "ci95_lower", "ci95_upper",
        ),
        "hte_bootstrap_bands.csv": (
            "grid_index", "feature_value_raw", "cate_estimate",
            "simultaneous_95_lower", "simultaneous_95_upper",
        ),
        "hte_bootstrap_status.csv": (
            "attempted_replicates", "successful_replicates", "failed_replicates",
        ),
        "hte_subgroup_estimates.csv": (
            "n_treatment", "n_control", "mean_treatment", "mean_control",
            "events_treatment", "events_control",
        ),
        "hte_bootstrap_failures.csv": ("replicate",),
    }[filename]
    # Some inference columns intentionally contain NaN for omnibus tests, failed
    # bootstrap curves, and unsupported subgroup contrasts.
    allow_missing = {
        "hte_hypothesis_tests.csv": {"p_value_adjusted"},
        "hte_bootstrap_bands.csv": {
            "simultaneous_95_lower", "simultaneous_95_upper", "cate_estimate",
        },
        "hte_subgroup_estimates.csv": {"mean_treatment", "mean_control", "events_treatment",
                                         "events_control", "estimate", "ci95_lower", "ci95_upper"},
        "hte_bootstrap_failures.csv": set(),
    }.get(filename, set())
    for column in numeric_columns:
        if column in allow_missing:
            values = pd.to_numeric(frame[column], errors="coerce")
            present = values.dropna().to_numpy(dtype=float)
            if not np.isfinite(present).all():
                raise DashboardDataError(
                    f"{filename}: non-finite values found in '{column}'."
                )
        else:
            _require_finite(frame, (column,), filename)

    if filename in {"itt_estimates.csv", "hte_hypothesis_tests.csv"}:
        p_columns = ("p_value_raw", "p_value_holm") if filename == "itt_estimates.csv" else (
            "p_value_raw", "p_value_adjusted",
        )
        for column in p_columns:
            values = pd.to_numeric(frame[column], errors="coerce").dropna()
            if ((values < 0) | (values > 1)).any():
                raise DashboardDataError(
                    f"{filename}: '{column}' contains values outside [0, 1]."
                )

    if filename == "assignment_counts.csv":
        counts = pd.to_numeric(frame["n"], errors="coerce")
        if (counts < 0).any() or frame["segment"].duplicated().any():
            raise DashboardDataError(f"{filename}: invalid assignment counts or duplicate groups.")
    elif filename == "hte_hypothesis_tests.csv":
        expected = {
            "primary_spend": 28,
            "secondary_exploratory": 56,
            "sensitivity_spend": 14,
            "sensitivity_secondary": 28,
        }
        counts = frame["adjustment_family"].value_counts().to_dict()
        for family, size in expected.items():
            if counts.get(family, 0) != size:
                raise DashboardDataError(
                    f"{filename}: family '{family}' expected {size} tests; "
                    f"found {counts.get(family, 0)}."
                )
    elif filename == "hte_bootstrap_status.csv":
        attempted = frame["attempted_replicates"]
        successful = frame["successful_replicates"]
        failed = frame["failed_replicates"]
        if ((attempted < 0) | (successful < 0) | (failed < 0) |
                (successful + failed != attempted)).any():
            raise DashboardDataError(f"{filename}: inconsistent bootstrap replicate counts.")


def load_table(filename: str) -> pd.DataFrame:
    """Load one allowlisted generated CSV and validate its expected structure."""
    if filename not in TABLE_COLUMNS:
        raise DashboardDataError(f"Unrecognized dashboard table '{filename}'.")
    path = (TABLES_DIR / filename).resolve()
    if path.parent != TABLES_DIR.resolve():
        raise DashboardDataError(f"Invalid table path for '{filename}'.")
    if not path.is_file():
        raise DashboardDataError(
            f"Required result file is missing: {path.relative_to(PROJECT_ROOT)}. "
            "Regenerate the completed analysis outputs before opening the dashboard."
        )
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DashboardDataError(f"Could not read {filename}: {exc}") from exc
    _validate_table(filename, frame)
    return frame


def load_report(filename: str) -> str:
    """Read one allowlisted report for optional reference text in the app."""
    if filename not in REPORT_FILES:
        raise DashboardDataError(f"Unrecognized dashboard report '{filename}'.")
    path = REPORTS_DIR / REPORT_FILES[filename]
    if not path.is_file():
        raise DashboardDataError(
            f"Reference report is missing: {path.relative_to(PROJECT_ROOT)}."
        )
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DashboardDataError(f"Could not read {filename}: {exc}") from exc
