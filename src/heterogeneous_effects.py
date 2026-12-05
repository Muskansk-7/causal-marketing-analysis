"""Regression and subgroup HTE analysis for the randomized Hillstrom experiment.

Run from the project root:
    python -m src.heterogeneous_effects

The analysis preserves pairwise ITT assignment, zero-spend rows, and the Phase 3
estimands. Primary history uses log1p(history); history_segment is a separate
sensitivity specification. No forest or dashboard is implemented here.
"""

from __future__ import annotations

import argparse
import html
import math
import numbers
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .causal_inference import (
    ALPHA,
    COMPARISONS,
    DATA_PATH,
    FIGURE_DIR,
    PRIMARY_OUTCOME,
    REPORT_PATH as PHASE3_REPORT_PATH,
    SECONDARY_OUTCOMES,
    TABLE_DIR,
    holm_adjust,
    two_proportion_difference,
    two_sided_normal_p,
    welch_mean_difference,
)
from .data_audit import validate_dataset


ROOT = Path(__file__).resolve().parents[1]
HTE_REPORT_PATH = ROOT / "reports" / "heterogeneous_effects.md"
PRIMARY_MODERATORS = (
    "recency", "history", "newbie", "mens", "womens", "channel", "zip_code"
)
PRIMARY_CATEGORICAL = ("newbie", "mens", "womens", "channel", "zip_code")
BINARY_MODERATORS = ("newbie", "mens", "womens")
CONTINUOUS_MODERATORS = ("recency", "history")
OUTCOME_ORDER = (PRIMARY_OUTCOME, *SECONDARY_OUTCOMES)
BOOTSTRAP_REPETITIONS = 1_000
BOOTSTRAP_SEED = 20261209
BOOTSTRAP_GRID_SIZE = 31
BOOTSTRAP_LOWER_PERCENTILE = 0.05
BOOTSTRAP_UPPER_PERCENTILE = 0.95
Z_975 = 1.959963984540054


@dataclass
class DesignSpec:
    """Frozen feature transforms and column map for one pairwise regression."""

    history_mode: str
    feature_order: tuple[str, ...]
    continuous_means: dict[str, float]
    continuous_scales: dict[str, float]
    category_levels: dict[str, tuple[str, ...]]
    references: dict[str, str]
    column_names: tuple[str, ...]
    feature_columns: dict[str, tuple[int, ...]]
    interaction_columns: dict[str, tuple[int, ...]]


@dataclass
class LinearFit:
    """OLS coefficients and HC3 covariance for one or more outcomes."""

    coefficients: np.ndarray  # columns are outcomes
    covariances: tuple[np.ndarray, ...]
    fitted: np.ndarray
    residuals: np.ndarray
    leverage: np.ndarray


def benjamini_hochberg(p_values: list[float], q: float = 0.10) -> list[float]:
    """Return BH adjusted p-values (q-values) in original order."""
    q = float(q)
    if not math.isfinite(q) or not 0 < q <= 1:
        raise ValueError("q must be finite and lie in (0, 1]")
    values = [float(p) for p in p_values]
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("p-values must be finite and lie in [0, 1]")
    m = len(values)
    if not m:
        return []
    order = sorted(range(m), key=values.__getitem__)
    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        index = order[rank]
        candidate = min(1.0, values[index] * m / (rank + 1))
        running_min = min(running_min, candidate)
        adjusted[index] = running_min
    return adjusted


def regularized_gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a,x), for chi-square tails."""
    a, x = float(a), float(x)
    if not math.isfinite(a) or not math.isfinite(x) or a <= 0 or x < 0:
        raise ValueError("Require finite a > 0 and finite x >= 0")
    if x == 0:
        return 1.0
    max_iterations = 1_000
    epsilon = 3.0e-14
    tiny = 1.0e-300
    log_prefactor = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(max_iterations):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * epsilon:
                p = total * math.exp(log_prefactor)
                return min(1.0, max(0.0, 1.0 - p))
        raise ArithmeticError("Incomplete gamma series did not converge")

    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / max(abs(b), tiny)
    if b < 0:
        d = -d
    h = d
    for i in range(1, max_iterations + 1):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= epsilon:
            return min(1.0, max(0.0, math.exp(log_prefactor) * h))
    raise ArithmeticError("Incomplete gamma continued fraction did not converge")


def choose_references(df: pd.DataFrame) -> dict[str, str]:
    """Choose categorical reference levels using pre-outcome frequencies only."""
    references: dict[str, str] = {name: "0" for name in BINARY_MODERATORS}
    for feature in ("channel", "zip_code", "history_segment"):
        counts = df[feature].astype(str).value_counts()
        most_common = counts[counts == counts.max()].index.tolist()
        references[feature] = sorted(most_common)[0]
    return references


def create_design_spec(
    df: pd.DataFrame,
    history_mode: str = "continuous",
    references: dict[str, str] | None = None,
) -> DesignSpec:
    """Freeze standardization and categorical references before fitting outcomes."""
    if history_mode not in {"continuous", "segment"}:
        raise ValueError("history_mode must be 'continuous' or 'segment'")
    refs = dict(references or choose_references(df))
    feature_order = (
        "recency",
        *( ("history",) if history_mode == "continuous" else ("history_segment",) ),
        "newbie", "mens", "womens", "channel", "zip_code",
    )
    transformed = {
        "recency": df["recency"].astype(float).to_numpy(),
    }
    if history_mode == "continuous":
        transformed["history"] = np.log1p(df["history"].astype(float).to_numpy())

    means: dict[str, float] = {}
    scales: dict[str, float] = {}
    for feature, values in transformed.items():
        mean = float(np.mean(values))
        scale = float(np.std(values, ddof=0))
        if not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"Feature {feature} cannot be standardized")
        means[feature], scales[feature] = mean, scale

    categories: dict[str, tuple[str, ...]] = {}
    for feature in feature_order:
        if feature in {"channel", "zip_code", "history_segment"}:
            levels = tuple(sorted(df[feature].astype(str).unique().tolist()))
            if len(levels) < 2:
                raise ValueError(f"Categorical feature {feature} requires at least two levels")
            if refs.get(feature) not in levels:
                raise ValueError(f"Reference level {refs.get(feature)!r} missing from {feature}")
            categories[feature] = levels
        elif feature in BINARY_MODERATORS:
            if not set(df[feature].unique()).issubset({0, 1}):
                raise ValueError(f"Binary moderator {feature} must contain only 0/1")

    names = ["intercept", "treatment"]
    feature_columns: dict[str, tuple[int, ...]] = {}
    pending: dict[str, list[tuple[str, np.ndarray]]] = {}
    for feature in feature_order:
        terms: list[tuple[str, np.ndarray]] = []
        if feature in {"recency", "history"}:
            raw = transformed[feature]
            terms.append((f"{feature}_z", (raw - means[feature]) / scales[feature]))
        elif feature in BINARY_MODERATORS:
            terms.append((feature, df[feature].astype(float).to_numpy()))
        else:
            for level in categories[feature]:
                if level != refs[feature]:
                    term = f"{feature}[{level}]"
                    terms.append((term, (df[feature].astype(str).to_numpy() == level).astype(float)))
        idxs: list[int] = []
        for term, _ in terms:
            idxs.append(len(names))
            names.append(term)
        feature_columns[feature] = tuple(idxs)
        pending[feature] = terms

    interaction_columns: dict[str, tuple[int, ...]] = {}
    for feature in feature_order:
        idxs = []
        for term, _ in pending[feature]:
            idxs.append(len(names))
            names.append(f"treatment:{term}")
        interaction_columns[feature] = tuple(idxs)
    return DesignSpec(
        history_mode=history_mode,
        feature_order=tuple(feature_order),
        continuous_means=means,
        continuous_scales=scales,
        category_levels=categories,
        references=refs,
        column_names=tuple(names),
        feature_columns=feature_columns,
        interaction_columns=interaction_columns,
    )


def build_design_matrix(df: pd.DataFrame, treatment: np.ndarray, spec: DesignSpec) -> np.ndarray:
    """Construct a full-rank candidate design with pre-treatment main effects/interactions."""
    treatment = np.asarray(treatment, dtype=float)
    if treatment.ndim != 1 or len(treatment) != len(df):
        raise ValueError("treatment must be a one-dimensional vector matching df")
    if not np.isfinite(treatment).all() or not set(np.unique(treatment)).issubset({0.0, 1.0}):
        raise ValueError("treatment must contain only finite 0/1 assignment values")
    columns: list[np.ndarray] = [np.ones(len(df), dtype=float), treatment]
    feature_terms: dict[str, list[np.ndarray]] = {}
    for feature in spec.feature_order:
        terms: list[np.ndarray] = []
        if feature in {"recency", "history"}:
            raw = df[feature].astype(float).to_numpy()
            if feature == "history":
                raw = np.log1p(raw)
            term = (raw - spec.continuous_means[feature]) / spec.continuous_scales[feature]
            terms.append(term)
        elif feature in BINARY_MODERATORS:
            values = df[feature].astype(float).to_numpy()
            if not set(np.unique(values)).issubset({0.0, 1.0}):
                raise ValueError(f"{feature} must contain only 0/1 values")
            terms.append(values)
        else:
            values = df[feature].astype(str).to_numpy()
            unknown = sorted(set(values) - set(spec.category_levels[feature]))
            if unknown:
                raise ValueError(f"Unknown {feature} level(s): {unknown}")
            for level in spec.category_levels[feature]:
                if level != spec.references[feature]:
                    terms.append((values == level).astype(float))
        feature_terms[feature] = terms
        columns.extend(terms)
    for feature in spec.feature_order:
        columns.extend(treatment * term for term in feature_terms[feature])
    matrix = np.column_stack(columns)
    if matrix.shape[1] != len(spec.column_names) or not np.isfinite(matrix).all():
        raise ValueError("Design matrix has invalid shape or non-finite values")
    return matrix


def fit_ols_hc3(x: np.ndarray, y: np.ndarray) -> LinearFit:
    """Fit OLS with HC3 sandwich covariance; supports a matrix of outcomes."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("x and y must be 2D arrays with equal observation counts")
    if x.shape[0] <= x.shape[1]:
        raise ValueError("OLS requires more observations than design columns")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("OLS inputs must contain only finite values")
    xtx = x.T @ x
    try:
        bread = np.linalg.inv(xtx)
        coefficients = bread @ (x.T @ y)
    except np.linalg.LinAlgError as exc:
        raise ValueError("OLS design is rank deficient") from exc
    if not np.isfinite(coefficients).all() or not np.isfinite(bread).all():
        raise ValueError("OLS coefficients are non-finite")
    fitted = x @ coefficients
    residuals = y - fitted
    leverage = np.einsum("ij,jk,ik->i", x, bread, x, optimize=True)
    if not np.isfinite(leverage).all() or np.any(leverage >= 1.0 - 1.0e-12):
        raise ValueError("HC3 undefined for an observation with leverage at or above one")
    covariances: list[np.ndarray] = []
    adjusted_x = x / (1.0 - leverage)[:, None]
    for outcome_index in range(y.shape[1]):
        score_x = adjusted_x * residuals[:, outcome_index, None]
        meat = score_x.T @ score_x
        covariance = bread @ meat @ bread
        if not np.isfinite(covariance).all():
            raise ValueError("HC3 covariance is non-finite")
        covariances.append((covariance + covariance.T) / 2.0)
    return LinearFit(coefficients, tuple(covariances), fitted, residuals, leverage)


def wald_block_test(
    beta: np.ndarray, covariance: np.ndarray, indices: tuple[int, ...]
) -> dict[str, float]:
    """Joint robust Wald chi-square test for an interaction block."""
    if not indices:
        raise ValueError("Wald test requires at least one coefficient")
    block = np.asarray(beta, dtype=float)[list(indices)]
    cov_block = np.asarray(covariance, dtype=float)[np.ix_(indices, indices)]
    if not np.isfinite(block).all() or not np.isfinite(cov_block).all():
        raise ValueError("Wald inputs must be finite")
    try:
        statistic = float(block @ np.linalg.solve(cov_block, block))
    except np.linalg.LinAlgError as exc:
        raise ValueError("Wald covariance block is singular") from exc
    statistic = max(0.0, statistic)
    df = len(indices)
    return {"statistic": statistic, "df": df, "p_value_raw": regularized_gamma_q(df / 2.0, statistic / 2.0)}


def contrast_result(beta: np.ndarray, covariance: np.ndarray, contrast: np.ndarray) -> dict[str, float]:
    """Estimate a linear contrast with HC3 SE, normal CI, and two-sided p-value."""
    beta = np.asarray(beta, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    contrast = np.asarray(contrast, dtype=float)
    if contrast.shape != beta.shape or not np.isfinite(contrast).all():
        raise ValueError("contrast must be a finite vector matching beta")
    estimate = float(contrast @ beta)
    variance = float(contrast @ covariance @ contrast)
    if not math.isfinite(estimate) or not math.isfinite(variance) or variance < -1e-12:
        raise ValueError("Contrast estimate or variance is invalid")
    standard_error = math.sqrt(max(0.0, variance))
    if standard_error == 0.0:
        if estimate != 0.0:
            raise ValueError("Nonzero contrast with zero standard error is degenerate")
        p_value = 1.0
    else:
        p_value = two_sided_normal_p(estimate / standard_error)
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "ci95_lower": estimate - Z_975 * standard_error,
        "ci95_upper": estimate + Z_975 * standard_error,
        "p_value_raw": p_value,
    }


def feature_contrast_vector(spec: DesignSpec, feature: str, level: str | int) -> np.ndarray:
    """Return the treatment-effect contrast for one category versus its reference."""
    if feature not in spec.interaction_columns:
        raise ValueError(f"Unknown feature: {feature}")
    contrast = np.zeros(len(spec.column_names), dtype=float)
    if feature in BINARY_MODERATORS:
        if level not in (1, "1"):
            raise ValueError("Binary reference contrast must compare level 1 with level 0")
        term_position = 0
    else:
        level = str(level)
        if level == spec.references[feature] or level not in spec.category_levels[feature]:
            raise ValueError("Requested level must be a non-reference observed category")
        nonref_levels = [x for x in spec.category_levels[feature] if x != spec.references[feature]]
        term_position = nonref_levels.index(level)
    contrast[spec.interaction_columns[feature][term_position]] = 1.0
    return contrast


def continuous_difference_vector(
    spec: DesignSpec, feature: str, lower_raw: float, upper_raw: float
) -> np.ndarray:
    """Contrast fitted linear CATE at two raw feature values; no separate test implied."""
    if feature not in {"recency", "history"}:
        raise ValueError("Continuous contrast feature must be recency or history")
    lower = math.log1p(lower_raw) if feature == "history" else float(lower_raw)
    upper = math.log1p(upper_raw) if feature == "history" else float(upper_raw)
    delta = (upper - lower) / spec.continuous_scales[feature]
    vector = np.zeros(len(spec.column_names), dtype=float)
    vector[spec.interaction_columns[feature][0]] = delta
    return vector


def _make_counterfactual_contrasts(
    df: pd.DataFrame, spec: DesignSpec, feature: str, grid_raw: np.ndarray
) -> np.ndarray:
    """Average T=1 minus T=0 design rows over observed non-target covariates."""
    contrasts = []
    n = len(df)
    for value in grid_raw:
        modified = df.copy()
        modified[feature] = value
        treated = build_design_matrix(modified, np.ones(n), spec)
        control = build_design_matrix(modified, np.zeros(n), spec)
        contrasts.append((treated - control).mean(axis=0))
    return np.asarray(contrasts, dtype=float)


def continuous_grid(df: pd.DataFrame, feature: str, history_mode: str) -> np.ndarray:
    """Predeclared 31-point grid from the feature's 5th to 95th percentile."""
    if feature == "recency":
        values = df["recency"].astype(float).to_numpy()
    elif feature == "history" and history_mode == "continuous":
        values = df["history"].astype(float).to_numpy()
    else:
        raise ValueError("Feature is not continuous in this model specification")
    lower, upper = np.quantile(values, [BOOTSTRAP_LOWER_PERCENTILE, BOOTSTRAP_UPPER_PERCENTILE])
    return np.linspace(float(lower), float(upper), BOOTSTRAP_GRID_SIZE)


def stratified_bootstrap_indices(treatment: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample rows independently within assignment arms, preserving each arm size."""
    values = np.asarray(treatment)
    if values.ndim != 1 or not np.isin(values, [0, 1]).all():
        raise ValueError("treatment must be a one-dimensional 0/1 assignment vector")
    treated = np.flatnonzero(values == 1)
    control = np.flatnonzero(values == 0)
    if not len(treated) or not len(control):
        raise ValueError("bootstrap requires non-empty treatment and control arms")
    return np.concatenate((
        rng.choice(treated, size=len(treated), replace=True),
        rng.choice(control, size=len(control), replace=True),
    ))


def simultaneous_band(
    point_estimate: np.ndarray, bootstrap_se: np.ndarray, critical_value: float
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a max-t band from the original curve and bootstrap SEs."""
    point = np.asarray(point_estimate, dtype=float)
    se = np.asarray(bootstrap_se, dtype=float)
    critical = float(critical_value)
    if point.ndim != 1 or se.shape != point.shape or not np.isfinite(point).all():
        raise ValueError("point estimate and bootstrap SE must be matching finite vectors")
    if not np.isfinite(se).all() or np.any(se <= 0):
        raise ValueError("bootstrap SE values must be finite and strictly positive")
    if not math.isfinite(critical) or critical < 0:
        raise ValueError("critical value must be finite and non-negative")
    return point - critical * se, point + critical * se


def bootstrap_model_curves(
    x: np.ndarray,
    y: np.ndarray,
    treatment: np.ndarray,
    curve_contrasts: dict[str, np.ndarray],
    repetitions: int,
    seed: int,
) -> tuple[dict[tuple[str, int], dict[str, Any]], list[dict[str, Any]]]:
    """Stratified row bootstrap and max-t bands; any fit failure invalidates bands.

    Studentization follows the approved definition: (tau_b(x)-tau_hat(x)) /
    SE_boot(tau_hat(x)), where SE_boot is the across-replicate SD at each grid
    point. The max absolute statistic is taken over that curve's full grid.
    """
    if isinstance(repetitions, bool) or not isinstance(repetitions, numbers.Integral) or repetitions < 2:
        raise ValueError("bootstrap repetitions must be an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    treatment = np.asarray(treatment)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or len(treatment) != len(y):
        raise ValueError("bootstrap inputs have inconsistent dimensions")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isin(treatment, [0, 1]).all():
        raise ValueError("bootstrap inputs must be finite and treatment must be 0/1")
    treatment_indices = np.flatnonzero(treatment == 1)
    control_indices = np.flatnonzero(treatment == 0)
    if not len(treatment_indices) or not len(control_indices):
        raise ValueError("bootstrap requires non-empty treatment and control arms")
    for name, matrix in curve_contrasts.items():
        if matrix.ndim != 2 or matrix.shape[1] != x.shape[1] or not np.isfinite(matrix).all():
            raise ValueError(f"curve contrasts for {name} have invalid shape or values")

    rng = np.random.default_rng(int(seed))
    draws = {
        (feature, outcome): np.full((int(repetitions), matrix.shape[0]), np.nan, dtype=float)
        for feature, matrix in curve_contrasts.items()
        for outcome in range(y.shape[1])
    }
    failures: list[dict[str, Any]] = []
    successful = 0
    for replicate in range(int(repetitions)):
        sampled = stratified_bootstrap_indices(treatment, rng)
        try:
            xb, yb = x[sampled], y[sampled]
            if xb.shape[0] <= xb.shape[1]:
                raise ValueError("bootstrap sample has no residual degrees of freedom")
            xtx = xb.T @ xb
            beta = np.linalg.solve(xtx, xb.T @ yb)
            if not np.isfinite(beta).all():
                raise ValueError("bootstrap coefficients are non-finite")
            for feature, contrast_matrix in curve_contrasts.items():
                curve = contrast_matrix @ beta
                if not np.isfinite(curve).all():
                    raise ValueError(f"non-finite {feature} bootstrap curve")
                for outcome in range(y.shape[1]):
                    draws[(feature, outcome)][replicate] = curve[:, outcome]
            successful += 1
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            failures.append({"replicate": replicate, "reason": f"{type(exc).__name__}: {exc}"})

    summaries: dict[tuple[str, int], dict[str, Any]] = {}
    for feature, contrast_matrix in curve_contrasts.items():
        for outcome in range(y.shape[1]):
            curves = draws[(feature, outcome)]
            bootstrap_se = np.std(curves, axis=0, ddof=1) if successful >= 2 else np.full(contrast_matrix.shape[0], np.nan)
            if failures:
                status = "band_unavailable_bootstrap_fit_failures"
                max_t = None
                critical = math.nan
            elif not np.isfinite(bootstrap_se).all() or np.any(bootstrap_se <= 0):
                status = "band_unavailable_degenerate_bootstrap_se"
                max_t = None
                critical = math.nan
            else:
                t_values = (curves - (contrast_matrix @ np.linalg.solve(x.T @ x, x.T @ y))[:, outcome]) / bootstrap_se
                max_t = np.max(np.abs(t_values), axis=1)
                critical = float(np.quantile(max_t, 0.95, method="higher"))
                status = "ok"
            summaries[(feature, outcome)] = {
                "bootstrap_se": bootstrap_se,
                "max_t": max_t,
                "critical_value": critical,
                "attempted": int(repetitions),
                "successful": successful,
                "failed": len(failures),
                "status": status,
                "draws": curves,
            }
    return summaries, failures


def _subgroup_rows(
    df: pd.DataFrame,
    model_spec: str,
    comparison: str,
    treatment_label: str,
    control_label: str,
    outcome: str,
    features: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for feature in features:
        for level in sorted(df[feature].astype(str).unique()):
            subgroup = df[df[feature].astype(str) == level]
            t = subgroup.loc[subgroup["segment"] == treatment_label, outcome].astype(float).to_numpy()
            c = subgroup.loc[subgroup["segment"] == control_label, outcome].astype(float).to_numpy()
            base: dict[str, Any] = {
                "model_spec": model_spec,
                "comparison": comparison,
                "outcome": outcome,
                "outcome_role": "primary" if outcome == PRIMARY_OUTCOME else "secondary",
                "feature": feature,
                "level": level,
                "n_treatment": len(t),
                "n_control": len(c),
                "mean_treatment": float(np.mean(t)) if len(t) else math.nan,
                "mean_control": float(np.mean(c)) if len(c) else math.nan,
                "events_treatment": int(np.sum(t > 0)) if outcome == PRIMARY_OUTCOME else int(np.sum(t)),
                "events_control": int(np.sum(c > 0)) if outcome == PRIMARY_OUTCOME else int(np.sum(c)),
                "estimate": math.nan,
                "standard_error": math.nan,
                "ci95_lower": math.nan,
                "ci95_upper": math.nan,
                "support_flag": "",
                "p_value": math.nan,
            }
            if len(t) < 2 or len(c) < 2:
                base["support_flag"] = "not_estimable_arm_n_below_2"
            else:
                try:
                    if outcome == PRIMARY_OUTCOME:
                        effect = welch_mean_difference(t, c)
                    else:
                        effect = two_proportion_difference(
                            int(np.sum(t)), len(t), int(np.sum(c)), len(c)
                        )
                    for key in ("estimate", "standard_error", "ci95_lower", "ci95_upper"):
                        base[key] = effect[key]
                    if outcome == PRIMARY_OUTCOME and (base["events_treatment"] == 0 or base["events_control"] == 0):
                        base["support_flag"] = "zero_positive_spend_in_one_arm"
                    elif outcome != PRIMARY_OUTCOME and (base["events_treatment"] == 0 or base["events_control"] == 0):
                        base["support_flag"] = f"zero_{outcome}_events_in_one_arm"
                except ValueError as exc:
                    base["support_flag"] = f"uncertainty_unavailable: {exc}"
            rows.append(base)
    return rows


def _run_model(
    df_all: pd.DataFrame,
    treatment_label: str,
    control_label: str,
    comparison: str,
    history_mode: str,
    references: dict[str, str],
    bootstrap_reps: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    pair = df_all[df_all["segment"].isin([treatment_label, control_label])].copy().reset_index(drop=True)
    t = (pair["segment"] == treatment_label).astype(int).to_numpy()
    spec = create_design_spec(pair, history_mode=history_mode, references=references)
    x = build_design_matrix(pair, t, spec)
    y = pair[list(OUTCOME_ORDER)].astype(float).to_numpy()
    fit = fit_ols_hc3(x, y)
    model_spec = "primary_log1p_history" if history_mode == "continuous" else "sensitivity_history_segment"
    model_results: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    interaction_features = PRIMARY_MODERATORS if history_mode == "continuous" else ("history_segment",)

    for outcome_index, outcome in enumerate(OUTCOME_ORDER):
        beta = fit.coefficients[:, outcome_index]
        covariance = fit.covariances[outcome_index]
        for feature in interaction_features:
            block = wald_block_test(beta, covariance, spec.interaction_columns[feature])
            model_results.append({
                "model_spec": model_spec,
                "comparison": comparison,
                "outcome": outcome,
                "outcome_role": "primary" if outcome == PRIMARY_OUTCOME else "secondary",
                "feature": feature,
                "test_type": "omnibus_interaction_wald",
                "contrast": "all interaction terms for feature jointly equal zero",
                "estimate": math.nan,
                "standard_error": math.nan,
                "ci95_lower": math.nan,
                "ci95_upper": math.nan,
                "test_statistic": block["statistic"],
                "test_df": block["df"],
                "p_value_raw": block["p_value_raw"],
                "adjustment_family": "",
                "p_value_adjusted": math.nan,
                "adjustment_method": "",
            })
        # Sensitivity testing is specific to history_segment: one omnibus test
        # plus its six non-reference contrasts per pair and outcome.
        categorical_features = PRIMARY_CATEGORICAL if history_mode == "continuous" else ("history_segment",)
        for feature in categorical_features:
            for level in spec.category_levels[feature] if feature in spec.category_levels else ("1",):
                if feature in spec.category_levels and level == spec.references[feature]:
                    continue
                contrast = feature_contrast_vector(spec, feature, level)
                estimate = contrast_result(beta, covariance, contrast)
                model_results.append({
                    "model_spec": model_spec,
                    "comparison": comparison,
                    "outcome": outcome,
                    "outcome_role": "primary" if outcome == PRIMARY_OUTCOME else "secondary",
                    "feature": feature,
                    "test_type": "reference_category_effect_contrast",
                    "contrast": f"{level} vs {spec.references.get(feature, '0')}",
                    **estimate,
                    "test_statistic": estimate["estimate"] / estimate["standard_error"] if estimate["standard_error"] else math.nan,
                    "test_df": 1,
                    "p_value_raw": estimate["p_value_raw"],
                    "adjustment_family": "",
                    "p_value_adjusted": math.nan,
                    "adjustment_method": "",
                })
        for idx, term in enumerate(spec.column_names):
            coefficient_rows.append({
                "model_spec": model_spec,
                "comparison": comparison,
                "outcome": outcome,
                "term": term,
                "coefficient": float(beta[idx]),
                "hc3_standard_error": math.sqrt(max(0.0, float(covariance[idx, idx]))),
            })

    continuous_effect_rows: list[dict[str, Any]] = []
    continuous_features = ("recency", "history") if history_mode == "continuous" else ("recency",)
    curve_contrasts: dict[str, np.ndarray] = {}
    grids: dict[str, np.ndarray] = {}
    for feature in continuous_features:
        grid = continuous_grid(pair, feature, history_mode)
        grids[feature] = grid
        curve_contrasts[feature] = _make_counterfactual_contrasts(pair, spec, feature, grid)
        lower_raw, upper_raw = np.quantile(
            pair[feature].astype(float).to_numpy(), [0.10, 0.90]
        )
        for outcome_index, outcome in enumerate(OUTCOME_ORDER):
            contrast = continuous_difference_vector(spec, feature, float(lower_raw), float(upper_raw))
            estimate = contrast_result(fit.coefficients[:, outcome_index], fit.covariances[outcome_index], contrast)
            continuous_effect_rows.append({
                "model_spec": model_spec,
                "comparison": comparison,
                "outcome": outcome,
                "outcome_role": "primary" if outcome == PRIMARY_OUTCOME else "secondary",
                "feature": feature,
                "p10_raw": float(lower_raw),
                "p90_raw": float(upper_raw),
                **estimate,
                "p_value_raw": math.nan,
                "p_value_adjusted": math.nan,
                "note": "effect-size contrast only; equivalent to linear interaction test, no duplicate p-value",
            })

    bootstrap_summary, bootstrap_failures = bootstrap_model_curves(
        x, y, t, curve_contrasts, bootstrap_reps, bootstrap_seed
    )
    band_rows: list[dict[str, Any]] = []
    band_status_rows: list[dict[str, Any]] = []
    for feature, grid in grids.items():
        contrast_matrix = curve_contrasts[feature]
        point_curves = contrast_matrix @ fit.coefficients
        for outcome_index, outcome in enumerate(OUTCOME_ORDER):
            summary = bootstrap_summary[(feature, outcome_index)]
            standard_errors = summary["bootstrap_se"]
            if summary["status"] == "ok":
                lower, upper = simultaneous_band(
                    point_curves[:, outcome_index], standard_errors, summary["critical_value"]
                )
            else:
                lower = np.full(len(grid), np.nan)
                upper = np.full(len(grid), np.nan)
            for grid_index, value in enumerate(grid):
                band_rows.append({
                    "model_spec": model_spec,
                    "comparison": comparison,
                    "outcome": outcome,
                    "feature": feature,
                    "grid_index": grid_index,
                    "feature_value_raw": float(value),
                    "cate_estimate": float(point_curves[grid_index, outcome_index]),
                    "bootstrap_se": float(standard_errors[grid_index]),
                    "simultaneous_95_lower": float(lower[grid_index]),
                    "simultaneous_95_upper": float(upper[grid_index]),
                    "max_t_critical_95": summary["critical_value"],
                    "attempted_replicates": summary["attempted"],
                    "successful_replicates": summary["successful"],
                    "failed_replicates": summary["failed"],
                    "band_status": summary["status"],
                })
            band_status_rows.append({
                "model_spec": model_spec,
                "comparison": comparison,
                "outcome": outcome,
                "feature": feature,
                "attempted_replicates": summary["attempted"],
                "successful_replicates": summary["successful"],
                "failed_replicates": summary["failed"],
                "seed": bootstrap_seed,
                "status": summary["status"],
                "handling": (
                    "all replicates succeeded; max-t computed over full grid"
                    if summary["status"] == "ok"
                    else "band withheld; failed/degenerate replicates were not silently omitted"
                ),
            })

    subgroup_rows: list[dict[str, Any]] = []
    categorical_for_model = PRIMARY_CATEGORICAL + (("history_segment",) if history_mode == "segment" else ())
    for outcome in OUTCOME_ORDER:
        subgroup_rows.extend(_subgroup_rows(
            pair, model_spec, comparison, treatment_label, control_label, outcome,
            categorical_for_model,
        ))
    return {
        "model_spec": model_spec,
        "design_spec": spec,
        "model_results": model_results,
        "coefficients": coefficient_rows,
        "continuous_effects": continuous_effect_rows,
        "bands": band_rows,
        "band_status": band_status_rows,
        "bootstrap_failures": [
            {"model_spec": model_spec, "comparison": comparison, **failure}
            for failure in bootstrap_failures
        ],
        "subgroups": subgroup_rows,
        "n_treatment": int(np.sum(t)),
        "n_control": int(len(t) - np.sum(t)),
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_repetitions": bootstrap_reps,
    }


def apply_hte_multiplicity(results: pd.DataFrame) -> pd.DataFrame:
    """Apply the four prespecified HTE families without combining sensitivities."""
    out = results.copy()
    out["p_value_adjusted"] = np.nan
    out["adjustment_method"] = ""
    family_definitions = {
        "primary_spend": ("primary_log1p_history", "spend", "holm"),
        "secondary_exploratory": ("primary_log1p_history", "secondary", "bh_0.10"),
        "sensitivity_spend": ("sensitivity_history_segment", "spend", "holm"),
        "sensitivity_secondary": ("sensitivity_history_segment", "secondary", "bh_0.10"),
    }
    for family, (model_spec, outcome_key, method) in family_definitions.items():
        outcome_mask = (out["outcome_role"] == "secondary") if outcome_key == "secondary" else (out["outcome"] == outcome_key)
        mask = (out["model_spec"] == model_spec) & outcome_mask
        indexes = out.index[mask].tolist()
        expected = {
            "primary_spend": 28,
            "secondary_exploratory": 56,
            "sensitivity_spend": 14,
            "sensitivity_secondary": 28,
        }[family]
        if len(indexes) != expected:
            raise ValueError(f"{family} family expected {expected} tests, found {len(indexes)}")
        p_values = out.loc[indexes, "p_value_raw"].astype(float).tolist()
        adjusted = holm_adjust(p_values) if method == "holm" else benjamini_hochberg(p_values, q=0.10)
        out.loc[indexes, "p_value_adjusted"] = adjusted
        out.loc[indexes, "adjustment_method"] = method
        out.loc[indexes, "adjustment_family"] = family
    return out


def save_band_figures(bands: pd.DataFrame) -> list[Path]:
    """Create outcome/spec SVG plots from simultaneous confidence-band rows."""
    paths: list[Path] = []
    model_configs = [
        ("primary_log1p_history", "primary"),
        ("sensitivity_history_segment", "history_sensitivity"),
    ]
    colors = {"Mens Email vs No Email": "#15789e", "Womens Email vs No Email": "#bd5545"}
    for model_spec, spec_tag in model_configs:
        for outcome in OUTCOME_ORDER:
            part = bands[(bands["model_spec"] == model_spec) & (bands["outcome"] == outcome)]
            features = list(part["feature"].drop_duplicates())
            if not features:
                continue
            # Explicitly preserve the campaign ordering used in the analysis.
            comparison_names = [item[0] for item in COMPARISONS]
            panel_specs = [(feature, comparison) for feature in features for comparison in comparison_names]
            width, height = 1080, 650
            body = f'<text x="35" y="30" class="title">{outcome} treatment-effect curves - {spec_tag.replace("_", " ")}</text>'
            body += '<text x="35" y="49" class="small">Bands are simultaneous over each panel grid; other features are averaged over the pair sample.</text>'
            cols = 2
            rows_n = math.ceil(len(panel_specs) / cols)
            panel_w, panel_h = 510, 270
            for panel_index, (feature, comparison) in enumerate(panel_specs):
                row, col = divmod(panel_index, cols)
                x0, y0 = 35 + col * 530, 75 + row * 285
                panel = part[(part["feature"] == feature) & (part["comparison"] == comparison)].sort_values("grid_index")
                if panel.empty:
                    continue
                xvals = panel["feature_value_raw"].to_numpy(float)
                estimate = panel["cate_estimate"].to_numpy(float)
                lower = panel["simultaneous_95_lower"].to_numpy(float)
                upper = panel["simultaneous_95_upper"].to_numpy(float)
                if not np.isfinite(lower).all() or not np.isfinite(upper).all():
                    body += f'<text x="{x0+10}" y="{y0+30}" class="small">Band unavailable: bootstrap failed or degenerate.</text>'
                    continue
                ymin = min(0.0, float(lower.min()))
                ymax = max(0.0, float(upper.max()))
                if ymax <= ymin:
                    ymax = ymin + 1.0
                pad = 0.08 * (ymax - ymin)
                ymin, ymax = ymin - pad, ymax + pad
                plot_l, plot_r, plot_t, plot_b = x0 + 64, x0 + panel_w - 12, y0 + 38, y0 + panel_h - 50
                def map_x(v: float) -> float:
                    span = xvals[-1] - xvals[0]
                    return plot_l if span == 0 else plot_l + (v - xvals[0]) / span * (plot_r - plot_l)
                def map_y(v: float) -> float:
                    return plot_b - (v - ymin) / (ymax - ymin) * (plot_b - plot_t)
                body += f'<text x="{x0+panel_w/2}" y="{y0+17}" text-anchor="middle" class="label" font-weight="700">{html.escape(feature)} - {html.escape(comparison)}</text>'
                zero_y = map_y(0.0)
                body += f'<line x1="{plot_l}" y1="{zero_y:.2f}" x2="{plot_r}" y2="{zero_y:.2f}" stroke="#68778a" stroke-dasharray="4,4"/>'
                upper_pts = " ".join(f"{map_x(a):.2f},{map_y(b):.2f}" for a, b in zip(xvals, upper))
                lower_pts = " ".join(f"{map_x(a):.2f},{map_y(b):.2f}" for a, b in zip(xvals[::-1], lower[::-1]))
                body += f'<polygon points="{upper_pts} {lower_pts}" fill="{colors[comparison]}" opacity="0.17"/>'
                line_pts = " ".join(f"{map_x(a):.2f},{map_y(b):.2f}" for a, b in zip(xvals, estimate))
                body += f'<polyline points="{line_pts}" fill="none" stroke="{colors[comparison]}" stroke-width="2.5"/>'
                body += f'<line x1="{plot_l}" y1="{plot_b}" x2="{plot_r}" y2="{plot_b}" stroke="#718096"/>'
                body += f'<text x="{(plot_l+plot_r)/2}" y="{plot_b+30}" text-anchor="middle" class="small">{html.escape(feature)} (observed support)</text>'
                body += f'<text x="{x0+15}" y="{(plot_t+plot_b)/2}" transform="rotate(-90 {x0+15} {(plot_t+plot_b)/2})" text-anchor="middle" class="small">Effect on {outcome}</text>'
            svg = (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
                '<style>text{font-family:Arial,sans-serif;fill:#243244}.title{font-size:18px;font-weight:700}'
                '.label{font-size:12px}.small{font-size:10px;fill:#526174}</style>'
                f'{body}</svg>'
            )
            path = FIGURE_DIR / f"hte_{outcome}_{spec_tag}.svg"
            path.write_text(svg, encoding="utf-8")
            paths.append(path)
    return paths


def save_subgroup_figure(subgroups: pd.DataFrame) -> Path:
    """Forest plot of direct randomized spend effects for natural categories."""
    data = subgroups[(subgroups["outcome"] == PRIMARY_OUTCOME) & subgroups["model_spec"].eq("primary_log1p_history")].copy()
    data["label"] = data["feature"].astype(str) + " = " + data["level"].astype(str)
    data = data.sort_values(["feature", "level", "comparison"]).reset_index(drop=True)
    width, height = 1100, max(440, 34 * len(data) + 100)
    left, right, top = 340, 32, 78
    vals = np.r_[data["ci95_lower"].to_numpy(float), data["ci95_upper"].to_numpy(float), [0.0]]
    xmin, xmax = float(np.nanmin(vals)), float(np.nanmax(vals))
    span = max(xmax - xmin, 0.1)
    xmin, xmax = xmin - .08 * span, xmax + .08 * span
    plot_w = width - left - right
    body = '<text x="36" y="30" class="title">Direct randomized spend effects by natural subgroup</text>'
    body += '<text x="36" y="50" class="small">Subgroup estimates are descriptive; heterogeneity claims require adjusted interaction/contrast tests.</text>'
    zero_x = left + (0 - xmin) / (xmax - xmin) * plot_w
    body += f'<line x1="{zero_x:.2f}" y1="{top-8}" x2="{zero_x:.2f}" y2="{height-48}" stroke="#526174" stroke-dasharray="5,4"/>'
    for i, row in data.iterrows():
        y = top + i * 34
        body += f'<text x="{left-12}" y="{y+4}" text-anchor="end" class="small">{html.escape(row["label"])} / {"Men" if row["comparison"].startswith("Mens") else "Women"}</text>'
        lo, hi, est = float(row["ci95_lower"]), float(row["ci95_upper"]), float(row["estimate"])
        xlo, xhi, xe = [left + (v - xmin) / (xmax - xmin) * plot_w for v in (lo, hi, est)]
        color = "#1479a5" if row["comparison"].startswith("Mens") else "#c45b48"
        body += f'<line x1="{xlo:.2f}" y1="{y}" x2="{xhi:.2f}" y2="{y}" stroke="{color}" stroke-width="2"/>'
        body += f'<circle cx="{xe:.2f}" cy="{y}" r="4" fill="{color}"/>'
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<style>text{font-family:Arial,sans-serif;fill:#243244}.title{font-size:18px;font-weight:700}.small{font-size:10px;fill:#526174}</style>'
        f'{body}</svg>'
    )
    path = FIGURE_DIR / "hte_spend_subgroups.svg"
    path.write_text(svg, encoding="utf-8")
    return path


def write_hte_report(
    tests: pd.DataFrame,
    continuous: pd.DataFrame,
    bands: pd.DataFrame,
    subgroup: pd.DataFrame,
    status: pd.DataFrame,
    references: dict[str, str],
    bootstrap_seed: int,
    bootstrap_reps: int,
) -> None:
    primary = tests[(tests["adjustment_family"] == "primary_spend") & (tests["p_value_adjusted"] < .05)]
    secondary = tests[(tests["adjustment_family"] == "secondary_exploratory") & (tests["p_value_adjusted"] < .10)]
    sens_spend = tests[(tests["adjustment_family"] == "sensitivity_spend") & (tests["p_value_adjusted"] < .05)]
    sens_secondary = tests[(tests["adjustment_family"] == "sensitivity_secondary") & (tests["p_value_adjusted"] < .10)]

    def listed(frame: pd.DataFrame, include_ci: bool = True) -> str:
        if frame.empty:
            return "- No tests passed the prespecified family-adjusted threshold."
        lines = []
        for _, row in frame.iterrows():
            ci = (
                f"; estimate {row['estimate']:.4g}, 95% CI [{row['ci95_lower']:.4g}, {row['ci95_upper']:.4g}]"
                if include_ci and pd.notna(row["estimate"]) else ""
            )
            lines.append(
                f"- {row['comparison']}, {row['outcome']}, {row['feature']} "
                f"({row['test_type']}, {row['contrast']}): adjusted p/q = "
                f"{row['p_value_adjusted']:.4g}{ci}."
            )
        return "\n".join(lines)

    cont_lines = []
    for _, row in continuous.iterrows():
        cont_lines.append(
            f"- {row['model_spec']}, {row['comparison']}, {row['outcome']}, {row['feature']}: "
            f"p90–p10 effect difference = {row['estimate']:.4g}, 95% CI "
            f"[{row['ci95_lower']:.4g}, {row['ci95_upper']:.4g}]. No separate p-value is assigned."
        )
    status_counts = status.groupby("status").size().to_dict()
    curve_status = status.drop_duplicates(["model_spec", "comparison", "outcome", "feature"])
    total_attempted = int(curve_status["attempted_replicates"].sum())
    total_successful = int(status.drop_duplicates(["model_spec", "comparison", "outcome", "feature"])["successful_replicates"].sum())
    total_failed = int(status.drop_duplicates(["model_spec", "comparison", "outcome", "feature"])["failed_replicates"].sum())
    unique_attempted = int(status.drop_duplicates(["model_spec", "comparison"])["attempted_replicates"].sum())
    unique_successful = int(status.drop_duplicates(["model_spec", "comparison"])["successful_replicates"].sum())
    unique_failed = int(status.drop_duplicates(["model_spec", "comparison"])["failed_replicates"].sum())

    report = f"""# Phase 4 — Heterogeneous treatment effects

## Design and scope

This phase estimates whether randomized email-assignment ITT effects vary with pre-treatment customer characteristics. Each contrast is fit separately: Mens E-Mail versus No E-Mail and Womens E-Mail versus No E-Mail. No opening effect is estimated. All rows in each relevant pair are retained, including zero-spend rows; no propensity matching, outcome-based filtering, trimming, or winsorization is used. The Phase 3 ATE analysis and outputs are unchanged.

The primary HTE model uses `log1p(history)` as the continuous historical-spending feature, alongside `recency`, `newbie`, `mens`, `womens`, `channel`, and `zip_code`. The sensitivity model replaces `log1p(history)` with categorical `history_segment`; both purchase-history encodings are never present in one model. Categorical references are selected from pre-outcome feature frequencies: `{references}`.

## Model and inference

For each pair and outcome, OLS estimates a linear conditional mean model with all approved pre-treatment main effects and treatment interactions. It uses HC3 heteroscedasticity-robust covariance. `spend` remains untransformed and includes zero-spend customers. `conversion` and `visit` use a linear-probability form, so effects are risk differences. A robust joint Wald chi-square test tests each moderator's full interaction block.

Primary continuous predictors are centered/scaled; `history` is transformed with `log1p` before scaling. Category indicators use a precomputed reference. Interaction coefficients describe conditional differences in treatment effects. The two continuous-feature p90–p10 effects are reported as effect-size contrasts with HC3 intervals; under this linear model they are equivalent to the interaction-coefficient tests, so no duplicate p-values are reported.

## Declared testing families

- Primary spend: 14 moderator omnibus tests plus 14 categorical/binary reference contrasts = **28 tests**, Holm adjusted.
- Secondary conversion and visit: 28 omnibus tests plus 28 categorical/binary reference contrasts = **56 tests**, Benjamini–Hochberg adjusted at q = 0.10.
- History-segment sensitivity: **14 spend tests** (two history-segment omnibus tests plus 12 non-reference category contrasts), Holm adjusted; **28 secondary tests** (four omnibus tests plus 24 non-reference category contrasts across conversion and visit), Benjamini-Hochberg q = 0.10. Only history-segment omnibus and category-contrast tests enter these sensitivity families. They remain separate from the primary and secondary families.

The complete test-level estimates, raw and adjusted p-values/q-values, and contrast confidence intervals are in [`tables/hte_hypothesis_tests.csv`](tables/hte_hypothesis_tests.csv). Continuous p90–p10 effect sizes are in [`tables/hte_continuous_effects.csv`](tables/hte_continuous_effects.csv).

## Continuous-feature simultaneous bands

For each continuous curve, the grid spans the pairwise sample's 5th to 95th percentile with {BOOTSTRAP_GRID_SIZE} points. At each grid point, the fitted treatment effect averages counterfactual predictions over the pair's observed distribution of the other features. Bands use a stratified row bootstrap with {bootstrap_reps:,} repetitions per pair/specification, resampling separately within email and No Email arms and preserving arm sizes. Every replicate refits the full model for all three outcomes.

Studentization is exactly `t_b(x) = (tau_b(x) - tau_hat(x)) / SE_boot(tau_hat(x))`, where `SE_boot` is the across-replicate standard deviation at that grid point. The 95th percentile of each replicate's maximum absolute t statistic over the grid defines a simultaneous band for that curve. These bands are simultaneous over each displayed grid, not across all curves.

The analysis performed **{unique_attempted:,} unique model-bootstrap refits**: {unique_successful:,} successful and {unique_failed:,} failed. Since each refit supplies multiple outcome-feature curves, curve-specific accounting totals **{total_attempted:,} attempted, {total_successful:,} successful, and {total_failed:,} failed replicate results** across the {len(curve_status)} curves. Status counts are `{status_counts}`. Failed fits are recorded in [`tables/hte_bootstrap_failures.csv`](tables/hte_bootstrap_failures.csv); if a model bootstrap has any failed fit, its bands are withheld rather than computed after silently discarding failures. Per-curve counts and statuses are in [`tables/hte_bootstrap_status.csv`](tables/hte_bootstrap_status.csv); pointwise curve values and simultaneous bounds are in [`tables/hte_bootstrap_bands.csv`](tables/hte_bootstrap_bands.csv).

## Subgroup estimates and interpretation

Natural binary/categorical subgroups are summarized with arm counts, outcome means/rates, event counts, direct randomized subgroup effects, and pointwise 95% intervals in [`tables/hte_subgroup_estimates.csv`](tables/hte_subgroup_estimates.csv). Sparse cells are identified when an arm has no positive spend or no outcome events; all event counts and intervals are shown. No arbitrary outcome-driven cutoff or group pooling is used.

Significance in one subgroup and non-significance in another is not evidence that effects differ. Heterogeneity claims require the reported direct interaction or reference-contrast tests and the corresponding adjusted p-value/q-value. No targeting recommendations are made from unstable estimates.

### Family-adjusted findings

Primary spend tests passing Holm-adjusted alpha 0.05:
{listed(primary)}

Secondary tests passing BH q = 0.10:
{listed(secondary)}

History-segment spend sensitivity tests passing its separate Holm alpha 0.05:
{listed(sens_spend)}

History-segment secondary sensitivity tests passing its separate BH q = 0.10:
{listed(sens_secondary)}

Continuous p90–p10 effect-size estimates:
{chr(10).join(cont_lines)}

## Limitations

Spending is highly sparse and right-skewed; positive-spend/conversion counts in each campaign-control pair are limited, and subdivision increases uncertainty. HC3 standard errors do not eliminate model misspecification or low support. Bootstrap bands depend on row-level resampling; the dataset has 6,562 rows identical to earlier full rows and no customer identifier, so row independence cannot be verified. Findings describe this randomized experiment only. Campaign costs and contribution margins are unavailable, so spend effects are not profit estimates.

## Reproducibility

Run `python -m src.heterogeneous_effects` from the project root. The default bootstrap seed is {bootstrap_seed}; each model uses a documented deterministic offset. Output figures show point estimates and simultaneous bands. The CSV tables preserve the family membership and multiplicity method for every test.
"""
    HTE_REPORT_PATH.write_text(report, encoding="utf-8")


def run_analysis(bootstrap_reps: int = BOOTSTRAP_REPETITIONS, bootstrap_seed: int = BOOTSTRAP_SEED) -> dict[str, pd.DataFrame]:
    """Run approved HTE models and write all tables, figures, and report."""
    if isinstance(bootstrap_reps, bool) or not isinstance(bootstrap_reps, numbers.Integral) or bootstrap_reps < 2:
        raise ValueError("bootstrap_reps must be an integer >= 2")
    if isinstance(bootstrap_seed, bool) or not isinstance(bootstrap_seed, numbers.Integral) or bootstrap_seed < 0:
        raise ValueError("bootstrap_seed must be a non-negative integer")
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Expected source CSV at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    validate_dataset(df)
    references = choose_references(df)
    all_models: list[dict[str, Any]] = []
    for comparison_index, (comparison, treatment_label, control_label) in enumerate(COMPARISONS):
        for spec_index, history_mode in enumerate(("continuous", "segment")):
            seed = int(bootstrap_seed + comparison_index * 100 + spec_index)
            print(f"Fitting {comparison} / {history_mode} model; bootstrap seed={seed}", flush=True)
            all_models.append(_run_model(
                df, treatment_label, control_label, comparison, history_mode,
                references, int(bootstrap_reps), seed,
            ))

    tests = pd.DataFrame([row for result in all_models for row in result["model_results"]])
    tests = apply_hte_multiplicity(tests)
    coefficients = pd.DataFrame([row for result in all_models for row in result["coefficients"]])
    continuous = pd.DataFrame([row for result in all_models for row in result["continuous_effects"]])
    bands = pd.DataFrame([row for result in all_models for row in result["bands"]])
    status = pd.DataFrame([row for result in all_models for row in result["band_status"]])
    failures = pd.DataFrame([row for result in all_models for row in result["bootstrap_failures"]],
                            columns=["model_spec", "comparison", "replicate", "reason"])
    subgroups = pd.DataFrame([row for result in all_models for row in result["subgroups"]])
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    tests.to_csv(TABLE_DIR / "hte_hypothesis_tests.csv", index=False, float_format="%.10g")
    coefficients.to_csv(TABLE_DIR / "hte_model_coefficients.csv", index=False, float_format="%.10g")
    continuous.to_csv(TABLE_DIR / "hte_continuous_effects.csv", index=False, float_format="%.10g")
    bands.to_csv(TABLE_DIR / "hte_bootstrap_bands.csv", index=False, float_format="%.10g")
    status.to_csv(TABLE_DIR / "hte_bootstrap_status.csv", index=False)
    failures.to_csv(TABLE_DIR / "hte_bootstrap_failures.csv", index=False)
    subgroups.to_csv(TABLE_DIR / "hte_subgroup_estimates.csv", index=False, float_format="%.10g")
    figure_paths = save_band_figures(bands)
    subgroup_figure = save_subgroup_figure(subgroups)
    write_hte_report(tests, continuous, bands, subgroups, status, references,
                     int(bootstrap_seed), int(bootstrap_reps))
    print(f"Tests by family: {tests.groupby('adjustment_family').size().to_dict()}", flush=True)
    print(f"Bootstrap curves: attempted={int(status['attempted_replicates'].sum())}, "
          f"successful={int(status['successful_replicates'].sum())}, failed={int(status['failed_replicates'].sum())}", flush=True)
    print("Family-adjusted HTE tests below thresholds:")
    sig = tests[(tests["p_value_adjusted"] < .05) & (tests["adjustment_family"].str.endswith("spend")) |
                ((tests["adjustment_family"].str.endswith("secondary")) & (tests["p_value_adjusted"] < .10))]
    print(sig[["model_spec", "comparison", "outcome", "feature", "test_type", "contrast", "p_value_adjusted"]].to_string(index=False))
    print(f"Saved {HTE_REPORT_PATH}")
    return {
        "tests": tests, "coefficients": coefficients, "continuous_effects": continuous,
        "bands": bands, "band_status": status, "failures": failures,
        "subgroups": subgroups, "figures": pd.DataFrame({"path": [str(p) for p in [*figure_paths, subgroup_figure]]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-reps", type=int, default=BOOTSTRAP_REPETITIONS)
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()
    if args.bootstrap_reps < 2 or args.bootstrap_seed < 0:
        parser.error("bootstrap-reps must be >= 2 and bootstrap-seed must be non-negative")
    run_analysis(args.bootstrap_reps, args.bootstrap_seed)


if __name__ == "__main__":
    main()
