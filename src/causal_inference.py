"""Randomized ITT estimates and inference for the Hillstrom email experiment.

Run from the project root:
    python -m src.causal_inference

The analysis uses all assigned customers. It estimates pairwise email-versus-
no-email effects and writes a results CSV, report, and SVG effect plot.
"""

from __future__ import annotations

import argparse
import math
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from .data_audit import DATA_PATH, FIGURE_DIR, TABLE_DIR, validate_dataset


ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "causal_estimation.md"
COMPARISONS = [
    ("Mens Email vs No Email", "Mens E-Mail", "No E-Mail"),
    ("Womens Email vs No Email", "Womens E-Mail", "No E-Mail"),
]
PRIMARY_OUTCOME = "spend"
SECONDARY_OUTCOMES = ("conversion", "visit")
DEFAULT_BOOTSTRAP_REPS = 5_000
DEFAULT_PERMUTATION_REPS = 9_999
DEFAULT_BOOTSTRAP_SEED = 20261205
DEFAULT_PERMUTATION_SEED = 20261206
ALPHA = 0.05
MIN_POSITIVE_FLOAT = math.ulp(0.0)


def _finite_float(name: str, value: float) -> float:
    """Convert a scalar to float and reject non-numeric or non-finite values."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _finite_observations(name: str, values: np.ndarray, minimum_size: int) -> np.ndarray:
    """Validate one-dimensional, finite numeric observations."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite numeric observations") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array")
    if len(array) < minimum_size:
        raise ValueError(f"{name} must contain at least {minimum_size} observation(s)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} observations must all be finite")
    return array


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return int(seed)


def _valid_binomial_counts(successes: int, n: int, label: str) -> tuple[int, int]:
    if (isinstance(n, bool) or not isinstance(n, numbers.Integral) or n <= 0):
        raise ValueError(f"{label} sample size must be a positive integer")
    if isinstance(successes, bool) or not isinstance(successes, numbers.Integral):
        raise ValueError(f"{label} successes must be an integer")
    if successes < 0 or successes > n:
        raise ValueError(f"{label} successes must be between zero and its sample size")
    return int(successes), int(n)


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction used by the regularized incomplete beta function."""
    max_iterations = 300
    epsilon = 3.0e-14
    tiny = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    converged = False
    for m in range(1, max_iterations + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < epsilon:
            converged = True
            break
    if not converged:
        raise ArithmeticError("Incomplete beta continued fraction did not converge")
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Evaluate I_x(a,b) using a stable continued-fraction algorithm."""
    x = _finite_float("x", x)
    a = _finite_float("a", a)
    b = _finite_float("b", b)
    if a <= 0 or b <= 0:
        raise ValueError("Beta shape parameters must be positive")
    if not 0 <= x <= 1:
        raise ValueError("x must lie in [0, 1]")
    if x == 0:
        return 0.0
    if x == 1:
        return 1.0
    log_term = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    log_term += a * math.log(x) + b * math.log1p(-x)
    term = math.exp(log_term)
    if x < (a + 1.0) / (a + b + 2.0):
        result = term * _beta_continued_fraction(a, b, x) / a
    else:
        result = 1.0 - term * _beta_continued_fraction(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, result))


def student_t_sf(value: float, degrees_freedom: float) -> float:
    """Student t survival probability, evaluated directly in the upper tail.

    For a positive finite statistic the beta-tail is evaluated directly instead
    of subtracting a CDF rounded near one. If the positive tail is below the
    smallest representable float, return that smallest positive float rather
    than a spurious zero.
    """
    value = _finite_float("t statistic", value)
    degrees_freedom = _finite_float("degrees of freedom", degrees_freedom)
    if degrees_freedom <= 0:
        raise ValueError("Degrees of freedom must be positive")
    if value == 0:
        return 0.5
    if value < 0:
        return 1.0 - student_t_sf(-value, degrees_freedom)

    log_df = math.log(degrees_freedom)
    log_t2 = 2.0 * math.log(value)
    maximum = max(log_df, log_t2)
    log_denominator = maximum + math.log(
        math.exp(log_df - maximum) + math.exp(log_t2 - maximum)
    )
    log_x = log_df - log_denominator
    x = math.exp(log_x) if log_x > math.log(MIN_POSITIVE_FLOAT) else 0.0
    a, b = degrees_freedom / 2.0, 0.5

    if x < 1.0e-8:
        # Log-domain evaluation avoids underflow in the beta prefactor.
        log_term = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        log_term += a * log_x + b * math.log1p(-x)
        fraction = _beta_continued_fraction(a, b, x)
        log_tail = math.log(0.5) + log_term + math.log(fraction) - math.log(a)
        if log_tail < math.log(MIN_POSITIVE_FLOAT):
            return MIN_POSITIVE_FLOAT
        return min(0.5, max(MIN_POSITIVE_FLOAT, math.exp(log_tail)))

    tail = 0.5 * regularized_incomplete_beta(x, a, b)
    return min(0.5, max(MIN_POSITIVE_FLOAT, tail))


def student_t_cdf(value: float, degrees_freedom: float) -> float:
    """Student t cumulative distribution, implemented with the beta function."""
    value = _finite_float("t statistic", value)
    degrees_freedom = _finite_float("degrees of freedom", degrees_freedom)
    if degrees_freedom <= 0:
        raise ValueError("Degrees of freedom must be positive")
    if value == 0:
        return 0.5
    return student_t_sf(-value, degrees_freedom) if value < 0 else 1.0 - student_t_sf(value, degrees_freedom)


def student_t_quantile(probability: float, degrees_freedom: float) -> float:
    """Invert the Student t CDF by bisection; supports probabilities in (0,1)."""
    probability = _finite_float("probability", probability)
    degrees_freedom = _finite_float("degrees of freedom", degrees_freedom)
    if not 0 < probability < 1:
        raise ValueError("Probability must be strictly between 0 and 1")
    if degrees_freedom <= 0:
        raise ValueError("Degrees of freedom must be positive")
    if probability == 0.5:
        return 0.0
    if probability == 0.5:
        return 0.0
    lower_tail = min(probability, 1.0 - probability)
    low, high = 0.0, 1.0
    while student_t_sf(high, degrees_freedom) > lower_tail:
        if high > float.fromhex("0x1.fffffffffffffp+1022") / 2.0:
            raise OverflowError("Requested t quantile is outside the finite float range")
        high *= 2.0
    for _ in range(100):
        mid = (low + high) / 2.0
        if student_t_sf(mid, degrees_freedom) > lower_tail:
            low = mid
        else:
            high = mid
    positive_quantile = (low + high) / 2.0
    return positive_quantile if probability > 0.5 else -positive_quantile


def two_sided_normal_p(z_value: float) -> float:
    """Two-sided p-value for a standard normal statistic."""
    z_value = _finite_float("z statistic", z_value)
    probability = math.erfc(abs(z_value) / math.sqrt(2.0))
    return max(MIN_POSITIVE_FLOAT, probability)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the original order."""
    checked = [_finite_float("p-value", p) for p in p_values]
    if any(not 0 <= p <= 1 for p in checked):
        raise ValueError("p-values must lie in [0, 1]")
    count = len(checked)
    order = sorted(range(count), key=checked.__getitem__)
    adjusted = [0.0] * count
    running_max = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * checked[index])
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted


def welch_mean_difference(treatment: np.ndarray, control: np.ndarray) -> dict[str, float]:
    """Mean difference, Welch SE/df, pointwise 95% CI, and two-sided p-value."""
    treatment = _finite_observations("treatment", treatment, minimum_size=2)
    control = _finite_observations("control", control, minimum_size=2)
    nt, nc = len(treatment), len(control)
    if nt < 2 or nc < 2:
        raise ValueError("Each comparison arm must contain at least two observations")
    estimate = float(treatment.mean() - control.mean())
    vt, vc = float(treatment.var(ddof=1)), float(control.var(ddof=1))
    at, ac = vt / nt, vc / nc
    standard_error = math.sqrt(at + ac)
    denominator = at * at / (nt - 1) + ac * ac / (nc - 1)
    degrees_freedom = (at + ac) ** 2 / denominator if denominator > 0 else float(nt + nc - 2)
    if not all(math.isfinite(value) for value in (estimate, standard_error, degrees_freedom)):
        raise ValueError("Welch statistics are non-finite; check observation magnitudes")
    if standard_error == 0 and estimate != 0:
        raise ValueError(
            "Welch inference is undefined when both arms have zero variance but different means"
        )
    statistic = estimate / standard_error if standard_error > 0 else 0.0
    p_value = min(1.0, 2.0 * student_t_sf(abs(statistic), degrees_freedom))
    critical = student_t_quantile(1.0 - ALPHA / 2.0, degrees_freedom)
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "degrees_freedom": degrees_freedom,
        "ci95_lower": estimate - critical * standard_error,
        "ci95_upper": estimate + critical * standard_error,
        "p_value_raw": p_value,
    }


def wilson_interval(successes: int, n: int, z_critical: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    successes, n = _valid_binomial_counts(successes, n, "Binomial")
    z_critical = _finite_float("z critical value", z_critical)
    if z_critical <= 0:
        raise ValueError("z critical value must be positive")
    p = successes / n
    z2 = z_critical * z_critical
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    half_width = z_critical * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denominator
    lower = 0.0 if successes == 0 else max(0.0, center - half_width)
    upper = 1.0 if successes == n else min(1.0, center + half_width)
    return lower, upper


def two_proportion_difference(
    treatment_successes: int,
    treatment_n: int,
    control_successes: int,
    control_n: int,
) -> dict[str, float]:
    """Risk difference, unpooled SE, Newcombe-Wilson CI, and pooled score p-value."""
    treatment_successes, treatment_n = _valid_binomial_counts(
        treatment_successes, treatment_n, "Treatment"
    )
    control_successes, control_n = _valid_binomial_counts(
        control_successes, control_n, "Control"
    )
    pt = treatment_successes / treatment_n
    pc = control_successes / control_n
    estimate = pt - pc
    standard_error = math.sqrt(pt * (1.0 - pt) / treatment_n + pc * (1.0 - pc) / control_n)
    lower_t, upper_t = wilson_interval(treatment_successes, treatment_n)
    lower_c, upper_c = wilson_interval(control_successes, control_n)
    ci_lower = estimate - math.sqrt((pt - lower_t) ** 2 + (upper_c - pc) ** 2)
    ci_upper = estimate + math.sqrt((upper_t - pt) ** 2 + (pc - lower_c) ** 2)
    pooled = (treatment_successes + control_successes) / (treatment_n + control_n)
    null_se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / treatment_n + 1.0 / control_n))
    z_value = estimate / null_se if null_se > 0 else 0.0
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "ci95_lower": ci_lower,
        "ci95_upper": ci_upper,
        "p_value_raw": two_sided_normal_p(z_value),
    }


def bootstrap_mean_difference(
    treatment: np.ndarray,
    control: np.ndarray,
    repetitions: int,
    seed: int,
    chunk_size: int = 64,
) -> tuple[float, float]:
    """Stratified nonparametric percentile CI, resampling independently within arms."""
    repetitions = _positive_integer("repetitions", repetitions)
    chunk_size = _positive_integer("chunk_size", chunk_size)
    seed = _nonnegative_seed(seed)
    treatment = _finite_observations("treatment", treatment, minimum_size=1)
    control = _finite_observations("control", control, minimum_size=1)
    rng = np.random.default_rng(seed)
    differences = np.empty(repetitions, dtype=float)
    for start in range(0, repetitions, chunk_size):
        size = min(chunk_size, repetitions - start)
        t_idx = rng.integers(0, len(treatment), size=(size, len(treatment)))
        c_idx = rng.integers(0, len(control), size=(size, len(control)))
        differences[start:start + size] = treatment[t_idx].mean(axis=1) - control[c_idx].mean(axis=1)
    lower, upper = np.quantile(differences, [ALPHA / 2.0, 1.0 - ALPHA / 2.0])
    return float(lower), float(upper)


def _pairwise_permutation_statistics(
    treatment: np.ndarray,
    control: np.ndarray,
    repetitions: int,
    seed: int,
) -> np.ndarray:
    """Generate pairwise permutation differences while fixing the treatment count."""
    repetitions = _positive_integer("repetitions", repetitions)
    seed = _nonnegative_seed(seed)
    treatment = _finite_observations("treatment", treatment, minimum_size=1)
    control = _finite_observations("control", control, minimum_size=1)
    pooled_outcomes = np.concatenate([treatment, control])
    treatment_n = len(treatment)
    rng = np.random.default_rng(seed)
    statistics = np.empty(repetitions, dtype=float)
    for i in range(repetitions):
        permuted = rng.permutation(pooled_outcomes)
        statistics[i] = float(permuted[:treatment_n].mean() - permuted[treatment_n:].mean())
    return statistics


def pairwise_randomization_test(
    treatment: np.ndarray,
    control: np.ndarray,
    repetitions: int,
    seed: int,
) -> float:
    """Monte Carlo two-sided test of the pairwise sharp null, preserving arm sizes."""
    treatment = _finite_observations("treatment", treatment, minimum_size=1)
    control = _finite_observations("control", control, minimum_size=1)
    observed = float(treatment.mean() - control.mean())
    statistics = _pairwise_permutation_statistics(treatment, control, repetitions, seed)
    extreme = 0
    for statistic in statistics:
        if abs(statistic) >= abs(observed) - 1e-14:
            extreme += 1
    # The plus-one correction yields a valid Monte Carlo randomization p-value.
    return (extreme + 1) / (repetitions + 1)


def _format_p(value: float) -> str:
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def _format_ci(lower: float, upper: float, percent: bool = False) -> str:
    multiplier = 100.0 if percent else 1.0
    suffix = " pp" if percent else ""
    return f"[{lower * multiplier:.4f}, {upper * multiplier:.4f}]{suffix}"


def save_effect_figure(results: pd.DataFrame) -> None:
    """Write a small-multiple SVG forest plot with outcome-specific scales."""
    width, height = 1120, 545
    colors = ["#1479a5", "#c45b48"]
    panels = [("spend", "Mean spend difference"), ("conversion", "Conversion risk difference"),
              ("visit", "Visit risk difference")]
    body = '<text x="40" y="30" class="title">Randomized ITT effects by assigned campaign</text>'
    body += '<text x="40" y="49" class="small">Point estimates and pointwise 95% confidence intervals; outcomes use separate scales</text>'
    panel_x = [50, 410, 770]
    for panel_index, (outcome, title) in enumerate(panels):
        x0, panel_w = panel_x[panel_index], 320
        part = results[results["outcome"] == outcome].reset_index(drop=True)
        lo = min(0.0, float(part["ci95_lower"].min()))
        hi = max(0.0, float(part["ci95_upper"].max()))
        span = hi - lo
        pad = span * 0.12 if span else 0.1
        lo, hi = lo - pad, hi + pad
        plot_left, plot_right = x0 + 90, x0 + panel_w - 12
        plot_top, plot_bottom = 112, 422
        body += f'<text x="{x0+panel_w/2}" y="82" text-anchor="middle" class="label" font-weight="700">{title}</text>'
        zero_x = plot_left + (0.0 - lo) / (hi - lo) * (plot_right - plot_left)
        body += f'<line x1="{zero_x:.1f}" y1="{plot_top}" x2="{zero_x:.1f}" y2="{plot_bottom}" stroke="#526174" stroke-dasharray="5,4"/>'
        for tick in range(5):
            value = lo + (hi - lo) * tick / 4
            x = plot_left + (plot_right - plot_left) * tick / 4
            body += f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_bottom}" class="grid"/>'
            label = f"{value:.2f}" if outcome == "spend" else f"{value*100:.1f}"
            body += f'<text x="{x:.1f}" y="{plot_bottom+19}" text-anchor="middle" class="small">{label}</text>'
        for i, row in part.iterrows():
            y = 200 + i * 125
            xl = plot_left + (row["ci95_lower"] - lo) / (hi - lo) * (plot_right - plot_left)
            xh = plot_left + (row["ci95_upper"] - lo) / (hi - lo) * (plot_right - plot_left)
            xe = plot_left + (row["estimate"] - lo) / (hi - lo) * (plot_right - plot_left)
            color = colors[i]
            body += f'<text x="{x0+4}" y="{y-6}" class="small">{("Men" if i == 0 else "Women")} vs</text>'
            body += f'<text x="{x0+4}" y="{y+10}" class="small">No Email</text>'
            body += f'<line x1="{xl:.1f}" y1="{y}" x2="{xh:.1f}" y2="{y}" stroke="{color}" stroke-width="3"/>'
            body += f'<line x1="{xl:.1f}" y1="{y-7}" x2="{xl:.1f}" y2="{y+7}" stroke="{color}" stroke-width="2"/>'
            body += f'<line x1="{xh:.1f}" y1="{y-7}" x2="{xh:.1f}" y2="{y+7}" stroke="{color}" stroke-width="2"/>'
            body += f'<circle cx="{xe:.1f}" cy="{y}" r="6" fill="{color}"/>'
        body += f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}" class="axis"/>'
        axis_label = "Spend units per customer" if outcome == "spend" else "Percentage points"
        body += f'<text x="{(plot_left+plot_right)/2}" y="{plot_bottom+43}" text-anchor="middle" class="small">{axis_label}</text>'
    body += '<text x="45" y="510" class="small">Positive estimates indicate higher outcome under the assigned email campaign.</text>'
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<style>text{font-family:Arial,sans-serif;fill:#243244}.title{font-size:19px;font-weight:700}'
        '.axis{stroke:#718096;stroke-width:1}.grid{stroke:#e5eaf0;stroke-width:1}'
        '.label{font-size:12px}.small{font-size:10px;fill:#526174}</style>'
        f'{body}</svg>'
    )
    (FIGURE_DIR / "itt_effects.svg").write_text(svg, encoding="utf-8")


def _build_results(df: pd.DataFrame, bootstrap_reps: int, permutation_reps: int,
                   bootstrap_seed: int, permutation_seed: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for comparison_index, (comparison, treatment_label, control_label) in enumerate(COMPARISONS):
        t_df = df.loc[df["segment"] == treatment_label]
        c_df = df.loc[df["segment"] == control_label]
        for outcome in (PRIMARY_OUTCOME, *SECONDARY_OUTCOMES):
            treatment = t_df[outcome].astype(float).to_numpy()
            control = c_df[outcome].astype(float).to_numpy()
            base: dict[str, object] = {
                "outcome_role": "primary" if outcome == PRIMARY_OUTCOME else "secondary",
                "outcome": outcome,
                "comparison": comparison,
                "treatment_group": treatment_label,
                "control_group": control_label,
                "n_treatment": len(treatment),
                "n_control": len(control),
                "mean_treatment": float(treatment.mean()),
                "mean_control": float(control.mean()),
            }
            if outcome == PRIMARY_OUTCOME:
                estimate = welch_mean_difference(treatment, control)
                base.update(estimate)
                boot_seed = bootstrap_seed + comparison_index
                boot_lower, boot_upper = bootstrap_mean_difference(
                    treatment, control, bootstrap_reps, boot_seed
                )
                ri_seed = permutation_seed + comparison_index
                ri_p = pairwise_randomization_test(
                    treatment, control, permutation_reps, ri_seed
                )
                base.update({
                    "test": "Welch t test",
                    "bootstrap_ci95_lower": boot_lower,
                    "bootstrap_ci95_upper": boot_upper,
                    "bootstrap_seed": boot_seed,
                    "bootstrap_repetitions": bootstrap_reps,
                    "randomization_p_value_raw": ri_p,
                    "randomization_seed": ri_seed,
                    "randomization_repetitions": permutation_reps,
                    "degrees_freedom": estimate["degrees_freedom"],
                })
            else:
                successes_t = int(treatment.sum())
                successes_c = int(control.sum())
                estimate = two_proportion_difference(
                    successes_t, len(treatment), successes_c, len(control)
                )
                base.update(estimate)
                base.update({
                    "test": "two-proportion score test",
                    "successes_treatment": successes_t,
                    "successes_control": successes_c,
                    "bootstrap_ci95_lower": np.nan,
                    "bootstrap_ci95_upper": np.nan,
                    "bootstrap_seed": np.nan,
                    "bootstrap_repetitions": np.nan,
                    "randomization_p_value_raw": np.nan,
                    "randomization_seed": np.nan,
                    "randomization_repetitions": np.nan,
                    "degrees_freedom": np.nan,
                })
            rows.append(base)

    results = pd.DataFrame(rows)
    results["p_value_holm"] = np.nan
    results["randomization_p_value_holm"] = np.nan
    primary_mask = results["outcome_role"] == "primary"
    primary_indexes = results.index[primary_mask].tolist()
    results.loc[primary_indexes, "p_value_holm"] = holm_adjust(
        results.loc[primary_indexes, "p_value_raw"].astype(float).tolist()
    )
    results.loc[primary_indexes, "randomization_p_value_holm"] = holm_adjust(
        results.loc[primary_indexes, "randomization_p_value_raw"].astype(float).tolist()
    )
    secondary_indexes = results.index[~primary_mask].tolist()
    results.loc[secondary_indexes, "p_value_holm"] = holm_adjust(
        results.loc[secondary_indexes, "p_value_raw"].astype(float).tolist()
    )
    return results


def _report_table(results: pd.DataFrame, outcome: str) -> str:
    subset = results[results["outcome"] == outcome]
    binary = outcome in SECONDARY_OUTCOMES
    mean_label = "Rate (email / control)" if binary else "Mean (email / control)"
    lines = [
        f"| Comparison | n (email / control) | {mean_label} | Effect | SE | 95% CI | Raw p | Holm p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in subset.iterrows():
        effect = row["estimate"] * 100 if binary else row["estimate"]
        se = row["standard_error"] * 100 if binary else row["standard_error"]
        effect_unit = " pp" if binary else ""
        ci = _format_ci(row["ci95_lower"], row["ci95_upper"], percent=binary)
        lines.append(
            f"| {row['comparison']} | {int(row['n_treatment']):,} / {int(row['n_control']):,} "
            f"| {row['mean_treatment']:.4f} / {row['mean_control']:.4f} "
            f"| {effect:.4f}{effect_unit} | {se:.4f}{effect_unit} | {ci} "
            f"| {_format_p(row['p_value_raw'])} | {_format_p(row['p_value_holm'])} |"
        )
    return "\n".join(lines)


def write_report(results: pd.DataFrame, bootstrap_reps: int, permutation_reps: int,
                 bootstrap_seed: int, permutation_seed: int) -> None:
    spend = results[results["outcome"] == PRIMARY_OUTCOME]
    randomization_lines = []
    for _, row in spend.iterrows():
        randomization_lines.append(
            f"- **{row['comparison']}:** raw pairwise randomization p = "
            f"{_format_p(row['randomization_p_value_raw'])}; Holm-adjusted across the two "
            f"spend contrasts = {_format_p(row['randomization_p_value_holm'])}. "
            f"Stratified bootstrap 95% percentile CI = "
            f"{_format_ci(row['bootstrap_ci95_lower'], row['bootstrap_ci95_upper'])}."
        )
    report = f"""# Phase 3 — Randomized ITT effects

## Design and estimands

This analysis follows the randomized assignment and retains all 64,000 observations, including customers with zero spend. It estimates intention-to-treat effects for two separate comparisons: Mens E-Mail versus No E-Mail and Womens E-Mail versus No E-Mail. Effects are treatment-arm means minus the No E-Mail mean. No propensity score matching, trimming, winsorization, or log transformation is used.

`spend` is the primary outcome. `conversion` and `visit` are secondary outcomes. Binary effects are risk differences and are shown in percentage points; spend effects are mean spend units per assigned customer. These are estimated incremental outcome effects, not profit. Campaign cost and contribution margin are not in the dataset.

## Primary outcome: spend

The point estimate is the difference in sample means. Standard errors use Welch's unequal-variance formula, with Welch-Satterthwaite degrees of freedom for the two-sided t test and pointwise 95% confidence interval. Raw p-values test a zero mean difference. Holm adjustment is applied across the two primary campaign contrasts. The intervals below are pointwise 95% intervals; the Holm p-values control family-wise error for the two primary tests.

{_report_table(results, PRIMARY_OUTCOME)}

### Sparse-spend robustness analyses

Spending is zero-inflated and right-skewed. The mean remains the target estimand. A stratified nonparametric percentile bootstrap independently resamples customers within each comparison arm and preserves its sample size. It uses {bootstrap_reps:,} repetitions, seed {bootstrap_seed}, and reports a pointwise 95% interval:

{chr(10).join(randomization_lines)}

The randomization analysis is a **pairwise sensitivity test of the sharp null** that assignment had no effect on any customer's spend for the given email-versus-control pair. For each comparison, assignment labels are permuted only within those two arms, preserving their original sample sizes; the other email arm is excluded from that permutation. The Monte Carlo p-value uses the plus-one correction with {permutation_reps:,} permutations and seed {permutation_seed}. Holm adjustment is across the two pairwise randomization p-values. This sharp-null test is not a test of a zero average treatment effect under heterogeneous individual effects.

### Numerical and degenerate-input behavior

Statistical helpers reject non-finite observations, invalid sample sizes, invalid probabilities, and non-integer or out-of-range binary success counts. Empty bootstrap and randomization arms raise clear errors. Welch inference returns a zero-width interval and p = 1 when both arms have zero variance and equal means; it raises a clear error when both variances are zero but the means differ, because a Welch t statistic is undefined in that case. Student t two-sided p-values are computed from the direct survival probability. If a positive tail is smaller than the representable floating-point range, the helper returns the smallest positive float rather than zero.

## Secondary outcomes

For `conversion` and `visit`, effects are differences in proportions. Standard errors use the unpooled binomial variance; confidence intervals use the Newcombe method based on separate Wilson score intervals; raw p-values use two-sided pooled two-proportion score tests. Holm adjustment is applied across the four secondary campaign-by-outcome tests. Estimates and intervals are:

### Conversion

{_report_table(results, 'conversion')}

### Visit

{_report_table(results, 'visit')}

## Interpretation and limits

These estimates describe the average effect of campaign assignment in this experiment and do not estimate email-opening effects. The outcomes are customer spending, conversion, and visit; no campaign costs or contribution margins are available, so incremental spending cannot be called profit. The analysis assumes the recorded randomized assignment is valid, outcomes are measured consistently, and customers do not materially interfere with one another. Resampling and permutations treat each row as a randomized customer unit. A repeated full-row audit found 6,562 rows matching an earlier identical record; because there is no customer identifier to establish whether those are duplicate customers or distinct customers with identical recorded fields, all rows are retained and the row-level independence assumption cannot be verified from this file alone.

## Reproducibility

Run `python -m src.causal_inference` from the project root. The default seeds are {bootstrap_seed} for bootstrap resampling and {permutation_seed} for pairwise randomization inference. The analysis writes `reports/tables/itt_estimates.csv`, this report, and `reports/figures/itt_effects.svg`. The exact resampling counts and per-comparison seeds are included in the results table.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS)
    parser.add_argument("--permutation-reps", type=int, default=DEFAULT_PERMUTATION_REPS)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--permutation-seed", type=int, default=DEFAULT_PERMUTATION_SEED)
    args = parser.parse_args()
    if args.bootstrap_reps < 1 or args.permutation_reps < 1:
        parser.error("bootstrap and permutation repetitions must be positive")
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Expected source CSV at {DATA_PATH}")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    validate_dataset(df)
    results = _build_results(
        df, args.bootstrap_reps, args.permutation_reps,
        args.bootstrap_seed, args.permutation_seed,
    )
    results.to_csv(TABLE_DIR / "itt_estimates.csv", index=False, float_format="%.10g")
    save_effect_figure(results)
    write_report(
        results, args.bootstrap_reps, args.permutation_reps,
        args.bootstrap_seed, args.permutation_seed,
    )
    print("ITT estimates (binary effects are proportions; multiply by 100 for percentage points):")
    display_columns = ["outcome_role", "outcome", "comparison", "estimate", "standard_error",
                       "ci95_lower", "ci95_upper", "p_value_raw", "p_value_holm"]
    print(results[display_columns].to_string(index=False))
    print(f"Saved {TABLE_DIR / 'itt_estimates.csv'}")
    print(f"Saved {REPORT_PATH}")
    print(f"Saved {FIGURE_DIR / 'itt_effects.svg'}")


if __name__ == "__main__":
    main()
