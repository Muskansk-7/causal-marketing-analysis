"""Read-only data audit and descriptive EDA for the Hillstrom experiment.

Run from the project root with Python and pandas/numpy installed:
    python src/data_audit.py

The script reads the raw CSV and writes descriptive tables and SVG figures.
It does not estimate treatment effects or alter the source data.
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / (
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
TABLE_DIR = ROOT / "reports" / "tables"
FIGURE_DIR = ROOT / "reports" / "figures"
GROUP_ORDER = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
OUTCOMES = ["spend", "conversion", "visit"]
FEATURES = [
    "recency", "history_segment", "history", "mens", "womens",
    "zip_code", "newbie", "channel",
]
EXPECTED_COLUMNS = [
    "recency", "history_segment", "history", "mens", "womens", "zip_code",
    "newbie", "channel", "segment", "visit", "conversion", "spend",
]


def write_svg(path: Path, width: int, height: int, body: str) -> None:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        '<style>text{font-family:Arial,sans-serif;fill:#243244}'
        '.title{font-size:19px;font-weight:700}.axis{stroke:#718096;stroke-width:1}'
        '.grid{stroke:#e5eaf0;stroke-width:1}.label{font-size:12px}'
        '.small{font-size:10px;fill:#526174}</style>'
        f'{body}</svg>'
    )
    path.write_text(svg, encoding="utf-8")


def validate_dataset(df: pd.DataFrame) -> list[dict[str, object]]:
    """Fail early with actionable messages when required source values are invalid."""
    missing_columns = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required column(s): " + ", ".join(missing_columns)
        )

    labels = df["segment"]
    missing_labels = int(labels.isna().sum())
    unexpected_labels = sorted(set(labels.dropna()) - set(GROUP_ORDER))
    absent_groups = [group for group in GROUP_ORDER if not (labels == group).any()]
    if missing_labels or unexpected_labels or absent_groups:
        details = []
        if missing_labels:
            details.append(f"{missing_labels} missing treatment label(s)")
        if unexpected_labels:
            details.append(f"unexpected treatment label(s): {unexpected_labels}")
        if absent_groups:
            details.append(f"expected treatment group(s) absent: {absent_groups}")
        raise ValueError("Invalid 'segment' assignment column: " + "; ".join(details))

    outcome_checks = []
    problems = []
    for outcome in OUTCOMES:
        numeric = pd.to_numeric(df[outcome], errors="coerce")
        non_numeric = int(numeric.isna().sum())
        non_finite = int((~np.isfinite(numeric.dropna())).sum())
        if outcome == "spend":
            outside = 0
            negative = int((numeric < 0).sum())
            if non_numeric or non_finite or negative:
                problems.append(
                    f"spend has {non_numeric} missing/non-numeric, {non_finite} non-finite, "
                    f"and {negative} negative value(s); expected finite numeric values >= 0"
                )
        else:
            outside = int((~numeric.isin([0, 1])).sum())
            negative = 0
            if non_numeric or non_finite or outside:
                problems.append(
                    f"{outcome} has {non_numeric} missing/non-numeric, {non_finite} non-finite, "
                    f"and {outside} value(s) outside {{0, 1}}; expected binary 0/1 values"
                )
        outcome_checks.append({
            "outcome": outcome,
            "non_numeric": non_numeric,
            "non_finite": non_finite,
            "values_outside_0_1": outside,
            "negative_values": negative,
        })
    if problems:
        raise ValueError("Invalid outcome value(s): " + "; ".join(problems))
    return outcome_checks


def save_spend_histogram(df: pd.DataFrame) -> None:
    width, height = 900, 480
    left, right, top, bottom = 76, 24, 64, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    spend = df["spend"].astype(float).to_numpy()
    # Keep the zero mass visible while using readable equal-width bins on [0, 500].
    edges = np.linspace(0, max(500.0, float(np.nanmax(spend))), 26)
    colors = {"No E-Mail": "#64748b", "Mens E-Mail": "#1d78a5", "Womens E-Mail": "#c45b48"}
    body = '<text x="76" y="30" class="title">Observed spend distribution by assignment group</text>'
    body += '<text x="76" y="49" class="small">Share of customers in each spend bin; descriptive, not a treatment-effect estimate</text>'
    max_share = 0.0
    histograms: dict[str, np.ndarray] = {}
    for group in GROUP_ORDER:
        vals = df.loc[df["segment"] == group, "spend"].astype(float).to_numpy()
        hist, _ = np.histogram(vals, bins=edges)
        shares = hist / len(vals)
        histograms[group] = shares
        max_share = max(max_share, float(shares.max()))
    y_max = max_share * 1.12
    for tick in range(5):
        value = y_max * tick / 4
        y = top + plot_h - (value / y_max) * plot_h
        body += f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" class="grid"/>'
        body += f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" class="small">{value:.0%}</text>'
    for gi, group in enumerate(GROUP_ORDER):
        shares = histograms[group]
        bar_w = plot_w / len(shares) / len(GROUP_ORDER) * 0.88
        offset = (gi - 1) * bar_w
        for i, share in enumerate(shares):
            x = left + i * plot_w / len(shares) + plot_w / len(shares) / 2 + offset - bar_w / 2
            bar_h = share / y_max * plot_h
            y = top + plot_h - bar_h
            body += f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" fill="{colors[group]}" opacity="0.82"/>'
    body += f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>'
    body += f'<text x="{left+plot_w/2}" y="{height-22}" text-anchor="middle" class="label">Spend per customer</text>'
    body += f'<text x="20" y="{top+plot_h/2}" transform="rotate(-90 20 {top+plot_h/2})" text-anchor="middle" class="label">Customer share</text>'
    for tick in range(6):
        val = edges[-1] * tick / 5
        x = left + plot_w * tick / 5
        body += f'<text x="{x:.1f}" y="{top+plot_h+20}" text-anchor="middle" class="small">{val:.0f}</text>'
    lx = left + plot_w - 275
    for gi, group in enumerate(GROUP_ORDER):
        x = lx + gi * 92
        body += f'<rect x="{x}" y="{height-51}" width="11" height="11" fill="{colors[group]}"/>'
        body += f'<text x="{x+15}" y="{height-41}" class="small">{html.escape(group)}</text>'
    write_svg(FIGURE_DIR / "spend_distribution.svg", width, height, body)


def save_group_outcomes(outcomes: pd.DataFrame) -> None:
    width, height = 900, 490
    left, right, top, bottom = 82, 28, 60, 78
    plot_w, plot_h = width - left - right, height - top - bottom
    colors = {"No E-Mail": "#64748b", "Mens E-Mail": "#1d78a5", "Womens E-Mail": "#c45b48"}
    metrics = [
        ("spend_mean", "Mean spend", "Spend units"),
        ("conversion_rate", "Conversion rate", "Percent"),
        ("visit_rate", "Visit rate", "Percent"),
    ]
    body = '<text x="82" y="30" class="title">Observed outcomes by assignment group</text>'
    body += '<text x="82" y="48" class="small">Descriptive group summaries; differences are not presented as causal estimates</text>'
    panel_w = plot_w / len(metrics)
    for pi, (col, title, unit) in enumerate(metrics):
        x0 = left + pi * panel_w + 18
        vals = outcomes.set_index("segment").loc[GROUP_ORDER, col].astype(float).to_numpy()
        ymax = max(vals) * 1.18 if max(vals) > 0 else 1
        if col.endswith("rate"):
            ymax = min(1.0, max(ymax, 0.01))
        body += f'<text x="{x0+panel_w/2-15}" y="{top-12}" text-anchor="middle" class="label" font-weight="700">{title}</text>'
        for t in range(4):
            value = ymax * t / 3
            y = top + plot_h - value / ymax * plot_h
            body += f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+panel_w-42}" y2="{y:.1f}" class="grid"/>'
            label = f"{value:.0%}" if unit == "Percent" else f"{value:.2f}"
            body += f'<text x="{x0-5}" y="{y+4:.1f}" text-anchor="end" class="small">{label}</text>'
        slot = (panel_w - 60) / 3
        bar_w = min(42, slot * 0.62)
        for gi, group in enumerate(GROUP_ORDER):
            bar_h = vals[gi] / ymax * plot_h
            x = x0 + 12 + gi * slot + (slot-bar_w)/2
            y = top + plot_h - bar_h
            body += f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{colors[group]}"/>'
            vlabel = f"{vals[gi]:.2f}" if unit != "Percent" else f"{vals[gi]:.1%}"
            body += f'<text x="{x+bar_w/2:.1f}" y="{max(top+10,y-6):.1f}" text-anchor="middle" class="small">{vlabel}</text>'
            short = ["None", "Men", "Women"][gi]
            body += f'<text x="{x+bar_w/2:.1f}" y="{top+plot_h+19}" text-anchor="middle" class="small">{short}</text>'
        body += f'<line x1="{x0}" y1="{top+plot_h}" x2="{x0+panel_w-42}" y2="{top+plot_h}" class="axis"/>'
    write_svg(FIGURE_DIR / "outcomes_by_group.svg", width, height, body)


def save_profile_chart(freq: pd.DataFrame) -> None:
    width, height = 900, 450
    body = '<text x="46" y="30" class="title">Customer profile: assignment-group composition</text>'
    body += '<text x="46" y="48" class="small">Percent within each group for selected pre-campaign categories</text>'
    colors = {"No E-Mail": "#64748b", "Mens E-Mail": "#1d78a5", "Womens E-Mail": "#c45b48"}
    variables = ["channel", "newbie", "zip_code"]
    panel_y = [78, 198, 318]
    for variable, y0 in zip(variables, panel_y):
        part = freq[freq["feature"] == variable].copy()
        categories = sorted(part["category"].astype(str).unique())
        body += f'<text x="48" y="{y0}" class="label" font-weight="700">{html.escape(variable)}</text>'
        xstart, row_h = 140, 29
        for ci, category in enumerate(categories):
            y = y0 + ci * row_h + 16
            label = category if len(category) <= 18 else category[:17] + "…"
            body += f'<text x="{xstart-12}" y="{y+4}" text-anchor="end" class="small">{html.escape(label)}</text>'
            for gi, group in enumerate(GROUP_ORDER):
                match = part[(part["category"].astype(str) == category) & (part["segment"] == group)]
                pct = float(match["share"].iloc[0]) if not match.empty else 0
                x = xstart + gi * 220
                body += f'<rect x="{x}" y="{y-7}" width="150" height="13" fill="#edf1f5" rx="3"/>'
                body += f'<rect x="{x}" y="{y-7}" width="{150*pct:.1f}" height="13" fill="{colors[group]}" rx="3"/>'
                body += f'<text x="{x+156}" y="{y+4}" class="small">{pct:.1%}</text>'
        # color labels on first panel
        if variable == variables[0]:
            for gi, group in enumerate(GROUP_ORDER):
                x = xstart + gi * 220
                body += f'<rect x="{x}" y="62" width="10" height="10" fill="{colors[group]}"/>'
                body += f'<text x="{x+14}" y="71" class="small">{html.escape(group)}</text>'
    write_svg(FIGURE_DIR / "customer_profile.svg", width, height, body)


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Expected source CSV at {DATA_PATH}")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    outcome_checks = validate_dataset(df)

    # Dataset structure and validity checks.
    schema = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "non_missing": [int(df[c].notna().sum()) for c in df.columns],
        "missing": [int(df[c].isna().sum()) for c in df.columns],
        "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    schema.to_csv(TABLE_DIR / "data_schema.csv", index=False)
    pd.DataFrame(outcome_checks).to_csv(TABLE_DIR / "outcome_validation.csv", index=False)

    # Overall numeric distribution summary.
    numeric_columns = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    df[numeric_columns].describe(percentiles=[.01, .25, .5, .75, .90, .95, .99]).T.to_csv(
        TABLE_DIR / "numeric_distributions.csv", float_format="%.6f"
    )

    # Assignment counts and descriptive outcome summaries by randomized arm.
    arm_counts = df["segment"].value_counts(dropna=False).rename_axis("segment").reset_index(name="n")
    arm_counts["share"] = arm_counts["n"] / len(df)
    arm_counts.to_csv(TABLE_DIR / "assignment_counts.csv", index=False, float_format="%.6f")
    outcome_rows = []
    for group in GROUP_ORDER:
        subset = df.loc[df["segment"] == group]
        outcome_rows.append({
            "segment": group,
            "n": len(subset),
            "spend_mean": subset["spend"].mean(),
            "spend_sd": subset["spend"].std(ddof=1),
            "spend_median": subset["spend"].median(),
            "spend_q90": subset["spend"].quantile(.90),
            "spend_positive_share": (subset["spend"] > 0).mean(),
            "conversion_rate": subset["conversion"].mean(),
            "visit_rate": subset["visit"].mean(),
        })
    outcome_summary = pd.DataFrame(outcome_rows)
    outcome_summary.to_csv(TABLE_DIR / "outcomes_by_group.csv", index=False, float_format="%.6f")

    # Customer profile frequency by arm for categorical/binary features.
    profile_rows = []
    for feature in ["history_segment", "zip_code", "channel", "mens", "womens", "newbie"]:
        temp = df.groupby(["segment", feature], dropna=False, observed=False).size().rename("n").reset_index()
        temp["share"] = temp["n"] / temp.groupby("segment")["n"].transform("sum")
        temp.insert(0, "feature", feature)
        temp = temp.rename(columns={feature: "category"})
        profile_rows.append(temp[["feature", "category", "segment", "n", "share"]])
    profile = pd.concat(profile_rows, ignore_index=True)
    profile.to_csv(TABLE_DIR / "customer_profile_by_group.csv", index=False, float_format="%.6f")

    # Randomization diagnostics: standardized mean differences (numeric/binary),
    # and maximum absolute level-specific standardized differences (categorical).
    balance_rows = []
    pairs = [("No E-Mail", "Mens E-Mail"), ("No E-Mail", "Womens E-Mail"),
             ("Mens E-Mail", "Womens E-Mail")]
    numeric_features = ["recency", "history", "mens", "womens", "newbie"]
    categorical_features = ["history_segment", "zip_code", "channel"]
    for control, treatment in pairs:
        a = df.loc[df["segment"] == control]
        b = df.loc[df["segment"] == treatment]
        for feature in numeric_features:
            x, y = a[feature].astype(float), b[feature].astype(float)
            pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
            smd = (y.mean() - x.mean()) / pooled if pooled else np.nan
            balance_rows.append({"control": control, "comparison": treatment, "feature": feature,
                                 "metric": "standardized_mean_difference", "level": "",
                                 "value": smd, "abs_value": abs(smd)})
        for feature in categorical_features:
            levels = sorted(set(a[feature].dropna()) | set(b[feature].dropna()), key=str)
            level_smds = []
            for level in levels:
                pa = (a[feature] == level).mean()
                pb = (b[feature] == level).mean()
                pooled = np.sqrt((pa * (1-pa) + pb * (1-pb)) / 2)
                level_smds.append((pb-pa)/pooled if pooled else 0.0)
            max_index = max(range(len(level_smds)), key=lambda i: abs(level_smds[i]))
            balance_rows.append({"control": control, "comparison": treatment, "feature": feature,
                                 "metric": "max_abs_level_standardized_difference",
                                 "level": levels[max_index], "value": level_smds[max_index],
                                 "abs_value": abs(level_smds[max_index])})
    balance = pd.DataFrame(balance_rows)
    if "level" not in balance.columns:
        balance["level"] = ""
    balance = balance[["control", "comparison", "feature", "metric", "level", "value", "abs_value"]]
    balance.to_csv(TABLE_DIR / "baseline_balance.csv", index=False, float_format="%.6f")

    save_spend_histogram(df)
    save_group_outcomes(outcome_summary)
    save_profile_chart(profile)

    print(f"Rows: {len(df):,}; columns: {len(df.columns)}")
    print("Required columns present and treatment/outcome values valid: True")
    print(f"Missing cells: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")
    print("Assignment counts:\n" + arm_counts.to_string(index=False))
    print("Outcome summaries by assignment (descriptive):\n" + outcome_summary.to_string(index=False))
    print("Largest absolute balance differences by comparison:\n" +
          balance.groupby("comparison")["abs_value"].max().to_string())
    print(f"Outputs written under {TABLE_DIR.relative_to(ROOT)} and {FIGURE_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
