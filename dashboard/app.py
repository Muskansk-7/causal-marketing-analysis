"""Interactive, read-only dashboard for the completed Hillstrom analyses.

Launch from the repository root with:
    streamlit run dashboard/app.py

The dashboard reads only generated CSV result tables. It never loads the raw
customer file or invokes any statistical analysis script.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.components import (
    OUTCOME_LABELS,
    campaign_effect_chart,
    cate_band_chart,
    format_effect,
    format_p,
    overview_outcomes_chart,
    subgroup_effect_chart,
)
from dashboard.data_loader import (
    TABLES_DIR,
    DashboardDataError,
    load_report,
    load_table,
)


st.set_page_config(
    page_title="Causal Marketing Analysis | Hillstrom",
    page_icon="✉️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
      :root { --ink:#17324d; --muted:#526579; --accent:#126a82; }
      .stApp { background: #f6f8fb; }
      [data-testid="stHeader"] { background: rgba(246,248,251,.88); }
      .block-container { padding-top: 1.6rem; padding-bottom: 2.4rem; max-width: 1440px; }
      h1, h2, h3 { color: var(--ink); letter-spacing: -.02em; }
      h2 { margin-top: 1.35rem; margin-bottom: .45rem; }
      h3 { margin-top: 1.1rem; margin-bottom: .4rem; }
      p, li { color: #263b50; line-height: 1.55; }
      [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
          color: #526579 !important; opacity: 1 !important; }
      .hero { padding: 1.35rem 1.55rem; border-radius: 18px;
              background: linear-gradient(120deg,#12344f 0%,#176b83 72%,#258ba0 100%);
              color: white; margin-bottom: 1.15rem; }
      .hero h1 { color: white; margin: .15rem 0 .35rem; font-size: 2rem; }
      .hero p { color: #e7f3f6; margin: 0; font-size: 1rem; }
      .eyebrow { text-transform: uppercase; font-size: .72rem; font-weight: 700;
                 letter-spacing: .13em; color: #b9e3e8; }
      .section-note { color: var(--muted); margin-top: -.45rem; margin-bottom: 1rem; }
      div[data-testid="stMetric"] { background: #ffffff !important; border: 1px solid #dbe4ec;
          padding: .95rem 1rem; border-radius: 14px; min-height: 126px;
          box-shadow: 0 2px 8px rgba(20,42,65,.05); }
      div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] * {
          color: #40566d !important; opacity: 1 !important; font-weight: 650 !important; }
      div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] * {
          color: #17324d !important; opacity: 1 !important; font-weight: 700 !important; }
      div[data-testid="stMetricDelta"], div[data-testid="stMetricDelta"] * {
          color: #40566d !important; opacity: 1 !important; }
      div[data-testid="stDataFrame"] { border: 1px solid #e5eaf0; border-radius: 10px; }
      [data-testid="stSidebar"] { background: #edf2f7 !important; }
      [data-testid="stSidebar"] p, [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
          color: #243b52 !important; opacity: 1 !important; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label {
          color: #243b52 !important; font-weight: 600 !important;
          border-radius: 8px; padding: .2rem .35rem; transition: background-color .15s ease; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label p {
          color: #243b52 !important; opacity: 1 !important; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
          color: #104e62 !important; background: #dceaf0 !important; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:hover p {
          color: #104e62 !important; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
          color: #123b50 !important; background: #d5e7ee !important; font-weight: 750 !important; }
      [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
          color: #123b50 !important; font-weight: 750 !important; }
      [data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"] { accent-color: #126a82; }
      .callout { padding: .9rem 1.05rem; border-left: 4px solid #167d9a;
          background: #eaf4f6; border-radius: 0 10px 10px 0; color: #29465e; }
      .caveat { padding: .9rem 1.05rem; border-left: 4px solid #c65d4b;
          background: #fff2ef; border-radius: 0 10px 10px 0; color: #5f3c36; }
      footer { visibility: hidden; }

      /* Sidebar readability override */
      [data-testid="stSidebar"] {
          background-color: #e8eef5 !important;
      }
      [data-testid="stSidebar"] h3,
      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] span,
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] [role="radiogroup"] *,
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
          color: #172b4d !important;
          opacity: 1 !important;
      }
      [data-testid="stSidebar"] [role="radiogroup"] label {
          background-color: #ffffff !important;
          border: 1px solid #c5d0df !important;
          border-radius: 6px !important;
          padding: 8px 10px !important;
          margin-bottom: 5px !important;
      }
      [data-testid="stSidebar"] [role="radiogroup"] label:hover {
          background-color: #dce8f5 !important;
      }
      [data-testid="stSidebar"] [role="radiogroup"] input {
          accent-color: #1d4ed8 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cached_table(filename: str, mtime_ns: int, size: int) -> pd.DataFrame:
    """Cache reads, invalidating when a generated result file changes."""
    del mtime_ns, size
    return load_table(filename)


def get_table(filename: str) -> pd.DataFrame:
    path = TABLES_DIR / filename
    try:
        stat = path.stat()
    except OSError:
        # Let the loader report the expected relative path and recovery hint.
        return load_table(filename)
    return cached_table(filename, stat.st_mtime_ns, stat.st_size)


def show_data_error(error: Exception) -> None:
    st.error(f"Dashboard data unavailable: {error}")
    st.caption("This app reads generated reports/tables outputs only; it does not rerun the analysis.")


def hero() -> None:
    st.markdown(
        '<div class="hero"><div class="eyebrow">Randomized email experiment · ITT analysis</div>'
        '<h1>Causal Marketing Analysis</h1>'
        '<p>What changed when customers were assigned to an email campaign, and for whom?</p></div>',
        unsafe_allow_html=True,
    )


def render_overview() -> None:
    st.header("Experiment overview")
    st.markdown('<p class="section-note">A three-arm randomized experiment with assignment-based estimates and all customers retained.</p>', unsafe_allow_html=True)
    try:
        assignments = get_table("assignment_counts.csv")
        outcomes = get_table("outcomes_by_group.csv")
        schema = get_table("data_schema.csv")
        validation = get_table("outcome_validation.csv")
    except DashboardDataError as exc:
        show_data_error(exc)
        return

    total_customers = int(pd.to_numeric(assignments["n"]).sum())
    missing_cells = int(pd.to_numeric(schema["missing"]).sum())
    arm_count = int(assignments["segment"].nunique())
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Randomized customers", f"{total_customers:,}")
    col1.caption("Customers represented in the randomized assignment table.")
    col2.metric("Assignment arms", str(arm_count))
    col2.caption("Men's Email, Women's Email, and No Email.")
    invalid_count = int(
        validation[["non_numeric", "non_finite", "values_outside_0_1", "negative_values"]]
        .apply(pd.to_numeric).sum().sum()
    )
    col3.metric("Missing data cells", f"{missing_cells:,}")
    col3.caption("Sum of the missing-cell counts across audited columns.")
    col4.metric("Outcome validation flags", f"{invalid_count:,}")
    col4.caption("Sum of nonnumeric, non-finite, out-of-range, and negative-value flags for the three outcomes.")

    st.markdown("#### Assignment and observed outcomes")
    left, right = st.columns([.8, 1.4], gap="large")
    with left:
        st.dataframe(
            assignments.rename(columns={"segment": "Assignment", "n": "Customers", "share": "Share"})
            .style.format({"Share": "{:.1%}"}),
            hide_index=True,
            width="stretch",
        )
        st.caption("Outcome summaries below are descriptive arm summaries, not causal estimates.")
    with right:
        st.plotly_chart(overview_outcomes_chart(outcomes), width="stretch", theme=None, config={"displaylogo": False})

    st.markdown(
        '<div class="callout"><b>Design:</b> campaign assignment is the treatment. '
        'The dataset does not record email opens, so the dashboard makes no claims about opening effects.</div>',
        unsafe_allow_html=True,
    )
    with st.expander("Data quality and audit notes"):
        st.markdown(
            "- The audit reports 64,000 rows, 12 columns, no missing values, and valid assignment/outcome fields.\n"
            "- All rows, including zero-spend customers and 6,562 exact repeated full rows, are retained. "
            "The file has no customer identifier to determine whether repeated full rows represent duplicate customers.\n"
            "- See `reports/data_audit.md` for the complete audit, balance measures, and distribution notes."
        )
        st.dataframe(validation, hide_index=True, width="stretch")


def _impact_display(frame: pd.DataFrame, outcome: str) -> pd.DataFrame:
    result = frame.copy()
    scale = 100.0 if outcome in {"conversion", "visit"} else 1.0
    result["Effect"] = result["estimate"].astype(float) * scale
    result["95% CI lower"] = result["ci95_lower"].astype(float) * scale
    result["95% CI upper"] = result["ci95_upper"].astype(float) * scale
    result["Holm-adjusted p"] = result["p_value_holm"].map(format_p)
    result["Effect unit"] = "percentage points" if scale == 100 else "spend units per assigned customer"
    columns = ["comparison", "n_treatment", "n_control", "mean_treatment", "mean_control",
               "Effect", "95% CI lower", "95% CI upper", "Holm-adjusted p"]
    if outcome == "spend":
        result["Bootstrap 95% CI"] = result.apply(
            lambda row: f"[{row['bootstrap_ci95_lower']:.3f}, {row['bootstrap_ci95_upper']:.3f}]"
            if pd.notna(row["bootstrap_ci95_lower"]) and pd.notna(row["bootstrap_ci95_upper"])
            else "Not available", axis=1,
        )
        result["Randomization Holm p"] = result["randomization_p_value_holm"].map(format_p)
        columns += ["Bootstrap 95% CI", "Randomization Holm p"]
    return result[columns].rename(columns={
        "comparison": "Comparison", "n_treatment": "Email n", "n_control": "No Email n",
        "mean_treatment": "Email mean / rate", "mean_control": "No Email mean / rate",
    })


def render_campaign_impact() -> None:
    st.header("Campaign impact")
    st.markdown('<p class="section-note">Intention-to-treat effects compare assigned email groups with No Email.</p>', unsafe_allow_html=True)
    try:
        estimates = get_table("itt_estimates.csv")
    except DashboardDataError as exc:
        show_data_error(exc)
        return

    outcome = st.selectbox("Outcome", ["spend", "conversion", "visit"], format_func=lambda x: f"{OUTCOME_LABELS[x]}{' · primary' if x == 'spend' else ' · secondary'}")
    frame = estimates[estimates["outcome"].eq(outcome)].copy()
    display = _impact_display(frame, outcome)
    st.plotly_chart(campaign_effect_chart(frame, outcome), width="stretch", theme=None, config={"displaylogo": False})
    st.dataframe(display, hide_index=True, width="stretch")

    if outcome == "spend":
        st.markdown(
            '<div class="callout"><b>Primary outcome:</b> effects are differences in mean spend per assigned customer. '
            'The plotted intervals are the reported Welch 95% confidence intervals; bootstrap intervals and '
            'pairwise randomization sensitivity p-values are shown in the table.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="callout"><b>Secondary outcome:</b> effects and confidence intervals are reported in '
            'percentage points. Holm-adjusted p-values cover the four Phase 3 campaign-by-secondary-outcome tests.</div>',
            unsafe_allow_html=True,
        )
    with st.expander("Inference notes"):
        st.markdown(
            "- Spend uses the Welch unequal-variance t interval and test; the bootstrap interval is a stratified percentile sensitivity analysis.\n"
            "- Spend randomization p-values are pairwise sharp-null sensitivity tests with assignment labels permuted within the two arms.\n"
            "- Conversion and visit use Newcombe-Wilson intervals and two-proportion score tests.\n"
            "- Full definitions and limitations: `reports/causal_estimation.md`."
        )


def _family_description(family: str) -> str:
    return {
        "primary_spend": "Primary spend · 28 tests · Holm · alpha = 0.05",
        "secondary_exploratory": "Secondary exploratory outcomes · 56 tests · BH · q = 0.10",
        "sensitivity_spend": "History-segment spend sensitivity · 14 tests · Holm · alpha = 0.05",
        "sensitivity_secondary": "History-segment secondary sensitivity · 28 tests · BH · q = 0.10",
    }[family]


def _test_display(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for column in ("estimate", "ci95_lower", "ci95_upper"):
        if column in output:
            output[column] = output.apply(
                lambda row: format_effect(row[column], row["outcome"]) if pd.notna(row[column]) else "—",
                axis=1,
            )
    output["p_value_raw"] = output["p_value_raw"].map(format_p)
    output["p_value_adjusted"] = output["p_value_adjusted"].map(format_p)
    keep = ["comparison", "outcome", "feature", "test_type", "contrast",
            "estimate", "ci95_lower", "ci95_upper", "p_value_raw", "p_value_adjusted"]
    return output[keep].rename(columns={
        "comparison": "Comparison", "outcome": "Outcome", "feature": "Feature",
        "test_type": "Test", "contrast": "Contrast", "estimate": "Effect difference",
        "ci95_lower": "95% CI lower", "ci95_upper": "95% CI upper",
        "p_value_raw": "Raw p", "p_value_adjusted": "Adjusted p / q",
    })


def _continuous_display(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for column in ("estimate", "ci95_lower", "ci95_upper"):
        output[column] = output.apply(
            lambda row: format_effect(row[column], row["outcome"]) if pd.notna(row[column]) else "—",
            axis=1,
        )
    output["p10_raw"] = output["p10_raw"].map(lambda value: f"{value:g}")
    output["p90_raw"] = output["p90_raw"].map(lambda value: f"{value:g}")
    return output[["comparison", "outcome", "feature", "p10_raw", "p90_raw", "estimate",
                   "ci95_lower", "ci95_upper", "note"]].rename(columns={
        "comparison": "Comparison", "outcome": "Outcome", "feature": "Continuous feature",
        "p10_raw": "p10 value", "p90_raw": "p90 value", "estimate": "Effect difference",
        "ci95_lower": "95% CI lower", "ci95_upper": "95% CI upper", "note": "Inference note",
    })


def _render_hte_test_panel(
    tests: pd.DataFrame, family: str, model_spec: str, outcome: str | None
) -> None:
    selected = tests[tests["adjustment_family"].eq(family)].copy()
    selected = selected[selected["model_spec"].eq(model_spec)]
    if outcome is not None:
        selected = selected[selected["outcome"].eq(outcome)]
    comparisons = sorted(selected["comparison"].dropna().unique().tolist())
    features = sorted(selected["feature"].dropna().unique().tolist())
    c1, c2 = st.columns(2)
    comparison = c1.selectbox("Campaign comparison", comparisons, key=f"{family}_comparison") if comparisons else None
    feature_options = ["All moderators", *features]
    feature = c2.selectbox("Moderator", feature_options, key=f"{family}_feature") if features else "All moderators"
    if comparison:
        selected = selected[selected["comparison"].eq(comparison)]
    if feature != "All moderators":
        selected = selected[selected["feature"].eq(feature)]
    threshold = .05 if family in {"primary_spend", "sensitivity_spend"} else .10
    if st.checkbox("Show only tests passing the declared adjusted threshold", key=f"{family}_sig_only"):
        selected = selected[selected["p_value_adjusted"] < threshold]
    st.caption(_family_description(family))
    if selected.empty:
        st.info("No rows match these filters. This does not imply a zero treatment effect.")
    else:
        st.dataframe(_test_display(selected), hide_index=True, width="stretch")


def render_segments() -> None:
    st.header("Customer segment analysis")
    st.markdown('<p class="section-note">All segment analyses use pre-treatment features and the original randomized assignment ITT framework.</p>', unsafe_allow_html=True)
    try:
        tests = get_table("hte_hypothesis_tests.csv")
        continuous = get_table("hte_continuous_effects.csv")
        bands = get_table("hte_bootstrap_bands.csv")
        status = get_table("hte_bootstrap_status.csv")
        subgroups = get_table("hte_subgroup_estimates.csv")
    except DashboardDataError as exc:
        show_data_error(exc)
        return

    spend_tests = tests[(tests.adjustment_family == "primary_spend") & (tests.p_value_adjusted < .05)]
    if spend_tests.empty:
        st.info("Primary HTE conclusion: no spend interaction or reference contrast passed the prespecified Holm-adjusted 0.05 threshold.")
    else:
        st.success(f"{len(spend_tests)} primary spend test rows passed the Holm-adjusted threshold. Review direct estimates and uncertainty below.")

    spend_tab, secondary_tab, sensitivity_tab = st.tabs([
        "Primary · spend", "Secondary · exploratory", "History-segment sensitivity",
    ])
    with spend_tab:
        st.markdown("#### Primary spend testing family")
        _render_hte_test_panel(tests, "primary_spend", "primary_log1p_history", "spend")
        spend_cont = continuous[continuous.outcome.eq("spend")]
        st.markdown("#### Continuous moderator effect differences")
        st.caption("p90–p10 contrasts are effect-size summaries with confidence intervals; they have no duplicate p-values.")
        st.dataframe(
            _continuous_display(spend_cont),
            hide_index=True,
            width="stretch",
        )
    with secondary_tab:
        st.markdown("#### Secondary outcome families")
        st.caption("Conversion and visit are exploratory secondary outcomes; BH-adjusted values use q = 0.10.")
        outcome = st.selectbox("Secondary outcome", ["conversion", "visit"], key="secondary_outcome")
        _render_hte_test_panel(tests, "secondary_exploratory", "primary_log1p_history", outcome)
        continuous_secondary = continuous[
            continuous.model_spec.eq("primary_log1p_history") & continuous.outcome.eq(outcome)
        ]
        st.markdown("#### Continuous moderator effect differences")
        st.caption("p90–p10 contrasts are effect-size summaries with confidence intervals and no duplicate p-values.")
        st.dataframe(_continuous_display(continuous_secondary), hide_index=True, width="stretch")
    with sensitivity_tab:
        st.markdown("#### Replace log1p(history) with history_segment")
        st.caption("Sensitivity results are separate families; only history_segment omnibus tests and category contrasts enter them.")
        outcome = st.selectbox("Sensitivity outcome", ["spend", "conversion", "visit"], key="sensitivity_outcome")
        family = "sensitivity_spend" if outcome == "spend" else "sensitivity_secondary"
        _render_hte_test_panel(tests, family, "sensitivity_history_segment", outcome)
        sensitivity_continuous = continuous[
            continuous.model_spec.eq("sensitivity_history_segment") & continuous.outcome.eq(outcome)
        ]
        st.markdown("#### Remaining continuous moderator")
        st.caption("Recency remains continuous in this sensitivity model; its p90–p10 effect difference has no duplicate p-value.")
        st.dataframe(_continuous_display(sensitivity_continuous), hide_index=True, width="stretch")

    with st.expander("Continuous-feature treatment-effect curves with simultaneous bands"):
        model_spec = st.selectbox(
            "Specification",
            ["primary_log1p_history", "sensitivity_history_segment"],
            format_func=lambda value: "Primary: log1p(history)" if value == "primary_log1p_history" else "Sensitivity: history_segment",
            key="curve_spec",
        )
        curve_data = bands[bands.model_spec.eq(model_spec)]
        available_features = sorted(curve_data.feature.unique().tolist())
        if not available_features:
            st.info("No continuous moderator curves are available for this specification.")
        else:
            c1, c2, c3 = st.columns(3)
            feature = c1.selectbox("Continuous feature", available_features, key="curve_feature")
            outcome = c2.selectbox("Curve outcome", ["spend", "conversion", "visit"], key="curve_outcome")
            comparison = c3.selectbox("Curve comparison", sorted(curve_data.comparison.unique()), key="curve_comparison")
            selection = curve_data[
                curve_data.feature.eq(feature) & curve_data.outcome.eq(outcome) & curve_data.comparison.eq(comparison)
            ].sort_values("grid_index")
            row_status = status[
                status.model_spec.eq(model_spec) & status.feature.eq(feature) &
                status.outcome.eq(outcome) & status.comparison.eq(comparison)
            ]
            if row_status.empty:
                st.warning("Bootstrap status is unavailable for this curve.")
            else:
                current = row_status.iloc[0]
                st.caption(
                    f"Bootstrap status: {current.status}; attempted {int(current.attempted_replicates):,}, "
                    f"successful {int(current.successful_replicates):,}, failed {int(current.failed_replicates):,}. "
                    f"{current.handling}"
                )
            if selection.empty or selection.simultaneous_95_lower.isna().any() or selection.simultaneous_95_upper.isna().any():
                st.warning("A simultaneous band is unavailable for this curve; see bootstrap status and failure table.")
            else:
                st.plotly_chart(cate_band_chart(selection, outcome, feature), width="stretch", theme=None, config={"displaylogo": False})
                st.caption("95% max-t band is simultaneous over the displayed supported grid, not across all features or curves.")

    with st.expander("Direct subgroup estimates"):
        c1, c2, c3, c4 = st.columns(4)
        model = c1.selectbox("Model", ["primary_log1p_history", "sensitivity_history_segment"], key="subgroup_model")
        outcome = c2.selectbox("Subgroup outcome", ["spend", "conversion", "visit"], key="subgroup_outcome")
        comparison = c3.selectbox("Subgroup comparison", sorted(subgroups.comparison.unique()), key="subgroup_comparison")
        available = sorted(subgroups[subgroups.model_spec.eq(model)].feature.unique().tolist())
        feature = c4.selectbox("Subgroup feature", available, key="subgroup_feature")
        subset = subgroups[
            subgroups.model_spec.eq(model) & subgroups.outcome.eq(outcome) &
            subgroups.comparison.eq(comparison) & subgroups.feature.eq(feature)
        ].copy()
        if subset.empty:
            st.info("No subgroup rows match these filters.")
        else:
            valid = subset.dropna(subset=["estimate", "ci95_lower", "ci95_upper"])
            if not valid.empty:
                st.plotly_chart(subgroup_effect_chart(valid, outcome), width="stretch", theme=None, config={"displaylogo": False})
            else:
                st.info("Subgroup effects are not estimable for these filter values.")
            st.dataframe(subset, hide_index=True, width="stretch")
            st.caption("Subgroup intervals are pointwise. Heterogeneity claims come from direct adjusted interaction/contrast tests above, not from comparing subgroup p-values.")


def render_findings() -> None:
    st.header("Findings and business interpretation")
    st.markdown('<p class="section-note">Evidence is shown with its outcome role, uncertainty, and declared multiplicity family.</p>', unsafe_allow_html=True)
    try:
        itt = get_table("itt_estimates.csv")
        hte = get_table("hte_hypothesis_tests.csv")
    except DashboardDataError as exc:
        show_data_error(exc)
        return

    spend = itt[itt.outcome.eq("spend")].copy()
    c1, c2 = st.columns(2)
    for container, (_, row) in zip((c1, c2), spend.iterrows()):
        container.metric(
            label=f"{row.comparison} · mean spend ITT",
            value=format_effect(row.estimate, "spend"),
            delta=f"95% CI [{row.ci95_lower:.3f}, {row.ci95_upper:.3f}]",
        )
        container.caption(f"Welch p: {format_p(row.p_value_raw)} · Holm-adjusted p: {format_p(row.p_value_holm)}")

    spend_hte = hte[(hte.adjustment_family == "primary_spend") & (hte.p_value_adjusted < .05)]
    if spend_hte.empty:
        st.success("No evidence of spend-effect heterogeneity passed the prespecified primary Holm-adjusted threshold.")
    secondary_hte = hte[(hte.adjustment_family == "secondary_exploratory") & (hte.p_value_adjusted < .10)]
    st.markdown("#### Secondary exploratory segment signals")
    st.caption("These are treatment-effect differences, not segment-specific treatment effects or profitability estimates.")
    if secondary_hte.empty:
        st.info("No secondary HTE test passed the declared BH q = 0.10 threshold.")
    else:
        st.dataframe(_test_display(secondary_hte), hide_index=True, width="stretch")
        st.caption("One-degree-of-freedom binary omnibus and reference-contrast rows are equivalent and are not independent evidence.")

    sensitivity_hte = hte[
        hte.adjustment_family.isin(["sensitivity_spend", "sensitivity_secondary"]) &
        hte.p_value_adjusted.lt(hte.adjustment_family.map({"sensitivity_spend": .05, "sensitivity_secondary": .10}))
    ]
    st.markdown("#### History-segment sensitivity")
    if sensitivity_hte.empty:
        st.write("No history-segment sensitivity test passed its separate adjusted threshold.")
    else:
        st.dataframe(_test_display(sensitivity_hte), hide_index=True, width="stretch")

    st.markdown("#### Interpretation guardrails")
    st.markdown(
        '<div class="caveat"><b>Incremental spend is not profit.</b> '
        'Campaign costs and contribution margins are unavailable, so these estimates do not establish net return or an optimal budget.</div>',
        unsafe_allow_html=True,
    )
    with st.expander("Limits and assumptions"):
        st.markdown(
            "- Assignment effects are ITT effects; email opens are not recorded.\n"
            "- Spending is sparse and right-skewed. Segment estimates carry more uncertainty than overall effects.\n"
            "- The data contain 6,562 repeated identical full rows but no customer identifier, so row independence cannot be verified.\n"
            "- Results describe this experiment and its measurement window; generalization to other audiences or campaigns requires care.\n"
            "- Full technical details: `reports/causal_estimation.md` and `reports/heterogeneous_effects.md`."
        )



def main() -> None:
    hero()
    with st.sidebar:
        st.markdown("### Navigate")
        section = st.radio(
            "Dashboard section",
            ["Experiment overview", "Campaign impact", "Customer segments", "Findings & interpretation"],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Data source: generated Phase 2–4 CSV outputs. The raw customer file is not loaded by this app.")
        st.caption("Analysis outputs: README and reports/ for methods and inference details.")

    if section == "Experiment overview":
        render_overview()
    elif section == "Campaign impact":
        render_campaign_impact()
    elif section == "Customer segments":
        render_segments()
    else:
        render_findings()

    st.divider()
    st.caption("Hillstrom email experiment · ITT by randomized assignment · Spend effects are not profit estimates")


if __name__ == "__main__":
    main()
