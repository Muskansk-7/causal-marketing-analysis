"""Small reusable display helpers and Plotly figures for the dashboard."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


CAMPAIGN_COLORS = {
    "Mens Email vs No Email": "#167D9A",
    "Womens Email vs No Email": "#C65D4B",
}
GROUP_COLORS = {
    "No E-Mail": "#64748B",
    "Mens E-Mail": "#167D9A",
    "Womens E-Mail": "#C65D4B",
}
OUTCOME_LABELS = {"spend": "Mean spend per customer", "conversion": "Conversion", "visit": "Visit"}
def apply_chart_theme(fig: go.Figure) -> go.Figure:
    """Apply consistent high-contrast light styling to dashboard charts."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(
            family="Inter, Segoe UI, sans-serif",
            size=13,
            color="#243244",
        ),
    )

    fig.update_xaxes(
        color="#334155",
        tickfont=dict(color="#334155", size=11),
        title_font=dict(color="#243244", size=12),
        gridcolor="#e5eaf0",
        zerolinecolor="#cbd5e1",
    )

    fig.update_yaxes(
        color="#334155",
        tickfont=dict(color="#334155", size=11),
        title_font=dict(color="#243244", size=12),
        gridcolor="#e5eaf0",
        zerolinecolor="#cbd5e1",
    )

    fig.update_annotations(font=dict(color="#243244", size=12))

    return fig

def format_p(value: object) -> str:
    """Format an existing p-value without rounding a small value to zero."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Not available"
    if not math.isfinite(number):
        return "Not available"
    if number < 0.0001:
        return "<0.0001"
    return f"{number:.4f}"


def format_effect(value: object, outcome: str, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Not available"
    if not math.isfinite(number):
        return "Not available"
    if outcome in {"conversion", "visit"}:
        return f"{number * 100:+.{digits}f} pp"
    return f"{number:+.{digits}f} spend units"


def overview_outcomes_chart(outcomes: pd.DataFrame) -> go.Figure:
    """Plot the descriptive arm summaries from outcomes_by_group.csv."""
    groups = outcomes["segment"].tolist()
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Mean spend", "Conversion rate", "Visit rate"),
        horizontal_spacing=0.1,
    )
    specifications = [
        ("spend_mean", 1, 1.0, "Spend units"),
        ("conversion_rate", 2, 100.0, "Percent"),
        ("visit_rate", 3, 100.0, "Percent"),
    ]
    for column, panel, multiplier, axis_title in specifications:
        values = outcomes[column].astype(float) * multiplier
        fig.add_trace(
            go.Bar(
                x=groups,
                y=values,
                marker_color=[GROUP_COLORS.get(group, "#526174") for group in groups],
                name=OUTCOME_LABELS.get(column.removesuffix("_rate"), column),
                showlegend=False,
                hovertemplate="%{x}<br>%{y:.3f}<extra></extra>",
            ),
            row=1,
            col=panel,
        )
        fig.update_yaxes(title_text=axis_title, row=1, col=panel, rangemode="tozero")
    fig.update_layout(
        height=360,
        margin=dict(l=20, r=15, t=65, b=70),
        bargap=0.38,
        template="plotly_white",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#243244"),
    )
    fig.update_xaxes(tickangle=-18)
    return apply_chart_theme(fig)


def campaign_effect_chart(results: pd.DataFrame, outcome: str) -> go.Figure:
    """Forest plot of Phase 3 ITT estimates with their existing 95% intervals."""
    frame = results[results["outcome"].eq(outcome)].copy()
    frame = frame.sort_values("comparison", ascending=False)
    scale = 100.0 if outcome in {"conversion", "visit"} else 1.0
    estimates = frame["estimate"].astype(float).to_numpy() * scale
    lower = frame["ci95_lower"].astype(float).to_numpy() * scale
    upper = frame["ci95_upper"].astype(float).to_numpy() * scale
    labels = frame["comparison"].tolist()
    custom = frame[["p_value_holm", "bootstrap_ci95_lower", "bootstrap_ci95_upper",
                    "randomization_p_value_holm"]].to_numpy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=estimates,
        y=labels,
        mode="markers",
        marker=dict(size=13, color=[CAMPAIGN_COLORS.get(label, "#526174") for label in labels]),
        error_x=dict(
            type="data", symmetric=False, array=upper - estimates,
            arrayminus=estimates - lower, thickness=2, width=5,
        ),
        customdata=custom,
        name="Estimate and 95% CI",
        hovertemplate=(
            "%{y}<br>Effect: %{x:.4f}<br>Holm-adjusted p: %{customdata[0]:.4g}"
            "<br>Spend bootstrap CI: [%{customdata[1]:.4f}, %{customdata[2]:.4f}]"
            "<br>Spend randomization Holm p: %{customdata[3]:.4g}<extra></extra>"
        ),
    ))
    fig.add_vline(x=0, line_color="#526174", line_dash="dash", line_width=1.3)
    fig.update_layout(
        height=310,
        margin=dict(l=20, r=20, t=30, b=45),
        template="plotly_white",
        xaxis_title=("Effect difference (percentage points)" if scale == 100 else "Effect (spend units per customer)"),
        yaxis_title="",
        showlegend=False,
        font=dict(family="Inter, Segoe UI, sans-serif", color="#243244"),
    )
    return apply_chart_theme(fig)


def cate_band_chart(bands: pd.DataFrame, outcome: str, feature: str) -> go.Figure:
    """Plot one stored CATE curve with its stored simultaneous max-t band."""
    frame = bands.sort_values("grid_index")
    x = frame["feature_value_raw"].astype(float)
    estimate = frame["cate_estimate"].astype(float)
    lower = frame["simultaneous_95_lower"].astype(float)
    upper = frame["simultaneous_95_upper"].astype(float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=upper, mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=lower, mode="lines", line=dict(width=0), fill="tonexty",
        fillcolor="rgba(22, 125, 154, 0.17)", name="95% simultaneous band",
        hovertemplate="Feature=%{x:.3f}<br>Lower bound=%{y:.4f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=estimate, mode="lines+markers", line=dict(color="#167D9A", width=2.5),
        marker=dict(size=5), name="Estimated treatment effect",
        hovertemplate="Feature=%{x:.3f}<br>Effect=%{y:.4f}<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="#526174", line_dash="dash", line_width=1.2)
    fig.update_layout(
        height=410,
        margin=dict(l=20, r=20, t=25, b=45),
        template="plotly_white",
        xaxis_title=("Recency" if feature == "recency" else "Historical spend"),
        yaxis_title=("Effect difference (percentage points)" if outcome in {"conversion", "visit"} else "Effect (spend units)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#243244"),
    )
    return apply_chart_theme(fig)


def subgroup_effect_chart(frame: pd.DataFrame, outcome: str) -> go.Figure:
    """Plot direct randomized subgroup effects and their stored intervals."""
    data = frame.sort_values("level").copy()
    scale = 100.0 if outcome in {"conversion", "visit"} else 1.0
    estimate = data["estimate"].astype(float).to_numpy() * scale
    lower = data["ci95_lower"].astype(float).to_numpy() * scale
    upper = data["ci95_upper"].astype(float).to_numpy() * scale
    labels = data["level"].astype(str).to_numpy()
    hover = data[["n_treatment", "n_control", "events_treatment", "events_control"]].to_numpy()
    fig = go.Figure(go.Scatter(
        x=estimate, y=labels, mode="markers",
        marker=dict(size=10, color="#167D9A"),
        error_x=dict(type="data", symmetric=False, array=upper-estimate,
                     arrayminus=estimate-lower, thickness=1.5, width=4),
        customdata=hover,
        hovertemplate=(
            "%{y}<br>Effect: %{x:.4f}<br>Treatment n=%{customdata[0]}"
            "<br>Control n=%{customdata[1]}<br>Treatment events=%{customdata[2]}"
            "<br>Control events=%{customdata[3]}<extra></extra>"
        ),
    ))
    fig.add_vline(x=0, line_color="#526174", line_dash="dash", line_width=1.2)
    fig.update_layout(
        height=max(320, 48 * len(data)),
        margin=dict(l=25, r=20, t=20, b=45),
        template="plotly_white",
        xaxis_title=("Effect difference (percentage points)" if scale == 100 else "Effect (spend units per customer)"),
        yaxis_title="Customer subgroup",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#243244"),
    )
    return apply_chart_theme(fig)
