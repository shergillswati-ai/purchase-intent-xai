"""Plotly charts for the dashboard. Each function takes plain data and returns a Figure."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BLUE = "#4c6ef5"
GREEN = "#2f9e44"
RED = "#e8590c"
GREY = "#868e96"


def _style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(t=50, l=40, r=20, b=40), title_x=0.0
    )
    return fig


def funnel_chart(stages: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Funnel(
            y=stages["stage"],
            x=stages["sessions"],
            texttemplate="%{value:,}<br>%{percentInitial:.1%} of all",
            marker={"color": [BLUE, "#748ffc", GREEN]},
        )
    )
    fig.update_layout(title="From visit to purchase")
    return _style(fig)


def depth_chart(bands: pd.DataFrame) -> go.Figure:
    fig = px.bar(
        bands,
        x="product pages",
        y="conversion_rate",
        text=bands["conversion_rate"].map("{:.0%}".format),
        title="Conversion rate by number of product pages viewed",
    )
    fig.update_traces(marker_color=BLUE, textposition="outside")
    fig.update_yaxes(tickformat=".0%", title="Conversion rate")
    return _style(fig)


def cohort_chart(table: pd.DataFrame, by: str, label: str) -> go.Figure:
    fig = px.bar(
        table,
        x=by,
        y="conversion_rate",
        hover_data={"sessions": True, "buyers": True},
        text=table["conversion_rate"].map("{:.0%}".format),
        title=f"Conversion rate by {label.lower()}",
    )
    fig.update_traces(marker_color=BLUE, textposition="outside")
    fig.update_yaxes(tickformat=".0%", title="Conversion rate")
    fig.update_xaxes(type="category", title=label)
    return _style(fig)


def monthly_chart(table: pd.DataFrame) -> go.Figure:
    """Sessions per month (bars) and conversion rate (line)."""
    fig = go.Figure()
    fig.add_bar(x=table["Month"], y=table["sessions"], name="Sessions", marker_color="#bac8ff")
    fig.add_scatter(
        x=table["Month"],
        y=table["conversion_rate"],
        name="Conversion rate",
        yaxis="y2",
        mode="lines+markers",
        line={"color": RED},
    )
    fig.update_layout(
        title="Sessions and conversion rate by month",
        yaxis={"title": "Sessions"},
        yaxis2={
            "title": "Conversion rate",
            "overlaying": "y",
            "side": "right",
            "tickformat": ".0%",
        },
        legend={"orientation": "h", "y": -0.2},
    )
    return _style(fig)


def comparison_chart(table: pd.DataFrame) -> go.Figure:
    long = table.melt(
        id_vars="Model",
        value_vars=["With PageValues", "Without PageValues"],
        var_name="Variant",
        value_name="PR-AUC",
    )
    fig = px.bar(
        long,
        x="Model",
        y="PR-AUC",
        color="Variant",
        barmode="group",
        text=long["PR-AUC"].map("{:.3f}".format),
        color_discrete_map={"With PageValues": GREY, "Without PageValues": BLUE},
        title="Cross-validated PR-AUC (higher is better)",
    )
    fig.update_traces(textposition="outside")
    return _style(fig, 420)


def importance_chart(importance: pd.DataFrame, top: int = 12) -> go.Figure:
    shown = importance.head(top).iloc[::-1]
    fig = px.bar(
        shown,
        x="share",
        y="feature",
        orientation="h",
        text=shown["share"].map("{:.1%}".format),
        title="Share of total SHAP importance",
    )
    fig.update_traces(marker_color=BLUE, textposition="outside")
    fig.update_xaxes(tickformat=".0%", title="Share of importance")
    fig.update_yaxes(title="")
    return _style(fig, 460)


def confusion_chart(matrix: list[list[int]]) -> go.Figure:
    labels = ["No purchase", "Purchase"]
    fig = px.imshow(
        matrix,
        x=[f"Predicted: {c}" for c in labels],
        y=[f"Actual: {c}" for c in labels],
        text_auto=True,
        color_continuous_scale="Blues",
        title="Test rows at the business threshold",
    )
    fig.update_coloraxes(showscale=False)
    return _style(fig, 360)


def profit_chart(table: pd.DataFrame, threshold: float) -> go.Figure:
    fig = px.line(
        table,
        x="threshold",
        y="profit_per_1000",
        title="Profit per 1,000 sessions at every threshold",
        labels={"threshold": "Threshold", "profit_per_1000": "Profit per 1,000 sessions"},
    )
    fig.update_traces(line_color=BLUE)
    fig.add_vline(
        x=threshold, line_dash="dash", line_color=RED, annotation_text=f"chosen {threshold:.2f}"
    )
    return _style(fig)


def reasons_chart(reasons: pd.DataFrame, unit: str) -> go.Figure:
    shown = reasons.iloc[::-1]
    colors = [GREEN if v > 0 else RED for v in shown["Push on score"]]
    fig = go.Figure(
        go.Bar(
            x=shown["Push on score"],
            y=shown["Feature"] + " = " + shown["Value"],
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_layout(title="What pushed this score (green = towards buying)")
    fig.update_xaxes(title=f"Push on the score ({unit})")
    return _style(fig, 340)


def gauge_chart(probability: float, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Purchase probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": GREEN if probability >= threshold else GREY},
                "threshold": {
                    "line": {"color": RED, "width": 4},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    _style(fig, 280)
    fig.update_layout(margin={"t": 60, "l": 40, "r": 60, "b": 20})  # room for the "100" label
    return fig
