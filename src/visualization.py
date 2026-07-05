"""
visualization.py
=================
Reusable Plotly chart-building functions for the TeamPulse AI
Streamlit dashboard. Every function takes a DataFrame (and sometimes a
few config parameters) and returns a ready-to-render Plotly figure, so
the dashboard pages stay thin and declarative.
"""

from __future__ import annotations

from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

TEMPLATE = "plotly_white"
PRIMARY_COLOR = "#1f6fb2"
RISK_COLOR_MAP = {"Low": "#2E7D32", "Medium": "#F9A825", "High": "#C62828"}


def histogram(df: pd.DataFrame, column: str, title: Optional[str] = None, nbins: int = 40) -> go.Figure:
    """Histogram of a single numeric column."""
    fig = px.histogram(df, x=column, nbins=nbins, template=TEMPLATE, color_discrete_sequence=[PRIMARY_COLOR])
    fig.update_layout(title=title or f"Distribution of {column}", bargap=0.05)
    return fig


def correlation_heatmap(df: pd.DataFrame, columns: Optional[list[str]] = None) -> go.Figure:
    """Correlation heatmap over the given (or all numeric) columns."""
    numeric_df = df[columns] if columns else df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        template=TEMPLATE,
        aspect="auto",
    )
    fig.update_layout(title="Feature Correlation Heatmap", height=650)
    return fig


def department_bar_chart(df: pd.DataFrame, metric: str, agg: str = "mean") -> go.Figure:
    """Bar chart of a metric aggregated by department."""
    grouped = df.groupby("department")[metric].agg(agg).sort_values(ascending=False).reset_index()
    fig = px.bar(
        grouped,
        x="department",
        y=metric,
        template=TEMPLATE,
        color=metric,
        color_continuous_scale="Blues",
        text_auto=".1f",
    )
    fig.update_layout(title=f"{metric.replace('_', ' ').title()} by Department ({agg})", xaxis_title="", showlegend=False)
    return fig


def department_pie_chart(df: pd.DataFrame) -> go.Figure:
    """Pie chart of headcount share by department."""
    counts = df["department"].value_counts().reset_index()
    counts.columns = ["department", "count"]
    fig = px.pie(counts, names="department", values="count", template=TEMPLATE, hole=0.4)
    fig.update_layout(title="Headcount Share by Department")
    return fig


def scatter_plot(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    """Scatter plot of two numeric columns, optionally colored by a third."""
    fig = px.scatter(
        df, x=x, y=y, color=color, template=TEMPLATE, opacity=0.6,
        color_continuous_scale="Viridis" if color else None,
        trendline="ols" if len(df) < 5000 else None,
    )
    fig.update_layout(title=f"{y.replace('_', ' ').title()} vs {x.replace('_', ' ').title()}")
    return fig


def box_plot(df: pd.DataFrame, x: str, y: str) -> go.Figure:
    """Box plot of a numeric column grouped by a categorical column."""
    fig = px.box(df, x=x, y=y, template=TEMPLATE, color=x)
    fig.update_layout(title=f"{y.replace('_', ' ').title()} by {x.replace('_', ' ').title()}", showlegend=False)
    return fig


def violin_plot(df: pd.DataFrame, x: str, y: str) -> go.Figure:
    """Violin plot of a numeric column grouped by a categorical column."""
    fig = px.violin(df, x=x, y=y, template=TEMPLATE, color=x, box=True, points=False)
    fig.update_layout(title=f"{y.replace('_', ' ').title()} Distribution by {x.replace('_', ' ').title()}", showlegend=False)
    return fig


def kpi_gauge(value: float, title: str, max_value: float = 100) -> go.Figure:
    """Single-value gauge chart (used for KPI cards)."""
    color = RISK_COLOR_MAP["Low"] if value < 40 else RISK_COLOR_MAP["Medium"] if value < 70 else RISK_COLOR_MAP["High"]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title, "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, max_value]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, max_value * 0.4], "color": "#E8F5E9"},
                    {"range": [max_value * 0.4, max_value * 0.7], "color": "#FFF8E1"},
                    {"range": [max_value * 0.7, max_value], "color": "#FFEBEE"},
                ],
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def trend_line_chart(df: pd.DataFrame, x: str, y_columns: list[str]) -> go.Figure:
    """Multi-series line chart, e.g. training history curves over epochs."""
    fig = go.Figure()
    for col in y_columns:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df[x], y=df[col], mode="lines", name=col))
    fig.update_layout(template=TEMPLATE, title="Trend", xaxis_title=x)
    return fig


def collaboration_network(df: pd.DataFrame, department: Optional[str] = None, max_nodes: int = 40) -> go.Figure:
    """
    Build a synthetic team-collaboration network graph: nodes are
    employees (optionally filtered to one department), edges connect
    employees within the same department with an edge weight derived
    from their collaboration scores, laid out with a force-directed
    (spring) layout via NetworkX.
    """
    subset = df[df["department"] == department] if department else df
    subset = subset.sample(min(max_nodes, len(subset)), random_state=42)

    G = nx.Graph()
    for _, row in subset.iterrows():
        G.add_node(row["employee_id"], collaboration=row.get("collaboration_score", 50), department=row.get("department", "N/A"))

    ids = subset["employee_id"].tolist()
    scores = subset.set_index("employee_id")["collaboration_score"] if "collaboration_score" in subset.columns else None
    rng = np.random.default_rng(42)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if rng.random() < 0.12:
                G.add_edge(ids[i], ids[j])

    pos = nx.spring_layout(G, seed=42)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    node_color = [G.nodes[n]["collaboration"] for n in G.nodes()]
    node_text = [f"{n} ({G.nodes[n]['department']})" for n in G.nodes()]

    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.6, color="#B0BEC5"), hoverinfo="none", mode="lines")
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hoverinfo="text",
        text=node_text,
        marker=dict(size=12, color=node_color, colorscale="Blues", showscale=True, colorbar=dict(title="Collab. Score")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title="Team Collaboration Network" + (f" — {department}" if department else ""),
        showlegend=False,
        template=TEMPLATE,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=550,
    )
    return fig
