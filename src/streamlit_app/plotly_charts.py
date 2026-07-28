"""Plotly chart builders for the Streamlit dashboard.

Deliberately not a reuse of src/stage6_reporting/charts.py's hand-rolled
SVG -- those are built for print/static consumption (no hover, no zoom,
fixed pixel size). This app is interactive by nature, so it uses a real
charting library instead, matching the "professional, not cramped"
brief -- Plotly is the standard choice for this class of dashboard and is
already a reviewed dependency (see LICENSES.md).
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_QUERY_COLORS = ("#2a78d6", "#e34948", "#1baf7a", "#eda100", "#4a3aa7")
_NEIGHBOR_COLOR = "#c8960c"


def novelty_histogram(novelty_values: list[float]) -> go.Figure | None:
    """None (not a chart) for fewer than 2 values -- a "distribution" of one
    point isn't meaningful, and Plotly's default auto-binning against a
    single value produces one bar spanning the entire plot width edge to
    edge, which reads as "something's broken", not "there's one value
    here". The caller (app.py) shows that single value as a plain metric
    instead.
    """
    if len(novelty_values) < 2:
        return None
    fig = px.histogram(x=novelty_values, nbins=30, labels={"x": "novelty_knn_distance"})
    fig.update_layout(
        height=340, margin=dict(l=10, r=10, t=30, b=10),
        showlegend=False, bargap=0.05,
        title="Applicability-domain novelty distribution",
    )
    return fig


def applicability_domain_scatter(
    reference_points: pd.DataFrame,  # columns: pc1, pc2
    query_points: list[tuple[str, float, float]],
    highlighted_points: list[tuple[str, float, float]] | None = None,
    explained_variance_ratio: float | None = None,
) -> go.Figure:
    """Same 3-layer design as stage6_reporting.charts.scatter_svg (reference
    cloud, highlighted nearest-neighbors, query points) -- reused here as a
    design, not as code, since Plotly's trace model is a different API.
    """
    fig = go.Figure()
    fig.add_trace(
        # Plain Scatter (SVG), not Scattergl -- ~1,100 reference points is
        # nowhere near WebGL-acceleration territory, and avoids a blank
        # render in browser contexts where WebGL is unavailable/disabled.
        go.Scatter(
            x=reference_points["pc1"], y=reference_points["pc2"], mode="markers",
            marker=dict(size=5, color="#9a988f", opacity=0.45),
            name="Thera-SAbDab reference", hoverinfo="skip",
        )
    )
    if highlighted_points:
        fig.add_trace(
            go.Scatter(
                x=[p[1] for p in highlighted_points], y=[p[2] for p in highlighted_points],
                mode="markers", marker=dict(size=10, color=_NEIGHBOR_COLOR, line=dict(width=1, color="white")),
                text=[p[0] for p in highlighted_points], name="Nearest neighbor",
                hovertemplate="%{text}<extra>nearest neighbor</extra>",
            )
        )
    for i, (antibody_id, x, y) in enumerate(query_points):
        fig.add_trace(
            go.Scatter(
                x=[x], y=[y], mode="markers+text", text=[antibody_id], textposition="top center",
                marker=dict(size=14, color=_QUERY_COLORS[i % len(_QUERY_COLORS)], line=dict(width=1.5, color="white")),
                name=antibody_id,
            )
        )
    variance_note = (
        f" (2D PCA captures {explained_variance_ratio * 100:.0f}% of the full embedding's variance)"
        if explained_variance_ratio is not None
        else ""
    )
    fig.update_layout(
        height=480, margin=dict(l=10, r=10, t=40, b=10),
        title=f"Applicability-domain 2D projection{variance_note}",
        xaxis_title="PC1", yaxis_title="PC2",
    )
    return fig


def clustering_scatter(points_df: pd.DataFrame) -> go.Figure:
    """points_df columns: antibody_id, novelty_pc1, novelty_pc2, cluster_id."""
    fig = px.scatter(
        points_df, x="novelty_pc1", y="novelty_pc2", color=points_df["cluster_id"].astype(str),
        text="antibody_id", labels={"color": "Cluster"},
    )
    fig.update_traces(textposition="top center", marker=dict(size=12, line=dict(width=1, color="white")))
    fig.update_layout(
        height=460, margin=dict(l=10, r=10, t=30, b=10),
        title="Batch clustering (own-embedding ward-linkage clusters)",
    )
    return fig


def descriptor_percentile_bar(descriptor_rows: list[dict]) -> go.Figure | None:
    """One horizontal bar per descriptor, at its cohort percentile -- rows
    without a percentile (cohort of 1, or the column not present in this
    run) are dropped rather than plotted as a misleading 0.

    Returns None (not an empty figure) when every row lacks a percentile --
    an empty chart with axes and no bars reads as broken, not as "no
    comparison available"; the caller should show an explanatory message
    instead (see app.py's render_antibody_detail).
    """
    rows = [r for r in descriptor_rows if r["percentile"] is not None]
    if not rows:
        return None
    fig = go.Figure(
        go.Bar(
            y=[r["label"] for r in rows],
            x=[r["percentile"] for r in rows],
            orientation="h",
            marker_color="#2a78d6",
            text=[f"{r['value']:.3g}" for r in rows],
            textposition="outside",
        )
    )
    fig.update_layout(
        height=max(280, 26 * len(rows)), margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(title="Cohort percentile", range=[0, 100]),
    )
    return fig
