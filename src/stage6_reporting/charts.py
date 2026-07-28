"""Dependency-free inline-SVG charts for the Stage 6 dashboard.

No plotting library (matplotlib/plotly) is in environment.yml, and adding
one just for a handful of static charts in an HTML report isn't worth the
extra dependency — plain SVG, generated directly, renders identically
everywhere the report is opened with no JS runtime required (only the
py3Dmol structure viewer needs JS, see structure_viewer.py).

Color choices follow the project's data-viz convention: a blue/red
diverging pair with a neutral gray midpoint for signed quantities
(correlation), a single blue hue for unsigned magnitude (histograms/bars).
"""

from __future__ import annotations

import html
import math

# -- palette (see the data-viz skill's reference palette) -------------------
DIVERGING_NEG = (42, 120, 214)  # blue  #2a78d6
DIVERGING_POS = (227, 73, 72)  # red   #e34948
NEUTRAL_MID = (240, 239, 236)  # gray  #f0efec
SEQUENTIAL_HUE = "#2a78d6"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
CHART_SURFACE = "#fcfcfb"
STATUS_GOOD = "#0ca30c"
STATUS_WARNING = "#fab219"
STATUS_SERIOUS = "#ec835a"
STATUS_CRITICAL = "#d03b3b"


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _diverging_color(value: float) -> str:
    """value in [-1, 1] -> hex color, blue (neg) <-> gray (0) <-> red (pos)."""
    value = max(-1.0, min(1.0, value))
    if value < 0:
        t = -value
        rgb = tuple(_lerp(NEUTRAL_MID[i], DIVERGING_NEG[i], t) for i in range(3))
    else:
        t = value
        rgb = tuple(_lerp(NEUTRAL_MID[i], DIVERGING_POS[i], t) for i in range(3))
    return "#" + "".join(f"{int(round(c)):02x}" for c in rgb)


def correlation_heatmap_svg(
    descriptors: list[str],
    assays: list[str],
    rho_lookup: dict[tuple[str, str], float],
    cell_size: int = 26,
    label_col_width: int = 190,
    label_row_height: int = 110,
) -> str:
    """Descriptor (rows) x assay (columns) Spearman-rho heatmap.

    ``rho_lookup`` maps (descriptor, assay) -> rho (NaN/missing allowed —
    rendered as an empty cell rather than a fabricated color, since a
    missing correlation is a real, honestly-reported outcome per
    docs/BUILD_PLAN.md §9.2, not something to paper over).
    """
    width = label_col_width + cell_size * len(assays) + 20
    height = label_row_height + cell_size * len(descriptors) + 40

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="Descriptor vs assay Spearman correlation heatmap" '
        f'style="background:{CHART_SURFACE};font-family:system-ui,-apple-system,\'Segoe UI\',sans-serif">'
    ]

    # Column labels (assay names), rotated for space.
    for j, assay in enumerate(assays):
        x = label_col_width + j * cell_size + cell_size / 2
        y = label_row_height - 8
        parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="10" fill="{INK_SECONDARY}" '
            f'text-anchor="start" transform="rotate(-55 {x:.1f} {y:.1f})">{html.escape(assay)}</text>'
        )

    # Rows
    for i, descriptor in enumerate(descriptors):
        y = label_row_height + i * cell_size
        parts.append(
            f'<text x="{label_col_width - 8}" y="{y + cell_size / 2 + 4:.1f}" font-size="11" '
            f'fill="{INK_PRIMARY}" text-anchor="end">{html.escape(descriptor)}</text>'
        )
        for j, assay in enumerate(assays):
            x = label_col_width + j * cell_size
            rho = rho_lookup.get((descriptor, assay))
            if rho is None or (isinstance(rho, float) and math.isnan(rho)):
                fill = "none"
                stroke = GRIDLINE
                title = f"{descriptor} vs {assay}: no defined correlation (n too small or constant input)"
            else:
                fill = _diverging_color(rho)
                stroke = "rgba(11,11,11,0.10)"
                title = f"{descriptor} vs {assay}: rho = {rho:.2f}"
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_size - 2}" height="{cell_size - 2}" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1" rx="2">'
                f"<title>{html.escape(title)}</title></rect>"
            )

    # Legend (diverging gradient bar)
    legend_y = height - 26
    legend_x = label_col_width
    legend_w = 160
    grad_id = "corrGradient"
    parts.append(
        f'<defs><linearGradient id="{grad_id}" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="{_diverging_color(-1)}"/>'
        f'<stop offset="50%" stop-color="{_diverging_color(0)}"/>'
        f'<stop offset="100%" stop-color="{_diverging_color(1)}"/>'
        f"</linearGradient></defs>"
    )
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="{legend_w}" height="10" fill="url(#{grad_id})" rx="2"/>'
    )
    for frac, label in ((0.0, "-1"), (0.5, "0"), (1.0, "+1")):
        lx = legend_x + legend_w * frac
        parts.append(
            f'<text x="{lx:.1f}" y="{legend_y + 24}" font-size="10" fill="{INK_MUTED}" '
            f'text-anchor="middle">{label}</text>'
        )
    parts.append(
        f'<text x="{legend_x}" y="{legend_y - 6}" font-size="10" fill="{INK_MUTED}">Spearman rho</text>'
    )

    parts.append("</svg>")
    return "".join(parts)


def histogram_svg(
    values: list[float],
    n_bins: int = 20,
    width: int = 480,
    height: int = 200,
    color: str = SEQUENTIAL_HUE,
    x_label: str = "",
) -> str:
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not values:
        return f'<svg width="{width}" height="{height}"><text x="10" y="20">No data</text></svg>'

    lo, hi = min(values), max(values)
    if lo == hi:
        hi = lo + 1e-9
    bin_width = (hi - lo) / n_bins
    counts = [0] * n_bins
    for v in values:
        idx = min(int((v - lo) / bin_width), n_bins - 1)
        counts[idx] += 1
    max_count = max(counts) or 1

    margin_left, margin_bottom, margin_top = 36, 28, 10
    plot_w = width - margin_left - 10
    plot_h = height - margin_bottom - margin_top
    bar_w = plot_w / n_bins

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{html.escape(x_label)} distribution histogram" '
        f'style="background:{CHART_SURFACE};font-family:system-ui,-apple-system,\'Segoe UI\',sans-serif">'
    ]
    # gridlines + y-axis labels (0, max)
    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" '
        f'stroke="{GRIDLINE}"/>'
    )
    parts.append(
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{width - 10}" y2="{margin_top + plot_h}" '
        f'stroke="{INK_MUTED}"/>'
    )
    parts.append(
        f'<text x="{margin_left - 6}" y="{margin_top + 4}" font-size="9" fill="{INK_MUTED}" '
        f'text-anchor="end">{max_count}</text>'
    )
    parts.append(
        f'<text x="{margin_left - 6}" y="{margin_top + plot_h}" font-size="9" fill="{INK_MUTED}" '
        f'text-anchor="end">0</text>'
    )

    for i, count in enumerate(counts):
        bar_h = plot_h * (count / max_count)
        x = margin_left + i * bar_w
        y = margin_top + plot_h - bar_h
        bin_lo = lo + i * bin_width
        bin_hi = bin_lo + bin_width
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(bar_w - 1, 0.5):.2f}" height="{bar_h:.2f}" '
            f'fill="{color}" rx="1"><title>{bin_lo:.3f}-{bin_hi:.3f}: {count} antibodies</title></rect>'
        )

    for frac, val in ((0.0, lo), (1.0, hi)):
        x = margin_left + plot_w * frac
        parts.append(
            f'<text x="{x:.1f}" y="{height - 8}" font-size="9" fill="{INK_MUTED}" '
            f'text-anchor="{"start" if frac == 0 else "end"}">{val:.2f}</text>'
        )
    if x_label:
        parts.append(
            f'<text x="{margin_left + plot_w / 2:.1f}" y="{height - 8}" font-size="9" '
            f'fill="{INK_SECONDARY}" text-anchor="middle">{html.escape(x_label)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def sequence_track_svg(
    values: list[float],
    cdr_ranges: list[tuple[int, int]] | None = None,
    width: int = 700,
    track_height: int = 22,
) -> str:
    """Per-residue heatmap strip along the sequence — one cell per position,
    diverging color scale (blue = low/negative, red = high/positive,
    relative to this sequence's own max magnitude). Used for Stage 3b's
    per-residue aggregation score and Stage 3c's per-residue solubility
    profile (sign-flipped by the caller first — see stage6_reporting/
    pipeline.py — so "red" consistently means "higher risk" for both,
    even though the two stages' raw sign conventions are opposite).

    ``cdr_ranges``, if given, are 0-indexed [start, end) half-open ranges
    (sequence positions) marked with a tick below the track.
    """
    n = len(values)
    if n == 0:
        return '<svg width="10" height="10"></svg>'

    max_abs = max((abs(v) for v in values if v is not None), default=1.0) or 1.0
    cell_w = max(width / n, 1.0)
    cdr_row_h = 8 if cdr_ranges else 0
    height = track_height + cdr_row_h + 4

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="Per-residue hotspot track" '
        f'style="background:{CHART_SURFACE};font-family:system-ui,-apple-system,\'Segoe UI\',sans-serif">'
    ]
    for i, value in enumerate(values):
        x = i * cell_w
        if value is None or (isinstance(value, float) and math.isnan(value)):
            fill = "none"
        else:
            fill = _diverging_color(value / max_abs)
        parts.append(
            f'<rect x="{x:.2f}" y="0" width="{cell_w + 0.5:.2f}" height="{track_height}" fill="{fill}">'
            f"<title>position {i + 1}: {'' if value is None else f'{value:.2f}'}</title></rect>"
        )

    if cdr_ranges:
        for start, end in cdr_ranges:
            x = start * cell_w
            w = max((end - start) * cell_w, 1.0)
            parts.append(
                f'<rect x="{x:.2f}" y="{track_height + 2}" width="{w:.2f}" height="{cdr_row_h - 2}" '
                f'fill="{INK_MUTED}" rx="1"><title>CDR {start + 1}-{end}</title></rect>'
            )

    parts.append("</svg>")
    return "".join(parts)


def bar_chart_svg(
    labels: list[str],
    values: list[float],
    width: int = 480,
    bar_height: int = 22,
    color: str = SEQUENTIAL_HUE,
    value_fmt: str = "{:.3f}",
) -> str:
    """Simple horizontal bar chart (single series -> no legend needed)."""
    n = len(labels)
    height = n * (bar_height + 6) + 20
    max_val = max([abs(v) for v in values if v is not None] or [1.0])
    label_w = 130
    plot_w = width - label_w - 60

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="bar chart" '
        f'style="background:{CHART_SURFACE};font-family:system-ui,-apple-system,\'Segoe UI\',sans-serif">'
    ]
    for i, (label, value) in enumerate(zip(labels, values)):
        y = i * (bar_height + 6) + 10
        bar_w = plot_w * (abs(value) / max_val) if max_val else 0
        parts.append(
            f'<text x="{label_w - 8}" y="{y + bar_height / 2 + 4:.1f}" font-size="11" '
            f'fill="{INK_PRIMARY}" text-anchor="end">{html.escape(str(label))}</text>'
        )
        parts.append(
            f'<rect x="{label_w}" y="{y}" width="{bar_w:.1f}" height="{bar_height}" '
            f'fill="{color}" rx="3"><title>{value_fmt.format(value)}</title></rect>'
        )
        parts.append(
            f'<text x="{label_w + bar_w + 6:.1f}" y="{y + bar_height / 2 + 4:.1f}" font-size="10" '
            f'fill="{INK_SECONDARY}">{value_fmt.format(value)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def scatter_svg(
    reference_points: list[tuple[float, float]],
    query_points: list[tuple[str, float, float]],
    width: int = 480,
    height: int = 400,
    reference_label: str = "Thera-SAbDab reference",
    color_key: list[int] | None = None,
    highlighted_points: list[tuple[str, float, float]] | None = None,
) -> str:
    """2D scatter: a background cloud of reference points (small, muted
    dots — "known precedented therapeutics") plus one or more highlighted
    query points (larger, colored, labeled) — Stage 6's applicability-
    domain visualization (docs/BUILD_PLAN.md §9.4's "where does this
    candidate sit relative to known therapeutics", made visual).

    ``query_points`` is a list of (antibody_id, x, y) so a batch report
    can plot every submitted antibody on the same reference background at
    once, not just a single candidate.

    ``color_key``, if given (same length as ``query_points``), colors each
    point by ``query_colors[color_key[i] % len(query_colors)]`` instead of
    by point order -- lets Stage 6's clustering section reuse this same
    function to color points by cluster_id instead of just cycling colors
    per antibody (the default, used by the applicability-domain scatter).

    ``highlighted_points`` (antibody_id, x, y), if given, renders that
    subset of ``reference_points`` distinctly (medium gold dots, between
    the muted reference cloud and a full query point in size) with a thin
    dashed line back to ``query_points[0]`` -- Stage 6's per-antibody AD
    scatter uses this for "which of these known therapeutics is this
    candidate's actual nearest neighbor", not just "here's the whole
    cloud". Assumes a single query point (the only current caller's
    usage); with more than one, lines are drawn from the first only.
    """
    all_x = [p[0] for p in reference_points] + [p[1] for p in query_points]
    all_y = [p[1] for p in reference_points] + [p[2] for p in query_points]
    if not all_x:
        return '<svg width="10" height="10"></svg>'

    x_min, x_max = min(all_x), max(all_x)
    y_min, y_max = min(all_y), max(all_y)
    x_pad = (x_max - x_min) * 0.08 or 1.0
    y_pad = (y_max - y_min) * 0.08 or 1.0
    x_min, x_max = x_min - x_pad, x_max + x_pad
    y_min, y_max = y_min - y_pad, y_max + y_pad

    margin = 20
    plot_w = width - 2 * margin
    plot_h = height - 2 * margin

    def to_svg(x: float, y: float) -> tuple[float, float]:
        svg_x = margin + (x - x_min) / (x_max - x_min) * plot_w
        # SVG y grows downward; flip so higher PC2 renders higher on screen
        svg_y = margin + (1 - (y - y_min) / (y_max - y_min)) * plot_h
        return svg_x, svg_y

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="Applicability-domain 2D projection scatter plot" '
        f'style="background:{CHART_SURFACE};font-family:system-ui,-apple-system,\'Segoe UI\',sans-serif">'
    ]

    for x, y in reference_points:
        svg_x, svg_y = to_svg(x, y)
        parts.append(
            f'<circle cx="{svg_x:.1f}" cy="{svg_y:.1f}" r="2.5" fill="{INK_MUTED}" '
            f'fill-opacity="0.45"><title>{html.escape(reference_label)}</title></circle>'
        )

    if highlighted_points and query_points:
        query_svg_x, query_svg_y = to_svg(query_points[0][1], query_points[0][2])
        for antibody_id, x, y in highlighted_points:
            svg_x, svg_y = to_svg(x, y)
            parts.append(
                f'<line x1="{query_svg_x:.1f}" y1="{query_svg_y:.1f}" x2="{svg_x:.1f}" y2="{svg_y:.1f}" '
                f'stroke="#c8960c" stroke-width="1" stroke-dasharray="3,3" stroke-opacity="0.6"/>'
            )
        for antibody_id, x, y in highlighted_points:
            svg_x, svg_y = to_svg(x, y)
            parts.append(
                f'<circle cx="{svg_x:.1f}" cy="{svg_y:.1f}" r="4" fill="#c8960c" '
                f'stroke="{CHART_SURFACE}" stroke-width="1"><title>{html.escape(antibody_id)} '
                f'(nearest neighbor)</title></circle>'
            )

    query_colors = (SEQUENTIAL_HUE, "#e34948", "#1baf7a", "#eda100", "#4a3aa7")
    for i, (antibody_id, x, y) in enumerate(query_points):
        svg_x, svg_y = to_svg(x, y)
        color_index = color_key[i] if color_key is not None else i
        color = query_colors[color_index % len(query_colors)]
        parts.append(
            f'<circle cx="{svg_x:.1f}" cy="{svg_y:.1f}" r="6" fill="{color}" '
            f'stroke="{CHART_SURFACE}" stroke-width="1.5">'
            f"<title>{html.escape(antibody_id)}</title></circle>"
        )
        parts.append(
            f'<text x="{svg_x + 9:.1f}" y="{svg_y + 4:.1f}" font-size="11" '
            f'fill="{INK_PRIMARY}">{html.escape(antibody_id)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)
