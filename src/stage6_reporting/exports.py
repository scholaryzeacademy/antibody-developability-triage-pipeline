"""JSON export of a Stage 6 report card's context — a clean, workflow-
friendly data dump alongside the human-facing HTML (docs/BUILD_PLAN.md §5:
py3Dmol/Jinja2 cover the HTML side; this covers programmatic reuse).
"""

from __future__ import annotations

# Pre-rendered HTML/SVG blobs -- meaningless as "data" and would bloat the
# JSON file with markup a downstream script has no use for.
_NON_DATA_KEYS = {"structure_html", "hotspot", "surface_mapping"}


def build_json_export(context: dict) -> dict:
    """Every plain-data field of a report card's render context (scorecard,
    descriptor values, risk flags, liability hits, novelty, measured assay
    values if any) — everything except the pre-rendered HTML/SVG.
    """
    return {k: v for k, v in context.items() if k not in _NON_DATA_KEYS}
