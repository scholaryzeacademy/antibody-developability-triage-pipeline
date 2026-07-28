"""Data layer for the Streamlit results dashboard.

Deliberately does *not* go through Stage 6's JSON export (build_json_export
strips the pre-rendered HTML/SVG blobs, keeping only plain data) since this
app needs those blobs too (the py3Dmol structure-viewer HTML, re-embedded
via st.components.v1.html rather than re-implemented). Instead this calls
the same stage6_reporting.pipeline functions Stage 6's own static-report
generator (run_stage6) calls internally -- one context dict per antibody,
with every field (numbers, tables, and HTML) intact -- so this app and the
static report share one source of truth rather than two independently-
maintained data paths that could drift apart.

Job execution reuses webapp/pipeline_runner.run_pipeline_job unchanged
(already headless, no FastAPI coupling) -- this app is a second consumer
of that same job-running function, not a fork of it.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.stage6_reporting.data_loader import load_report_table
from src.stage6_reporting.pipeline import (
    _load_reference_projection,
    build_antibody_context,
    load_reference_metadata,
)
from src.webapp.pipeline_runner import JobResult, run_pipeline_job

_STAGE3_OPTIONAL_SUFFIXES = ("3d", "3e", "3f", "3g", "3h", "3i", "3j")


def _stage_path(job_dir: Path, name: str) -> Path:
    return job_dir / name


@dataclass
class DashboardData:
    job_result: JobResult
    report_df: pd.DataFrame
    contexts: dict[str, dict]  # antibody_id -> full build_antibody_context() dict


def run_job_and_build_dashboard_data(input_df: pd.DataFrame, job_dir: Path) -> DashboardData:
    """Runs the full pipeline (same as the FastAPI webapp) and then builds
    every antibody's full report-card context, for this app's own
    Streamlit/Plotly rendering.
    """
    job_result = run_pipeline_job(input_df, job_dir)
    if job_result.n_antibodies == 0:
        return DashboardData(job_result, pd.DataFrame(), {})

    optional_stage_paths = {
        f"stage{suffix}_path": path
        for suffix in _STAGE3_OPTIONAL_SUFFIXES
        if (path := _stage_path(job_dir, f"stage{suffix}_output.csv")).exists()
    }

    report_df = load_report_table(
        _stage_path(job_dir, "stage1_output.csv"),
        _stage_path(job_dir, "stage2_summary.csv"),
        _stage_path(job_dir, "stage3a_output.csv"),
        _stage_path(job_dir, "stage3b_output.csv"),
        _stage_path(job_dir, "stage3c_output.csv"),
        _stage_path(job_dir, "stage4_output.csv"),
        **optional_stage_paths,
    )

    reference_metadata = load_reference_metadata()
    reference_projection_df, projection_explained_variance = _load_reference_projection(
        _stage_path(job_dir, "stage4_output.csv")
    )
    generated_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # The static report card's 420x360 default (stage6_reporting.pipeline's
    # own _DEFAULT_STRUCTURE_VIEW_SIZE) was sized for that report's narrow
    # single-column card layout -- this app runs st.set_page_config(layout=
    # "wide") and gives the structure viewer roughly half the window width
    # in a two-column layout (see app.py's render_antibody_detail), so it
    # gets its own larger, explicitly-requested size instead of silently
    # sitting undersized inside a much bigger container.
    structure_view_size = (760, 560)

    contexts = {}
    for _, row in report_df.iterrows():
        context = build_antibody_context(
            report_df,
            row,
            assay_columns=[],  # Stage 5/GDPa1 ground truth doesn't apply here, see pipeline_runner.py
            generated_at=generated_at,
            reference_metadata=reference_metadata,
            reference_projection_df=reference_projection_df,
            projection_explained_variance=projection_explained_variance,
            structure_view_size=structure_view_size,
        )
        from src.stage6_reporting.structure_viewer import embed_structure_html

        context["structure_html"] = embed_structure_html(
            row["pdb_path"], width=structure_view_size[0], height=structure_view_size[1]
        )
        contexts[context["antibody_id"]] = context

    return DashboardData(job_result, report_df, contexts)
