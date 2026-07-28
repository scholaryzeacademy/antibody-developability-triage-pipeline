"""Interactive results dashboard, alongside (not replacing) Stage 6's
static HTML/PDF report cards -- see docs/BUILD_PLAN.md, which frames those
static reports as an intentional deliverable (portable, no server needed).
This app is a second, interactive way to browse the same underlying data
(src/streamlit_app/data.py builds it from the exact same
stage6_reporting.pipeline functions the static report uses), for a more
exploratory session than a fixed report card gives you.

Run with:
    streamlit run src/streamlit_app/app.py

Local-only, single-user, same as src/webapp/ (BUILD_PLAN.md Sec 1.2) --
one job at a time, state lost on restart (session-scoped only).
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import traceback
from pathlib import Path

# `streamlit run <path>` puts only the script's own directory on sys.path
# (unlike `uvicorn src.webapp.app:app`, which imports this project as a
# properly-qualified package) -- add the repo root so the `src.*` imports
# below resolve regardless of the caller's own working directory.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import streamlit as st

from src.streamlit_app.data import DashboardData, run_job_and_build_dashboard_data
from src.streamlit_app.plotly_charts import (
    applicability_domain_scatter,
    clustering_scatter,
    descriptor_percentile_bar,
    novelty_histogram,
)
from src.webapp.pipeline_runner import validate_input_df

JOBS_ROOT = Path(os.environ.get("WEBAPP_JOBS_DIR", tempfile.gettempdir())) / "adtp_streamlit_jobs"

st.set_page_config(
    page_title="Antibody Developability Triage",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_TIER_BADGE = {"Low": "🟢 Low", "Medium": "🟡 Medium", "High": "🔴 High"}


def _reset_session() -> None:
    for key in ("dashboard_data", "job_error"):
        st.session_state.pop(key, None)


def _run_submission(input_df: pd.DataFrame) -> None:
    # Every branch below ends in st.rerun() rather than a plain return --
    # setting st.session_state["job_error"] alone wouldn't render anything
    # until the *next* interaction, since render_submit_screen's own
    # st.error(...) check already ran earlier this same script pass.
    clean_df, validation_errors = validate_input_df(input_df)
    if clean_df.empty:
        st.session_state["job_error"] = "No valid antibody rows to submit: " + "; ".join(
            f"{e.antibody_id}: {e.message}" for e in validation_errors
        )
        st.rerun()

    job_dir = JOBS_ROOT / next(tempfile._get_candidate_names())
    job_dir.mkdir(parents=True, exist_ok=True)
    with st.spinner(
        f"Running the pipeline on {len(clean_df)} antibody(ies) -- structure prediction takes "
        "roughly 15-30s each, longer for the first run in this session (model download/load)."
    ):
        try:
            data = run_job_and_build_dashboard_data(clean_df, job_dir)
        except Exception:
            st.session_state["job_error"] = f"Pipeline run failed:\n\n```\n{traceback.format_exc()}\n```"
            st.rerun()

    if data.job_result.n_antibodies == 0:
        st.session_state["job_error"] = "All submitted antibodies failed QC or structure prediction. " + " ".join(
            data.job_result.warnings
        )
        st.rerun()

    st.session_state["dashboard_data"] = data
    st.session_state["validation_errors"] = validation_errors
    st.rerun()


def render_submit_screen() -> None:
    st.title("🧬 Antibody Developability Triage Pipeline")
    st.caption(
        "Runs Stages 1-4 and 6 (sequence QC, structure prediction, developability panel, "
        "applicability-domain scoring, report generation) on your own sequences. Stage 5 "
        "(GDPa1/Jain benchmarking) doesn't apply here -- it compares against *known* measured "
        "assay values."
    )

    if st.session_state.get("job_error"):
        st.error(st.session_state["job_error"])

    tab_single, tab_batch = st.tabs(["Single antibody", "Batch (CSV upload)"])

    with tab_single:
        with st.form("single_antibody_form"):
            antibody_id = st.text_input("Antibody ID", placeholder="e.g. my_candidate_1")
            col_h, col_l = st.columns(2)
            heavy_seq = col_h.text_area("Heavy chain (VH) sequence", placeholder="EVQLVESGGG...", height=120)
            light_seq = col_l.text_area("Light chain (VL) sequence", placeholder="DIQMTQSPSS...", height=120)
            submitted = st.form_submit_button("Generate report", type="primary")
        if submitted:
            if not (antibody_id and heavy_seq and light_seq):
                st.session_state["job_error"] = "Antibody ID and both chain sequences are required."
                st.rerun()
            _run_submission(
                pd.DataFrame(
                    [{"antibody_id": antibody_id, "heavy_seq": heavy_seq, "light_seq": light_seq}]
                )
            )

    with tab_batch:
        st.caption(
            "CSV with columns `antibody_id`, `heavy_seq`, `light_seq`. A batch of several "
            "antibodies becomes its own comparison cohort for cohort-relative risk flags, "
            "applicability-domain neighbor highlighting, and clustering -- a single antibody "
            "has nothing to compare against, so those degrade gracefully."
        )
        with st.form("batch_form"):
            uploaded = st.file_uploader("CSV file", type="csv")
            submitted = st.form_submit_button("Generate report", type="primary")
        if submitted:
            if uploaded is None:
                st.session_state["job_error"] = "Choose a CSV file first."
                st.rerun()
            else:
                try:
                    df = pd.read_csv(io.BytesIO(uploaded.getvalue()), dtype=str)
                except Exception as exc:
                    st.session_state["job_error"] = f"Could not parse CSV: {exc}"
                    st.rerun()
                else:
                    missing = {"antibody_id", "heavy_seq", "light_seq"} - set(df.columns)
                    if missing:
                        st.session_state["job_error"] = f"CSV is missing required column(s): {', '.join(missing)}"
                        st.rerun()
                    else:
                        _run_submission(df)


def _antibody_index_row(context: dict) -> dict:
    liability = context.get("liability")
    interface = context.get("interface")
    disulfide = context.get("disulfide")
    germline = context.get("germline")
    humanness = context.get("humanness")
    conservation = context.get("conservation")
    return {
        "Antibody": context["antibody_id"],
        "Tier": _TIER_BADGE.get(context["scorecard_tier"], context["scorecard_tier"]),
        "Flags": len(context["flags"]),
        "Mean structure error (Å)": round(context["mean_error_estimate"], 2),
        "Novelty (kNN)": round(context["novelty_knn"], 3),
        "Liability hits": liability["n_total"] if liability else None,
        "Interface BSA (Å²)": round(interface["buried_surface_area"], 0) if interface else None,
        "Disulfides clear": disulfide["all_clear"] if disulfide else None,
        "Heavy V-identity": (
            round(germline["heavy"]["v_identity_pct"], 1) if germline and germline["heavy"]["v_identity_pct"] is not None else None
        ),
        "Humanness": (
            round(humanness["humanness_score_pct"], 1) if humanness and humanness["humanness_score_pct"] is not None else None
        ),
        "Rare framework residues": conservation["n_rare_residues_framework"] if conservation else None,
    }


def render_overview_tab(data: DashboardData) -> None:
    index_df = pd.DataFrame([_antibody_index_row(c) for c in data.contexts.values()])
    index_df = index_df.dropna(axis=1, how="all")
    st.dataframe(index_df, width="stretch", hide_index=True)

    novelty_values = data.report_df["novelty_knn_distance"].dropna().tolist()
    col_hist, col_meta = st.columns([2, 1])
    with col_hist:
        hist_fig = novelty_histogram(novelty_values)
        if hist_fig is not None:
            st.plotly_chart(hist_fig, width="stretch")
        elif novelty_values:
            st.metric("Novelty (kNN distance)", f"{novelty_values[0]:.3f}")
            st.caption("A distribution needs more than one antibody -- submit a batch to see one.")
    with col_meta:
        st.metric("Antibodies in this run", len(data.contexts))
        n_flagged_high = sum(1 for c in data.contexts.values() if c["scorecard_tier"] == "High")
        st.metric("High-tier flags", n_flagged_high)
        if data.job_result.warnings:
            for warning in data.job_result.warnings:
                st.warning(warning)


def render_ad_tab(data: DashboardData) -> None:
    if "novelty_pc1" not in data.report_df.columns:
        st.info("2D applicability-domain projection isn't available for this run.")
        return

    query_points = [
        (row.antibody_id, float(row.novelty_pc1), float(row.novelty_pc2))
        for row in data.report_df.itertuples(index=False)
        if pd.notna(row.novelty_pc1)
    ]
    if not query_points:
        st.info("2D applicability-domain projection isn't available for this run.")
        return

    from src.stage6_reporting.pipeline import _load_reference_projection

    reference_projection_df, explained_variance = _load_reference_projection(
        data.job_result.report_dir.parent / "stage4_output.csv"
    )
    if reference_projection_df is None:
        st.info("Reference cloud projection isn't cached for this run.")
        return

    all_highlighted: list[tuple[str, float, float]] = []
    projection_by_id = reference_projection_df.set_index("antibody_id")
    for context in data.contexts.values():
        comparison = context.get("reference_comparison")
        if not comparison:
            continue
        for r in comparison["nearest"]:
            if r["antibody_id"] in projection_by_id.index and r["antibody_id"] not in {h[0] for h in all_highlighted}:
                row = projection_by_id.loc[r["antibody_id"]]
                all_highlighted.append((r["antibody_id"], float(row["pc1"]), float(row["pc2"])))

    st.plotly_chart(
        applicability_domain_scatter(
            reference_projection_df, query_points, all_highlighted, explained_variance
        ),
        width="stretch",
    )
    st.caption(
        "Gold points are this batch's nearest known-therapeutic neighbors (Thera-SAbDab) -- "
        "see the Reference Comparison section on each antibody's detail tab for exact distances "
        "and sequence identity."
    )


def render_clustering_tab(data: DashboardData) -> None:
    if "cluster_id" not in data.report_df.columns or data.report_df["cluster_id"].isna().all():
        st.info(
            "Clustering needs at least 3 antibodies in a batch to be meaningful "
            "(this run has fewer, or clustering wasn't computed)."
        )
        return

    points_df = data.report_df[["antibody_id", "novelty_pc1", "novelty_pc2", "cluster_id"]].dropna(
        subset=["novelty_pc1", "novelty_pc2"]
    )
    st.plotly_chart(clustering_scatter(points_df), width="stretch")

    near_dup = (
        data.report_df[["antibody_id", "nearest_neighbor_within_batch_distance"]]
        .dropna()
        .nsmallest(5, "nearest_neighbor_within_batch_distance")
    )
    if not near_dup.empty:
        st.caption("Closest pairs in this batch's embedding space (smallest nearest-neighbor distance first):")
        st.dataframe(near_dup, width="stretch", hide_index=True)


_STRUCTURE_VIEW_OPTIONS = {
    "Confidence (per-residue prediction error)": ("structure_html", None),
    "Aggregation propensity (Aggrescan3D)": ("hotspot", "hotspot_structure_html"),
    "Intrinsic solubility (CamSol-style)": ("hotspot", "solubility_structure_html"),
    "Liability severity": ("liability", "liability_structure_html"),
    "Residue conservation": ("conservation", "conservation_structure_html"),
    "Interface residues & H-bonds": ("interface", "interface_structure_html"),
    "Hydrophobicity (surface mapping)": ("surface_mapping", "hydrophobicity_structure_html"),
    "Charge (surface mapping)": ("surface_mapping", "charge_structure_html"),
}


def _resolve_structure_view(context: dict, label: str) -> str | None:
    section_key, field = _STRUCTURE_VIEW_OPTIONS[label]
    if field is None:
        return context.get(section_key)
    section = context.get(section_key)
    return section.get(field) if section else None


def render_antibody_detail(context: dict) -> None:
    header_cols = st.columns([2, 1, 1, 1])
    header_cols[0].subheader(context["antibody_id"])
    header_cols[1].metric("Scorecard tier", context["scorecard_tier"])
    header_cols[2].metric("Mean structure error", f"{context['mean_error_estimate']:.2f} Å")
    novelty_pct = context.get("novelty_percentile")
    header_cols[3].metric(
        "Novelty percentile",
        f"{novelty_pct:.0f}th" if novelty_pct is not None else "—",
        help=(
            None
            if novelty_pct is not None
            else "No cohort-relative percentile for a cohort of 1 -- submit a batch to enable this."
        ),
    )
    st.caption(context["risk_summary_text"])

    col_structure, col_descriptors = st.columns([1, 1])
    with col_structure:
        available_views = [
            label for label in _STRUCTURE_VIEW_OPTIONS if _resolve_structure_view(context, label)
        ]
        chosen = st.selectbox(
            "Color structure by", available_views, key=f"structure_view_{context['antibody_id']}"
        )
        html = _resolve_structure_view(context, chosen)
        if html:
            # Matches data.py's structure_view_size=(760, 560) the py3Dmol
            # canvas inside `html` was actually rendered at -- bounded,
            # proportioned to this column, deliberately not a full-page
            # iframe either.
            st.components.v1.html(html, height=580, scrolling=False)

    with col_descriptors:
        percentile_fig = descriptor_percentile_bar(context["descriptor_rows"])
        if percentile_fig is not None:
            st.plotly_chart(percentile_fig, width="stretch")
        elif context.get("cohort_size", 1) == 1:
            st.info(
                "This antibody was run on its own (cohort of 1), so no cohort-relative "
                "percentile is available -- submit a batch to enable this comparison."
            )
        else:
            st.info("No descriptor columns with a cohort percentile are available for this run.")

    if context["flags"]:
        with st.expander(f"Cohort-outlier flags ({len(context['flags'])})", expanded=True):
            st.dataframe(pd.DataFrame(context["flags"]), width="stretch", hide_index=True)

    liability = context.get("liability")
    if liability and liability["n_total"]:
        with st.expander(f"Sequence liability hits ({liability['n_total']})"):
            st.dataframe(pd.DataFrame(liability["hits"]), width="stretch", hide_index=True)

    interface = context.get("interface")
    if interface:
        with st.expander("VH–VL interface analysis"):
            st.write(
                f"BSA: **{interface['buried_surface_area']:.0f} Å²** · "
                f"Interface residues: **{interface['interface_residues_total']}** · "
                f"Hydrogen bonds: **{interface['n_hydrogen_bonds']}**"
            )
            if interface["hydrogen_bonds"]:
                st.dataframe(pd.DataFrame(interface["hydrogen_bonds"]), width="stretch", hide_index=True)

    germline = context.get("germline")
    humanness = context.get("humanness")
    if germline or humanness:
        with st.expander("Germline & humanness"):
            if germline:
                st.dataframe(pd.DataFrame([germline["heavy"], germline["light"]]), width="stretch")
            if humanness:
                st.write(
                    f"Humanness score: **{humanness['humanness_score_pct']:.1f}%**"
                    + (
                        f" · OASis-style score: **{humanness['oasis_style_score_pct']:.1f}%**"
                        if humanness.get("oasis_style_score_pct") is not None
                        else ""
                    )
                )

    conservation = context.get("conservation")
    if conservation and conservation["rare_residues"]:
        with st.expander(f"Rare residues ({len(conservation['rare_residues'])})"):
            st.dataframe(pd.DataFrame(conservation["rare_residues"]), width="stretch", hide_index=True)

    reference_comparison = context.get("reference_comparison")
    if reference_comparison:
        with st.expander("Reference antibody comparison"):
            st.dataframe(pd.DataFrame(reference_comparison["nearest"]), width="stretch", hide_index=True)

    export_cols = st.columns(3)
    antibodies_dir = context.get("_report_dir")
    if antibodies_dir:
        for col, (label, suffix, mime) in zip(
            export_cols,
            [("HTML report", "html", "text/html"), ("PDF report", "pdf", "application/pdf"), ("JSON data", "json", "application/json")],
        ):
            file_path = antibodies_dir / f"{context['antibody_id']}.{suffix}"
            if file_path.exists():
                col.download_button(
                    f"Download {label}", file_path.read_bytes(), file_name=file_path.name, mime=mime,
                    key=f"dl_{context['antibody_id']}_{suffix}",
                )


def render_results_screen(data: DashboardData) -> None:
    top_cols = st.columns([4, 1])
    top_cols[0].title(f"🧬 Results — {len(data.contexts)} antibody(ies)")
    if top_cols[1].button("New submission", type="secondary"):
        _reset_session()
        st.rerun()

    validation_errors = st.session_state.get("validation_errors") or []
    if validation_errors:
        st.warning(
            f"{len(validation_errors)} row(s) were skipped before submission: "
            + "; ".join(f"{e.antibody_id}: {e.message}" for e in validation_errors)
        )

    tab_overview, tab_ad, tab_clustering, tab_detail = st.tabs(
        ["Overview", "Applicability Domain", "Clustering & Diversity", "Antibody Detail"]
    )
    with tab_overview:
        render_overview_tab(data)
    with tab_ad:
        render_ad_tab(data)
    with tab_clustering:
        render_clustering_tab(data)
    with tab_detail:
        antibody_ids = list(data.contexts.keys())
        chosen_id = st.selectbox("Antibody", antibody_ids)
        context = dict(data.contexts[chosen_id])
        context["_report_dir"] = data.job_result.report_dir / "antibodies"
        render_antibody_detail(context)


def main() -> None:
    if "dashboard_data" in st.session_state:
        render_results_screen(st.session_state["dashboard_data"])
    else:
        render_submit_screen()


main()
