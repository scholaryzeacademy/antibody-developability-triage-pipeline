"""Runs Stages 1-4 + 6 end-to-end on a small user-submitted antibody set.

Deliberately skips Stage 5 (GDPa1/Jain benchmarking) — that stage compares
predictions against measured ground truth for *known* antibodies and has
no meaning for an arbitrary user-submitted sequence. It also deliberately
never touches GDPa1 at all: Stage 4's Thera-SAbDab reference embeddings
are the only external reference data needed, and that dataset's license
is already cleared for this use (see LICENSES.md) — GDPa1's redistribution
terms are not (§11's checklist still has that item unconfirmed), so this
module doesn't bundle or depend on any GDPa1-derived cohort. This means a
single-antibody submission has no other antibodies to compare against and
so gets no cohort-relative risk flags (Stage 6 already degrades to "no
flags" gracefully for a degenerate/one-row cohort) — a batch CSV upload of
several antibodies becomes its own self-relative comparison cohort.

Each stage writes its intermediate table to disk under ``job_dir``,
matching every other stage's file-based convention in this repo, so a
user can also download and inspect e.g. stage2_summary.csv directly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

_VALID_ID_RE = re.compile(r"[^A-Za-z0-9_-]")


def sanitize_antibody_id(raw_id: str) -> str:
    """Antibody IDs end up as filenames (PDB paths, report card paths) and
    are attacker-controlled in a web-facing form, so restrict to a safe
    charset rather than trusting free-text input.
    """
    cleaned = _VALID_ID_RE.sub("_", raw_id.strip())
    return cleaned or "antibody"


def dedupe_antibody_ids(ids: list[str]) -> list[str]:
    """Appends _2, _3, ... to any repeated id so file paths never collide."""
    seen: dict[str, int] = {}
    result = []
    for raw in ids:
        seen[raw] = seen.get(raw, 0) + 1
        result.append(raw if seen[raw] == 1 else f"{raw}_{seen[raw]}")
    return result


_SEQUENCE_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")


@dataclass
class ValidationError:
    antibody_id: str
    message: str


def validate_input_df(df: pd.DataFrame) -> tuple[pd.DataFrame, list[ValidationError]]:
    """Sanitizes IDs and drops rows with empty/non-protein sequences,
    returning (clean_df, errors) so the caller can surface what was
    skipped rather than silently dropping or crashing on bad input.
    """
    errors: list[ValidationError] = []
    rows = []
    raw_ids = [sanitize_antibody_id(str(v)) for v in df["antibody_id"]]
    deduped_ids = dedupe_antibody_ids(raw_ids)

    for antibody_id, record in zip(deduped_ids, df.itertuples(index=False)):
        heavy = str(record.heavy_seq).strip().upper()
        light = str(record.light_seq).strip().upper()
        if not heavy or not light:
            errors.append(ValidationError(antibody_id, "missing heavy or light chain sequence"))
            continue
        if not _SEQUENCE_RE.match(heavy):
            errors.append(ValidationError(antibody_id, "heavy chain has non-standard amino acid characters"))
            continue
        if not _SEQUENCE_RE.match(light):
            errors.append(ValidationError(antibody_id, "light chain has non-standard amino acid characters"))
            continue
        rows.append({"antibody_id": antibody_id, "heavy_seq": heavy, "light_seq": light})

    return pd.DataFrame(rows, columns=["antibody_id", "heavy_seq", "light_seq"]), errors


@dataclass
class JobResult:
    report_dir: Path
    n_antibodies: int
    antibody_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    validation_errors: list[ValidationError] = field(default_factory=list)


def run_pipeline_job(
    input_df: pd.DataFrame,
    job_dir: Path,
    aggrescan_bin: str | None = None,
) -> JobResult:
    from src.stage1_qc_numbering.pipeline import process_antibodies as stage1_process
    from src.stage2_structure.io import load_qc_passed_antibodies
    from src.stage2_structure.pipeline import process_antibodies_batched, split_successes_and_failures
    from src.stage3_developability.aggrescan3d_wrapper import resolve_aggrescan_bin
    from src.stage3_developability.aggrescan_pipeline import process_antibodies as stage3b_process
    from src.stage3_developability.disulfide_pipeline import run_stage3g
    from src.stage3_developability.conservation_pipeline import run_stage3j
    from src.stage3_developability.germline_pipeline import run_stage3h
    from src.stage3_developability.humanness_pipeline import run_stage3i
    from src.stage3_developability.interface_pipeline import run_stage3e
    from src.stage3_developability.liability_pipeline import run_stage3d
    from src.stage3_developability.pipeline import process_antibodies as stage3a_process
    from src.stage3_developability.solubility_pipeline import process_antibodies as stage3c_process
    from src.stage3_developability.structural_quality_pipeline import run_stage3f
    from src.stage4_applicability_domain.pipeline import get_reference_embeddings
    from src.stage4_applicability_domain.pipeline import process_antibodies as stage4_process
    from src.stage4_applicability_domain.pipeline import write_reference_projection
    from src.stage6_reporting.pipeline import run_stage6

    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    clean_df, validation_errors = validate_input_df(input_df)
    clean_df.to_csv(job_dir / "input.csv", index=False)
    if clean_df.empty:
        return JobResult(job_dir / "report", 0, [], warnings, validation_errors)

    # Stage 1
    stage1_df = stage1_process(clean_df)
    stage1_path = job_dir / "stage1_output.csv"
    stage1_df.to_csv(stage1_path, index=False)

    qc_passed = load_qc_passed_antibodies(stage1_path)
    n_failed_qc = len(clean_df) - len(qc_passed)
    if n_failed_qc:
        failed_ids = sorted(set(clean_df["antibody_id"]) - set(qc_passed["antibody_id"]))
        warnings.append(
            f"{n_failed_qc} antibody(ies) failed sequence QC and were excluded: {', '.join(failed_ids)}"
        )
    if qc_passed.empty:
        return JobResult(job_dir / "report", 0, [], warnings, validation_errors)

    # Stage 2 (subprocess-batched -- see src/stage2_structure/pipeline.py's
    # docstring for why a single long-lived process isn't safe here)
    pdb_dir = job_dir / "stage2_pdbs"
    stage2_raw_df = process_antibodies_batched(qc_passed, pdb_dir, batch_size=10)
    stage2_df, stage2_failed = split_successes_and_failures(stage2_raw_df)
    if len(stage2_failed):
        warnings.append(
            "{n} antibody(ies) failed structure prediction and were excluded: {details}".format(
                n=len(stage2_failed),
                details="; ".join(
                    f"{row.antibody_id} ({row.error})" for row in stage2_failed.itertuples(index=False)
                ),
            )
        )
    stage2_path = job_dir / "stage2_summary.csv"
    stage2_df.to_csv(stage2_path, index=False)
    if stage2_df.empty:
        return JobResult(job_dir / "report", 0, [], warnings, validation_errors)

    # Stage 3a (TAP-style, in-process)
    stage3a_df = stage3a_process(stage2_df)
    stage3a_path = job_dir / "stage3a_output.csv"
    stage3a_df.to_csv(stage3a_path, index=False)

    # Stage 3b (Aggrescan3D) -- optional; degrade gracefully rather than
    # failing the whole job if the isolated Python 2.7 env isn't configured.
    stage3b_path = job_dir / "stage3b_output.csv"
    try:
        resolve_aggrescan_bin(aggrescan_bin)
        stage3b_df = stage3b_process(stage2_df, job_dir / "stage3b_work", aggrescan_bin=aggrescan_bin)
    except (FileNotFoundError, RuntimeError) as exc:
        warnings.append(f"Aggrescan3D (Stage 3b) unavailable, skipped: {exc}")
        stage3b_df = pd.DataFrame(
            {
                "antibody_id": stage2_df["antibody_id"],
                "total_agg_score": None,
                "avg_agg_score": None,
                "min_agg_score": None,
                "max_agg_score": None,
                "heavy_total_agg_score": None,
                "heavy_avg_agg_score": None,
                "light_total_agg_score": None,
                "light_avg_agg_score": None,
                "per_residue_scores": "[]",
            }
        )
    stage3b_df.to_csv(stage3b_path, index=False)

    # Stage 3c (CamSol-style solubility, sequence-only, in-process)
    stage3c_df = stage3c_process(qc_passed)
    stage3c_path = job_dir / "stage3c_output.csv"
    stage3c_df.to_csv(stage3c_path, index=False)

    # Stage 4 (applicability-domain novelty, Thera-SAbDab reference only --
    # no GDPa1 involved)
    reference_ids, reference_matrix = get_reference_embeddings()
    stage4_df = stage4_process(qc_passed, reference_matrix, reference_ids=reference_ids)
    stage4_path = job_dir / "stage4_output.csv"
    stage4_df.to_csv(stage4_path, index=False)
    write_reference_projection(reference_ids, reference_matrix, stage4_path)

    # Stage 3d (sequence liability scan, sequence + Stage 1 numbering only)
    stage3d_path = job_dir / "stage3d_output.csv"
    run_stage3d(stage1_path, stage3d_path)

    # Stage 3e (VH-VL interface analysis, needs Stage 2's structure)
    stage3e_path = job_dir / "stage3e_output.csv"
    run_stage3e(stage2_path, stage3e_path)

    # Stage 3f (structural quality assessment, needs Stage 2's structure)
    stage3f_path = job_dir / "stage3f_output.csv"
    run_stage3f(stage2_path, stage3f_path)

    # Stage 3g (disulfide bond validation, needs Stage 2's structure)
    stage3g_path = job_dir / "stage3g_output.csv"
    run_stage3g(stage2_path, stage3g_path)

    # Stage 3h (germline assignment, sequence + Stage 1 numbering only)
    stage3h_path = job_dir / "stage3h_output.csv"
    run_stage3h(stage1_path, stage3h_path)

    # Stage 3i (humanness analysis, sequence + Stage 1 numbering only)
    stage3i_path = job_dir / "stage3i_output.csv"
    run_stage3i(stage1_path, stage3i_path)

    # Stage 3j (residue conservation, sequence + Stage 1 numbering only) --
    # needs the OAS reference build (oas_repertoire.py), which streams
    # multi-GB files and takes minutes; degrade gracefully rather than
    # triggering that build inline inside a live web request, same
    # convention as Stage 3b (Aggrescan3D) above.
    from src.stage3_developability.oas_repertoire import oas_reference_cache_exists

    stage3j_path = job_dir / "stage3j_output.csv"
    if oas_reference_cache_exists():
        run_stage3j(stage1_path, stage3j_path)
    else:
        warnings.append("Residue conservation (Stage 3j) unavailable: OAS reference not built yet, skipped")
        pd.DataFrame(
            {
                "antibody_id": qc_passed["antibody_id"],
                "n_rare_residues_framework": None,
                "n_rare_residues_cdr": None,
                "per_residue_conservation": None,
            }
        ).to_csv(stage3j_path, index=False)

    # Stage 6 report (no GDPa1 ground truth, no Stage 5 benchmark tables --
    # see module docstring)
    report_dir = job_dir / "report"
    run_stage6(
        stage1_path,
        stage2_path,
        stage3a_path,
        stage3b_path,
        stage3c_path,
        stage4_path,
        report_dir,
        dataset_name="user-submitted",
        stage3d_path=stage3d_path,
        stage3e_path=stage3e_path,
        stage3f_path=stage3f_path,
        stage3g_path=stage3g_path,
        stage3h_path=stage3h_path,
        stage3i_path=stage3i_path,
        stage3j_path=stage3j_path,
    )

    return JobResult(
        report_dir, len(stage2_df), sorted(stage2_df["antibody_id"]), warnings, validation_errors
    )
