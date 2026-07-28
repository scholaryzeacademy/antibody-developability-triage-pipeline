"""Merges Stage 1-5 output tables into the reporting table Stage 6 renders from.

Mirrors src/stage5_benchmark/pipeline.py's merge convention (inner join on
antibody_id across Stage 3a/3b/3c/4 — an antibody only gets a report card if
it has a full descriptor panel) but stays independent of Stage 5's GDPa1/
Jain-specific ground truth, since Stage 6 should also work on an arbitrary
input set that was never benchmarked. GDPa1 ground truth + fold + Stage 5's
correlation tables are merged in *only if provided*, enriching report cards
with a "measured vs. cohort" comparison when available.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_report_table(
    stage1_path: str | Path,
    stage2_path: str | Path,
    stage3a_path: str | Path,
    stage3b_path: str | Path,
    stage3c_path: str | Path,
    stage4_path: str | Path,
    gdpa1_path: str | Path | None = None,
    stage3d_path: str | Path | None = None,
    stage3e_path: str | Path | None = None,
    stage3f_path: str | Path | None = None,
    stage3g_path: str | Path | None = None,
    stage3h_path: str | Path | None = None,
    stage3i_path: str | Path | None = None,
    stage3j_path: str | Path | None = None,
) -> pd.DataFrame:
    """One row per antibody with every Stage 2-4 output plus sequences,
    inner-joined on antibody_id (same "no partial rows" policy as Stage 5).

    ``stage3d_path`` (liability scan), ``stage3e_path`` (VH-VL interface
    analysis), ``stage3f_path`` (structural quality), ``stage3g_path``
    (disulfide bond validation), ``stage3h_path`` (germline assignment),
    ``stage3i_path`` (humanness analysis), and ``stage3j_path`` (residue
    conservation) are all optional, added after 3a/3b/3c/4 were already an
    established Stage 6 contract -- report cards degrade gracefully (no
    liability/interface/structural-quality/disulfide/germline/humanness/
    conservation section) when any is omitted.
    """
    from src.stage2_structure.io import load_qc_passed_antibodies

    sequences_df = load_qc_passed_antibodies(stage1_path)
    stage2_df = _read_table(stage2_path)
    stage3a_df = _read_table(stage3a_path)
    stage3b_df = _read_table(stage3b_path)
    stage3c_df = _read_table(stage3c_path)
    stage4_df = _read_table(stage4_path)

    merged = sequences_df.merge(stage2_df, on="antibody_id", how="inner")
    merged = merged.merge(stage3a_df, on="antibody_id", how="inner", suffixes=("", "_3a"))
    merged = merged.merge(stage3b_df, on="antibody_id", how="inner", suffixes=("", "_3b"))
    merged = merged.merge(stage3c_df, on="antibody_id", how="inner", suffixes=("", "_3c"))
    merged = merged.merge(stage4_df, on="antibody_id", how="inner", suffixes=("", "_4"))

    if stage3d_path is not None:
        stage3d_df = _read_table(stage3d_path)
        merged = merged.merge(stage3d_df, on="antibody_id", how="inner", suffixes=("", "_3d"))

    if stage3e_path is not None:
        stage3e_df = _read_table(stage3e_path)
        merged = merged.merge(stage3e_df, on="antibody_id", how="inner", suffixes=("", "_3e"))

    if stage3f_path is not None:
        stage3f_df = _read_table(stage3f_path)
        merged = merged.merge(stage3f_df, on="antibody_id", how="inner", suffixes=("", "_3f"))

    if stage3g_path is not None:
        stage3g_df = _read_table(stage3g_path)
        merged = merged.merge(stage3g_df, on="antibody_id", how="inner", suffixes=("", "_3g"))

    if stage3h_path is not None:
        stage3h_df = _read_table(stage3h_path)
        merged = merged.merge(stage3h_df, on="antibody_id", how="inner", suffixes=("", "_3h"))

    if stage3i_path is not None:
        stage3i_df = _read_table(stage3i_path)
        merged = merged.merge(stage3i_df, on="antibody_id", how="inner", suffixes=("", "_3i"))

    if stage3j_path is not None:
        stage3j_df = _read_table(stage3j_path)
        merged = merged.merge(stage3j_df, on="antibody_id", how="inner", suffixes=("", "_3j"))

    if gdpa1_path is not None:
        from src.stage5_benchmark.gdpa1_data import load_gdpa1

        gdpa1_df = load_gdpa1(gdpa1_path)
        gdpa1_cols = [c for c in gdpa1_df.columns if c not in ("heavy_seq", "light_seq")]
        merged = merged.merge(gdpa1_df[gdpa1_cols], on="antibody_id", how="left", suffixes=("", "_gdpa1"))

    return merged.sort_values("antibody_id").reset_index(drop=True)
