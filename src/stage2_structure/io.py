"""Load QC-passed antibodies from the Stage 1 output table.

Stage 1 (src/stage1_qc_numbering/pipeline.py) writes one row per
(antibody_id, chain). Stage 2 needs one row per antibody with both chains,
and only antibodies where *both* chains passed QC — a partially-QC-failed
antibody has no business getting a predicted structure.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_qc_passed_antibodies(stage1_output_path: str | Path) -> pd.DataFrame:
    """Return antibody_id/heavy_seq/light_seq for antibodies with both chains QC-passed."""
    long_df = _read_table(stage1_output_path)

    required = {"antibody_id", "chain", "sequence", "qc_pass"}
    missing = required - set(long_df.columns)
    if missing:
        raise ValueError(f"Stage 1 output is missing expected columns: {sorted(missing)}")

    wide = long_df.pivot(index="antibody_id", columns="chain", values="sequence")
    wide = wide.reindex(columns=["heavy", "light"])
    qc_pass = long_df.pivot(index="antibody_id", columns="chain", values="qc_pass")
    qc_pass = qc_pass.reindex(columns=["heavy", "light"])

    both_present = wide[["heavy", "light"]].notna().all(axis=1)
    both_passed = qc_pass[["heavy", "light"]].fillna(False).infer_objects(copy=False).all(axis=1)

    keep = wide[both_present & both_passed].copy()
    keep = keep.rename(columns={"heavy": "heavy_seq", "light": "light_seq"})
    keep = keep.reset_index()[["antibody_id", "heavy_seq", "light_seq"]]
    return keep
