"""Stage 2 orchestration: QC-passed antibodies -> predicted structures + confidence table.

Reads the Stage 1 output table, predicts a structure for every antibody
that passed QC on both chains, writes one PDB per antibody plus a summary
table (antibody_id, pdb_path, mean_error, per-residue error JSON) keyed by
antibody ID, matching the shared intermediate-format convention
(docs/BUILD_PLAN.md §3).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .io import load_qc_passed_antibodies
from .predictor import predict_structure


def process_antibodies(df: pd.DataFrame, pdb_output_dir: str | Path) -> pd.DataFrame:
    """Predict a structure for every row of ``df`` (antibody_id, heavy_seq, light_seq)."""
    rows = []
    for record in df.itertuples(index=False):
        result = predict_structure(
            record.antibody_id, record.heavy_seq, record.light_seq, pdb_output_dir
        )
        rows.append(
            {
                "antibody_id": result.antibody_id,
                "pdb_path": str(result.pdb_path),
                "mean_error_estimate": result.mean_error,
                "per_residue_error_estimate": json.dumps(result.per_residue_error),
            }
        )
    return pd.DataFrame(rows)


def write_output(result: pd.DataFrame, summary_output_path: str | Path) -> None:
    summary_output_path = Path(summary_output_path)
    summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_output_path.suffix.lower() == ".parquet":
        result.to_parquet(summary_output_path, index=False)
    else:
        result.to_csv(summary_output_path, index=False)


def run_stage2(
    stage1_output_path: str | Path,
    pdb_output_dir: str | Path,
    summary_output_path: str | Path,
) -> pd.DataFrame:
    df = load_qc_passed_antibodies(stage1_output_path)
    result = process_antibodies(df, pdb_output_dir)
    write_output(result, summary_output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2: structure prediction (ABodyBuilder2 / ImmuneBuilder)."
    )
    parser.add_argument("--stage1-output", required=True, help="Stage 1 output table path")
    parser.add_argument("--pdb-output-dir", required=True, help="Directory to write per-antibody PDB files")
    parser.add_argument("--summary-output", required=True, help="Summary table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage2(args.stage1_output, args.pdb_output_dir, args.summary_output)
    print(f"Stage 2 complete: {len(result)} structures predicted -> {args.pdb_output_dir}")


if __name__ == "__main__":
    main()
