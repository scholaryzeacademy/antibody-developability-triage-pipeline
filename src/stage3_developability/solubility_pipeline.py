"""Stage 3c orchestration: QC-passed sequences -> CamSol-style solubility table.

Unlike Stage 3a/3b, this stage is sequence-only (CamSol *intrinsic* needs
no structure — docs/BUILD_PLAN.md §6 Stage 3c) and so reads directly from
Stage 1's output rather than Stage 2's. Reuses Stage 2's QC-passed-pair
loader (same input contract: antibody_id/heavy_seq/light_seq for
antibodies that passed QC on both chains) rather than duplicating it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.stage2_structure.io import load_qc_passed_antibodies

from .solubility_score import compute_solubility


def process_antibodies(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the CamSol-style solubility score for every antibody in ``df``."""
    rows = []
    for record in df.itertuples(index=False):
        result = compute_solubility(record.antibody_id, record.heavy_seq, record.light_seq)
        rows.append(
            {
                "antibody_id": result.antibody_id,
                "solubility_score": result.overall_score,
                "heavy_solubility_score": result.heavy_score,
                "light_solubility_score": result.light_score,
                # Per-residue smoothed profile (one value per sequence
                # position, same order as heavy_seq/light_seq) -- the
                # aggregate scores above are just this profile's own
                # aggregation (see solubility_score.py:_aggregate). Kept as
                # a JSON blob, same convention as Stage 3b's
                # per_residue_scores column, for Stage 6's hotspot mapping.
                "heavy_solubility_profile": json.dumps(result.heavy_profile),
                "light_solubility_profile": json.dumps(result.light_profile),
            }
        )
    return pd.DataFrame(rows)


def write_output(result: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".parquet":
        result.to_parquet(output_path, index=False)
    else:
        result.to_csv(output_path, index=False)


def run_stage3c(stage1_output_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    df = load_qc_passed_antibodies(stage1_output_path)
    result = process_antibodies(df)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3c: CamSol-style intrinsic solubility score."
    )
    parser.add_argument("--stage1-output", required=True, help="Stage 1 output table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage3c(args.stage1_output, args.output)
    print(f"Stage 3c complete: {len(result)} antibodies profiled -> {args.output}")


if __name__ == "__main__":
    main()
