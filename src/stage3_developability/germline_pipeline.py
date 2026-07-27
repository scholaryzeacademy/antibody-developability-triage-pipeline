"""Stage 3h orchestration: QC-passed sequences -> germline gene assignment table.

Sequence-only, like Stage 3c/3d — reads directly from Stage 1's output
(reusing Stage 2's QC-passed-pair loader) rather than needing a predicted
structure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.stage2_structure.io import load_qc_passed_antibodies

from .germline_analysis import compute_germline_assignment


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def process_antibodies(df: pd.DataFrame) -> pd.DataFrame:
    """Compute germline assignment for every antibody in ``df``."""
    rows = []
    for record in df.itertuples(index=False):
        result = compute_germline_assignment(record.antibody_id, record.heavy_seq, record.light_seq)
        rows.append(
            {
                "antibody_id": result.antibody_id,
                "heavy_germline_species": result.heavy.species,
                "heavy_v_gene": result.heavy.v_gene,
                "heavy_v_identity": result.heavy.v_identity,
                "heavy_j_gene": result.heavy.j_gene,
                "heavy_j_identity": result.heavy.j_identity,
                "light_chain_type": result.light.chain_type,
                "light_germline_species": result.light.species,
                "light_v_gene": result.light.v_gene,
                "light_v_identity": result.light.v_identity,
                "light_j_gene": result.light.j_gene,
                "light_j_identity": result.light.j_identity,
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


def run_stage3h(stage1_output_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    df = load_qc_passed_antibodies(stage1_output_path)
    result = process_antibodies(df)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3h: germline V/J gene assignment (ANARCI).")
    parser.add_argument("--stage1-output", required=True, help="Stage 1 output table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage3h(args.stage1_output, args.output)
    n_assigned = int(result["heavy_v_gene"].notna().sum())
    print(f"Stage 3h complete: {n_assigned}/{len(result)} antibodies got a heavy-chain germline call -> {args.output}")


if __name__ == "__main__":
    main()
