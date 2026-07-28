"""Stage 3i orchestration: QC-passed sequences -> humanness score table.

Sequence-only, like Stage 3h -- reads directly from Stage 1's output
(reusing Stage 2's QC-passed-pair loader) rather than needing a predicted
structure.

Adds the OAS 9-mer prevalence score (``oasis_style_score``) as an optional
extra column when a built OAS reference table is available (see
oas_repertoire.py); the germline-identity score always runs since it only
needs ANARCI, already a hard Stage 1 dependency.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.stage2_structure.io import load_qc_passed_antibodies

from .humanness_analysis import compute_humanness, compute_oasis_style_score
from .oas_repertoire import load_ninemer_prevalence, oas_reference_cache_exists


def process_antibodies(df: pd.DataFrame, ninemer_tables: dict | None = None) -> pd.DataFrame:
    """Compute the humanness score for every antibody in ``df``.

    ``ninemer_tables``, if given (``{"heavy": load_ninemer_prevalence("heavy"),
    "light": load_ninemer_prevalence("light")}``), adds the OASis-style
    ``oasis_style_score`` column; omitted (the default), the output matches
    the germline-identity-only schema.
    """
    rows = []
    for record in df.itertuples(index=False):
        result = compute_humanness(record.antibody_id, record.heavy_seq, record.light_seq)
        row = {
            "antibody_id": result.antibody_id,
            "heavy_v_identity_human": result.heavy_v_identity_human,
            "light_v_identity_human": result.light_v_identity_human,
            "humanness_score": result.humanness_score,
        }
        if ninemer_tables is not None:
            row["oasis_style_score"] = compute_oasis_style_score(
                record.heavy_seq, record.light_seq, ninemer_tables
            )
        rows.append(row)
    return pd.DataFrame(rows)


def write_output(result: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".parquet":
        result.to_parquet(output_path, index=False)
    else:
        result.to_csv(output_path, index=False)


def run_stage3i(stage1_output_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    df = load_qc_passed_antibodies(stage1_output_path)
    ninemer_tables = None
    if oas_reference_cache_exists():
        ninemer_tables = {
            "heavy": load_ninemer_prevalence("heavy"),
            "light": load_ninemer_prevalence("light"),
        }
    result = process_antibodies(df, ninemer_tables=ninemer_tables)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3i: humanness analysis.")
    parser.add_argument("--stage1-output", required=True, help="Stage 1 output table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage3i(args.stage1_output, args.output)
    n_scored = int(result["humanness_score"].notna().sum())
    print(f"Stage 3i complete: {n_scored}/{len(result)} antibodies got a humanness score -> {args.output}")


if __name__ == "__main__":
    main()
