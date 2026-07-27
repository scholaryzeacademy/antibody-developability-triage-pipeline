"""Stage 3f orchestration: Stage 2 structures -> structural quality assessment table."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .structural_quality import compute_structural_quality


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def process_antibodies(stage2_summary: pd.DataFrame) -> pd.DataFrame:
    """Compute the structural quality assessment for every antibody in the Stage 2 summary table."""
    rows = []
    for record in stage2_summary.itertuples(index=False):
        result = compute_structural_quality(record.antibody_id, record.pdb_path)
        rows.append(
            {
                "antibody_id": result.antibody_id,
                "n_clashes": result.n_clashes,
                "n_peptide_bond_outliers": result.n_peptide_bond_outliers,
                "n_cis_peptide_bonds": result.n_cis_peptide_bonds,
                "n_ramachandran_outliers": result.n_ramachandran_outliers,
                "clash_detail": json.dumps([asdict(c) for c in result.clashes]),
                "peptide_bond_outlier_detail": json.dumps([asdict(b) for b in result.peptide_bond_outliers]),
                "cis_peptide_bond_detail": json.dumps([asdict(cb) for cb in result.cis_peptide_bonds]),
                "ramachandran_outlier_detail": json.dumps([asdict(r) for r in result.ramachandran_outliers]),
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


def run_stage3f(stage2_summary_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    stage2_summary = _read_table(stage2_summary_path)
    result = process_antibodies(stage2_summary)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3f: structural quality assessment.")
    parser.add_argument("--stage2-summary", required=True, help="Stage 2 summary table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage3f(args.stage2_summary, args.output)
    n_flagged = int((result[["n_clashes", "n_peptide_bond_outliers", "n_cis_peptide_bonds"]].sum(axis=1) > 0).sum())
    print(
        f"Stage 3f complete: {len(result)} antibodies profiled, {n_flagged} with at least one "
        f"clash/bond-geometry/cis-bond issue -> {args.output}"
    )


if __name__ == "__main__":
    main()
