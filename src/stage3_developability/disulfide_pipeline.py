"""Stage 3g orchestration: Stage 2 structures -> disulfide bond validation table."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .disulfide_analysis import compute_disulfide_analysis


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def process_antibodies(stage2_summary: pd.DataFrame) -> pd.DataFrame:
    """Compute the disulfide bond validation for every antibody in the Stage 2 summary table."""
    rows = []
    for record in stage2_summary.itertuples(index=False):
        result = compute_disulfide_analysis(record.antibody_id, record.pdb_path)
        rows.append(
            {
                "antibody_id": result.antibody_id,
                "n_disulfide_bonds": result.n_disulfide_bonds,
                "n_canonical_bonds_formed": result.n_canonical_bonds_formed,
                "n_noncanonical_bonds": result.n_noncanonical_bonds,
                "n_unpaired_cysteines": result.n_unpaired_cysteines,
                "n_expected_canonical_missing": len(result.expected_canonical_missing),
                "expected_canonical_missing": json.dumps(result.expected_canonical_missing),
                "disulfide_bond_detail": json.dumps([asdict(b) for b in result.bonds]),
                "unpaired_cysteine_detail": json.dumps([asdict(u) for u in result.unpaired]),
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


def run_stage3g(stage2_summary_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    stage2_summary = _read_table(stage2_summary_path)
    result = process_antibodies(stage2_summary)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3g: disulfide bond geometry validation.")
    parser.add_argument("--stage2-summary", required=True, help="Stage 2 summary table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage3g(args.stage2_summary, args.output)
    n_flagged = int(
        ((result["n_noncanonical_bonds"] > 0) | (result["n_unpaired_cysteines"] > 0)
         | (result["n_expected_canonical_missing"] > 0)).sum()
    )
    print(
        f"Stage 3g complete: {len(result)} antibodies profiled, {n_flagged} with a non-canonical "
        f"bond, unpaired cysteine, or missing expected bond -> {args.output}"
    )


if __name__ == "__main__":
    main()
