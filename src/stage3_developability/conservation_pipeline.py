"""Stage 3j orchestration: Stage 1 numbering -> residue conservation table.

Sequence-only, like Stage 3d -- reuses liability_pipeline.py's
``load_qc_passed_chains_with_numbering`` (Stage 1's numbering column parsed
into a per-chain IMGT position list) rather than re-deriving it. The OAS
reference frequency table (oas_repertoire.py) is built once and cached; a
missing cache is built on first use here rather than requiring a separate
manual step, but expect that first call to be slow (see
oas_repertoire.py's module docstring) -- run it once ahead of time
(``python -m src.stage3_developability.oas_repertoire``-style pre-warm, or
just accept the one-time cost on the first Stage 3j run).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .conservation_analysis import ResidueConservation, compute_conservation
from .liability_pipeline import load_qc_passed_chains_with_numbering
from .oas_repertoire import build_oas_reference, load_position_frequencies

COUNT_COLUMNS = ["n_rare_residues_framework", "n_rare_residues_cdr"]


def _residue_to_dict(chain: str, r: ResidueConservation) -> dict:
    return {
        "chain": chain,
        "imgt_position": r.imgt_position,
        "residue": r.residue,
        "cdr": r.cdr,
        "frequency": r.frequency,
        "is_rare": r.is_rare,
    }


def process_antibodies(chains_df: pd.DataFrame, position_frequencies: dict) -> pd.DataFrame:
    """One row per antibody, combining heavy+light chain conservation results
    (mirrors liability_pipeline.py's per-antibody combination of per-chain scans).
    """
    chain_tables = position_frequencies["chains"]
    by_antibody: dict[str, dict] = {}

    for record in chains_df.itertuples(index=False):
        result = compute_conservation(
            record.antibody_id,
            record.chain,
            record.sequence,
            record.imgt_positions,
            chain_tables.get(record.chain, {}),
        )
        entry = by_antibody.setdefault(
            record.antibody_id,
            {
                "antibody_id": record.antibody_id,
                "n_rare_residues_framework": 0,
                "n_rare_residues_cdr": 0,
                "per_residue": [],
            },
        )
        entry["n_rare_residues_framework"] += result.n_rare_residues_framework
        entry["n_rare_residues_cdr"] += result.n_rare_residues_cdr
        entry["per_residue"].extend(_residue_to_dict(record.chain, r) for r in result.per_residue)

    rows = [
        {
            "antibody_id": entry["antibody_id"],
            "n_rare_residues_framework": entry["n_rare_residues_framework"],
            "n_rare_residues_cdr": entry["n_rare_residues_cdr"],
            "per_residue_conservation": json.dumps(entry["per_residue"]),
        }
        for entry in by_antibody.values()
    ]
    return pd.DataFrame(rows)


def write_output(result: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".parquet":
        result.to_parquet(output_path, index=False)
    else:
        result.to_csv(output_path, index=False)


def run_stage3j(stage1_output_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    build_oas_reference()
    position_frequencies = load_position_frequencies()
    chains_df = load_qc_passed_chains_with_numbering(stage1_output_path)
    result = process_antibodies(chains_df, position_frequencies)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3j: residue conservation analysis (OAS-backed).")
    parser.add_argument("--stage1-output", required=True, help="Stage 1 output table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage3j(args.stage1_output, args.output)
    print(f"Stage 3j complete: {len(result)} antibodies profiled -> {args.output}")


if __name__ == "__main__":
    main()
