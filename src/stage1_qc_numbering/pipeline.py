"""Stage 1 orchestration: load input -> number each chain -> QC -> write table.

Output is a long-format table, one row per (antibody_id, chain), matching
the shared Parquet/CSV-keyed-by-antibody-ID convention used between stages
(docs/BUILD_PLAN.md §3). Downstream stages should filter to ``qc_pass`` rows
before proceeding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .io import load_input
from .numbering import number_sequence
from .qc import run_qc


def _numbering_to_json(numbering_result) -> str | None:
    if numbering_result is None:
        return None
    return json.dumps(
        [
            [f"{pos}{ins}".strip(), residue]
            for (pos, ins), residue in sorted(numbering_result.numbered_residues.items())
        ]
    )


def process_antibodies(df: pd.DataFrame) -> pd.DataFrame:
    """Number and QC every chain of every antibody in ``df``.

    ``df`` must have columns antibody_id, heavy_seq, light_seq (see io.py).
    Returns a long-format DataFrame: one row per (antibody_id, chain).
    """
    rows = []
    for record in df.itertuples(index=False):
        for chain, sequence in (("heavy", record.heavy_seq), ("light", record.light_seq)):
            numbering_result = number_sequence(f"{record.antibody_id}_{chain}", sequence)
            qc_flags = run_qc(sequence, numbering_result)

            rows.append(
                {
                    "antibody_id": record.antibody_id,
                    "chain": chain,
                    "sequence": sequence,
                    "length": len(sequence),
                    "anarci_chain_type": numbering_result.chain_type if numbering_result else None,
                    "numbering": _numbering_to_json(numbering_result),
                    "qc_pass": len(qc_flags) == 0,
                    "qc_flags": ";".join(qc_flags),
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


def run_stage1(input_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    df = load_input(input_path)
    result = process_antibodies(df)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1: sequence QC & IMGT CDR numbering (ANARCI)."
    )
    parser.add_argument("--input", required=True, help="CSV or paired-FASTA input path")
    parser.add_argument(
        "--output", required=True, help="Output table path (.parquet or .csv)"
    )
    args = parser.parse_args()

    result = run_stage1(args.input, args.output)
    n_total = len(result)
    n_pass = int(result["qc_pass"].sum())
    print(f"Stage 1 complete: {n_pass}/{n_total} chains passed QC -> {args.output}")


if __name__ == "__main__":
    main()
