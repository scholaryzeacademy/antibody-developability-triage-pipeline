"""Stage 3d orchestration: Stage 1 numbering -> sequence liability motif table.

Sequence-only, like Stage 3c — reads directly from Stage 1's output rather
than needing a predicted structure. Unlike Stage 3c, it needs Stage 1's
*numbering* column (not just the QC-passed sequence pair), to tag each
liability hit with its IMGT position and CDR membership, so it reads
Stage 1's raw long-format table directly instead of reusing Stage 2's
io.load_qc_passed_antibodies helper (which discards the numbering column).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .liability_scan import LiabilityHit, scan_liabilities

COUNT_COLUMNS = [
    "n_deamidation_motifs",
    "n_deamidation_motifs_cdr",
    "n_isomerization_motifs",
    "n_isomerization_motifs_cdr",
    "n_oxidation_motifs",
    "n_oxidation_motifs_cdr",
    "n_glycosylation_motifs",
    "n_glycosylation_motifs_cdr",
    "n_unpaired_cysteines",
]


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _imgt_positions_from_numbering_json(numbering_json) -> list[str]:
    if numbering_json is None or (isinstance(numbering_json, float) and pd.isna(numbering_json)):
        return []
    pairs = json.loads(numbering_json)
    return [pos for pos, _residue in pairs]


def load_qc_passed_chains_with_numbering(stage1_output_path: str | Path) -> pd.DataFrame:
    """One row per (antibody_id, chain) for chains that passed Stage 1 QC,
    with the sequence and its parsed IMGT position list.
    """
    long_df = _read_table(stage1_output_path)
    passed = long_df[long_df["qc_pass"]].copy()
    passed["imgt_positions"] = passed["numbering"].apply(_imgt_positions_from_numbering_json)
    return passed[["antibody_id", "chain", "sequence", "imgt_positions"]]


def _hit_to_dict(hit: LiabilityHit, chain: str) -> dict:
    return {
        "chain": chain,
        "liability_type": hit.liability_type,
        "motif": hit.motif,
        "sequence_index": hit.sequence_index,
        "imgt_position": hit.imgt_position,
        "cdr": hit.cdr,
        "risk": hit.risk,
    }


def summarize_hits(hits: list[LiabilityHit]) -> dict:
    def count(liability_type: str, cdr_only: bool = False) -> int:
        return sum(
            1
            for h in hits
            if h.liability_type == liability_type and (not cdr_only or h.cdr is not None)
        )

    return {
        "n_deamidation_motifs": count("deamidation"),
        "n_deamidation_motifs_cdr": count("deamidation", cdr_only=True),
        "n_isomerization_motifs": count("isomerization"),
        "n_isomerization_motifs_cdr": count("isomerization", cdr_only=True),
        "n_oxidation_motifs": count("oxidation"),
        "n_oxidation_motifs_cdr": count("oxidation", cdr_only=True),
        "n_glycosylation_motifs": count("n_glycosylation"),
        "n_glycosylation_motifs_cdr": count("n_glycosylation", cdr_only=True),
        "n_unpaired_cysteines": count("unpaired_cysteine"),
    }


def process_antibodies(chains_df: pd.DataFrame) -> pd.DataFrame:
    """Scan every QC-passed chain and combine heavy+light into one row per antibody."""
    rows = []
    for antibody_id, group in chains_df.groupby("antibody_id"):
        all_hit_dicts = []
        combined_counts = {col: 0 for col in COUNT_COLUMNS}
        for record in group.itertuples(index=False):
            hits = scan_liabilities(record.sequence, record.imgt_positions)
            all_hit_dicts.extend(_hit_to_dict(h, record.chain) for h in hits)
            chain_counts = summarize_hits(hits)
            for col in COUNT_COLUMNS:
                combined_counts[col] += chain_counts[col]

        rows.append(
            {
                "antibody_id": antibody_id,
                **combined_counts,
                "liability_hits": json.dumps(all_hit_dicts),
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


def run_stage3d(stage1_output_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    chains_df = load_qc_passed_chains_with_numbering(stage1_output_path)
    result = process_antibodies(chains_df)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3d: sequence liability motif scanning (deamidation, "
        "isomerization, oxidation, N-glycosylation, unpaired cysteines)."
    )
    parser.add_argument("--stage1-output", required=True, help="Stage 1 output table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage3d(args.stage1_output, args.output)
    n_total_hits = int(sum(result[col].sum() for col in COUNT_COLUMNS))
    print(f"Stage 3d complete: {len(result)} antibodies scanned, {n_total_hits} total liability hits -> {args.output}")


if __name__ == "__main__":
    main()
