"""Stage 5 orchestration: merge Stages 3a/3b/3c/4 outputs with GDPa1 ground
truth, then run the three validation exercises from docs/BUILD_PLAN.md §9:
(2) pooled correlation matrix, (3) scaffold-fold correlation breakdown,
(4) applicability-domain (novelty-bin) correlation breakdown.

This module does the *analysis*, not the heavy per-antibody compute — it
takes already-computed Stage 3a/3b/3c/4 output tables (produced by running
those stages' own pipelines on GDPa1's sequences) as input, consistent
with every other stage's convention of stage N's pipeline consuming stage
N-1's output table rather than re-running earlier stages itself.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .applicability_domain_validation import correlation_by_novelty_bin, summarize_ad_validation
from .correlation_analysis import compute_correlation_matrix
from .gdpa1_data import DEFAULT_GDPA1_PATH, assay_columns_clean, load_gdpa1
from .scaffold_validation import fold_correlation_spread, per_fold_correlation

# Numeric descriptor columns from each Stage 3 sub-stage's output (excludes
# antibody_id and non-numeric/blob columns like Stage 3b's per_residue_scores
# JSON string). Kept as an explicit list rather than "every numeric column"
# so a stray metadata column added later doesn't silently get treated as a
# developability descriptor.
STAGE3A_DESCRIPTOR_COLUMNS = [
    "cdr_length_total",
    "cdr_length_CDR-H1",
    "cdr_length_CDR-H2",
    "cdr_length_CDR-H3",
    "cdr_length_CDR-L1",
    "cdr_length_CDR-L2",
    "cdr_length_CDR-L3",
    "psh",
    "ppc",
    "pnc",
    "sfvcsp",
    "net_heavy_charge",
    "net_light_charge",
    "n_cdr_vicinity_residues",
    "n_salt_bridges",
]
STAGE3B_DESCRIPTOR_COLUMNS = [
    "total_agg_score",
    "avg_agg_score",
    "min_agg_score",
    "max_agg_score",
    "heavy_total_agg_score",
    "heavy_avg_agg_score",
    "light_total_agg_score",
    "light_avg_agg_score",
]
STAGE3C_DESCRIPTOR_COLUMNS = [
    "solubility_score",
    "heavy_solubility_score",
    "light_solubility_score",
]
ALL_DESCRIPTOR_COLUMNS = (
    STAGE3A_DESCRIPTOR_COLUMNS + STAGE3B_DESCRIPTOR_COLUMNS + STAGE3C_DESCRIPTOR_COLUMNS
)

NOVELTY_COLUMN = "novelty_knn_distance"


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def merge_descriptors_and_ground_truth(
    stage3a_df: pd.DataFrame,
    stage3b_df: pd.DataFrame,
    stage3c_df: pd.DataFrame,
    stage4_df: pd.DataFrame,
    gdpa1_df: pd.DataFrame,
) -> pd.DataFrame:
    """Inner-join everything on antibody_id — an antibody only enters the
    benchmark if it has a full set of predicted descriptors, a novelty
    score, and GDPa1 ground truth. Antibodies missing from any one table
    (e.g. failed Stage 1 QC, or a name mismatch against GDPa1) are
    dropped, not silently filled — a partial row would corrupt the
    correlation analysis rather than just being missing from it.
    """
    merged = stage3a_df.merge(stage3b_df, on="antibody_id", how="inner", suffixes=("", "_3b"))
    merged = merged.merge(stage3c_df, on="antibody_id", how="inner", suffixes=("", "_3c"))
    merged = merged.merge(stage4_df, on="antibody_id", how="inner", suffixes=("", "_4"))
    merged = merged.merge(gdpa1_df, on="antibody_id", how="inner", suffixes=("", "_gdpa1"))
    return merged


def run_stage5(
    stage3a_path: str | Path,
    stage3b_path: str | Path,
    stage3c_path: str | Path,
    stage4_path: str | Path,
    output_dir: str | Path,
    gdpa1_path: str | Path = DEFAULT_GDPA1_PATH,
    fold_column: str = "hierarchical_cluster_fold",
    n_novelty_bins: int = 3,
) -> dict[str, pd.DataFrame]:
    stage3a_df = _read_table(stage3a_path)
    stage3b_df = _read_table(stage3b_path)
    stage3c_df = _read_table(stage3c_path)
    stage4_df = _read_table(stage4_path)
    gdpa1_df = load_gdpa1(gdpa1_path)

    merged = merge_descriptors_and_ground_truth(
        stage3a_df, stage3b_df, stage3c_df, stage4_df, gdpa1_df
    )

    assay_cols = assay_columns_clean()

    correlation_matrix = compute_correlation_matrix(merged, ALL_DESCRIPTOR_COLUMNS, assay_cols)

    scaffold_df = per_fold_correlation(merged, ALL_DESCRIPTOR_COLUMNS, assay_cols, fold_column)
    scaffold_spread_df = fold_correlation_spread(scaffold_df)

    ad_df = correlation_by_novelty_bin(
        merged, ALL_DESCRIPTOR_COLUMNS, assay_cols, NOVELTY_COLUMN, n_bins=n_novelty_bins
    )
    ad_summary_df = summarize_ad_validation(ad_df)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    correlation_matrix.to_csv(output_dir / "correlation_matrix.csv", index=False)
    scaffold_df.to_csv(output_dir / "scaffold_fold_correlation.csv", index=False)
    scaffold_spread_df.to_csv(output_dir / "scaffold_fold_spread.csv", index=False)
    ad_df.to_csv(output_dir / "applicability_domain_correlation_by_bin.csv", index=False)
    ad_summary_df.to_csv(output_dir / "applicability_domain_summary.csv", index=False)
    merged.to_csv(output_dir / "merged_descriptors_and_ground_truth.csv", index=False)

    return {
        "merged": merged,
        "correlation_matrix": correlation_matrix,
        "scaffold_fold_correlation": scaffold_df,
        "scaffold_fold_spread": scaffold_spread_df,
        "ad_correlation_by_bin": ad_df,
        "ad_summary": ad_summary_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 5: benchmark predicted descriptors against GDPa1 ground truth."
    )
    parser.add_argument("--stage3a", required=True, help="Stage 3a (TAP-style) output table path")
    parser.add_argument("--stage3b", required=True, help="Stage 3b (Aggrescan3D) output table path")
    parser.add_argument("--stage3c", required=True, help="Stage 3c (solubility) output table path")
    parser.add_argument("--stage4", required=True, help="Stage 4 (novelty score) output table path")
    parser.add_argument("--output-dir", required=True, help="Directory to write benchmark result tables")
    parser.add_argument("--gdpa1", default=str(DEFAULT_GDPA1_PATH), help="Path to the local GDPa1 CSV")
    parser.add_argument(
        "--fold-column",
        default="hierarchical_cluster_fold",
        help="GDPa1 fold column to use for the scaffold-split validation",
    )
    args = parser.parse_args()

    results = run_stage5(
        args.stage3a,
        args.stage3b,
        args.stage3c,
        args.stage4,
        args.output_dir,
        gdpa1_path=args.gdpa1,
        fold_column=args.fold_column,
    )
    n_antibodies = len(results["merged"])
    print(f"Stage 5 complete: {n_antibodies} antibodies benchmarked -> {args.output_dir}")


if __name__ == "__main__":
    main()
