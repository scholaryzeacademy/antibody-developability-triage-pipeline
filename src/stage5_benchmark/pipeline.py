"""Stage 5 orchestration: merge Stages 3a/3b/3c/4 outputs with GDPa1 ground
truth, then run the validation exercises from docs/BUILD_PLAN.md §9:
(2) pooled correlation matrix, (3) scaffold-fold correlation breakdown,
(4) applicability-domain (novelty-bin) correlation breakdown, and, if the
Jain et al. 2017 supplementary files are available, (5) cross-dataset
consistency — both our own descriptors' correlation with Jain's ground
truth, and a direct GDPa1-vs-Jain agreement check on the 135 antibodies
present in both datasets.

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
from .cross_dataset_consistency import cross_dataset_assay_correlation
from .descriptor_correlation import compute_descriptor_correlation_matrix, flag_redundant_pairs
from .gdpa1_data import DEFAULT_GDPA1_PATH, assay_columns_clean, load_gdpa1
from .jain_data import (
    DEFAULT_SD01_PATH as DEFAULT_JAIN_SD01_PATH,
    DEFAULT_SD02_PATH as DEFAULT_JAIN_SD02_PATH,
    DEFAULT_SD03_PATH as DEFAULT_JAIN_SD03_PATH,
)
from .jain_data import assay_columns_clean as jain_assay_columns_clean
from .jain_data import load_jain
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
# Mirrors src/stage3_developability/liability_pipeline.py's COUNT_COLUMNS --
# duplicated rather than imported, same convention as STAGE3A/B/C above (this
# module reads generic CSV/parquet tables by path and deliberately doesn't
# import stage3_developability's own heavier modules).
STAGE3D_DESCRIPTOR_COLUMNS = [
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
# Mirrors src/stage3_developability/interface_pipeline.py's output columns
# (excludes the interface_hbond_detail JSON blob), same convention as
# STAGE3A/B/C/D above.
STAGE3E_DESCRIPTOR_COLUMNS = [
    "interface_bsa",
    "interface_residues_heavy",
    "interface_residues_light",
    "interface_residues_total",
    "interface_hydrogen_bonds",
]
# Mirrors src/stage3_developability/structural_quality_pipeline.py's output
# columns (excludes the *_detail JSON blobs), same convention as above.
STAGE3F_DESCRIPTOR_COLUMNS = [
    "n_clashes",
    "n_peptide_bond_outliers",
    "n_cis_peptide_bonds",
    "n_ramachandran_outliers",
]
# Mirrors src/stage3_developability/disulfide_pipeline.py's output columns
# (excludes the *_detail JSON blobs and the string-list
# expected_canonical_missing column), same convention as above.
STAGE3G_DESCRIPTOR_COLUMNS = [
    "n_disulfide_bonds",
    "n_canonical_bonds_formed",
    "n_noncanonical_bonds",
    "n_unpaired_cysteines",
    "n_expected_canonical_missing",
]
# Mirrors src/stage3_developability/germline_pipeline.py's *numeric* output
# columns only -- v_gene/j_gene/species/chain_type are categorical strings,
# not correlate-able with Spearman rho, so they're excluded here (still
# reported in full in Stage 6's report card).
STAGE3H_DESCRIPTOR_COLUMNS = [
    "heavy_v_identity",
    "heavy_j_identity",
    "light_v_identity",
    "light_j_identity",
]
ALL_DESCRIPTOR_COLUMNS = (
    STAGE3A_DESCRIPTOR_COLUMNS + STAGE3B_DESCRIPTOR_COLUMNS + STAGE3C_DESCRIPTOR_COLUMNS
)
# Stage 3d (liability scan), Stage 3e (VH-VL interface analysis), Stage 3f
# (structural quality assessment), Stage 3g (disulfide bond validation), and
# Stage 3h (germline assignment) are optional inputs to run_stage5 (added
# after 3a/b/c/4 were already an established contract) -- kept as separate
# lists rather than folded into ALL_DESCRIPTOR_COLUMNS so existing callers
# that don't pass stage3d_path/stage3e_path/stage3f_path/stage3g_path/
# stage3h_path aren't asked for columns that were never merged in.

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
    stage3d_df: pd.DataFrame | None = None,
    stage3e_df: pd.DataFrame | None = None,
    stage3f_df: pd.DataFrame | None = None,
    stage3g_df: pd.DataFrame | None = None,
    stage3h_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Inner-join everything on antibody_id — an antibody only enters the
    benchmark if it has a full set of predicted descriptors, a novelty
    score, and GDPa1 ground truth. Antibodies missing from any one table
    (e.g. failed Stage 1 QC, or a name mismatch against GDPa1) are
    dropped, not silently filled — a partial row would corrupt the
    correlation analysis rather than just being missing from it.

    ``stage3d_df`` (liability scan), ``stage3e_df`` (VH-VL interface
    analysis), ``stage3f_df`` (structural quality), ``stage3g_df``
    (disulfide bond validation), and ``stage3h_df`` (germline assignment)
    are all optional — omitting any reproduces the exact merge/column set
    from before it existed, so existing callers aren't forced to supply
    them.
    """
    merged = stage3a_df.merge(stage3b_df, on="antibody_id", how="inner", suffixes=("", "_3b"))
    merged = merged.merge(stage3c_df, on="antibody_id", how="inner", suffixes=("", "_3c"))
    merged = merged.merge(stage4_df, on="antibody_id", how="inner", suffixes=("", "_4"))
    if stage3d_df is not None:
        merged = merged.merge(stage3d_df, on="antibody_id", how="inner", suffixes=("", "_3d"))
    if stage3e_df is not None:
        merged = merged.merge(stage3e_df, on="antibody_id", how="inner", suffixes=("", "_3e"))
    if stage3f_df is not None:
        merged = merged.merge(stage3f_df, on="antibody_id", how="inner", suffixes=("", "_3f"))
    if stage3g_df is not None:
        merged = merged.merge(stage3g_df, on="antibody_id", how="inner", suffixes=("", "_3g"))
    if stage3h_df is not None:
        merged = merged.merge(stage3h_df, on="antibody_id", how="inner", suffixes=("", "_3h"))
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
    jain_sd01_path: str | Path = DEFAULT_JAIN_SD01_PATH,
    jain_sd02_path: str | Path = DEFAULT_JAIN_SD02_PATH,
    jain_sd03_path: str | Path = DEFAULT_JAIN_SD03_PATH,
    include_jain: bool = True,
    stage3d_path: str | Path | None = None,
    stage3e_path: str | Path | None = None,
    stage3f_path: str | Path | None = None,
    stage3g_path: str | Path | None = None,
    stage3h_path: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    stage3a_df = _read_table(stage3a_path)
    stage3b_df = _read_table(stage3b_path)
    stage3c_df = _read_table(stage3c_path)
    stage4_df = _read_table(stage4_path)
    gdpa1_df = load_gdpa1(gdpa1_path)
    stage3d_df = _read_table(stage3d_path) if stage3d_path is not None else None
    stage3e_df = _read_table(stage3e_path) if stage3e_path is not None else None
    stage3f_df = _read_table(stage3f_path) if stage3f_path is not None else None
    stage3g_df = _read_table(stage3g_path) if stage3g_path is not None else None
    stage3h_df = _read_table(stage3h_path) if stage3h_path is not None else None

    merged = merge_descriptors_and_ground_truth(
        stage3a_df, stage3b_df, stage3c_df, stage4_df, gdpa1_df,
        stage3d_df=stage3d_df, stage3e_df=stage3e_df, stage3f_df=stage3f_df, stage3g_df=stage3g_df,
        stage3h_df=stage3h_df,
    )

    assay_cols = assay_columns_clean()
    descriptor_cols = (
        ALL_DESCRIPTOR_COLUMNS
        + (STAGE3D_DESCRIPTOR_COLUMNS if stage3d_df is not None else [])
        + (STAGE3E_DESCRIPTOR_COLUMNS if stage3e_df is not None else [])
        + (STAGE3F_DESCRIPTOR_COLUMNS if stage3f_df is not None else [])
        + (STAGE3G_DESCRIPTOR_COLUMNS if stage3g_df is not None else [])
        + (STAGE3H_DESCRIPTOR_COLUMNS if stage3h_df is not None else [])
    )

    correlation_matrix = compute_correlation_matrix(merged, descriptor_cols, assay_cols)

    scaffold_df = per_fold_correlation(merged, descriptor_cols, assay_cols, fold_column)
    scaffold_spread_df = fold_correlation_spread(scaffold_df)

    ad_df = correlation_by_novelty_bin(
        merged, descriptor_cols, assay_cols, NOVELTY_COLUMN, n_bins=n_novelty_bins
    )
    ad_summary_df = summarize_ad_validation(ad_df)

    # Redundancy among our own predicted descriptors (descriptor-vs-
    # descriptor, not descriptor-vs-assay) -- a separate question from
    # everything above: not "does this track ground truth" but "is this
    # descriptor actually adding independent information, or just echoing
    # another one we already compute". See descriptor_correlation.py.
    descriptor_correlation_matrix = compute_descriptor_correlation_matrix(merged, descriptor_cols)
    redundant_descriptor_pairs = flag_redundant_pairs(descriptor_correlation_matrix)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    correlation_matrix.to_csv(output_dir / "correlation_matrix.csv", index=False)
    scaffold_df.to_csv(output_dir / "scaffold_fold_correlation.csv", index=False)
    scaffold_spread_df.to_csv(output_dir / "scaffold_fold_spread.csv", index=False)
    ad_df.to_csv(output_dir / "applicability_domain_correlation_by_bin.csv", index=False)
    ad_summary_df.to_csv(output_dir / "applicability_domain_summary.csv", index=False)
    descriptor_correlation_matrix.to_csv(output_dir / "descriptor_correlation_matrix.csv", index=False)
    redundant_descriptor_pairs.to_csv(output_dir / "redundant_descriptor_pairs.csv", index=False)
    merged.to_csv(output_dir / "merged_descriptors_and_ground_truth.csv", index=False)

    results = {
        "merged": merged,
        "descriptor_correlation_matrix": descriptor_correlation_matrix,
        "redundant_descriptor_pairs": redundant_descriptor_pairs,
        "correlation_matrix": correlation_matrix,
        "scaffold_fold_correlation": scaffold_df,
        "scaffold_fold_spread": scaffold_spread_df,
        "ad_correlation_by_bin": ad_df,
        "ad_summary": ad_summary_df,
    }

    jain_paths_exist = all(
        Path(p).exists() for p in (jain_sd01_path, jain_sd02_path, jain_sd03_path)
    )
    if include_jain and jain_paths_exist:
        jain_df = load_jain(jain_sd01_path, jain_sd02_path, jain_sd03_path)

        # §9.5a: do our own predicted descriptors correlate with Jain's
        # independently-measured assays the way they do with GDPa1's?
        jain_merged = stage3a_df.merge(stage3b_df, on="antibody_id", how="inner", suffixes=("", "_3b"))
        jain_merged = jain_merged.merge(stage3c_df, on="antibody_id", how="inner", suffixes=("", "_3c"))
        jain_merged = jain_merged.merge(stage4_df, on="antibody_id", how="inner", suffixes=("", "_4"))
        if stage3d_df is not None:
            jain_merged = jain_merged.merge(stage3d_df, on="antibody_id", how="inner", suffixes=("", "_3d"))
        if stage3e_df is not None:
            jain_merged = jain_merged.merge(stage3e_df, on="antibody_id", how="inner", suffixes=("", "_3e"))
        if stage3f_df is not None:
            jain_merged = jain_merged.merge(stage3f_df, on="antibody_id", how="inner", suffixes=("", "_3f"))
        if stage3g_df is not None:
            jain_merged = jain_merged.merge(stage3g_df, on="antibody_id", how="inner", suffixes=("", "_3g"))
        if stage3h_df is not None:
            jain_merged = jain_merged.merge(stage3h_df, on="antibody_id", how="inner", suffixes=("", "_3h"))
        jain_merged = jain_merged.merge(jain_df, on="antibody_id", how="inner", suffixes=("", "_jain"))
        jain_correlation_matrix = compute_correlation_matrix(
            jain_merged, descriptor_cols, jain_assay_columns_clean()
        )

        # §9.5b: do GDPa1 and Jain agree with *each other* on the antibodies
        # they share, independent of anything this pipeline predicts?
        cross_dataset_df = cross_dataset_assay_correlation(gdpa1_df, jain_df)

        jain_correlation_matrix.to_csv(output_dir / "jain_correlation_matrix.csv", index=False)
        cross_dataset_df.to_csv(output_dir / "gdpa1_jain_cross_dataset_consistency.csv", index=False)
        jain_merged.to_csv(output_dir / "jain_merged_descriptors_and_ground_truth.csv", index=False)

        results["jain_merged"] = jain_merged
        results["jain_correlation_matrix"] = jain_correlation_matrix
        results["gdpa1_jain_cross_dataset_consistency"] = cross_dataset_df
    elif include_jain:
        print(
            "Jain et al. 2017 supplementary files not found; skipping cross-dataset "
            "consistency check (§9.5). See jain_data.py for the expected file paths."
        )

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 5: benchmark predicted descriptors against GDPa1 ground truth."
    )
    parser.add_argument("--stage3a", required=True, help="Stage 3a (TAP-style) output table path")
    parser.add_argument("--stage3b", required=True, help="Stage 3b (Aggrescan3D) output table path")
    parser.add_argument("--stage3c", required=True, help="Stage 3c (solubility) output table path")
    parser.add_argument("--stage4", required=True, help="Stage 4 (novelty score) output table path")
    parser.add_argument(
        "--stage3d",
        default=None,
        help="Optional Stage 3d (liability scan) output table path -- if given, liability "
        "descriptor columns are included in the correlation/scaffold/AD analyses",
    )
    parser.add_argument(
        "--stage3e",
        default=None,
        help="Optional Stage 3e (VH-VL interface analysis) output table path -- if given, "
        "interface descriptor columns are included in the correlation/scaffold/AD analyses",
    )
    parser.add_argument(
        "--stage3f",
        default=None,
        help="Optional Stage 3f (structural quality) output table path -- if given, structural "
        "quality descriptor columns are included in the correlation/scaffold/AD analyses",
    )
    parser.add_argument(
        "--stage3g",
        default=None,
        help="Optional Stage 3g (disulfide bond validation) output table path -- if given, "
        "disulfide descriptor columns are included in the correlation/scaffold/AD analyses",
    )
    parser.add_argument(
        "--stage3h",
        default=None,
        help="Optional Stage 3h (germline assignment) output table path -- if given, germline "
        "identity descriptor columns are included in the correlation/scaffold/AD analyses",
    )
    parser.add_argument("--output-dir", required=True, help="Directory to write benchmark result tables")
    parser.add_argument("--gdpa1", default=str(DEFAULT_GDPA1_PATH), help="Path to the local GDPa1 CSV")
    parser.add_argument(
        "--fold-column",
        default="hierarchical_cluster_fold",
        help="GDPa1 fold column to use for the scaffold-split validation",
    )
    parser.add_argument(
        "--no-jain",
        action="store_true",
        help="Skip the Jain et al. 2017 cross-dataset consistency check (§9.5) even if its files are present",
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
        include_jain=not args.no_jain,
        stage3d_path=args.stage3d,
        stage3e_path=args.stage3e,
        stage3f_path=args.stage3f,
        stage3g_path=args.stage3g,
        stage3h_path=args.stage3h,
    )
    n_antibodies = len(results["merged"])
    print(f"Stage 5 complete: {n_antibodies} antibodies benchmarked -> {args.output_dir}")
    if "jain_merged" in results:
        print(f"  + {len(results['jain_merged'])} antibodies cross-checked against Jain et al. 2017")


if __name__ == "__main__":
    main()
