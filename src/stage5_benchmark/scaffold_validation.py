"""Scaffold-aware validation split — docs/BUILD_PLAN.md §9.3: "explicitly
check whether correlation strength differs between antibody subfamilies/
scaffolds in the dataset... rather than reporting only a single pooled
correlation number."

Uses GDPa1's own pre-computed hierarchical_cluster_fold assignment
(sequence-similarity-based clustering, not a re-derivation of germline
families ourselves) as the scaffold grouping, per its column
documentation in gdpa1_data.py.
"""

from __future__ import annotations

import pandas as pd

from .correlation_analysis import compute_correlation_matrix


def per_fold_correlation(
    merged_df: pd.DataFrame,
    descriptor_columns: list[str],
    assay_columns: list[str],
    fold_column: str,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Correlation matrix computed once per fold plus once pooled (all
    folds together), tagged by a "fold" column ("pooled" or the fold id)
    so the two are easy to compare side by side.
    """
    pooled = compute_correlation_matrix(merged_df, descriptor_columns, assay_columns, confidence)
    pooled.insert(0, "fold", "pooled")

    per_fold = []
    for fold_value, group in merged_df.groupby(fold_column):
        fold_result = compute_correlation_matrix(group, descriptor_columns, assay_columns, confidence)
        fold_result.insert(0, "fold", str(fold_value))
        per_fold.append(fold_result)

    return pd.concat([pooled] + per_fold, ignore_index=True)


def fold_correlation_spread(per_fold_df: pd.DataFrame) -> pd.DataFrame:
    """For each (descriptor, assay) pair, the range of rho across folds vs.
    the pooled rho — a large spread flags a pair whose apparent
    correlation is driven by one scaffold cluster rather than holding
    consistently across subfamilies (exactly the failure mode §9.3 is
    checking for).
    """
    per_scaffold = per_fold_df[per_fold_df["fold"] != "pooled"]
    spread = (
        per_scaffold.groupby(["descriptor", "assay"])["rho"]
        .agg(fold_rho_min="min", fold_rho_max="max", fold_rho_std="std")
        .reset_index()
    )
    pooled = per_fold_df[per_fold_df["fold"] == "pooled"][["descriptor", "assay", "rho"]].rename(
        columns={"rho": "pooled_rho"}
    )
    merged = spread.merge(pooled, on=["descriptor", "assay"], how="left")
    merged["fold_rho_range"] = merged["fold_rho_max"] - merged["fold_rho_min"]
    return merged.sort_values("fold_rho_range", ascending=False).reset_index(drop=True)
