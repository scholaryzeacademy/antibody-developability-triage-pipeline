"""Does the Stage 4 novelty score actually predict where our own
descriptor predictions are less trustworthy? — docs/BUILD_PLAN.md §9.4,
"the key novel contribution": "bin antibodies by novelty score and show
whether prediction-vs-ground-truth correlation degrades in the
highest-novelty bin. If it doesn't, say so plainly in the write-up; a
negative result here is still a genuinely useful, honest finding."

Since our descriptors don't share units with the GDPa1 assays (e.g. PSH
isn't measured in the same units as HIC), "prediction error" per
antibody isn't directly defined the way it would be for a same-unit
regression; instead we operationalize this exactly as BUILD_PLAN
describes — bin by novelty score, and compare correlation *strength*
(not a per-antibody error) between bins, using every descriptor/assay
pair's Spearman rho computed separately within each bin.
"""

from __future__ import annotations

import pandas as pd

from .correlation_analysis import compute_correlation_matrix


def bin_by_novelty(
    merged_df: pd.DataFrame, novelty_column: str, n_bins: int = 3, labels: list[str] | None = None
) -> pd.DataFrame:
    """Adds a `novelty_bin` column (quantile-based, so each bin has a
    roughly equal number of antibodies) to a copy of ``merged_df``.
    """
    labels = labels or [f"bin_{i}" for i in range(n_bins)]
    df = merged_df.copy()
    df["novelty_bin"] = pd.qcut(df[novelty_column], q=n_bins, labels=labels, duplicates="drop")
    return df


def correlation_by_novelty_bin(
    merged_df: pd.DataFrame,
    descriptor_columns: list[str],
    assay_columns: list[str],
    novelty_column: str,
    n_bins: int = 3,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Full (descriptor, assay) correlation matrix computed separately
    within each novelty-score bin, tagged by a "novelty_bin" column
    (bins ordered low -> high novelty via pandas' categorical ordering
    from qcut, lowest-novelty first).
    """
    binned = bin_by_novelty(merged_df, novelty_column, n_bins=n_bins)

    results = []
    for bin_label, group in binned.groupby("novelty_bin", observed=True):
        bin_result = compute_correlation_matrix(group, descriptor_columns, assay_columns, confidence)
        bin_result.insert(0, "novelty_bin", str(bin_label))
        results.append(bin_result)
    return pd.concat(results, ignore_index=True)


def summarize_ad_validation(by_bin_df: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute rho per novelty bin, averaged across every
    (descriptor, assay) pair with a defined correlation — the headline
    number for "does correlation strength degrade at high novelty".
    Bins are already ordered low -> high novelty (see
    correlation_by_novelty_bin); a declining trend across rows here is
    the signal BUILD_PLAN §9.4 is asking us to check for.
    """
    valid = by_bin_df.dropna(subset=["rho"])
    summary = (
        valid.assign(abs_rho=valid["rho"].abs())
        .groupby("novelty_bin", observed=True)["abs_rho"]
        .agg(mean_abs_rho="mean", n_pairs="count")
        .reset_index()
    )
    return summary
