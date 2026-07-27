"""Descriptor-vs-descriptor correlation (redundancy) analysis.

Every other correlation this project computes is descriptor-vs-assay
(does a predicted descriptor track a measured developability property?
— correlation_analysis.py, used by Stage 5's headline benchmarking
result). This module answers a different question: do our own predicted
descriptors correlate strongly with *each other* — e.g. is PSH nearly
redundant with total_agg_score, or does the liability scan's oxidation
count just track CDR-H3 length? A cohort of "13 independent developability
signals" is a much weaker credibility claim than it sounds if half of them
are actually measuring the same underlying thing; this is the check that
finds out, using the exact same Spearman-with-CI machinery
(spearman_with_ci) already validated and used for the assay correlations,
just applied descriptor-to-descriptor instead of descriptor-to-assay.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .correlation_analysis import spearman_with_ci

# |rho| at or above this is flagged as a "highly redundant" pair -- the
# same threshold conventionally used in feature-selection literature for
# "these two variables are largely measuring the same thing" (e.g.
# variance-inflation-factor guidance commonly cites |r| > 0.7-0.8 as the
# point multicollinearity becomes a practical concern).
HIGH_REDUNDANCY_THRESHOLD = 0.7


def compute_descriptor_correlation_matrix(
    merged_df: pd.DataFrame, descriptor_columns: list[str], confidence: float = 0.95
) -> pd.DataFrame:
    """Every unique (descriptor_a, descriptor_b) pair's Spearman correlation
    (upper triangle only, a descriptor is never correlated against
    itself) — long-format, matching compute_correlation_matrix's own
    column layout so downstream code (Stage 6's heatmap chart) can reuse
    the same rendering path.
    """
    rows = []
    for descriptor_a, descriptor_b in itertools.combinations(descriptor_columns, 2):
        if descriptor_a not in merged_df.columns or descriptor_b not in merged_df.columns:
            continue
        result = spearman_with_ci(
            merged_df[descriptor_a].to_numpy(), merged_df[descriptor_b].to_numpy(), confidence=confidence
        )
        if result is None:
            rows.append(
                {
                    "descriptor_a": descriptor_a,
                    "descriptor_b": descriptor_b,
                    "n": int((~(merged_df[descriptor_a].isna() | merged_df[descriptor_b].isna())).sum()),
                    "rho": np.nan,
                    "p_value": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                }
            )
        else:
            rows.append(
                {
                    "descriptor_a": descriptor_a,
                    "descriptor_b": descriptor_b,
                    "n": result.n,
                    "rho": result.rho,
                    "p_value": result.p_value,
                    "ci_low": result.ci_low,
                    "ci_high": result.ci_high,
                }
            )
    return pd.DataFrame(rows)


def flag_redundant_pairs(
    descriptor_correlation_df: pd.DataFrame, threshold: float = HIGH_REDUNDANCY_THRESHOLD
) -> pd.DataFrame:
    """Pairs whose |rho| meets or exceeds ``threshold``, sorted by |rho|
    descending — the "these might be measuring the same thing" shortlist,
    not the full matrix.
    """
    valid = descriptor_correlation_df.dropna(subset=["rho"]).copy()
    valid["abs_rho"] = valid["rho"].abs()
    flagged = valid[valid["abs_rho"] >= threshold]
    return flagged.sort_values("abs_rho", ascending=False).drop(columns=["abs_rho"]).reset_index(drop=True)
