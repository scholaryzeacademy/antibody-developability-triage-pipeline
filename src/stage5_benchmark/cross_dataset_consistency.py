"""Cross-dataset consistency check between GDPa1 and Jain et al. 2017 —
docs/BUILD_PLAN.md §9.5: "Compare descriptor distributions and correlation
patterns between GDPa1 and Jain 2017 for any overlapping antibodies or
property types — meaningful divergence here is itself worth reporting,
since it speaks directly to the assay-heterogeneity problem."

135 of Jain's 137 antibodies also appear in GDPa1's 246 (verified) — a
large enough overlap to directly compare the two datasets' *measured*
assay values for the same antibodies, independent of anything this
pipeline predicts. This is a check on the ground-truth data itself: do
two independent industrial platforms agree on the same antibodies'
biophysical properties?

Rather than us deciding by hand which GDPa1 assay "is the same as" which
Jain assay (e.g. assuming HIC retention time means the same thing on both
platforms) — which would bake in our own assumption about assay
equivalence before looking at the data — this computes the full
cross-correlation matrix between every GDPa1 assay and every Jain assay
for the overlapping antibodies, reusing correlation_analysis.py's generic
matrix function. Pairs that turn out to correlate strongly are evidence
of shared measurement of the same underlying property; that's a finding,
not an assumption baked into the code.
"""

from __future__ import annotations

import pandas as pd

from .correlation_analysis import compute_correlation_matrix
from .gdpa1_data import assay_columns_clean as gdpa1_assay_columns
from .jain_data import assay_columns_clean as jain_assay_columns


def merge_overlapping_antibodies(gdpa1_df: pd.DataFrame, jain_df: pd.DataFrame) -> pd.DataFrame:
    """Inner-join GDPa1 and Jain on antibody_id. GDPa1 and Jain assay
    columns use distinct clean names (see gdpa1_data.py/jain_data.py), so
    no suffix collisions occur.
    """
    return gdpa1_df.merge(jain_df, on="antibody_id", how="inner", suffixes=("_gdpa1", "_jain"))


def cross_dataset_assay_correlation(
    gdpa1_df: pd.DataFrame, jain_df: pd.DataFrame, confidence: float = 0.95
) -> pd.DataFrame:
    """Every (GDPa1 assay, Jain assay) pair's Spearman correlation, computed
    only over antibodies present in both datasets.
    """
    merged = merge_overlapping_antibodies(gdpa1_df, jain_df)
    result = compute_correlation_matrix(merged, gdpa1_assay_columns(), jain_assay_columns(), confidence)
    return result.rename(columns={"descriptor": "gdpa1_assay", "assay": "jain_assay"})
