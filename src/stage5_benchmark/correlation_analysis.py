"""Spearman correlation of predicted descriptors against measured assay
values, with confidence intervals — docs/BUILD_PLAN.md §2 Definition of
Done #2 and §9.2: "report the Spearman correlation (and confidence
interval)... reported honestly including any near-zero or negative
correlations."

Computes the *full* cross-correlation matrix (every numeric descriptor we
predict x every GDPa1/Jain assay column) rather than a hand-picked subset
of "expected" pairings — deliberately, per §9.2's warning that "a
suspiciously perfect correlation should be treated as a bug to
investigate, not a result to celebrate": picking only the pairs we expect
to correlate well before looking at the data would bias the reported
result exactly the way that section warns against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class CorrelationResult:
    descriptor: str
    assay: str
    n: int
    rho: float
    p_value: float
    ci_low: float
    ci_high: float


def spearman_with_ci(x: np.ndarray, y: np.ndarray, confidence: float = 0.95) -> CorrelationResult | None:
    """Pairwise-complete Spearman rho, p-value, and a Fisher z-transform
    confidence interval. Returns None if fewer than 4 paired observations
    remain after dropping NaNs (Fisher's approximation needs n > 3, and a
    correlation from 3 or fewer points isn't a meaningful result to report).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    if n <= 3:
        return None
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        # A constant descriptor or assay (e.g. PPC=0 for every antibody in
        # a small subset) has no defined correlation -- report that
        # honestly as "no result" rather than letting scipy emit a
        # ConstantInputWarning and return nan for us to catch below.
        return None

    rho, p_value = stats.spearmanr(x, y)
    if not math.isfinite(rho):
        return None

    # Fisher z-transformation confidence interval (standard approach for
    # Spearman rho; treats it as approximately normally distributed after
    # the atanh transform, valid for the sample sizes here, n up to ~250).
    rho_clamped = min(max(rho, -0.999999), 0.999999)  # atanh is undefined at +-1
    z = math.atanh(rho_clamped)
    se = 1.0 / math.sqrt(n - 3)
    z_crit = stats.norm.ppf(1 - (1 - confidence) / 2)
    ci_low = math.tanh(z - z_crit * se)
    ci_high = math.tanh(z + z_crit * se)

    return CorrelationResult(
        descriptor="",  # filled in by the caller
        assay="",
        n=n,
        rho=float(rho),
        p_value=float(p_value),
        ci_low=ci_low,
        ci_high=ci_high,
    )


def compute_correlation_matrix(
    merged_df: pd.DataFrame,
    descriptor_columns: list[str],
    assay_columns: list[str],
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Every (descriptor, assay) pair's Spearman correlation, long-format.

    ``merged_df`` must contain both the descriptor columns (our predicted
    developability panel) and the assay columns (measured ground truth),
    one row per antibody.
    """
    rows = []
    for descriptor in descriptor_columns:
        for assay in assay_columns:
            result = spearman_with_ci(
                merged_df[descriptor].to_numpy(), merged_df[assay].to_numpy(), confidence=confidence
            )
            if result is None:
                rows.append(
                    {
                        "descriptor": descriptor,
                        "assay": assay,
                        "n": int(
                            (~(merged_df[descriptor].isna() | merged_df[assay].isna())).sum()
                        ),
                        "rho": np.nan,
                        "p_value": np.nan,
                        "ci_low": np.nan,
                        "ci_high": np.nan,
                    }
                )
            else:
                rows.append(
                    {
                        "descriptor": descriptor,
                        "assay": assay,
                        "n": result.n,
                        "rho": result.rho,
                        "p_value": result.p_value,
                        "ci_low": result.ci_low,
                        "ci_high": result.ci_high,
                    }
                )
    return pd.DataFrame(rows)
