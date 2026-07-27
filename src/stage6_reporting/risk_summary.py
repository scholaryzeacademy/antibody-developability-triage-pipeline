"""Plain-language, cohort-relative risk flags for the Stage 6 report card.

docs/BUILD_PLAN.md §6 calls for a "plain-language risk summary" per
antibody. This pipeline's descriptors are physics/rule-based reimplementations,
not calibrated clinical risk models (§1.2 is explicit that this is not the
goal) — so rather than inventing an absolute risk score, this module flags
descriptors that are *outliers relative to the antibodies actually run
through this pipeline* (the cohort), the same "how does this compare to
other clinical-stage antibodies" logic TAP's own red-flag methodology
(Raybould et al. 2019) uses, just computed against our own cohort instead of
their published reference set. This keeps the summary honest about what it
actually is: a relative comparison, not an absolute developability verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

# Each entry: (column, direction, low_label, high_label)
#   direction="high_is_risk"  -> only the upper tail is flagged
#   direction="low_is_risk"   -> only the lower tail is flagged
#   direction="two_sided"     -> either tail is flagged (TAP-style outlier flag;
#                                 the paper flags antibodies outside the typical
#                                 range in either direction, not just one)
_TWO_SIDED_TAIL = 0.05  # flag outside the 5th/95th percentile, either side
_ONE_SIDED_TAIL = 0.25  # flag beyond the 25th/75th percentile, one side only

DESCRIPTOR_RISK_SPECS = [
    ("psh", "two_sided", "unusually low surface hydrophobic patch (PSH)", "unusually high surface hydrophobic patch (PSH)"),
    ("ppc", "two_sided", "unusually low positive-patch score (PPC)", "unusually high positive-patch score (PPC)"),
    ("pnc", "two_sided", "unusually low negative-patch score (PNC)", "unusually high negative-patch score (PNC)"),
    ("sfvcsp", "two_sided", "unusually low Fv charge symmetry (SFvCSP)", "unusually high Fv charge symmetry (SFvCSP)"),
    ("avg_agg_score", "high_is_risk", "", "higher predicted aggregation propensity (Aggrescan3D)"),
    ("solubility_score", "low_is_risk", "lower predicted intrinsic solubility (CamSol-style)", ""),
    ("novelty_knn_distance", "high_is_risk", "", "higher applicability-domain novelty (further from known therapeutics)"),
]


@dataclass(frozen=True)
class RiskFlag:
    column: str
    label: str
    value: float
    percentile: float  # this antibody's percentile rank (0-100) within the cohort
    severity: str  # "warning" or "serious" (status palette roles)


def _percentile_rank(cohort: pd.Series, value: float) -> float:
    valid = cohort.dropna()
    if len(valid) == 0 or pd.isna(value):
        return float("nan")
    if valid.max() == valid.min():
        # A constant column (every antibody has the same value) has no
        # meaningful percentile rank -- treating it as "0th percentile" would
        # spuriously flag every antibody as an extreme-low outlier (same
        # constant-input edge case correlation_analysis.py already guards
        # against for correlations).
        return float("nan")
    return float((valid < value).sum()) / len(valid) * 100.0


def flag_outliers(cohort_df: pd.DataFrame, antibody_row: pd.Series) -> list[RiskFlag]:
    """Compare one antibody's descriptors against the full cohort (``cohort_df``,
    typically the same benchmarked set the antibody itself is drawn from) and
    return a flag for every descriptor that lands in an extreme tail.
    """
    flags: list[RiskFlag] = []
    for column, direction, low_label, high_label in DESCRIPTOR_RISK_SPECS:
        if column not in cohort_df.columns or column not in antibody_row.index:
            continue
        value = antibody_row[column]
        if pd.isna(value):
            continue
        pct = _percentile_rank(cohort_df[column], value)
        if pd.isna(pct):
            continue

        if direction == "two_sided":
            if pct <= _TWO_SIDED_TAIL * 100:
                flags.append(RiskFlag(column, low_label, float(value), pct, "warning"))
            elif pct >= (1 - _TWO_SIDED_TAIL) * 100:
                flags.append(RiskFlag(column, high_label, float(value), pct, "warning"))
        elif direction == "high_is_risk":
            if pct >= (1 - _ONE_SIDED_TAIL) * 100:
                severity = "serious" if pct >= (1 - _TWO_SIDED_TAIL) * 100 else "warning"
                flags.append(RiskFlag(column, high_label, float(value), pct, severity))
        elif direction == "low_is_risk":
            if pct <= _ONE_SIDED_TAIL * 100:
                severity = "serious" if pct <= _TWO_SIDED_TAIL * 100 else "warning"
                flags.append(RiskFlag(column, low_label, float(value), pct, severity))

    return flags


def summarize_flags(flags: list[RiskFlag]) -> str:
    """One-sentence plain-language summary of the flag list."""
    if not flags:
        return (
            "No descriptors fall in the extreme tails of this benchmark cohort — "
            "this antibody's predicted developability profile looks unremarkable "
            "relative to the other antibodies scored by this pipeline."
        )
    n_serious = sum(1 for f in flags if f.severity == "serious")
    n_total = len(flags)
    if n_serious:
        return (
            f"{n_total} descriptor(s) fall outside the typical range for this cohort, "
            f"including {n_serious} in the most extreme 5% — worth a closer look before "
            "treating this candidate as low-risk."
        )
    return (
        f"{n_total} descriptor(s) fall outside the typical range for this cohort "
        "(top/bottom quartile) — not extreme outliers, but worth noting."
    )
