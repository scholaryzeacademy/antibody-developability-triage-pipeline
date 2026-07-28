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
    ("humanness_score", "low_is_risk", "unusually low humanness (germline-content) score relative to this cohort", ""),
    ("n_rare_residues_framework", "high_is_risk", "", "more framework residues rare in the natural human repertoire (cohort-relative)"),
]


@dataclass(frozen=True)
class RiskFlag:
    column: str
    label: str
    value: float
    percentile: float  # this antibody's percentile rank (0-100) within the cohort
    severity: str  # "warning" or "serious" (status palette roles)


def percentile_rank(cohort: pd.Series, value: float) -> float:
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
        pct = percentile_rank(cohort_df[column], value)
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


@dataclass(frozen=True)
class ScorecardResult:
    tier: str  # "Low" | "Medium" | "High"
    rationale: list[str]  # every factor that contributed, shown verbatim in the report


def compute_developability_scorecard(
    flags: list[RiskFlag], liability_risk_counts: dict[str, int] | None = None
) -> ScorecardResult:
    """A transparent Low/Medium/High summary combining two things this
    pipeline already computes independently:
      - cohort-relative outlier flags (flag_outliers above): how unusual
        this antibody's descriptors are vs. the antibodies it was run
        alongside
      - Stage 3d's sequence liability hits (absolute, sequence-only
        findings — deamidation/isomerization/oxidation/glycosylation/
        unpaired-cysteine motifs), if available

    This is *not* a trained or validated risk model — docs/BUILD_PLAN.md
    §1.2 is explicit that calibrated clinical risk prediction is not this
    project's goal. It is a documented, fixed-threshold aggregation of
    signals the pipeline already reports individually elsewhere, and
    every factor that contributed to the tier is always listed alongside
    it (never just the tier alone) — the point of building this instead
    of a single opaque number.

    Thresholds are deliberately conservative about reaching "High": a
    single high-risk liability motif (e.g. one NG deamidation hotspot) is
    common even in approved therapeutics and isn't on its own treated as
    alarming — see liability_scan.py's module docstring. Two or more
    independent serious signals are required for "High".
    """
    liability_risk_counts = liability_risk_counts or {}
    n_serious_flags = sum(1 for f in flags if f.severity == "serious")
    n_warning_flags = sum(1 for f in flags if f.severity == "warning")
    n_high_liability = liability_risk_counts.get("high", 0)
    n_medium_liability = liability_risk_counts.get("medium", 0)

    rationale = []
    if n_serious_flags:
        rationale.append(
            f"{n_serious_flags} cohort-outlier descriptor(s) in the most extreme 5% of this cohort"
        )
    if n_warning_flags:
        rationale.append(
            f"{n_warning_flags} cohort-outlier descriptor(s) outside the typical range (top/bottom quartile)"
        )
    if n_high_liability:
        rationale.append(f"{n_high_liability} high-risk sequence liability motif(s)")
    if n_medium_liability:
        rationale.append(f"{n_medium_liability} medium-risk sequence liability motif(s)")
    if not rationale:
        rationale.append("no cohort-outlier flags and no sequence liability motifs found")

    if n_serious_flags >= 2 or n_high_liability >= 3:
        tier = "High"
    elif n_serious_flags >= 1 or n_high_liability >= 1 or n_warning_flags >= 3:
        tier = "Medium"
    else:
        tier = "Low"

    return ScorecardResult(tier=tier, rationale=rationale)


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
