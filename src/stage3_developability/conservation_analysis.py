"""Stage 3j — residue conservation analysis.

Per-IMGT-position amino-acid frequency, computed once over a natural human
antibody repertoire (a curated OAS subset — see oas_repertoire.py), then for
each query antibody residue, conservation = frequency of its own amino acid
at that IMGT position among reference sequences of the same chain
("heavy"/"light", not kappa/lambda-specific — same bucketing convention as
everywhere else in this project) that have a residue there at all.

Framework vs. CDR is reused from Stage 3d's liability_scan.py
(``imgt_numeric_position``, ``cdr_for_position``, ``IMGT_CDR_RANGES``), not
reimplemented. The framework/CDR distinction matters for interpretation,
not just labeling: a rare *framework* residue is a plausible
mutation-intolerance / stability signal (frameworks are conserved
scaffold, not the antigen-binding surface), while a rare *CDR* residue is
expected and unremarkable — CDRs are hypervariable by biological design,
that's their job. This module reports both counts but only the framework
one feeds Stage 6's cohort-relative risk flag (see risk_summary.py) — CDR
rarity being non-alarming is a documented design choice, not an omission.
"""

from __future__ import annotations

from dataclasses import dataclass

from .liability_scan import cdr_for_position, imgt_numeric_position

# Below this many reference sequences observed at a position, the frequency
# estimate is too noisy to call anything "rare" or "common" -- guards
# against flagging rarely-numbered insertion-code positions on thin
# coverage. Documented assumption (not derived from a paper), same
# "documented, not invented-and-hidden" convention as risk_summary.py's
# percentile-tail constants.
MIN_POSITION_COVERAGE = 20

# A residue observed in less than this fraction of reference sequences at
# its own IMGT position is called "rare". Documented assumption.
RARE_RESIDUE_FREQUENCY_THRESHOLD = 0.10


@dataclass(frozen=True)
class ResidueConservation:
    imgt_position: str
    residue: str
    chain: str  # "heavy" | "light"
    cdr: str | None
    frequency: float | None  # None if coverage at this position is below MIN_POSITION_COVERAGE
    is_rare: bool


@dataclass(frozen=True)
class ConservationResult:
    antibody_id: str
    per_residue: list[ResidueConservation]
    n_rare_residues_framework: int
    n_rare_residues_cdr: int


def _position_frequency(
    position_counts: dict[str, int] | None, residue: str
) -> tuple[float | None, int]:
    if not position_counts:
        return None, 0
    total = sum(position_counts.values())
    if total < MIN_POSITION_COVERAGE:
        return None, total
    return position_counts.get(residue, 0) / total, total


def compute_conservation(
    antibody_id: str,
    chain: str,
    sequence: str,
    imgt_positions: list[str],
    chain_position_frequencies: dict[str, dict[str, int]],
) -> ConservationResult:
    """``imgt_positions`` must be the same length as ``sequence`` (same
    convention as liability_scan.scan_liabilities). ``chain_position_frequencies``
    is ``load_position_frequencies(...)["chains"][chain]`` from
    oas_repertoire.py: ``{imgt_position: {residue: count}}``.
    """
    per_residue = []
    n_rare_framework = 0
    n_rare_cdr = 0

    for residue, position in zip(sequence, imgt_positions):
        numeric_position = imgt_numeric_position(position)
        cdr = cdr_for_position(numeric_position)
        frequency, _coverage = _position_frequency(
            chain_position_frequencies.get(position), residue
        )
        is_rare = frequency is not None and frequency < RARE_RESIDUE_FREQUENCY_THRESHOLD

        per_residue.append(
            ResidueConservation(
                imgt_position=position,
                residue=residue,
                chain=chain,
                cdr=cdr,
                frequency=frequency,
                is_rare=is_rare,
            )
        )
        if is_rare:
            if cdr is None:
                n_rare_framework += 1
            else:
                n_rare_cdr += 1

    return ConservationResult(
        antibody_id=antibody_id,
        per_residue=per_residue,
        n_rare_residues_framework=n_rare_framework,
        n_rare_residues_cdr=n_rare_cdr,
    )
