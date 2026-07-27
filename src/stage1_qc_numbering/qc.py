"""QC checks flagging malformed sequences before they reach Stage 2+.

Per docs/BUILD_PLAN.md §6 (Stage 1): flag missing conserved cysteines,
out-of-range lengths, and non-standard residues.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .numbering import NumberingResult

STANDARD_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")

# Broad sanity bounds on raw (unaligned) V-domain length. Real VH/VL domains
# are ~95-130 aa; this is intentionally generous so it only catches inputs
# that are clearly not a single antibody variable domain (e.g. a full Fab,
# scFv, or truncated fragment), not borderline-but-valid CDR3 lengths.
MIN_DOMAIN_LENGTH = 70
MAX_DOMAIN_LENGTH = 150

# IMGT unique numbering positions of the two invariant cysteines that form
# the intradomain disulfide bond, conserved across both VH and VL (Raybould
# et al. 2019 use the same IMGT scheme; Lefranc et al. IMGT numbering).
IMGT_CONSERVED_CYSTEINE_POSITIONS = (23, 104)

# A full V-domain's IMGT numbering should reach close to both ends of the
# ~1-128 IMGT range. Mirrors ImmuneBuilder's own internal check
# (ImmuneBuilder/sequence_checks.py: `assert (max(numbers) > 120) and
# (min(numbers) < 8)`) so a truncated/partial sequence (e.g. missing CDR-H3
# and framework 4 -- a real case seen in practice: ANARCI numbers it fine,
# up to IMGT position 117, but ImmuneBuilder's stricter internal assertion
# then raises) is caught here, at Stage 1, with a clear QC flag -- instead
# of as an uncaught AssertionError deep inside Stage 2's ImmuneBuilder call.
IMGT_MIN_POSITION_CEILING = 8  # numbering must start at or before this position
IMGT_MAX_POSITION_FLOOR = 120  # numbering must reach at least this position


def check_non_standard_residues(sequence: str) -> list[str]:
    """Flag any characters outside the 20 standard amino acid codes."""
    bad = sorted(set(sequence) - STANDARD_AMINO_ACIDS)
    if bad:
        return [f"non_standard_residues:{''.join(bad)}"]
    return []


def check_length(sequence: str) -> list[str]:
    """Flag raw sequence lengths outside the plausible V-domain range."""
    n = len(sequence)
    if n < MIN_DOMAIN_LENGTH or n > MAX_DOMAIN_LENGTH:
        return [f"length_out_of_range:{n}"]
    return []


def check_conserved_cysteines(numbered_residues: dict[tuple[int, str], str]) -> list[str]:
    """Flag missing conserved Cys at IMGT positions 23 and 104.

    ``numbered_residues`` maps (imgt_position, insertion_code) -> residue,
    as produced by stage1_qc_numbering.numbering.number_sequence.
    """
    flags = []
    by_position: dict[int, list[str]] = {}
    for (pos, _ins), residue in numbered_residues.items():
        by_position.setdefault(pos, []).append(residue)

    for pos in IMGT_CONSERVED_CYSTEINE_POSITIONS:
        residues_at_pos = by_position.get(pos, [])
        if not residues_at_pos or "C" not in residues_at_pos:
            flags.append(f"missing_conserved_cysteine:{pos}")
    return flags


def check_full_domain_coverage(numbered_residues: dict[tuple[int, str], str]) -> list[str]:
    """Flag numbering that doesn't span close to the full ~1-128 IMGT range
    -- a sequence truncated at either end (most commonly the C-terminus:
    missing CDR-H3/L3 and framework 4) can still number cleanly under ANARCI
    while being unusable for structure prediction (see module docstring).
    """
    if not numbered_residues:
        return ["incomplete_v_domain_coverage"]
    positions = [pos for (pos, _ins) in numbered_residues]
    if min(positions) >= IMGT_MIN_POSITION_CEILING or max(positions) <= IMGT_MAX_POSITION_FLOOR:
        return [f"incomplete_v_domain_coverage:{min(positions)}-{max(positions)}"]
    return []


def run_qc(sequence: str, numbering_result: "NumberingResult | None") -> list[str]:
    """Run all Stage 1 QC checks for one chain and return the combined flag list.

    ``numbering_result`` is None when ANARCI failed to number the sequence
    at all (not recognizable as an antibody variable domain); the conserved-
    cysteine check is skipped in that case since there is no numbering to
    check, but the failure itself is flagged.
    """
    flags = check_non_standard_residues(sequence)
    flags += check_length(sequence)

    if numbering_result is None:
        flags.append("anarci_numbering_failed")
    else:
        flags += check_conserved_cysteines(numbering_result.numbered_residues)
        flags += check_full_domain_coverage(numbering_result.numbered_residues)

    return flags
