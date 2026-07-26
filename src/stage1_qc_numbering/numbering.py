"""Thin wrapper around ANARCI for IMGT numbering of a single V-domain.

ANARCI (https://github.com/oxpig/ANARCI) is the numbering tool; this module
adapts its output into the shape the rest of Stage 1 (qc.py, pipeline.py)
expects, and turns "not a recognizable antibody variable domain" into a
``None`` result rather than an exception, since that is itself a QC finding
(see qc.run_qc).
"""

from __future__ import annotations

from dataclasses import dataclass

ALLOWED_CHAIN_TYPES = ("H", "K", "L")


@dataclass(frozen=True)
class NumberingResult:
    chain_type: str  # "H" (heavy), "K" (kappa) or "L" (lambda)
    numbered_residues: dict[tuple[int, str], str]  # (imgt_position, insertion_code) -> residue
    e_value: float | None


def number_sequence(antibody_id: str, sequence: str) -> NumberingResult | None:
    """Run ANARCI (IMGT scheme) on one sequence; None if no domain is found."""
    from anarci import anarci

    numbering, alignment_details, _hit_tables = anarci(
        [(antibody_id, sequence)],
        scheme="imgt",
        allow=set(ALLOWED_CHAIN_TYPES),
    )

    domains = numbering[0]
    if not domains:
        return None

    # A sequence should contain a single V-domain by construction (Stage 1
    # takes pre-split VH/VL input); if ANARCI finds more than one, use the
    # first and rely on downstream QC (length/cysteine checks) to catch
    # anything that looks wrong.
    domain_numbering, _start, _end = domains[0]
    details = alignment_details[0][0]

    numbered_residues = {
        (pos, ins.strip()): residue
        for (pos, ins), residue in domain_numbering
        if residue != "-"
    }

    return NumberingResult(
        chain_type=details["chain_type"],
        numbered_residues=numbered_residues,
        e_value=details.get("evalue"),
    )
