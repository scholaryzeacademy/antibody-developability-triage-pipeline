"""Stage 3d — sequence liability motif scanning.

Sequence-only (no structure needed, like Stage 3c) — reads Stage 1's IMGT
numbering (already computed, not re-derived here) purely to tag each hit
with its IMGT position and CDR membership (via the same IMGT_CDR_RANGES
Stage 3a uses), not to re-run ANARCI.

Motif rules are well-established, multi-source consensus antibody-
engineering heuristics — not one single paper's proprietary method, so
cited generally rather than to one source:
  - Deamidation (Asn, N-X): reactivity is governed mainly by the
    flexibility/size of the following residue. NG (highest risk), NS, NT,
    NH, NA is the standard ranking (Robinson & Robinson, 2001, PNAS
    98:4367; Wakankar & Borchardt, 2006, J Pharm Sci 95:2321).
  - Isomerization (Asp, D-X): succinimide-formation kinetics follow an
    analogous ranking — DG (highest), DD, DS, DH, DT (Wakankar & Borchardt
    2006; Vlasak & Ionescu, 2011, mAbs 3:253 "Fragmentation of monoclonal
    antibodies").
  - Oxidation: solvent-exposed Met/Trp are the classic oxidation-prone
    residues (Vlasak & Ionescu 2011). This sequence-only scan can't
    determine solvent exposure directly, so CDR-region hits (more likely
    surface-exposed and functionally relevant) are flagged at higher
    severity than framework hits, rather than either suppressing framework
    hits entirely or treating them identically.
  - N-linked glycosylation sequon: N-X-S/T, X != Proline — the canonical
    consensus sequence (Kornfeld & Kornfeld, 1985, Annu Rev Biochem 54:631).
  - Unpaired cysteine: any Cys outside the two canonical conserved IMGT
    positions (23, 104) that form the intradomain disulfide (see Stage 1's
    qc.py) — an unpaired free thiol is a well-known aggregation/mispairing
    risk factor.

None of this requires a new dataset or third-party tool — pure regex/table
lookup over the sequence and Stage 1's own numbering output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .constants import IMGT_CDR_RANGES

DEAMIDATION_MOTIF_RISK = {
    "NG": "high",
    "NS": "medium",
    "NT": "medium",
    "NH": "low",
    "NA": "low",
}
ISOMERIZATION_MOTIF_RISK = {
    "DG": "high",
    "DD": "medium",
    "DS": "medium",
    "DH": "low",
    "DT": "low",
}
OXIDATION_RESIDUES = frozenset({"M", "W"})
CONSERVED_CYSTEINE_IMGT_POSITIONS = (23, 104)

_LEADING_DIGITS_RE = re.compile(r"(\d+)")


@dataclass(frozen=True)
class LiabilityHit:
    liability_type: str  # deamidation | isomerization | oxidation | n_glycosylation | unpaired_cysteine
    motif: str
    sequence_index: int  # 0-indexed position in the raw (chain) sequence
    imgt_position: str | None  # e.g. "111A"; None if this position wasn't numbered
    cdr: str | None  # "CDR1" / "CDR2" / "CDR3" if in a CDR loop, else None
    risk: str  # "high" | "medium" | "low"


def imgt_numeric_position(position_str: str) -> int | None:
    match = _LEADING_DIGITS_RE.match(position_str)
    return int(match.group(1)) if match else None


def cdr_for_position(numeric_position: int | None) -> str | None:
    if numeric_position is None:
        return None
    for cdr_name, (start, end) in IMGT_CDR_RANGES.items():
        if start <= numeric_position <= end:
            return cdr_name
    return None


def scan_liabilities(sequence: str, imgt_positions: list[str] | None = None) -> list[LiabilityHit]:
    """Scan one chain's raw sequence for known developability liability motifs.

    ``imgt_positions``, if given, must be the same length as ``sequence``:
    the IMGT position string (e.g. "27", "111A") for each residue in N-to-C
    order (see liability_pipeline.py for how Stage 1's numbering column is
    turned into this list). Used only to tag each hit's IMGT position/CDR
    membership — the motif scan itself works on the raw sequence regardless
    of whether numbering is available.
    """

    def position_info(i: int) -> tuple[str | None, str | None]:
        if imgt_positions is None or i >= len(imgt_positions):
            return None, None
        pos_str = imgt_positions[i]
        return pos_str, cdr_for_position(imgt_numeric_position(pos_str))

    hits: list[LiabilityHit] = []

    for i in range(len(sequence) - 1):
        dipeptide = sequence[i : i + 2]
        risk = None
        liability_type = None
        if dipeptide[0] == "N" and dipeptide in DEAMIDATION_MOTIF_RISK:
            liability_type, risk = "deamidation", DEAMIDATION_MOTIF_RISK[dipeptide]
        elif dipeptide[0] == "D" and dipeptide in ISOMERIZATION_MOTIF_RISK:
            liability_type, risk = "isomerization", ISOMERIZATION_MOTIF_RISK[dipeptide]
        if liability_type:
            pos_str, cdr = position_info(i)
            hits.append(LiabilityHit(liability_type, dipeptide, i, pos_str, cdr, risk))

    for i in range(len(sequence) - 2):
        tripeptide = sequence[i : i + 3]
        if tripeptide[0] == "N" and tripeptide[1] != "P" and tripeptide[2] in "ST":
            pos_str, cdr = position_info(i)
            hits.append(LiabilityHit("n_glycosylation", tripeptide, i, pos_str, cdr, "high"))

    for i, residue in enumerate(sequence):
        if residue in OXIDATION_RESIDUES:
            pos_str, cdr = position_info(i)
            risk = "medium" if cdr is not None else "low"
            hits.append(LiabilityHit("oxidation", residue, i, pos_str, cdr, risk))

        if residue == "C":
            pos_str, cdr = position_info(i)
            numeric_pos = imgt_numeric_position(pos_str) if pos_str else None
            if numeric_pos not in CONSERVED_CYSTEINE_IMGT_POSITIONS:
                hits.append(LiabilityHit("unpaired_cysteine", "C", i, pos_str, cdr, "high"))

    return sorted(hits, key=lambda h: h.sequence_index)
