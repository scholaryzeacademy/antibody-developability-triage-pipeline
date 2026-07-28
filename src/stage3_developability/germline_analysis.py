"""Stage 3h — germline gene assignment.

Identifies the most likely V/J germline genes (and percent identity to
them) for the heavy and light chain, using ANARCI's own built-in
``assign_germline`` capability — no second tool or database dependency:
ANARCI (already a hard Stage 1 dependency for IMGT numbering) ships this
as a flag on the exact same HMM alignment it already runs, so this is a
second ANARCI invocation with one extra argument, not new machinery.

The underlying germline gene reference data ANARCI's own HMMs are built
from is IMGT/GENE-DB data, not ANARCI's own original content — see
LICENSES.md for the license review of that data specifically (distinct
from ANARCI-the-code's own BSD-3-Clause license, already covered).

Germline identity is a well-established humanization/engineering
indicator: a fully human (e.g. phage-display-derived) antibody typically
shows high (>90%) identity to its nearest human V-gene, while a
humanized (grafted-from-another-species) antibody shows comparatively
lower identity, reflecting the framework engineering — confirmed
empirically against this project's own reference fixtures (adalimumab,
fully human: ~93%/97% V-gene identity; trastuzumab, humanized-from-
mouse: ~82%/87%), not just asserted from the literature.
"""

from __future__ import annotations

from dataclasses import dataclass

ALLOWED_SPECIES = ("human", "mouse")


@dataclass(frozen=True)
class ChainGermline:
    species: str | None
    v_gene: str | None
    v_identity: float | None
    j_gene: str | None
    j_identity: float | None
    chain_type: str | None  # "H", "K" (kappa), or "L" (lambda)


def _assign_chain_germline(
    antibody_id: str, sequence: str, allowed_species: tuple[str, ...] = ALLOWED_SPECIES
) -> ChainGermline:
    """``allowed_species`` defaults to this module's own human+mouse search (the
    "what species is this chain closest to" question). Stage 3i (humanness
    analysis) calls this with ``allowed_species=("human",)`` instead, to force
    the *always-vs-human* comparison humanness needs regardless of which
    species the chain's nearest germline actually is -- see
    humanness_analysis.py's module docstring.
    """
    from anarci import anarci

    _numbering, alignment_details, _hit_tables = anarci(
        [(antibody_id, sequence)],
        scheme="imgt",
        allow={"H", "K", "L"},
        assign_germline=True,
        allowed_species=list(allowed_species),
    )
    details_list = alignment_details[0]
    if not details_list:
        return ChainGermline(None, None, None, None, None, None)

    details = details_list[0]
    germlines = details.get("germlines", {})
    v_species_gene, v_identity = germlines.get("v_gene", (None, None))
    j_species_gene, j_identity = germlines.get("j_gene", (None, None))
    v_gene = v_species_gene[1] if v_species_gene else None
    j_gene = j_species_gene[1] if j_species_gene else None

    return ChainGermline(
        species=details.get("species"),
        v_gene=v_gene,
        v_identity=v_identity,
        j_gene=j_gene,
        j_identity=j_identity,
        chain_type=details.get("chain_type"),
    )


@dataclass(frozen=True)
class GermlineResult:
    antibody_id: str
    heavy: ChainGermline
    light: ChainGermline


def compute_germline_assignment(antibody_id: str, heavy_seq: str, light_seq: str) -> GermlineResult:
    heavy = _assign_chain_germline(f"{antibody_id}_H", heavy_seq)
    light = _assign_chain_germline(f"{antibody_id}_L", light_seq)
    return GermlineResult(antibody_id=antibody_id, heavy=heavy, light=light)
