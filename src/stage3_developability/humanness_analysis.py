"""Stage 3i — humanness analysis.

Two independent, complementary humanness signals, both built entirely on
already-license-cleared infrastructure (no new third-party tool or dataset):

1. **Germline-content score** (this module's baseline, computed here): each
   chain's V-gene identity to its nearest *human* germline specifically --
   unlike Stage 3h's germline assignment, which picks whichever of
   {human, mouse} is nearest overall (the right question for "what species
   is this"), this always forces a human comparison (the right question for
   "how human is this"), by calling germline_analysis._assign_chain_germline
   with ``allowed_species=("human",)``. This is the same simplified
   germline-identity approach standard humanization scores (the T20/Z-score
   family, e.g. Gao et al. 2013) use. It covers framework + CDR1/2 (both
   germline-encoded); CDR3 is excluded because it is junctional
   (V(D)J-recombination-generated), not because of a gap in the method --
   no antibody's CDR3, however human, has meaningful "identity to a single
   germline gene".

   Validated against this project's own reference fixtures (same ones
   germline_analysis.py uses): adalimumab (fully human, phage-display-
   derived) scores measurably higher than trastuzumab (humanized from a
   murine antibody) -- see tests/test_stage3.py.

2. **OAS 9-mer prevalence score** ("OASis-style", Prihoda et al. 2022 mAbs
   / BioPhi): the fraction of the antibody's own 9-residue peptide windows
   also observed in a natural human antibody repertoire (a curated OAS
   subset -- see oas_repertoire.py). Unlike the published OASis method
   (which thresholds each peptide as "prevalent" if seen in at least some
   percentage of hundreds of source repertoires), this project's OAS subset
   is only ~10 donor repertoires per chain -- too few for a percentage
   threshold to be meaningful (each repertoire is ~10% of the total). So
   instead of a threshold, ``compute_oasis_style_score`` averages the
   continuous per-peptide prevalence fraction (subjects that peptide was
   seen in / total subjects) across all of the query's 9-mers -- a
   documented, scale-appropriate simplification, not a reimplementation of
   OASis's own exact scoring rule. Needs ``load_ninemer_prevalence`` from
   oas_repertoire.py (built once, cached -- see that module).

Neither signal is a calibrated absolute "human-likeness" percentage --
docs/BUILD_PLAN.md Sec 1.2 is explicit that calibrated clinical risk
scoring is not this project's goal. Stage 6 flags humanness the same
cohort-relative way it flags every other descriptor (risk_summary.py),
not against an invented absolute band.
"""

from __future__ import annotations

from dataclasses import dataclass

from .germline_analysis import ChainGermline, _assign_chain_germline
from .oas_repertoire import sliding_9mers

_HUMAN_ONLY = ("human",)


@dataclass(frozen=True)
class HumannessResult:
    antibody_id: str
    heavy: ChainGermline
    light: ChainGermline
    heavy_v_identity_human: float | None
    light_v_identity_human: float | None
    humanness_score: float | None  # mean of the two chain V-identities-to-human


def compute_humanness(antibody_id: str, heavy_seq: str, light_seq: str) -> HumannessResult:
    heavy = _assign_chain_germline(f"{antibody_id}_H", heavy_seq, allowed_species=_HUMAN_ONLY)
    light = _assign_chain_germline(f"{antibody_id}_L", light_seq, allowed_species=_HUMAN_ONLY)

    heavy_identity = heavy.v_identity
    light_identity = light.v_identity
    if heavy_identity is not None and light_identity is not None:
        score = (heavy_identity + light_identity) / 2.0
    else:
        score = None

    return HumannessResult(
        antibody_id=antibody_id,
        heavy=heavy,
        light=light,
        heavy_v_identity_human=heavy_identity,
        light_v_identity_human=light_identity,
        humanness_score=score,
    )


def _chain_oasis_score(sequence: str, prevalence_table: tuple[dict[str, int], int] | None) -> float | None:
    if prevalence_table is None:
        return None
    prevalence_counts, total_subjects = prevalence_table
    if total_subjects == 0:
        return None
    peptides = sliding_9mers(sequence)
    if not peptides:
        return None
    fractions = [prevalence_counts.get(peptide, 0) / total_subjects for peptide in peptides]
    return sum(fractions) / len(fractions)


def compute_oasis_style_score(
    heavy_seq: str,
    light_seq: str,
    ninemer_tables: dict[str, tuple[dict[str, int], int]],
) -> float | None:
    """``ninemer_tables`` is ``{"heavy": load_ninemer_prevalence("heavy"), "light":
    load_ninemer_prevalence("light")}`` from oas_repertoire.py. Mean of the two
    chains' own mean-peptide-prevalence scores (see module docstring for why
    this averages a continuous prevalence fraction rather than applying
    OASis's own percentage threshold, given the reduced subject count here).
    """
    heavy_score = _chain_oasis_score(heavy_seq, ninemer_tables.get("heavy"))
    light_score = _chain_oasis_score(light_seq, ninemer_tables.get("light"))
    if heavy_score is None or light_score is None:
        return None
    return (heavy_score + light_score) / 2.0
