"""Stage 3c — CamSol-style intrinsic solubility score.

Reimplementation of the CamSol *intrinsic* solubility method (Sormanni,
Aprile & Vendruscolo 2015, J Mol Biol 427:478-490,
https://doi.org/10.1016/j.jmb.2014.09.026) — sequence-only, no structure
required, per docs/BUILD_PLAN.md §6 Stage 3c Option A. The CamSol web
server itself is not used (Option B is a manual cross-check only, never a
pipeline dependency).

What's implemented exactly as published (Materials and Methods, main
text — Eqs. 1, 2, 3, 9):
  - the 7-residue window-smoothing structure of the solubility profile
  - the gatekeeper term's functional form (a distance-weighted sum of
    nearby residues' charge)
  - the final solubility score: average, over the full sequence, of only
    the smoothed per-residue values exceeding +-0.7, after rescaling so a
    random polypeptide has profile mean 0 / std 1

What's a documented substitution or omission, because the paper's Eq. (1)
linear-combination weights and its "adapted Wimley-White" hydrophobicity
scale live only in Supplementary Table S3 (paywalled, not accessible):
  - hydrophobicity uses this project's own verified Kyte-Doolittle table
    (src/stage3_developability/constants.py KYTE_DOOLITTLE, already used
    and cross-checked in Stage 3a) instead of CamSol's adapted
    Wimley-White scale, SIGN-FLIPPED so hydrophobic residues contribute
    negatively (see below)
  - charge uses this project's own pH-7.4 charge table (RESIDUE_CHARGE,
    also shared with Stage 3a), used with its literal sign from Eq. (1)
  - the alpha-helix/beta-strand propensity terms in Eq. (1) are omitted
    (no verified propensity scale available) — equivalent to a_alpha =
    a_beta = 0
  - the I_pat "alternating hydrophobic/hydrophilic pattern" term in Eq.
    (2) is omitted — its formula isn't restated in the main text, only
    cited to two other papers not fetched here — equivalent to a_pat = 0
  - all linear-combination weights we do use (hydrophobicity, charge,
    gatekeeper) default to 1.0, since Table S3's actual values aren't
    available (see constants.py CAMSOL_WEIGHT_*)

On the hydrophobicity sign: the paper states its own convention
explicitly ("increasingly negative profiles represent increasingly
insoluble regions"), so hydrophobic (aggregation-prone) residues must
contribute *negatively*. This is checked, not just assumed: charged
residues (Asp/Glu/Lys/Arg) already sit at the hydrophilic extreme of the
Kyte-Doolittle scale, so this sign choice alone reproduces the paper's
own qualitative finding that inserting charged residues into a poorly
soluble region increases the overall solubility score (Table 1 of the
paper: progressively adding Glu insertions took the gammabody's score
from -0.569 (WT) to -0.399 (EEE), the most soluble variant tested).

Given how much of this is a documented reconstruction rather than a
literal reproduction, treat this module's absolute output values as
indicative, not as CamSol-equivalent numbers — the *relative* ordering
of sequences (more vs. less soluble) is the more defensible use of this
score until Table S3 can be obtained and the exact weights substituted in.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .constants import (
    CAMSOL_GATEKEEPER_EXP_DIVISOR,
    CAMSOL_GATEKEEPER_RADIUS,
    CAMSOL_RANDOM_SEED,
    CAMSOL_RANDOM_SEQUENCE_COUNT,
    CAMSOL_RANDOM_SEQUENCE_LENGTH,
    CAMSOL_SOLUBILITY_THRESHOLD,
    CAMSOL_WEIGHT_CHARGE,
    CAMSOL_WEIGHT_GATEKEEPER,
    CAMSOL_WEIGHT_HYDROPHOBICITY,
    CAMSOL_WINDOW_HALF_WIDTH,
    KYTE_DOOLITTLE,
    RESIDUE_CHARGE,
    THREE_TO_ONE,
)

ONE_TO_THREE = {v: k for k, v in THREE_TO_ONE.items()}
_AMINO_ACIDS_ONE_LETTER = tuple(ONE_TO_THREE.keys())

_KD_MIN = min(KYTE_DOOLITTLE.values())
_KD_MAX = max(KYTE_DOOLITTLE.values())


def hydrophobicity_term(residue: str) -> float:
    """p_i^H: Kyte-Doolittle, min-max normalized to [-1, 1] and sign-flipped
    so hydrophobic residues (high raw KD) contribute negatively (toward
    "insoluble") and hydrophilic residues contribute positively — see
    module docstring for why the sign flip is required and checked.
    """
    raw = KYTE_DOOLITTLE[ONE_TO_THREE[residue]]
    normalized = 2 * (raw - _KD_MIN) / (_KD_MAX - _KD_MIN) - 1  # -> [-1, 1]
    return -normalized


def charge_term(residue: str) -> float:
    """p_i^C: signed charge at neutral pH (literal reading of Eq. (1))."""
    return RESIDUE_CHARGE.get(ONE_TO_THREE[residue], 0.0)


def initial_scores(sequence: str) -> list[float]:
    """Eq. (1), restricted to the two terms we implement:
    s_i = w_H * p_i^H + w_C * p_i^C.
    """
    return [
        CAMSOL_WEIGHT_HYDROPHOBICITY * hydrophobicity_term(r)
        + CAMSOL_WEIGHT_CHARGE * charge_term(r)
        for r in sequence
    ]


def gatekeeper_terms(sequence: str) -> list[float]:
    """Eq. (3): I_i^gk = sum_{j=-5}^{5} exp(-j^4 / D) * C_{i+j}, clipped at
    sequence boundaries (not specified by the paper; our own reasonable choice).
    """
    charges = [charge_term(r) for r in sequence]
    n = len(sequence)
    terms = []
    for i in range(n):
        total = 0.0
        for j in range(-CAMSOL_GATEKEEPER_RADIUS, CAMSOL_GATEKEEPER_RADIUS + 1):
            k = i + j
            if 0 <= k < n:
                weight = math.exp(-(j**4) / CAMSOL_GATEKEEPER_EXP_DIVISOR)
                total += weight * charges[k]
        terms.append(total)
    return terms


def smoothed_profile_unrescaled(sequence: str) -> list[float]:
    """Eq. (2) minus the I_pat term (see module docstring):
    S_i = (1/7) * sum_{j=i-3}^{i+3} s_j + w_gk * I_i^gk, window clipped at
    sequence boundaries (not specified by the paper; our own reasonable choice).
    """
    s = initial_scores(sequence)
    gk = gatekeeper_terms(sequence)
    n = len(sequence)
    half = CAMSOL_WINDOW_HALF_WIDTH
    profile = []
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        window_avg = sum(s[lo:hi]) / (hi - lo)
        profile.append(window_avg + CAMSOL_WEIGHT_GATEKEEPER * gk[i])
    return profile


_random_norm_cache: tuple[float, float] | None = None


def random_polypeptide_normalization() -> tuple[float, float]:
    """(mu_random, sigma_random): derived by actually running the smoothing
    procedure on random sequences, per the paper's described rescaling
    procedure ("rescaled so that a random polypeptide yields a profile
    with mean 0 and standard deviation 1") — our own Monte Carlo estimate
    rather than the paper's (inaccessible) reported constants; faithful to
    the *procedure*, not to their specific random draw. Cached after first
    call (deterministic given CAMSOL_RANDOM_SEED).
    """
    global _random_norm_cache
    if _random_norm_cache is not None:
        return _random_norm_cache

    rng = random.Random(CAMSOL_RANDOM_SEED)
    values: list[float] = []
    for _ in range(CAMSOL_RANDOM_SEQUENCE_COUNT):
        seq = "".join(
            rng.choice(_AMINO_ACIDS_ONE_LETTER) for _ in range(CAMSOL_RANDOM_SEQUENCE_LENGTH)
        )
        values.extend(smoothed_profile_unrescaled(seq))

    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    _random_norm_cache = (mean, math.sqrt(variance))
    return _random_norm_cache


def rescaled_profile(sequence: str) -> list[float]:
    """S_i: smoothed profile rescaled to mean-0/std-1 over a random polypeptide."""
    mu, sigma = random_polypeptide_normalization()
    return [(v - mu) / sigma for v in smoothed_profile_unrescaled(sequence)]


def solubility_score(sequence: str) -> float:
    """Eq. (9): S_P = (1/N) * sum_i { S_i if |S_i| > threshold else 0 }."""
    profile = rescaled_profile(sequence)
    total = sum(s for s in profile if abs(s) > CAMSOL_SOLUBILITY_THRESHOLD)
    return total / len(profile)


@dataclass(frozen=True)
class SolubilityResult:
    antibody_id: str
    overall_score: float
    heavy_score: float
    light_score: float
    heavy_profile: list[float]
    light_profile: list[float]


def compute_solubility(antibody_id: str, heavy_seq: str, light_seq: str) -> SolubilityResult:
    """CamSol-style solubility for one antibody: per-chain scores (each
    chain smoothed/rescaled independently, since heavy and light chains
    aren't covalently contiguous) plus an overall score treating the two
    chains' residues together as "the whole protein" per Eq. (9)'s framing.
    """
    heavy_profile = rescaled_profile(heavy_seq)
    light_profile = rescaled_profile(light_seq)

    def _aggregate(profile: list[float]) -> float:
        return sum(s for s in profile if abs(s) > CAMSOL_SOLUBILITY_THRESHOLD) / len(profile)

    return SolubilityResult(
        antibody_id=antibody_id,
        overall_score=_aggregate(heavy_profile + light_profile),
        heavy_score=_aggregate(heavy_profile),
        light_score=_aggregate(light_profile),
        heavy_profile=heavy_profile,
        light_profile=light_profile,
    )
