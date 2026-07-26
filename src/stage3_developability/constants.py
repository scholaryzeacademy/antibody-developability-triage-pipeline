"""Constants for Stage 3a (TAP-style panel) and Stage 3c (CamSol-style solubility).

Every value here is either taken verbatim from the relevant paper's
Materials and Methods, from IMGT's own published numbering scheme, or is
a documented assumption where the paper is not fully explicit — see the
comment on each such constant.

Stage 3a (TAP, Raybould et al. 2019 PNAS, PMC6410772) constants are
cross-checked against a real reference example published by the TAP web
tool itself (see tests/fixtures/tap_reference_example.md).

Stage 3c (CamSol-style, Sormanni et al. 2015 J Mol Biol) constants are
taken from the paper's Materials and Methods (Eqs. 1-3, 9) where that
text was directly readable; several linear-combination weights and the
"adapted Wimley-White" hydrophobicity scale live only in the paper's
Supplementary Table S3, which was not accessible — see the CAMSOL_*
section below and solubility_score.py's module docstring for exactly
which pieces are exact vs. documented substitutions.
"""

from __future__ import annotations

# IMGT unique numbering position ranges for the V-DOMAIN (Lefranc et al.;
# https://www.imgt.org/IMGTScientificChart/Numbering/IMGTIGVLsuperfamily.html).
# Same ranges apply to both VH and VL.
IMGT_CDR_RANGES = {
    "CDR1": (27, 38),
    "CDR2": (56, 65),
    "CDR3": (105, 117),
}

# ASSUMPTION (not stated explicitly in the paper's accessible text): "anchor
# residue" is taken to mean the framework residues immediately flanking each
# CDR loop on both sides, which is the standard sense of "anchor" for a loop
# region. We use 2 flanking residues per side; this is a documented
# assumption to be revisited if TAP's own anchor definition surfaces.
CDR_ANCHOR_FLANK_RESIDUES = 2

# "Residues defined as 'surface-exposed' have >=7.5% relative exposure
# across side-chain atoms" (Raybould et al. 2019, Methods).
SURFACE_EXPOSURE_THRESHOLD_PCT = 7.5

# "...every other surface-exposed residue with a heavy atom within a 4-A
# radius" of a CDR/anchor residue is included in the CDR vicinity.
CDR_VICINITY_RADIUS_ANGSTROM = 4.0

# "R1 and R2 are two surface-exposed residues with a closest heavy-atom
# distance, r12, <7.5 A" — the patch-summation cutoff for PSH/PPC/PNC.
PATCH_DISTANCE_CUTOFF_ANGSTROM = 7.5

# "Salt bridges were defined as pairs of lysines/arginines and aspartic
# acids/glutamic acids with a N+-O- distance <=3.2 A."
SALT_BRIDGE_DISTANCE_CUTOFF_ANGSTROM = 3.2

# Formal charge assigned to each residue type at pH 7.4 (Henderson-Hasselbalch,
# pKa 6 for His, rounded to one decimal place). Residues not listed are
# uncharged (Q = 0). Salt-bridged Lys/Arg/Asp/Glu are re-assigned Q = 0
# (see qc note in tap_style_panel.py).
RESIDUE_CHARGE = {
    "ASP": -1.0,
    "GLU": -1.0,
    "LYS": 1.0,
    "ARG": 1.0,
    "HIS": 0.1,
}
POSITIVE_CHARGE_RESIDUES = frozenset({"LYS", "ARG", "HIS"})
NEGATIVE_CHARGE_RESIDUES = frozenset({"ASP", "GLU"})
SALT_BRIDGE_RESIDUES = frozenset({"LYS", "ARG", "ASP", "GLU"})

# Kyte & Doolittle (1982) hydrophobicity scale — the scale TAP's main-text
# results and the reference example use (of the five scales the paper
# tested). Raw scale; normalized to [1, 2] by normalized_hydrophobicity()
# below (see ASSUMPTION there: linear min-max rescaling, since the paper
# doesn't spell out the exact normalization procedure).
KYTE_DOOLITTLE = {
    "ALA": 1.8, "ARG": -4.5, "ASN": -3.5, "ASP": -3.5, "CYS": 2.5,
    "GLN": -3.5, "GLU": -3.5, "GLY": -0.4, "HIS": -3.2, "ILE": 4.5,
    "LEU": 3.8, "LYS": -3.9, "MET": 1.9, "PHE": 2.8, "PRO": -1.6,
    "SER": -0.8, "THR": -0.7, "TRP": -0.9, "TYR": -1.3, "VAL": 4.2,
}

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

# ---------------------------------------------------------------------------
# Stage 3c — CamSol-style intrinsic solubility (Sormanni et al. 2015 JMB,
# https://doi.org/10.1016/j.jmb.2014.09.026). See solubility_score.py.
# ---------------------------------------------------------------------------

# Eq. (2): smoothing window is "seven residues", i.e. i-3..i+3.
CAMSOL_WINDOW_HALF_WIDTH = 3

# Eq. (3): I_i^gk = sum_{j=-5}^{5} exp(-j^4 / CAMSOL_GATEKEEPER_EXP_DIVISOR) * C_{i+j}
# ASSUMPTION: the divisor (202 in the source PDF) was extracted via PDF/vision
# OCR of a rendered equation image, not machine-readable text — superscript/
# subscript OCR on this kind of figure is error-prone. The resulting decay
# curve is smooth and monotonic (weight ~1.0 at j=0 down to ~0.045 at j=+-5),
# which is qualitatively sensible for a locally-decaying kernel, but this
# specific numeral should be re-verified against the primary PDF if exact
# fidelity to the paper matters.
CAMSOL_GATEKEEPER_RADIUS = 5
CAMSOL_GATEKEEPER_EXP_DIVISOR = 202.0

# Eq. (1) linear-combination weights (a_H, a_C, a_alpha, a_beta) and Eq. (2)'s
# (a_pat, a_gk) are given in the paper's Supplementary Table S3, which was
# not accessible (paywalled ScienceDirect supplementary file). Rather than
# fabricate numbers, we use unit weight on hydrophobicity and charge (the
# two terms we do implement) and omit the alpha-helix/beta-strand propensity
# terms and the I_pat pattern-correction term entirely (equivalent to
# a_alpha = a_beta = a_pat = 0) — see solubility_score.py module docstring.
# ASSUMPTION, clearly flagged: not from the paper.
CAMSOL_WEIGHT_HYDROPHOBICITY = 1.0
CAMSOL_WEIGHT_CHARGE = 1.0
CAMSOL_WEIGHT_GATEKEEPER = 1.0

# Eq. (9): S_P = (1/N) * sum_i { S_i if |S_i| > threshold else 0 }.
CAMSOL_SOLUBILITY_THRESHOLD = 0.7

# Random-polypeptide rescaling ("the solubility profiles are rescaled so
# that a random polypeptide yields a profile with mean 0 and standard
# deviation 1"): rather than use the paper's own (also-inaccessible)
# reported mu_random/sigma_random, we derive them ourselves by literally
# running the described procedure — generating random sequences and
# computing their raw-profile mean/std — which is faithful to the
# *procedure* even though our numeric constants won't exactly match the
# paper's (different random sequences, same method). See
# solubility_score.py:_random_polypeptide_normalization().
CAMSOL_RANDOM_SEQUENCE_COUNT = 500
CAMSOL_RANDOM_SEQUENCE_LENGTH = 120  # ~typical single Ig domain length
CAMSOL_RANDOM_SEED = 20150130  # arbitrary but fixed, for reproducibility
