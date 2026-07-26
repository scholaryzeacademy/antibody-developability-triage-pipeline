"""Constants for the TAP-style descriptor panel (Raybould et al. 2019, PNAS).

Every value here is either taken verbatim from the paper's Materials and
Methods (PMC6410772), from IMGT's own published numbering scheme, or is a
documented assumption where the paper is not fully explicit — see the
comment on each such constant. Cross-checked against a real reference
example published by the TAP web tool itself (see
tests/fixtures/tap_reference_example.md) before trusting these numbers.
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
