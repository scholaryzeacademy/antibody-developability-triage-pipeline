"""Stage 3f — structural quality assessment of the predicted Fv structure.

Reuses ImmuneBuilder's own internal validation primitives (atom_radii,
CLASH_CUTOFF, cutoffs, cis_bond — from ImmuneBuilder.refine, already a
hard dependency of Stage 2) rather than reimplementing separate clash/
bond-geometry logic that could silently diverge from what Stage 2's own
refinement step already checks when deciding whether to accept a refined
structure (src/stage2_structure/predictor.py: ImmuneBuilder's own
refine() retries with different restraint strengths until these same
checks pass, or gives up and saves anyway — this stage reports whether
that actually succeeded). Where ImmuneBuilder's own checks are early-exit
booleans (pass/fail on the first violation found), this module
reimplements *counting* variants using the identical geometric criteria,
so the report says how many issues there are, not just whether any
exist.

Ramachandran backbone-torsion outlier flagging is a genuinely new
addition (ImmuneBuilder's refine.py has no phi/psi check) and is
deliberately a coarse, honestly-labeled approximation — three broad
basins around the classic alpha-helix, beta-sheet, and left-handed-alpha
regions with a generous tolerance, not a full density-based
classification like MolProbity's (which is built from a curated
high-resolution crystal structure library this project doesn't have
access to and isn't taking on as a new dependency). Documented as an
approximation, the same convention this project's TAP-style panel and
CamSol-style solubility modules already use for their own simplified
substitutions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser
from ImmuneBuilder.refine import cis_bond, cutoffs

PEPTIDE_BOND_IDEAL_LENGTH = 1.329  # Å — Engh & Huber 1991; same value ImmuneBuilder's bond_check uses
PEPTIDE_BOND_TOLERANCE = 0.1  # Å — same tolerance ImmuneBuilder's bond_check uses
DISULFIDE_SG_SG_MIN_DISTANCE = 1.88  # Å — same disulfide-bond exemption ImmuneBuilder's clash_check uses

# Coarse Ramachandran basin centers + generous radius -- see module
# docstring for why this is an approximation, not a MolProbity-equivalent
# density classification. Centers are the textbook alpha-helix, beta-sheet
# and left-handed-alpha regions.
RAMACHANDRAN_BASINS = {
    "alpha_helix": (-60.0, -45.0),
    "beta_sheet": (-120.0, 120.0),
    "left_handed_alpha": (60.0, 45.0),
}
RAMACHANDRAN_OUTLIER_RADIUS_DEGREES = 60.0


def _load_structure(pdb_path: str | Path):
    return PDBParser(QUIET=True).get_structure("antibody", str(pdb_path))


def _residue_label(residue) -> str:
    _hetflag, resseq, icode = residue.id
    return f"{residue.resname}{resseq}{icode.strip()}"


@dataclass(frozen=True)
class Clash:
    chain_a: str
    residue_a: str
    atom_a: str
    chain_b: str
    residue_b: str
    atom_b: str
    distance: float


def count_clashes(pdb_path: str | Path) -> list[Clash]:
    """Same geometric criterion ImmuneBuilder's own clash_check uses
    (element-pair van der Waals cutoff x CLASH_CUTOFF is baked into the
    imported ``cutoffs`` dict already), just counting every violation
    instead of stopping at the first one.
    """
    structure = _load_structure(pdb_path)
    model = next(structure.get_models())
    heavies = [a for a in model.get_atoms() if a.element != "H"]
    coords = np.array([a.coord for a in heavies])

    from scipy.spatial import cKDTree

    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=max(cutoffs.values()))

    clashes = []
    for i, j in pairs:
        atom_i, atom_j = heavies[i], heavies[j]
        res_i, res_j = atom_i.get_parent(), atom_j.get_parent()
        if res_i is res_j:
            continue
        names = {atom_i.get_name(), atom_j.get_name()}
        if names == {"C", "N"}:  # peptide bond -- same exemption ImmuneBuilder's own check uses
            continue

        distance = float(np.linalg.norm(atom_i.coord - atom_j.coord))
        if names == {"SG"} and distance > DISULFIDE_SG_SG_MIN_DISTANCE:
            continue

        cutoff = cutoffs.get(atom_i.element + atom_j.element) or cutoffs.get(atom_j.element + atom_i.element)
        if cutoff is None or distance >= cutoff:
            continue

        chain_i, chain_j = res_i.get_parent(), res_j.get_parent()
        clashes.append(
            Clash(
                chain_a=chain_i.id,
                residue_a=_residue_label(res_i),
                atom_a=atom_i.get_name(),
                chain_b=chain_j.id,
                residue_b=_residue_label(res_j),
                atom_b=atom_j.get_name(),
                distance=distance,
            )
        )
    return clashes


@dataclass(frozen=True)
class PeptideBondOutlier:
    chain: str
    residue_before: str
    residue_after: str
    length: float


def check_peptide_bond_lengths(pdb_path: str | Path) -> list[PeptideBondOutlier]:
    """Counting variant of ImmuneBuilder's bond_check (peptide C-N bond
    length only, "as the rest should be correct as they are hard coded" —
    ImmuneBuilder's own comment, since ideal bond lengths are baked into
    OpenMM's force field for everything else)."""
    structure = _load_structure(pdb_path)
    model = next(structure.get_models())
    outliers = []
    for chain in model:
        residues = list(chain)
        for i in range(len(residues) - 1):
            try:
                c_atom = residues[i]["C"]
                n_atom = residues[i + 1]["N"]
            except KeyError:
                continue
            length = float(np.linalg.norm(c_atom.coord - n_atom.coord))
            if abs(length - PEPTIDE_BOND_IDEAL_LENGTH) > PEPTIDE_BOND_TOLERANCE:
                outliers.append(
                    PeptideBondOutlier(
                        chain=chain.id,
                        residue_before=_residue_label(residues[i]),
                        residue_after=_residue_label(residues[i + 1]),
                        length=length,
                    )
                )
    return outliers


@dataclass(frozen=True)
class CisPeptideBond:
    chain: str
    residue_before: str
    residue_after: str  # the cis bond is between residue_before's C and residue_after's N


def check_cis_peptide_bonds(pdb_path: str | Path) -> list[CisPeptideBond]:
    """Counting variant of ImmuneBuilder's cis_check (proline excluded --
    cis-proline is a known, common, non-pathological conformation)."""
    structure = _load_structure(pdb_path)
    model = next(structure.get_models())
    outliers = []
    for chain in model:
        residues = list(chain)
        for i in range(1, len(residues)):
            if residues[i].resname == "PRO":
                continue
            try:
                p0 = residues[i - 1]["CA"].coord
                p1 = residues[i - 1]["C"].coord
                p2 = residues[i]["N"].coord
                p3 = residues[i]["CA"].coord
            except KeyError:
                continue
            if cis_bond(p0, p1, p2, p3):
                outliers.append(
                    CisPeptideBond(
                        chain=chain.id,
                        residue_before=_residue_label(residues[i - 1]),
                        residue_after=_residue_label(residues[i]),
                    )
                )
    return outliers


def _dihedral_degrees(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return math.degrees(math.atan2(y, x))


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


@dataclass(frozen=True)
class RamachandranOutlier:
    chain: str
    residue: str
    phi: float
    psi: float


def find_ramachandran_outliers(pdb_path: str | Path) -> list[RamachandranOutlier]:
    """Flags residues whose backbone phi/psi falls outside a generous
    radius of every classic allowed-region basin center — see module
    docstring: a coarse approximation, not a density-based classification.

    Glycine and proline are skipped, not just tolerated with the same
    basins as everything else: real Ramachandran analysis (MolProbity,
    PROCHECK) uses separate reference distributions for Gly/Pro because
    their actual allowed regions are genuinely different (glycine has no
    side chain and a much wider allowed region including areas forbidden
    to other residues; proline's ring geometry fixes phi near -60 deg but
    lets psi range more freely) — confirmed empirically before shipping
    this: an unfiltered first pass on a real refined structure flagged
    ~90% Gly/Pro "outliers" that are routine, expected conformations for
    those two residue types, not real quality problems. This module
    doesn't implement separate Gly/Pro reference regions, so it reports
    nothing for them rather than a misleading false-positive rate.
    """
    structure = _load_structure(pdb_path)
    model = next(structure.get_models())
    outliers = []
    for chain in model:
        residues = list(chain)
        for i in range(1, len(residues) - 1):
            if residues[i].resname in ("GLY", "PRO"):
                continue
            try:
                c_prev = residues[i - 1]["C"].coord
                n = residues[i]["N"].coord
                ca = residues[i]["CA"].coord
                c = residues[i]["C"].coord
                n_next = residues[i + 1]["N"].coord
            except KeyError:
                continue
            phi = _dihedral_degrees(c_prev, n, ca, c)
            psi = _dihedral_degrees(n, ca, c, n_next)
            if any(
                _angle_diff(phi, basin_phi) <= RAMACHANDRAN_OUTLIER_RADIUS_DEGREES
                and _angle_diff(psi, basin_psi) <= RAMACHANDRAN_OUTLIER_RADIUS_DEGREES
                for basin_phi, basin_psi in RAMACHANDRAN_BASINS.values()
            ):
                continue
            outliers.append(
                RamachandranOutlier(chain=chain.id, residue=_residue_label(residues[i]), phi=phi, psi=psi)
            )
    return outliers


@dataclass(frozen=True)
class StructuralQualityResult:
    antibody_id: str
    n_clashes: int
    n_peptide_bond_outliers: int
    n_cis_peptide_bonds: int
    n_ramachandran_outliers: int
    clashes: list[Clash]
    peptide_bond_outliers: list[PeptideBondOutlier]
    cis_peptide_bonds: list[CisPeptideBond]
    ramachandran_outliers: list[RamachandranOutlier]


def compute_structural_quality(antibody_id: str, pdb_path: str | Path) -> StructuralQualityResult:
    clashes = count_clashes(pdb_path)
    bond_outliers = check_peptide_bond_lengths(pdb_path)
    cis_bonds = check_cis_peptide_bonds(pdb_path)
    rama_outliers = find_ramachandran_outliers(pdb_path)
    return StructuralQualityResult(
        antibody_id=antibody_id,
        n_clashes=len(clashes),
        n_peptide_bond_outliers=len(bond_outliers),
        n_cis_peptide_bonds=len(cis_bonds),
        n_ramachandran_outliers=len(rama_outliers),
        clashes=clashes,
        peptide_bond_outliers=bond_outliers,
        cis_peptide_bonds=cis_bonds,
        ramachandran_outliers=rama_outliers,
    )
