"""Stage 3g — disulfide bond geometry validation.

Extends Stage 1's QC (sequence-level: are the two canonical conserved
cysteines *present at all*, see qc.py's check_conserved_cysteines) and
Stage 3d's liability scan (sequence-level: any Cys outside the two
canonical IMGT positions) with real 3D geometry from the predicted
structure (Stage 2): does a canonical disulfide bond actually *form*
between Cys23 and Cys104 in the predicted fold, and are there any
unexpected disulfide bonds or genuinely unpaired (non-bonded) free
cysteines? Sequence presence doesn't guarantee bond formation in a
*predicted* structure — this is the check that actually looks.

Disulfide bond geometry criteria: S-S distance 1.8-2.5 A around the ideal
~2.05 A covalent S-S bond length (a generous window since these are
predicted, not crystallographic, structures). The Cbeta-Sgamma-Sgamma'-
Cbeta' dihedral angle is also reported (ideal near +-90 degrees for a
strain-free disulfide; near 0/180 is strained/higher-energy) but not used
as a bond/no-bond criterion by itself, since ABodyBuilder2 predictions
routinely have moderate torsional error even when the bond itself is
correctly formed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser

DISULFIDE_DISTANCE_MIN = 1.8  # Å
DISULFIDE_DISTANCE_MAX = 2.5  # Å
# Same canonical IMGT positions as Stage 1's qc.py CONSERVED_CYSTEINE positions.
CANONICAL_IMGT_CYS_POSITIONS = (23, 104)


def _load_structure(pdb_path: str | Path):
    return PDBParser(QUIET=True).get_structure("antibody", str(pdb_path))


def _residue_label(residue) -> str:
    _hetflag, resseq, icode = residue.id
    return f"{residue.resname}{resseq}{icode.strip()}"


def _dihedral_degrees(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return math.degrees(math.atan2(y, x))


def find_cysteines(pdb_path: str | Path) -> list[tuple[str, object]]:
    """(chain_id, residue) for every CYS in the structure, across all chains."""
    structure = _load_structure(pdb_path)
    model = next(structure.get_models())
    return [(chain.id, residue) for chain in model for residue in chain if residue.resname == "CYS"]


@dataclass(frozen=True)
class DisulfideBond:
    chain_a: str
    residue_a: str
    imgt_position_a: int
    chain_b: str
    residue_b: str
    imgt_position_b: int
    distance: float
    dihedral: float | None
    is_canonical: bool  # same chain, positions == {23, 104}


@dataclass(frozen=True)
class UnpairedCysteine:
    chain: str
    residue: str
    imgt_position: int


def analyze_disulfides(pdb_path: str | Path) -> tuple[list[DisulfideBond], list[UnpairedCysteine]]:
    cys_list = find_cysteines(pdb_path)

    bonds = []
    bonded_keys: set[tuple[str, tuple]] = set()
    for i in range(len(cys_list)):
        chain_i, res_i = cys_list[i]
        if "SG" not in res_i:
            continue
        for j in range(i + 1, len(cys_list)):
            chain_j, res_j = cys_list[j]
            if "SG" not in res_j:
                continue
            sg_i, sg_j = res_i["SG"].coord, res_j["SG"].coord
            distance = float(np.linalg.norm(sg_i - sg_j))
            if not (DISULFIDE_DISTANCE_MIN <= distance <= DISULFIDE_DISTANCE_MAX):
                continue

            dihedral = None
            try:
                dihedral = _dihedral_degrees(res_i["CB"].coord, sg_i, sg_j, res_j["CB"].coord)
            except KeyError:
                pass

            pos_i, pos_j = res_i.id[1], res_j.id[1]
            is_canonical = chain_i == chain_j and {pos_i, pos_j} == set(CANONICAL_IMGT_CYS_POSITIONS)

            bonds.append(
                DisulfideBond(
                    chain_a=chain_i, residue_a=_residue_label(res_i), imgt_position_a=pos_i,
                    chain_b=chain_j, residue_b=_residue_label(res_j), imgt_position_b=pos_j,
                    distance=distance, dihedral=dihedral, is_canonical=is_canonical,
                )
            )
            bonded_keys.add((chain_i, res_i.id))
            bonded_keys.add((chain_j, res_j.id))

    unpaired = [
        UnpairedCysteine(chain=chain_id, residue=_residue_label(res), imgt_position=res.id[1])
        for chain_id, res in cys_list
        if (chain_id, res.id) not in bonded_keys
    ]
    return bonds, unpaired


def _find_expected_canonical_missing(pdb_path: str | Path, bonds: list[DisulfideBond]) -> list[str]:
    """Chains that have Cys residues at *both* canonical IMGT positions
    (23 and 104) present in the structure, but no bonded disulfide formed
    between them within the distance cutoff — a real, structurally
    meaningful negative finding (the predicted fold didn't bring the
    expected pair close enough), not just "sequence looks fine".
    """
    cys_list = find_cysteines(pdb_path)
    cys_positions_by_chain: dict[str, set[int]] = {}
    for chain_id, res in cys_list:
        cys_positions_by_chain.setdefault(chain_id, set()).add(res.id[1])

    formed_canonical_chains = {b.chain_a for b in bonds if b.is_canonical}

    missing = []
    for chain_id, positions in cys_positions_by_chain.items():
        if set(CANONICAL_IMGT_CYS_POSITIONS).issubset(positions) and chain_id not in formed_canonical_chains:
            missing.append(chain_id)
    return sorted(missing)


@dataclass(frozen=True)
class DisulfideResult:
    antibody_id: str
    n_disulfide_bonds: int
    n_canonical_bonds_formed: int
    n_noncanonical_bonds: int
    n_unpaired_cysteines: int
    expected_canonical_missing: list[str]  # chains with both Cys23/104 present but unbonded
    bonds: list[DisulfideBond]
    unpaired: list[UnpairedCysteine]


def compute_disulfide_analysis(antibody_id: str, pdb_path: str | Path) -> DisulfideResult:
    bonds, unpaired = analyze_disulfides(pdb_path)
    n_canonical = sum(1 for b in bonds if b.is_canonical)
    missing = _find_expected_canonical_missing(pdb_path, bonds)
    return DisulfideResult(
        antibody_id=antibody_id,
        n_disulfide_bonds=len(bonds),
        n_canonical_bonds_formed=n_canonical,
        n_noncanonical_bonds=len(bonds) - n_canonical,
        n_unpaired_cysteines=len(unpaired),
        expected_canonical_missing=missing,
        bonds=bonds,
        unpaired=unpaired,
    )
