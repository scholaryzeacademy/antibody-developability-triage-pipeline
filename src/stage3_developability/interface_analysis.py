"""Stage 3e — VH-VL interface analysis.

Computes buried surface area (BSA), interface residues, and interface
hydrogen bonds between the heavy (VH) and light (VL) chains of a
predicted Fv structure (Stage 2 PDB) — standard structural-biology
interface characterization (see Lo Conte, Chothia & Janin 1999, J Mol
Biol 285:2177, "The atomic structure of protein-protein recognition
sites", for the BSA/delta-ASA methodology this follows; the same
definition PDBePISA reports).

BSA: freesasa is run on the isolated H chain, the isolated L chain, and
the VH-VL complex; BSA = ASA(H alone) + ASA(L alone) - ASA(complex). Per-
residue delta-ASA (isolated minus complex) identifies interface residues
— any residue losing >1 A^2 of solvent accessibility upon complex
formation (Lo Conte et al.'s own working definition).

Interface hydrogen bonds: ABodyBuilder2's OpenMM-refined output PDBs
(Stage 2) include explicit hydrogen positions (confirmed empirically:
roughly half of all atoms are H), so this uses real donor-H...acceptor
geometry rather than a heavy-atom-only distance proxy — standard
geometric H-bond criteria (Baker & Hubbard, 1984, Prog Biophys Mol Biol
44:97): a donor heavy atom (N or O with a covalently bonded H, identified
by H...heavy-atom distance < 1.2 A) and an acceptor heavy atom (any N or
O) on the *other* chain, with H...acceptor distance <= 2.5 A and
donor-H...acceptor angle >= 120 degrees.

"Packing quality" in the fullest sense (shape complementarity, gap
volume) needs dedicated tools (e.g. Sc from CCP4) this project doesn't
take on as a new dependency — instead this reports the more tractable,
still-informative proxies: interface residue count, BSA, and H-bond
count, documented honestly as partial substitutes rather than badged as
a complete packing-quality metric.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

import freesasa
import numpy as np
from Bio.PDB import PDBParser

DELTA_ASA_INTERFACE_THRESHOLD = 1.0  # Å² — Lo Conte et al. 1999's own interface-residue cutoff
HBOND_DISTANCE_CUTOFF = 2.5  # Å, H...acceptor (Baker & Hubbard 1984)
HBOND_ANGLE_CUTOFF_DEGREES = 120.0  # donor-H...acceptor
DONOR_H_BOND_LENGTH_CUTOFF = 1.2  # Å — used to identify which heavy atom an H is bonded to
HBOND_DONOR_ACCEPTOR_ELEMENTS = ("N", "O")


def _load_structure(pdb_path: str | Path):
    return PDBParser(QUIET=True).get_structure("antibody", str(pdb_path))


def _chain_residue_sasa(pdb_path: str | Path, chain_id: str | None) -> dict[str, float]:
    """Per-residue total SASA (key: "{resseq}{icode}") for one chain, computed
    in isolation if ``chain_id`` is given, or for the whole structure (as
    loaded) if None — i.e. the complex.
    """
    structure = _load_structure(pdb_path)
    model = next(structure.get_models())
    if chain_id is not None:
        for chain in list(model):
            if chain.id != chain_id:
                model.detach_child(chain.id)

    fs_structure = freesasa.structureFromBioPDB(structure)
    result = freesasa.calc(fs_structure, freesasa.Parameters({"algorithm": freesasa.ShrakeRupley}))
    residue_areas = result.residueAreas()

    per_residue = {}
    for cid, residues in residue_areas.items():
        for key, area in residues.items():
            per_residue[f"{cid}:{key}"] = area.total
    return per_residue


@dataclass(frozen=True)
class HydrogenBond:
    donor_chain: str
    donor_residue: str  # "{resname}{resseq}{icode}"
    acceptor_chain: str
    acceptor_residue: str
    distance: float  # H...acceptor, Å
    angle: float  # donor-H...acceptor, degrees


def _find_donor_h_pairs(chain) -> list[tuple]:
    """(donor_heavy_atom, hydrogen_atom) pairs within one chain — the
    hydrogen's covalently bonded heavy atom is whichever N/O/C atom in the
    same residue is closest and within DONOR_H_BOND_LENGTH_CUTOFF (no
    CONECT records for standard residues in these PDBs, so bonding is
    inferred geometrically rather than read directly).
    """
    pairs = []
    for residue in chain:
        atoms = list(residue)
        hydrogens = [a for a in atoms if a.element == "H"]
        heavy = [a for a in atoms if a.element in HBOND_DONOR_ACCEPTOR_ELEMENTS]
        for h in hydrogens:
            best = None
            best_dist = DONOR_H_BOND_LENGTH_CUTOFF
            for heavy_atom in heavy:
                d = np.linalg.norm(h.coord - heavy_atom.coord)
                if d < best_dist:
                    best, best_dist = heavy_atom, d
            if best is not None:
                pairs.append((best, h, residue))
    return pairs


def _residue_label(residue) -> str:
    _hetflag, resseq, icode = residue.id
    return f"{residue.resname}{resseq}{icode.strip()}"


def find_interface_hbonds(pdb_path: str | Path, chain_h: str = "H", chain_l: str = "L") -> list[HydrogenBond]:
    """Hydrogen bonds bridging the two named chains (donor in one, acceptor
    in the other — checked both directions).
    """
    structure = _load_structure(pdb_path)
    model = next(structure.get_models())
    chains = {c.id: c for c in model}
    if chain_h not in chains or chain_l not in chains:
        return []

    donor_pairs_h = _find_donor_h_pairs(chains[chain_h])
    donor_pairs_l = _find_donor_h_pairs(chains[chain_l])
    acceptors_h = [(a, r) for r in chains[chain_h] for a in r if a.element in HBOND_DONOR_ACCEPTOR_ELEMENTS]
    acceptors_l = [(a, r) for r in chains[chain_l] for a in r if a.element in HBOND_DONOR_ACCEPTOR_ELEMENTS]

    bonds = []
    for donor_pairs, acceptors, donor_chain_id, acceptor_chain_id in (
        (donor_pairs_h, acceptors_l, chain_h, chain_l),
        (donor_pairs_l, acceptors_h, chain_l, chain_h),
    ):
        for donor_heavy, h_atom, donor_residue in donor_pairs:
            for acceptor_atom, acceptor_residue in acceptors:
                if acceptor_atom is donor_heavy:
                    continue
                distance = np.linalg.norm(h_atom.coord - acceptor_atom.coord)
                if distance > HBOND_DISTANCE_CUTOFF:
                    continue
                v1 = donor_heavy.coord - h_atom.coord
                v2 = acceptor_atom.coord - h_atom.coord
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                angle = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
                if angle < HBOND_ANGLE_CUTOFF_DEGREES:
                    continue
                bonds.append(
                    HydrogenBond(
                        donor_chain=donor_chain_id,
                        donor_residue=_residue_label(donor_residue),
                        acceptor_chain=acceptor_chain_id,
                        acceptor_residue=_residue_label(acceptor_residue),
                        distance=float(distance),
                        angle=float(angle),
                    )
                )
    return bonds


@dataclass(frozen=True)
class InterfaceResult:
    antibody_id: str
    buried_surface_area: float  # Å², BSA = ASA(H alone) + ASA(L alone) - ASA(complex)
    interface_residues_heavy: int
    interface_residues_light: int
    n_hydrogen_bonds: int
    hydrogen_bonds: list[HydrogenBond]
    # "{resseq}{icode}" strings (same convention _chain_residue_sasa's own
    # keys already use -- no resname prefix, unlike HydrogenBond's residue
    # labels) for every residue that qualified as an interface residue --
    # Stage 6's 3D hotspot mapping needs the actual residue identities, not
    # just the counts above, to highlight them on the structure.
    interface_residue_keys_heavy: list[str]
    interface_residue_keys_light: list[str]


def compute_interface_analysis(
    antibody_id: str, pdb_path: str | Path, chain_h: str = "H", chain_l: str = "L"
) -> InterfaceResult:
    complex_sasa = _chain_residue_sasa(pdb_path, chain_id=None)
    heavy_alone_sasa = _chain_residue_sasa(pdb_path, chain_id=chain_h)
    light_alone_sasa = _chain_residue_sasa(pdb_path, chain_id=chain_l)

    bsa = sum(heavy_alone_sasa.values()) + sum(light_alone_sasa.values()) - sum(complex_sasa.values())

    def _interface_residue_keys(alone: dict[str, float]) -> list[str]:
        # _chain_residue_sasa's own keys are "{chain_id}:{resseq}{icode}"
        # (chain-prefixed, from freesasa's own residueAreas() nesting) --
        # strip that prefix so what this function returns is just
        # "{resseq}{icode}", matching Aggrescan3D's own residue_number
        # convention (structure_annotation.parse_residue_number expects
        # exactly that, no chain prefix) that Stage 6's hotspot mapping
        # already relies on.
        keys = []
        for key, alone_area in alone.items():
            complex_area = complex_sasa.get(key, 0.0)
            if (alone_area - complex_area) > DELTA_ASA_INTERFACE_THRESHOLD:
                keys.append(key.split(":", 1)[1])
        return keys

    interface_keys_heavy = _interface_residue_keys(heavy_alone_sasa)
    interface_keys_light = _interface_residue_keys(light_alone_sasa)

    hbonds = find_interface_hbonds(pdb_path, chain_h=chain_h, chain_l=chain_l)

    return InterfaceResult(
        antibody_id=antibody_id,
        buried_surface_area=float(bsa),
        interface_residues_heavy=len(interface_keys_heavy),
        interface_residues_light=len(interface_keys_light),
        n_hydrogen_bonds=len(hbonds),
        hydrogen_bonds=hbonds,
        interface_residue_keys_heavy=interface_keys_heavy,
        interface_residue_keys_light=interface_keys_light,
    )
