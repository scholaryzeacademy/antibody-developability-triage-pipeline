"""Stage 3a — TAP-style structural developability descriptors.

Independent reimplementation of the five descriptors published in
Raybould et al. 2019 (PNAS, https://doi.org/10.1073/pnas.1810576116),
computed from ABodyBuilder2 structures (Stage 2) and FreeSASA. This is a
from-paper reimplementation, not a redistribution of OPIG's SAbBox code —
see docs/BUILD_PLAN.md §11 for why that distinction matters.

Descriptors: CDR length, PSH, PPC, PNC, SFvCSP.

Two implementation details are not fully specified by the paper's
accessible text and are documented, testable assumptions (see
constants.py and tests/fixtures/tap_reference_example.md for the
reference numbers used to sanity-check them):
  - what exactly counts as an "anchor residue" flanking each CDR loop
  - how the raw hydrophobicity scale is normalized to TAP's [1, 2] range
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import freesasa
import numpy as np
from Bio.PDB import PDBParser

from .constants import (
    CDR_ANCHOR_FLANK_RESIDUES,
    CDR_VICINITY_RADIUS_ANGSTROM,
    IMGT_CDR_RANGES,
    KYTE_DOOLITTLE,
    NEGATIVE_CHARGE_RESIDUES,
    PATCH_DISTANCE_CUTOFF_ANGSTROM,
    POSITIVE_CHARGE_RESIDUES,
    RESIDUE_CHARGE,
    SALT_BRIDGE_DISTANCE_CUTOFF_ANGSTROM,
    SALT_BRIDGE_RESIDUES,
    SURFACE_EXPOSURE_THRESHOLD_PCT,
)

# Side-chain heavy atoms that carry the formal charge for each charged
# residue type — used for the paper's specific "N+-O- distance" salt-bridge
# criterion (as opposed to the generic "closest heavy atom" used everywhere
# else). Raybould et al. 2019, Methods.
CHARGED_ATOM_NAMES = {
    "LYS": {"NZ"},
    "ARG": {"NH1", "NH2", "NE"},
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}

_KD_MIN = min(KYTE_DOOLITTLE.values())
_KD_MAX = max(KYTE_DOOLITTLE.values())


@dataclass
class Residue:
    chain: str  # "H" or "L"
    imgt_pos: int
    insertion: str
    resname: str  # 3-letter code
    atom_names: list[str]  # parallel to heavy_atom_coords rows
    heavy_atom_coords: np.ndarray  # (n_atoms, 3)
    relative_side_chain_sasa: float

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.chain, self.imgt_pos, self.insertion)

    def charged_atom_coords(self) -> np.ndarray:
        """Coordinates of this residue's formally-charged side-chain atoms
        (empty array if this residue type isn't charged or none are resolved).
        """
        wanted = CHARGED_ATOM_NAMES.get(self.resname, set())
        idx = [i for i, name in enumerate(self.atom_names) if name in wanted]
        return self.heavy_atom_coords[idx]

    @property
    def is_cdr_loop(self) -> bool:
        return any(lo <= self.imgt_pos <= hi for lo, hi in IMGT_CDR_RANGES.values())

    @property
    def is_surface_exposed(self) -> bool:
        return self.relative_side_chain_sasa * 100 >= SURFACE_EXPOSURE_THRESHOLD_PCT


def load_residues(pdb_path: str | Path) -> list[Residue]:
    """Parse an ABodyBuilder2 PDB (Stage 2 output) into per-residue records
    with heavy-atom coordinates and relative side-chain SASA.

    Chains are expected to be "H" (heavy) and "L" (light), IMGT-numbered —
    ABodyBuilder2 writes residue number = IMGT position, insertion code =
    IMGT insertion letter (ImmuneBuilder/util.py:to_pdb), so no separate
    renumbering step is needed here.
    """
    pdb_path = str(pdb_path)
    structure = PDBParser(QUIET=True).get_structure("antibody", pdb_path)
    model = next(structure.get_models())

    freesasa_structure = freesasa.structureFromBioPDB(structure)
    result = freesasa.calc(freesasa_structure, freesasa.Parameters({"algorithm": freesasa.ShrakeRupley}))
    residue_areas = result.residueAreas()

    residues = []
    for chain in model:
        chain_id = chain.id
        for bio_residue in chain:
            resname = bio_residue.get_resname()
            _hetflag, resseq, icode = bio_residue.id
            heavy_atom_list = [atom for atom in bio_residue if atom.element != "H"]
            if len(heavy_atom_list) == 0:
                continue
            atom_names = [atom.get_name() for atom in heavy_atom_list]
            heavy_atoms = np.array([atom.coord for atom in heavy_atom_list])

            # freesasa's residueAreas() keys are plain resSeq strings with no
            # insertion code; disambiguate inserted residues (e.g. long
            # CDR-H3 loops) by falling back to a resSeq+icode key if the
            # plain one is missing or looks reused.
            icode_str = icode.strip()
            area = residue_areas[chain_id].get(f"{resseq}{icode_str}") or residue_areas[
                chain_id
            ].get(str(resseq))
            if area is None:
                raise ValueError(
                    f"No FreeSASA result for chain {chain_id} residue {resseq}{icode_str}"
                )

            relative_side_chain = area.relativeSideChain if area.hasRelativeAreas else 0.0
            if math.isnan(relative_side_chain):
                # Glycine has no side chain beyond CA/H, so freesasa's
                # side-chain reference area (and thus relativeSideChain) is
                # 0/0 = nan. Fall back to whole-residue relative exposure —
                # there's no side-chain hydrophobicity/charge to weight for
                # Gly either way (KD score -0.4, charge 0), so this only
                # affects whether it counts toward CDR-vicinity membership.
                relative_side_chain = area.relativeTotal if area.hasRelativeAreas else 0.0

            residues.append(
                Residue(
                    chain=chain_id,
                    imgt_pos=resseq,
                    insertion=icode_str,
                    resname=resname,
                    atom_names=atom_names,
                    heavy_atom_coords=heavy_atoms,
                    relative_side_chain_sasa=relative_side_chain,
                )
            )
    return residues


def _closest_heavy_atom_distance(r1: Residue, r2: Residue) -> float:
    diffs = r1.heavy_atom_coords[:, None, :] - r2.heavy_atom_coords[None, :, :]
    return float(np.sqrt((diffs**2).sum(-1)).min())


def find_salt_bridges(
    residues: list[Residue],
) -> tuple[set[tuple[str, int, str]], int]:
    """Residues in a Lys/Arg-Asp/Glu pair with N+-O- distance <=3.2 A
    (Raybould et al. 2019, Methods) — specifically their charged side-chain
    atoms (Lys NZ; Arg NH1/NH2/NE; Asp OD1/OD2; Glu OE1/OE2), not just any
    heavy atom of the two residues.

    Returns (bridged_residue_keys, n_bridge_pairs). A residue can appear in
    more than one bridge (e.g. one Lys near two Asp/Glu), so n_bridge_pairs
    is tracked directly rather than derived as len(bridged_residue_keys)//2.
    """
    bridged: set[tuple[str, int, str]] = set()
    n_pairs = 0
    charged = [r for r in residues if r.resname in SALT_BRIDGE_RESIDUES]
    for r1, r2 in itertools.combinations(charged, 2):
        same_sign = (r1.resname in POSITIVE_CHARGE_RESIDUES) == (
            r2.resname in POSITIVE_CHARGE_RESIDUES
        )
        if same_sign:
            continue
        c1, c2 = r1.charged_atom_coords(), r2.charged_atom_coords()
        if len(c1) == 0 or len(c2) == 0:
            continue
        diffs = c1[:, None, :] - c2[None, :, :]
        min_dist = float(np.sqrt((diffs**2).sum(-1)).min())
        if min_dist <= SALT_BRIDGE_DISTANCE_CUTOFF_ANGSTROM:
            bridged.add(r1.key)
            bridged.add(r2.key)
            n_pairs += 1
    return bridged, n_pairs


def normalized_hydrophobicity(resname: str, salt_bridged: bool) -> float:
    """H(R,S) in [1, 2]; salt-bridged residues take glycine's value."""
    lookup_name = "GLY" if salt_bridged else resname
    raw = KYTE_DOOLITTLE[lookup_name]
    return 1.0 + (raw - _KD_MIN) / (_KD_MAX - _KD_MIN)


def residue_charge(resname: str, salt_bridged: bool) -> float:
    """Q(R); salt-bridged residues contribute 0."""
    if salt_bridged:
        return 0.0
    return RESIDUE_CHARGE.get(resname, 0.0)


def compute_cdr_vicinity(residues: list[Residue]) -> list[Residue]:
    """Surface-exposed CDR/anchor residues, plus surface-exposed residues
    with a heavy atom within 4 A of one of those (Raybould et al. 2019).
    """
    exposed = [r for r in residues if r.is_surface_exposed]

    cdr_and_anchor = []
    for r in exposed:
        if r.is_cdr_loop:
            cdr_and_anchor.append(r)
            continue
        for lo, hi in IMGT_CDR_RANGES.values():
            if (lo - CDR_ANCHOR_FLANK_RESIDUES) <= r.imgt_pos < lo or hi < r.imgt_pos <= (
                hi + CDR_ANCHOR_FLANK_RESIDUES
            ):
                if r.chain:  # anchors are same-chain-local; nothing chain-specific needed here
                    cdr_and_anchor.append(r)
                break

    vicinity = set(r.key for r in cdr_and_anchor)
    for r1 in exposed:
        if r1.key in vicinity:
            continue
        for r2 in cdr_and_anchor:
            if _closest_heavy_atom_distance(r1, r2) <= CDR_VICINITY_RADIUS_ANGSTROM:
                vicinity.add(r1.key)
                break

    by_key = {r.key: r for r in exposed}
    return [by_key[k] for k in vicinity]


def _patch_sum(residues: list[Residue], salt_bridged: set, weight_fn) -> float:
    total = 0.0
    for r1, r2 in itertools.combinations(residues, 2):
        d = _closest_heavy_atom_distance(r1, r2)
        if d >= PATCH_DISTANCE_CUTOFF_ANGSTROM:
            continue
        w1 = weight_fn(r1.resname, r1.key in salt_bridged)
        w2 = weight_fn(r2.resname, r2.key in salt_bridged)
        total += (w1 * w2) / (d * d)
    return total


def compute_psh(vicinity: list[Residue], salt_bridged: set) -> float:
    return _patch_sum(vicinity, salt_bridged, normalized_hydrophobicity)


def compute_ppc(vicinity: list[Residue], salt_bridged: set) -> float:
    positive = [r for r in vicinity if r.resname in POSITIVE_CHARGE_RESIDUES]
    return _patch_sum(positive, salt_bridged, lambda name, sb: abs(residue_charge(name, sb)))


def compute_pnc(vicinity: list[Residue], salt_bridged: set) -> float:
    negative = [r for r in vicinity if r.resname in NEGATIVE_CHARGE_RESIDUES]
    return _patch_sum(negative, salt_bridged, lambda name, sb: abs(residue_charge(name, sb)))


def compute_sfvcsp(residues: list[Residue], salt_bridged: set) -> tuple[float, float, float]:
    """Returns (SFvCSP, net_heavy_charge, net_light_charge).

    SFvCSP = (sum of Q over surface-exposed VH residues) x (sum of Q over
    surface-exposed VL residues) — the whole-Fv scope, not CDR vicinity
    (Raybould et al. 2019, Methods).
    """
    net_heavy = sum(
        residue_charge(r.resname, r.key in salt_bridged)
        for r in residues
        if r.chain == "H" and r.is_surface_exposed
    )
    net_light = sum(
        residue_charge(r.resname, r.key in salt_bridged)
        for r in residues
        if r.chain == "L" and r.is_surface_exposed
    )
    return net_heavy * net_light, net_heavy, net_light


def compute_residue_property_profiles(
    residues: list[Residue], salt_bridged: set
) -> dict[str, list[dict]]:
    """Per-residue hydrophobicity (normalized_hydrophobicity) and charge
    (residue_charge) for every residue, grouped by chain in the same N-to-C
    order load_residues returns them (matching Stage 1's raw heavy_seq/
    light_seq order) — for Stage 6's electrostatic/hydrophobic surface
    mapping. PSH/PPC/PNC (above) only ever sum over the CDR-vicinity
    subset; this profile covers every residue and flags which ones are
    surface-exposed, so Stage 6 can show the full picture rather than
    silently restricting the visualization to the same subset the patch
    score already summarizes numerically.
    """
    profiles: dict[str, list[dict]] = {}
    for r in residues:
        is_sb = r.key in salt_bridged
        profiles.setdefault(r.chain, []).append(
            {
                "imgt_position": f"{r.imgt_pos}{r.insertion}",
                "resname": r.resname,
                "hydrophobicity": normalized_hydrophobicity(r.resname, is_sb),
                "charge": residue_charge(r.resname, is_sb),
                "surface_exposed": r.is_surface_exposed,
            }
        )
    return profiles


def compute_cdr_length(residues: list[Residue]) -> dict[str, int]:
    """Raw per-loop and total CDR length (IMGT loop residues, no exposure filter)."""
    lengths = {}
    for chain in ("H", "L"):
        for loop_name, (lo, hi) in IMGT_CDR_RANGES.items():
            key = f"CDR-{chain}{loop_name[-1]}"
            lengths[key] = sum(
                1 for r in residues if r.chain == chain and lo <= r.imgt_pos <= hi
            )
    lengths["total"] = sum(lengths.values())
    return lengths


@dataclass
class TapPanel:
    antibody_id: str
    cdr_lengths: dict[str, int]
    psh: float
    ppc: float
    pnc: float
    sfvcsp: float
    net_heavy_charge: float
    net_light_charge: float
    n_cdr_vicinity_residues: int
    n_salt_bridges: int
    residue_properties: dict[str, list[dict]]


def compute_tap_panel(antibody_id: str, pdb_path: str | Path) -> TapPanel:
    residues = load_residues(pdb_path)
    salt_bridged, n_salt_bridges = find_salt_bridges(residues)
    vicinity = compute_cdr_vicinity(residues)
    sfvcsp, net_heavy, net_light = compute_sfvcsp(residues, salt_bridged)

    return TapPanel(
        antibody_id=antibody_id,
        cdr_lengths=compute_cdr_length(residues),
        psh=compute_psh(vicinity, salt_bridged),
        ppc=compute_ppc(vicinity, salt_bridged),
        pnc=compute_pnc(vicinity, salt_bridged),
        sfvcsp=sfvcsp,
        net_heavy_charge=net_heavy,
        net_light_charge=net_light,
        n_cdr_vicinity_residues=len(vicinity),
        n_salt_bridges=n_salt_bridges,
        residue_properties=compute_residue_property_profiles(residues, salt_bridged),
    )
