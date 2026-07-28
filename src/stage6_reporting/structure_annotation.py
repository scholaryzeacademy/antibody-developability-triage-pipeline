"""Maps Stage 3b (Aggrescan3D) per-residue scores onto the Stage 2 PDB for
the 3D-viewer hotspot-coloring mode.

Rewrites the PDB's B-factor column with the supplied per-residue score —
the same mechanism ImmuneBuilder itself already uses to store per-residue
confidence (see src/stage2_structure/predictor.py) and py3Dmol's own
B-factor colorscheme (structure_viewer.py) already knows how to render, so
no new rendering path is needed, just a differently-annotated copy of the
PDB.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_RESIDUE_NUMBER_RE = re.compile(r"^(\d+)([A-Za-z]?)$")
_RESIDUE_LABEL_RE = re.compile(r"^[A-Za-z]{3}(\d+)([A-Za-z]?)$")


def parse_residue_number(residue_number: str) -> tuple[int, str]:
    """"111A" -> (111, "A"); "27" -> (27, ""). Falls back to (0, "") for a
    string that doesn't match the expected pattern rather than raising —
    a residue this can't place just won't get a score override.
    """
    match = _RESIDUE_NUMBER_RE.match(str(residue_number).strip())
    if not match:
        return 0, ""
    return int(match.group(1)), match.group(2)


def parse_residue_label(label: str) -> tuple[int, str]:
    """"CYS23A" -> (23, "A"); "SER111" -> (111, ""). Same shape as
    parse_residue_number, but for interface_analysis.HydrogenBond's
    ``"{resname}{resseq}{icode}"`` label convention (a 3-letter residue
    name prefix, not present in Aggrescan3D's own residue_number strings).
    Falls back to (0, "") for an unrecognized label, same "don't raise,
    just skip this one" convention as parse_residue_number.
    """
    match = _RESIDUE_LABEL_RE.match(str(label).strip())
    if not match:
        return 0, ""
    return int(match.group(1)), match.group(2)


def aggregation_scores_by_residue(per_residue_scores_json: str) -> dict[tuple[str, int, str], float]:
    """Parses Stage 3b's ``per_residue_scores`` column (JSON list of
    [chain, residue_number, residue_one_letter, score]) into a
    (chain, resseq, icode) -> score lookup matching Bio.PDB's residue.id
    convention, for render_pdb_with_bfactor_override below.
    """
    rows = json.loads(per_residue_scores_json)
    scores: dict[tuple[str, int, str], float] = {}
    for chain, residue_number, _residue_one_letter, score in rows:
        resseq, icode = parse_residue_number(residue_number)
        scores[(chain, resseq, icode)] = float(score)
    return scores


def aggregation_scores_by_chain_in_order(per_residue_scores_json: str) -> dict[str, list[float]]:
    """Same input as aggregation_scores_by_residue, but grouped by chain and
    kept in the JSON list's own order (Aggrescan3D emits residues in the
    same N-to-C order they appear in the PDB) — this is what Stage 6's
    per-residue sequence-track chart needs (one value per raw sequence
    position), as opposed to the (chain, resseq, icode) keying the
    B-factor override needs.
    """
    rows = json.loads(per_residue_scores_json)
    by_chain: dict[str, list[float]] = {}
    for chain, _residue_number, _residue_one_letter, score in rows:
        by_chain.setdefault(chain, []).append(float(score))
    return by_chain


def residue_ca_coordinates(pdb_path: str | Path) -> dict[tuple[str, int, str], tuple[float, float, float]]:
    """(chain, resseq, icode) -> CA atom (x, y, z) for every residue with a
    CA atom -- used to anchor H-bond visualization lines (interface
    hotspot mapping) at each partner residue's approximate position, since
    interface_analysis.HydrogenBond doesn't retain which specific atom
    formed the bond (only the residue and the donor-H...acceptor distance/
    angle) -- CA is a documented approximation, not the literal bonded atom.
    """
    from Bio.PDB import PDBParser

    structure = PDBParser(QUIET=True).get_structure("antibody", str(pdb_path))
    model = next(structure.get_models())

    coordinates: dict[tuple[str, int, str], tuple[float, float, float]] = {}
    for chain in model:
        for residue in chain:
            if "CA" not in residue:
                continue
            _hetflag, resseq, icode = residue.id
            coord = residue["CA"].coord
            coordinates[(chain.id, resseq, icode.strip())] = (float(coord[0]), float(coord[1]), float(coord[2]))
    return coordinates


def residue_scores_from_ordered_profile(
    pdb_path: str | Path, chain_profiles: dict[str, list[float]]
) -> dict[tuple[str, int, str], float]:
    """Positionally zips a per-chain list of scores (one value per residue,
    N-to-C order -- e.g. Stage 3c's CamSol-style ``heavy_solubility_profile``/
    ``light_solubility_profile``, which is sequence-only and so carries no
    IMGT-tagged residue numbers of its own) against the Stage 2 PDB's own
    residue order for that chain, producing the same (chain, resseq, icode)
    -> score keying render_pdb_with_bfactor_override needs.

    Safe because the profile was computed from the exact same heavy_seq/
    light_seq Stage 2 used to predict this structure (same sequence, same
    length, same N-to-C order) -- not a coincidental alignment. A chain
    whose profile length doesn't match the PDB's residue count for that
    chain is skipped entirely (rather than guessing a partial zip), since
    that would indicate a QC-passed-sequence mismatch worth investigating,
    not silently mis-mapping scores to the wrong residues.
    """
    from Bio.PDB import PDBParser

    structure = PDBParser(QUIET=True).get_structure("antibody", str(pdb_path))
    model = next(structure.get_models())

    scores: dict[tuple[str, int, str], float] = {}
    for chain in model:
        profile = chain_profiles.get(chain.id)
        if not profile:
            continue
        residues = list(chain)
        if len(residues) != len(profile):
            continue
        for residue, value in zip(residues, profile):
            _hetflag, resseq, icode = residue.id
            scores[(chain.id, resseq, icode.strip())] = float(value)
    return scores


def render_pdb_with_bfactor_override(
    pdb_path: str | Path,
    residue_scores: dict[tuple[str, int, str], float],
    default_bfactor: float = 0.0,
) -> str:
    """Returns PDB text (in-memory, no file written) identical to
    ``pdb_path`` except every atom's B-factor is replaced by its residue's
    score from ``residue_scores`` (keyed (chain, resseq, icode), matching
    Bio.PDB's own residue.id convention) — residues with no matching score
    keep ``default_bfactor`` rather than their original confidence value,
    so the two coloring modes are never visually mixed.
    """
    import io as _io

    from Bio.PDB import PDBIO, PDBParser

    structure = PDBParser(QUIET=True).get_structure("antibody", str(pdb_path))
    model = next(structure.get_models())

    for chain in model:
        for residue in chain:
            _hetflag, resseq, icode = residue.id
            key = (chain.id, resseq, icode.strip())
            score = residue_scores.get(key, default_bfactor)
            for atom in residue:
                atom.set_bfactor(float(score))

    buffer = _io.StringIO()
    pdb_io = PDBIO()
    pdb_io.set_structure(structure)
    pdb_io.save(buffer)
    return buffer.getvalue()
