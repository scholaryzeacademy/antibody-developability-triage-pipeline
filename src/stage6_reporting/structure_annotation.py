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


def parse_residue_number(residue_number: str) -> tuple[int, str]:
    """"111A" -> (111, "A"); "27" -> (27, ""). Falls back to (0, "") for a
    string that doesn't match the expected pattern rather than raising —
    a residue this can't place just won't get a score override.
    """
    match = _RESIDUE_NUMBER_RE.match(str(residue_number).strip())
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
