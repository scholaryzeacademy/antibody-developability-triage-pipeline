"""Structure prediction via ABodyBuilder2 (ImmuneBuilder).

Loads the model once per process (module-level cache) and reuses it across
calls — per docs/BUILD_PLAN.md §6 (Stage 2 note), reloading ABodyBuilder2
per antibody is dramatically slower than batching predictions through one
loaded model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

_predictor = None


def get_predictor():
    """Lazily construct and cache the ABodyBuilder2 predictor for this process."""
    global _predictor
    if _predictor is None:
        from ImmuneBuilder import ABodyBuilder2

        _predictor = ABodyBuilder2()
    return _predictor


@dataclass(frozen=True)
class StructureResult:
    antibody_id: str
    pdb_path: Path
    per_residue_error: list[float]  # RMSD-like error estimate (Angstroms), one per residue
    mean_error: float


def predict_structure(
    antibody_id: str, heavy_seq: str, light_seq: str, output_dir: str | Path
) -> StructureResult:
    """Predict one antibody's Fv structure and write it to ``output_dir/{antibody_id}.pdb``."""
    predictor = get_predictor()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = output_dir / f"{antibody_id}.pdb"

    antibody = predictor.predict({"H": heavy_seq, "L": light_seq})
    antibody.save(str(pdb_path))

    # Same per-residue error estimate ABodyBuilder2 itself writes into the
    # saved PDB's B-factor column (ImmuneBuilder/ABodyBuilder2.py Antibody.save):
    # the ensemble's per-residue squared deviation from the mean structure
    # (error_estimates), averaged across all 4 models, then sqrt'd to an
    # RMSD-like Angstrom value. Using the same definition here keeps this
    # number consistent with what's visible if the PDB is loaded in PyMOL/py3Dmol.
    per_residue_error = antibody.error_estimates.mean(0).sqrt().cpu().tolist()

    return StructureResult(
        antibody_id=antibody_id,
        pdb_path=pdb_path,
        per_residue_error=per_residue_error,
        mean_error=sum(per_residue_error) / len(per_residue_error),
    )
