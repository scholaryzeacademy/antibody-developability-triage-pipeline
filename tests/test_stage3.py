"""Tests for Stage 3a (src/stage3_developability/tap_style_panel.py, pipeline.py).

Unit tests for the charge/hydrophobicity/salt-bridge building blocks need
no heavy dependencies beyond freesasa+biopython (already required by
tap_style_panel.py itself). The structural validation test runs our
reimplementation against tests/fixtures/Fv1_tap_reference.pdb — a
pre-generated ABodyBuilder2 structure for the exact sequence TAP's own web
tool publishes as a worked example (tests/fixtures/tap_reference_example.md)
— and checks the result lands in the same ballpark as TAP's published
numbers. Exact numeric match isn't the bar (two implementation details,
"anchor residue" width and hydrophobicity-scale normalization, aren't
fully specified in the paper's accessible text — see constants.py); see
tests/fixtures/tap_reference_example.md for the full investigation of the
remaining gap.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.stage3_developability.constants import IMGT_CDR_RANGES
from src.stage3_developability.tap_style_panel import (
    compute_cdr_length,
    compute_tap_panel,
    load_residues,
    normalized_hydrophobicity,
    residue_charge,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FV1_PDB = FIXTURES_DIR / "Fv1_tap_reference.pdb"


# ---------------------------------------------------------------------------
# Pure functions — charge, hydrophobicity, no structure needed
# ---------------------------------------------------------------------------


def test_residue_charge_signs():
    assert residue_charge("ASP", salt_bridged=False) == -1.0
    assert residue_charge("GLU", salt_bridged=False) == -1.0
    assert residue_charge("LYS", salt_bridged=False) == 1.0
    assert residue_charge("ARG", salt_bridged=False) == 1.0
    assert residue_charge("HIS", salt_bridged=False) == pytest.approx(0.1)
    assert residue_charge("ALA", salt_bridged=False) == 0.0


def test_salt_bridged_residue_has_zero_charge():
    assert residue_charge("ASP", salt_bridged=True) == 0.0
    assert residue_charge("LYS", salt_bridged=True) == 0.0


def test_normalized_hydrophobicity_in_range():
    for resname in ("ILE", "ARG", "GLY", "SER", "TRP"):
        h = normalized_hydrophobicity(resname, salt_bridged=False)
        assert 1.0 <= h <= 2.0


def test_normalized_hydrophobicity_most_hydrophobic_is_ile():
    # Ile has the max Kyte-Doolittle value (4.5) -> should normalize to 2.0
    assert normalized_hydrophobicity("ILE", salt_bridged=False) == pytest.approx(2.0)
    # Arg has the min value (-4.5) -> should normalize to 1.0
    assert normalized_hydrophobicity("ARG", salt_bridged=False) == pytest.approx(1.0)


def test_salt_bridged_hydrophobicity_uses_glycine_value():
    salt_bridged_lys = normalized_hydrophobicity("LYS", salt_bridged=True)
    gly = normalized_hydrophobicity("GLY", salt_bridged=False)
    assert salt_bridged_lys == pytest.approx(gly)


# ---------------------------------------------------------------------------
# Structural validation against the TAP web tool's own published example
# ---------------------------------------------------------------------------

freesasa = pytest.importorskip("freesasa", reason="freesasa is not installed; see environment.yml")


def test_cdr_length_matches_tap_reference_exactly():
    """TAP's own IMGT CDR calls for this sequence (tap_reference_example.md)."""
    residues = load_residues(FV1_PDB)
    lengths = compute_cdr_length(residues)

    assert lengths["CDR-H1"] == 8
    assert lengths["CDR-H2"] == 8
    assert lengths["CDR-H3"] == 13
    assert lengths["CDR-L1"] == 11
    assert lengths["CDR-L2"] == 3
    assert lengths["CDR-L3"] == 9
    assert lengths["total"] == 52


def test_imgt_cdr_ranges_match_published_scheme():
    assert IMGT_CDR_RANGES["CDR1"] == (27, 38)
    assert IMGT_CDR_RANGES["CDR2"] == (56, 65)
    assert IMGT_CDR_RANGES["CDR3"] == (105, 117)


def test_tap_panel_directionally_consistent_with_reference():
    """Reference (tap_reference_example.md): PSH(CDR)=185.99, net_heavy=+1,
    net_light=+1.1, SFvCSP=+1.1, CDR-vicinity residues=62 (43 genuine CDR).
    """
    panel = compute_tap_panel("Fv1", FV1_PDB)

    assert panel.cdr_lengths["total"] == 52

    # CDR-vicinity residue count should be close (our IMGT/anchor/4A-radius
    # logic reproduces TAP's own count to within a handful of residues).
    assert 45 <= panel.n_cdr_vicinity_residues <= 70

    # PSH must be positive and in the same order of magnitude as TAP's 186 —
    # not an exact match (see module docstring), but nowhere near zero and
    # nowhere near, say, 10x off.
    assert 30 <= panel.psh <= 400

    # Both chains carry a small net positive charge in the reference (+1,
    # +1.1); same sign and same rough magnitude here is the bar.
    assert 0 <= panel.net_heavy_charge <= 4
    assert 0 <= panel.net_light_charge <= 4

    # SFvCSP is the product of the two net charges, so also small and
    # positive here (TAP: +1.1 — a positive SFvCSP is explicitly the
    # non-flagged case per TAP's own guideline table).
    assert panel.sfvcsp > 0

    assert panel.ppc >= 0
    assert panel.pnc >= 0


# ---------------------------------------------------------------------------
# End-to-end: full Stage1 -> Stage2 -> Stage3a pipeline on the reference
# antibodies (skipped unless the heavy structure-prediction deps are present).
#
# Uses skipif on just this one test, not a second module-level importorskip
# — a module-level importorskip part-way through the file would abort
# collection of the whole module (including every test above this point)
# when ImmuneBuilder is missing, not just this one test.
# ---------------------------------------------------------------------------

try:
    import ImmuneBuilder  # noqa: F401

    _HAS_IMMUNEBUILDER = True
except ImportError:
    _HAS_IMMUNEBUILDER = False


@pytest.mark.skipif(not _HAS_IMMUNEBUILDER, reason="ImmuneBuilder is not installed; see environment.yml")
def test_full_pipeline_on_reference_antibodies(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage2_structure.pipeline import run_stage2
    from src.stage3_developability.pipeline import run_stage3a

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    stage2_summary = tmp_path / "stage2_summary.csv"
    run_stage2(stage1_out, tmp_path / "pdbs", stage2_summary)

    stage3_out = tmp_path / "stage3a.csv"
    result = run_stage3a(stage2_summary, stage3_out)

    assert len(result) == 3
    assert (result["cdr_length_total"] > 0).all()
    assert (result["n_cdr_vicinity_residues"] > 0).all()
    assert result["psh"].ge(0).all()
    assert result["ppc"].ge(0).all()
    assert result["pnc"].ge(0).all()
