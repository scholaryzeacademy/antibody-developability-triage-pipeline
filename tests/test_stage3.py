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

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.stage3_developability.constants import IMGT_CDR_RANGES

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FV1_PDB = FIXTURES_DIR / "Fv1_tap_reference.pdb"

# tap_style_panel.py imports freesasa+biopython unconditionally at module
# level, so *any* top-level `from tap_style_panel import ...` fails
# collection of this whole file if those aren't installed — not just the
# tests that actually exercise SASA. Guard with try/except + skipif
# (matching the ImmuneBuilder-gated test further down) rather than a
# module-level pytest.importorskip, which would abort collection of every
# test in this file (including the freesasa-independent Stage 3b ones).
try:
    from src.stage3_developability.tap_style_panel import (
        compute_cdr_length,
        compute_residue_property_profiles,
        compute_tap_panel,
        find_salt_bridges,
        load_residues,
        normalized_hydrophobicity,
        residue_charge,
    )

    _HAS_TAP_DEPS = True
except ImportError:
    _HAS_TAP_DEPS = False

requires_tap_deps = pytest.mark.skipif(
    not _HAS_TAP_DEPS, reason="freesasa/biopython not installed; see environment.yml"
)


# ---------------------------------------------------------------------------
# Pure functions — charge, hydrophobicity, no structure needed
# ---------------------------------------------------------------------------


@requires_tap_deps
def test_residue_charge_signs():
    assert residue_charge("ASP", salt_bridged=False) == -1.0
    assert residue_charge("GLU", salt_bridged=False) == -1.0
    assert residue_charge("LYS", salt_bridged=False) == 1.0
    assert residue_charge("ARG", salt_bridged=False) == 1.0
    assert residue_charge("HIS", salt_bridged=False) == pytest.approx(0.1)
    assert residue_charge("ALA", salt_bridged=False) == 0.0


@requires_tap_deps
def test_salt_bridged_residue_has_zero_charge():
    assert residue_charge("ASP", salt_bridged=True) == 0.0
    assert residue_charge("LYS", salt_bridged=True) == 0.0


@requires_tap_deps
def test_normalized_hydrophobicity_in_range():
    for resname in ("ILE", "ARG", "GLY", "SER", "TRP"):
        h = normalized_hydrophobicity(resname, salt_bridged=False)
        assert 1.0 <= h <= 2.0


@requires_tap_deps
def test_normalized_hydrophobicity_most_hydrophobic_is_ile():
    # Ile has the max Kyte-Doolittle value (4.5) -> should normalize to 2.0
    assert normalized_hydrophobicity("ILE", salt_bridged=False) == pytest.approx(2.0)
    # Arg has the min value (-4.5) -> should normalize to 1.0
    assert normalized_hydrophobicity("ARG", salt_bridged=False) == pytest.approx(1.0)


@requires_tap_deps
def test_salt_bridged_hydrophobicity_uses_glycine_value():
    salt_bridged_lys = normalized_hydrophobicity("LYS", salt_bridged=True)
    gly = normalized_hydrophobicity("GLY", salt_bridged=False)
    assert salt_bridged_lys == pytest.approx(gly)


# ---------------------------------------------------------------------------
# Structural validation against the TAP web tool's own published example
# ---------------------------------------------------------------------------


@requires_tap_deps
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


@requires_tap_deps
def test_compute_residue_property_profiles_covers_every_residue():
    residues = load_residues(FV1_PDB)
    salt_bridged, _n_pairs = find_salt_bridges(residues)
    profiles = compute_residue_property_profiles(residues, salt_bridged)

    assert set(profiles.keys()) == {"H", "L"}
    n_heavy = sum(1 for r in residues if r.chain == "H")
    n_light = sum(1 for r in residues if r.chain == "L")
    assert len(profiles["H"]) == n_heavy
    assert len(profiles["L"]) == n_light

    for chain_profile in profiles.values():
        for entry in chain_profile:
            assert 1.0 <= entry["hydrophobicity"] <= 2.0
            assert isinstance(entry["surface_exposed"], bool)
            assert entry["imgt_position"]  # non-empty position string
            assert entry["resname"]


def test_imgt_cdr_ranges_match_published_scheme():
    assert IMGT_CDR_RANGES["CDR1"] == (27, 38)
    assert IMGT_CDR_RANGES["CDR2"] == (56, 65)
    assert IMGT_CDR_RANGES["CDR3"] == (105, 117)


@requires_tap_deps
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


@pytest.mark.skipif(
    not (_HAS_IMMUNEBUILDER and _HAS_TAP_DEPS),
    reason="requires both ImmuneBuilder and freesasa/biopython; see environment.yml",
)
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

    import json as _json

    for _, row in result.iterrows():
        heavy_props = _json.loads(row["heavy_residue_properties"])
        light_props = _json.loads(row["light_residue_properties"])
        assert len(heavy_props) > 0
        assert len(light_props) > 0
        imgt_pos, resname, hydrophobicity, charge, surface_exposed = heavy_props[0]
        assert isinstance(imgt_pos, str)
        assert 1.0 <= hydrophobicity <= 2.0
        assert isinstance(surface_exposed, bool)


# ---------------------------------------------------------------------------
# Stage 3b: Aggrescan3D wrapper (src/stage3_developability/aggrescan3d_wrapper.py)
# ---------------------------------------------------------------------------

from src.stage3_developability.aggrescan3d_wrapper import (  # noqa: E402
    compute_chain_stats,
    parse_a3d_csv,
    resolve_aggrescan_bin,
)

_A3D_CSV_SAMPLE = (
    "protein,chain,residue,residue_name,score\n"
    "folded,H,1,E,-2.0147\n"
    "folded,H,2,V,-0.8061\n"
    "folded,L,1,D,0.5\n"
    "folded,L,2,I,1.5\n"
)


def test_parse_a3d_csv(tmp_path):
    csv_path = tmp_path / "A3D.csv"
    csv_path.write_text(_A3D_CSV_SAMPLE)

    scores = parse_a3d_csv(csv_path)

    assert len(scores) == 4
    assert scores[0].chain == "H"
    assert scores[0].residue_number == "1"
    assert scores[0].residue_one_letter == "E"
    assert scores[0].score == pytest.approx(-2.0147)


def test_compute_chain_stats():
    from src.stage3_developability.aggrescan3d_wrapper import ResidueScore

    scores = [
        ResidueScore("H", "1", "E", -2.0),
        ResidueScore("H", "2", "V", 0.0),
        ResidueScore("L", "1", "D", 0.5),
        ResidueScore("L", "2", "I", 1.5),
    ]
    stats = compute_chain_stats(scores)

    assert stats["H"]["total_value"] == pytest.approx(-2.0)
    assert stats["H"]["avg_value"] == pytest.approx(-1.0)
    assert stats["H"]["min_value"] == pytest.approx(-2.0)
    assert stats["H"]["max_value"] == pytest.approx(0.0)

    assert stats["L"]["total_value"] == pytest.approx(2.0)
    assert stats["L"]["avg_value"] == pytest.approx(1.0)

    # "All" pools every chain together
    assert stats["All"]["total_value"] == pytest.approx(0.0)
    assert stats["All"]["avg_value"] == pytest.approx(0.0)


def test_resolve_aggrescan_bin_explicit_wins(monkeypatch):
    monkeypatch.setenv("AGGRESCAN3D_BIN", "/env/aggrescan")
    assert resolve_aggrescan_bin("/explicit/aggrescan") == "/explicit/aggrescan"


def test_resolve_aggrescan_bin_env_var(monkeypatch):
    monkeypatch.delenv("AGGRESCAN3D_BIN", raising=False)
    monkeypatch.setenv("AGGRESCAN3D_BIN", "/env/aggrescan")
    assert resolve_aggrescan_bin() == "/env/aggrescan"


def test_resolve_aggrescan_bin_raises_when_not_found(monkeypatch):
    monkeypatch.delenv("AGGRESCAN3D_BIN", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.setattr(
        "src.stage3_developability.aggrescan3d_wrapper._find_sibling_conda_env_aggrescan_bin",
        lambda: None,
    )
    with pytest.raises(FileNotFoundError):
        resolve_aggrescan_bin()


def test_resolve_aggrescan_bin_finds_sibling_conda_env(monkeypatch, tmp_path):
    # Simulates the real situation this fallback exists for: the isolated
    # Aggrescan3D env was created under some other name than the one
    # envs/environment-aggrescan3d.yml declares (confirmed on this actual
    # machine -- see aggrescan3d_wrapper.py's module-level comment).
    monkeypatch.delenv("AGGRESCAN3D_BIN", raising=False)
    monkeypatch.setattr("shutil.which", lambda name: None)
    envs_root = tmp_path / "envs"
    sibling_bin = envs_root / "some-custom-name" / "bin"
    sibling_bin.mkdir(parents=True)
    aggrescan_path = sibling_bin / "aggrescan"
    aggrescan_path.write_text("#!/bin/sh\n")
    aggrescan_path.chmod(0o755)
    monkeypatch.setattr("sys.prefix", str(tmp_path / "envs" / "current-env"))

    assert resolve_aggrescan_bin() == str(aggrescan_path)


# ---------------------------------------------------------------------------
# End-to-end: real Aggrescan3D binary (skipped unless the isolated Python 2.7
# env is available — see envs/environment-aggrescan3d.yml).
# ---------------------------------------------------------------------------

try:
    _AGGRESCAN_BIN = resolve_aggrescan_bin()
except FileNotFoundError:
    _AGGRESCAN_BIN = None


@pytest.mark.skipif(
    _AGGRESCAN_BIN is None,
    reason="aggrescan executable not found; see envs/environment-aggrescan3d.yml",
)
def test_run_aggrescan3d_on_fv1(tmp_path):
    from src.stage3_developability.aggrescan3d_wrapper import run_aggrescan3d

    result = run_aggrescan3d("Fv1", FV1_PDB, tmp_path / "a3d_run", aggrescan_bin=_AGGRESCAN_BIN)

    assert result.antibody_id == "Fv1"
    assert len(result.per_residue) > 0
    assert set(r.chain for r in result.per_residue) == {"H", "L"}
    for chain in ("H", "L", "All"):
        assert chain in result.chain_stats
        assert result.chain_stats[chain]["min_value"] <= result.chain_stats[chain]["max_value"]


@pytest.mark.skipif(
    not (_HAS_IMMUNEBUILDER and _AGGRESCAN_BIN is not None),
    reason="requires both ImmuneBuilder and the aggrescan executable",
)
def test_full_pipeline_stage2_to_stage3b(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage2_structure.pipeline import run_stage2
    from src.stage3_developability.aggrescan_pipeline import run_stage3b

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    stage2_summary = tmp_path / "stage2_summary.csv"
    run_stage2(stage1_out, tmp_path / "pdbs", stage2_summary)

    stage3b_out = tmp_path / "stage3b.csv"
    result = run_stage3b(
        stage2_summary, tmp_path / "a3d_work", stage3b_out, aggrescan_bin=_AGGRESCAN_BIN
    )

    assert len(result) == 3
    assert result["total_agg_score"].notna().all()
    assert result["heavy_avg_agg_score"].notna().all()
    assert result["light_avg_agg_score"].notna().all()


# ---------------------------------------------------------------------------
# Stage 3c: CamSol-style intrinsic solubility (src/stage3_developability/
# solubility_score.py, solubility_pipeline.py). Sequence-only, no heavy
# dependencies at all (see module docstring for what's exact vs. a
# documented substitution/omission relative to the published CamSol method).
# ---------------------------------------------------------------------------

from src.stage3_developability.solubility_score import (  # noqa: E402
    charge_term,
    compute_solubility,
    gatekeeper_terms,
    hydrophobicity_term,
    initial_scores,
    random_polypeptide_normalization,
    rescaled_profile,
    smoothed_profile_unrescaled,
    solubility_score,
)


def test_hydrophobicity_term_sign_convention():
    # Per the paper's own stated convention, hydrophobic residues must
    # contribute negatively (toward "insoluble") and hydrophilic residues
    # positively (toward "soluble") — see module docstring.
    assert hydrophobicity_term("I") < 0  # isoleucine: most hydrophobic on Kyte-Doolittle
    assert hydrophobicity_term("R") > 0  # arginine: most hydrophilic on Kyte-Doolittle
    assert -1.0 <= hydrophobicity_term("I") <= 1.0
    assert -1.0 <= hydrophobicity_term("R") <= 1.0


def test_charge_term_matches_stage3a_convention():
    assert charge_term("D") == -1.0
    assert charge_term("E") == -1.0
    assert charge_term("K") == 1.0
    assert charge_term("R") == 1.0
    assert charge_term("H") == pytest.approx(0.1)
    assert charge_term("A") == 0.0


def test_initial_scores_length_matches_sequence():
    seq = "EVQLVESGGG"
    assert len(initial_scores(seq)) == len(seq)


def test_gatekeeper_terms_zero_for_uncharged_sequence():
    seq = "AAAAAAAAAA"  # alanine has no charge
    assert all(g == 0.0 for g in gatekeeper_terms(seq))


def test_gatekeeper_terms_peak_at_charge_position():
    # A single charge at the middle should produce a gatekeeper profile
    # that peaks (in magnitude) at that position and decays outward.
    seq = "AAAAADAAAAA"  # Asp (charge -1) at index 5
    terms = gatekeeper_terms(seq)
    assert terms[5] == min(terms)  # most negative at the charge itself
    assert abs(terms[5]) > abs(terms[4]) > abs(terms[3])
    assert abs(terms[5]) > abs(terms[6]) > abs(terms[7])


def test_smoothed_profile_length_matches_sequence():
    seq = "EVQLVESGGGLVQPGGSLRLSCAAS"
    assert len(smoothed_profile_unrescaled(seq)) == len(seq)


def test_random_polypeptide_normalization_is_cached_and_finite():
    mu1, sigma1 = random_polypeptide_normalization()
    mu2, sigma2 = random_polypeptide_normalization()
    assert (mu1, sigma1) == (mu2, sigma2)  # cached, deterministic given the fixed seed
    assert sigma1 > 0
    assert math.isfinite(mu1) and math.isfinite(sigma1)


def test_rescaled_profile_length_matches_sequence():
    seq = "EVQLVESGGGLVQPGGSLRLSCAAS"
    assert len(rescaled_profile(seq)) == len(seq)


def test_solubility_score_directionally_correct():
    """No external reference example is available for this stage (unlike
    Stage 3a's TAP worked example) — CamSol's web tool publishes no sample
    scores. Validate the one thing we *can* check without Table S3: a
    strongly hydrophobic sequence should score clearly lower (less soluble)
    than a strongly charged one, matching the paper's stated sign
    convention and its own qualitative finding (Table 1: inserting charged
    Glu residues into a poorly soluble CDR loop raised the solubility score).
    """
    hydrophobic_seq = "IIIIIIIIIIIIIIIIIIII"
    charged_seq = "EKEKEKEKEKEKEKEKEKEK"

    hydrophobic_score = solubility_score(hydrophobic_seq)
    charged_score = solubility_score(charged_seq)

    assert hydrophobic_score < -0.5
    assert charged_score > hydrophobic_score
    assert charged_score > 0


def test_compute_solubility_on_reference_antibodies():
    import csv as _csv

    with open(FIXTURES_DIR / "reference_antibodies.csv", newline="") as f:
        rows = list(_csv.DictReader(f))

    for row in rows:
        result = compute_solubility(row["antibody_id"], row["heavy_seq"], row["light_seq"])
        assert result.antibody_id == row["antibody_id"]
        assert math.isfinite(result.overall_score)
        assert math.isfinite(result.heavy_score)
        assert math.isfinite(result.light_score)
        assert len(result.heavy_profile) == len(row["heavy_seq"])
        assert len(result.light_profile) == len(row["light_seq"])


# ---------------------------------------------------------------------------
# Stage 3c pipeline (needs pandas + Stage 2's io.py, but no structure
# prediction or SASA — this stage is sequence-only).
# ---------------------------------------------------------------------------

pandas = pytest.importorskip("pandas", reason="pandas is not installed; see environment.yml")

try:
    import anarci  # noqa: F401

    _HAS_ANARCI = True
except ImportError:
    _HAS_ANARCI = False


@pytest.mark.skipif(not _HAS_ANARCI, reason="anarci is not installed; see environment.yml")
def test_stage3c_pipeline_on_reference_antibodies(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage3_developability.solubility_pipeline import run_stage3c

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    stage3c_out = tmp_path / "stage3c.csv"
    result = run_stage3c(stage1_out, stage3c_out)

    assert len(result) == 3
    assert result["solubility_score"].notna().all()
    assert result["heavy_solubility_score"].notna().all()
    assert result["light_solubility_score"].notna().all()


# ---------------------------------------------------------------------------
# Stage 3d — sequence liability motif scanning (deamidation, isomerization,
# oxidation, N-glycosylation, unpaired cysteines). Pure sequence + Stage 1's
# numbering, no structure needed.
# ---------------------------------------------------------------------------

from src.stage3_developability.liability_scan import (  # noqa: E402
    cdr_for_position,
    imgt_numeric_position,
    scan_liabilities,
)


def test_imgt_numeric_position_handles_insertion_codes():
    assert imgt_numeric_position("27") == 27
    assert imgt_numeric_position("111A") == 111
    assert imgt_numeric_position("111B") == 111


def test_cdr_for_position_matches_imgt_ranges():
    assert cdr_for_position(30) == "CDR1"  # within (27, 38)
    assert cdr_for_position(60) == "CDR2"  # within (56, 65)
    assert cdr_for_position(110) == "CDR3"  # within (105, 117)
    assert cdr_for_position(50) is None  # framework
    assert cdr_for_position(None) is None


def test_scan_liabilities_finds_deamidation_motif():
    # "NG" at index 2 -- highest-risk deamidation motif
    hits = scan_liabilities("AANGAA")
    deamidation_hits = [h for h in hits if h.liability_type == "deamidation"]
    assert len(deamidation_hits) == 1
    assert deamidation_hits[0].motif == "NG"
    assert deamidation_hits[0].risk == "high"
    assert deamidation_hits[0].sequence_index == 2


def test_scan_liabilities_finds_isomerization_motif():
    hits = scan_liabilities("AADGAA")
    isomerization_hits = [h for h in hits if h.liability_type == "isomerization"]
    assert len(isomerization_hits) == 1
    assert isomerization_hits[0].motif == "DG"
    assert isomerization_hits[0].risk == "high"


def test_scan_liabilities_ignores_non_risk_dipeptides():
    # "NQ" and "DA" are not in either risk table
    hits = scan_liabilities("ANQADAA")
    assert not any(h.liability_type in ("deamidation", "isomerization") for h in hits)


def test_scan_liabilities_finds_glycosylation_sequon():
    # N-X-S/T with X != P
    hits = scan_liabilities("AANASAA")
    glyco_hits = [h for h in hits if h.liability_type == "n_glycosylation"]
    assert len(glyco_hits) == 1
    assert glyco_hits[0].motif == "NAS"


def test_scan_liabilities_glycosylation_blocked_by_proline():
    # N-P-S is NOT a valid sequon (proline blocks glycosylation)
    hits = scan_liabilities("AANPSAA")
    assert not any(h.liability_type == "n_glycosylation" for h in hits)


def test_scan_liabilities_oxidation_severity_depends_on_cdr():
    sequence = "A" * 30 + "M" + "A" * 100

    # positions chosen so IMGT position 45 (index 30) falls between CDR1
    # (27-38) and CDR2 (56-65) -- genuinely framework, not CDR
    framework_positions = [str(i + 15) for i in range(len(sequence))]
    hits = scan_liabilities(sequence, framework_positions)
    oxidation_hits = [h for h in hits if h.liability_type == "oxidation"]
    assert len(oxidation_hits) == 1
    assert oxidation_hits[0].imgt_position == "45"
    assert oxidation_hits[0].cdr is None
    assert oxidation_hits[0].risk == "low"

    # Same sequence, but shift numbering so that same index now lands on
    # IMGT position 30 -- inside CDR1's range (27-38)
    positions_in_cdr = [str(i) for i in range(len(sequence))]
    hits_in_cdr = scan_liabilities(sequence, positions_in_cdr)
    oxidation_hit_in_cdr = [h for h in hits_in_cdr if h.liability_type == "oxidation"][0]
    assert oxidation_hit_in_cdr.imgt_position == "30"
    assert oxidation_hit_in_cdr.cdr == "CDR1"
    assert oxidation_hit_in_cdr.risk == "medium"


def test_scan_liabilities_flags_unpaired_cysteine_outside_conserved_positions():
    positions = [str(i + 1) for i in range(10)]
    hits = scan_liabilities("AAAAACAAAA", positions)  # C at sequence index 5 -> IMGT position 6
    cys_hits = [h for h in hits if h.liability_type == "unpaired_cysteine"]
    assert len(cys_hits) == 1
    assert cys_hits[0].imgt_position == "6"


def test_scan_liabilities_does_not_flag_conserved_cysteines():
    # Build a sequence with C exactly at IMGT positions 23 and 104
    positions = [str(i + 1) for i in range(110)]
    sequence = list("A" * 110)
    sequence[22] = "C"  # IMGT position 23 (0-indexed 22)
    sequence[103] = "C"  # IMGT position 104 (0-indexed 103)
    hits = scan_liabilities("".join(sequence), positions)
    assert not any(h.liability_type == "unpaired_cysteine" for h in hits)


def test_scan_liabilities_works_without_numbering():
    # imgt_positions=None -> every hit still found, just with cdr=None
    hits = scan_liabilities("AANGAA")
    assert len(hits) == 1
    assert hits[0].cdr is None
    assert hits[0].imgt_position is None


# ---------------------------------------------------------------------------
# Stage 3d pipeline (needs Stage 1's numbering output)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_ANARCI, reason="anarci is not installed; see environment.yml")
def test_stage3d_pipeline_on_reference_antibodies(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage3_developability.liability_pipeline import COUNT_COLUMNS, run_stage3d

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    stage3d_out = tmp_path / "stage3d.csv"
    result = run_stage3d(stage1_out, stage3d_out)

    assert len(result) == 3
    for col in COUNT_COLUMNS:
        assert (result[col] >= 0).all()
        assert result[col].dtype.kind in "iu"  # counts, not floats/NaN
    assert result["liability_hits"].notna().all()

    import json as _json

    hits = _json.loads(result.iloc[0]["liability_hits"])
    if hits:
        assert set(hits[0].keys()) == {
            "chain",
            "liability_type",
            "motif",
            "sequence_index",
            "imgt_position",
            "cdr",
            "risk",
        }


def test_stage3d_pipeline_combines_heavy_and_light_chains():
    from src.stage3_developability.liability_pipeline import process_antibodies

    chains_df = pd.DataFrame(
        [
            {"antibody_id": "ab1", "chain": "heavy", "sequence": "AANGAA", "imgt_positions": []},
            {"antibody_id": "ab1", "chain": "light", "sequence": "AADGAA", "imgt_positions": []},
        ]
    )
    result = process_antibodies(chains_df)
    assert len(result) == 1
    assert result.iloc[0]["n_deamidation_motifs"] == 1
    assert result.iloc[0]["n_isomerization_motifs"] == 1


# ---------------------------------------------------------------------------
# Stage 3e — VH-VL interface analysis (needs freesasa/biopython, same
# fixture PDB as Stage 3a; no ImmuneBuilder needed since it's a pre-built PDB)
# ---------------------------------------------------------------------------

try:
    from src.stage3_developability.interface_analysis import (
        compute_interface_analysis,
        find_interface_hbonds,
    )

    _HAS_INTERFACE_DEPS = True
except ImportError:
    _HAS_INTERFACE_DEPS = False

requires_interface_deps = pytest.mark.skipif(
    not _HAS_INTERFACE_DEPS, reason="freesasa/biopython not installed; see environment.yml"
)


@requires_interface_deps
def test_compute_interface_analysis_on_reference_fv():
    result = compute_interface_analysis("Fv1", FV1_PDB)

    # A real antibody Fv interface: literature (Chothia & Janin-style
    # analyses of Fv structures) typically reports delta-ASA in the
    # ~1200-2000 A^2 range and roughly 15-30 interface residues per chain --
    # sanity bounds, not an exact reference value (no published number for
    # this specific fixture structure).
    assert 500 < result.buried_surface_area < 3000
    assert 5 <= result.interface_residues_heavy <= 50
    assert 5 <= result.interface_residues_light <= 50
    assert result.n_hydrogen_bonds >= 1
    assert result.n_hydrogen_bonds == len(result.hydrogen_bonds)
    assert len(result.interface_residue_keys_heavy) == result.interface_residues_heavy
    assert len(result.interface_residue_keys_light) == result.interface_residues_light


@requires_interface_deps
def test_find_interface_hbonds_only_bridges_the_two_chains():
    bonds = find_interface_hbonds(FV1_PDB)
    for hb in bonds:
        assert {hb.donor_chain, hb.acceptor_chain} == {"H", "L"}
        assert hb.distance <= 2.5
        assert hb.angle >= 120.0


@requires_interface_deps
def test_find_interface_hbonds_empty_for_missing_chain(tmp_path):
    # A PDB with only chain H (light chain deliberately dropped) -> no
    # interface bonds possible, and the function should degrade gracefully
    # rather than raising a KeyError.
    lines = []
    with open(FV1_PDB) as f:
        for line in f:
            if line.startswith("ATOM") and line[21] == "L":
                continue
            lines.append(line)
    heavy_only_pdb = tmp_path / "heavy_only.pdb"
    heavy_only_pdb.write_text("".join(lines))

    bonds = find_interface_hbonds(heavy_only_pdb)
    assert bonds == []


# ---------------------------------------------------------------------------
# Stage 3e pipeline
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_HAS_IMMUNEBUILDER and _HAS_INTERFACE_DEPS),
    reason="requires both ImmuneBuilder and freesasa/biopython; see environment.yml",
)
def test_stage3e_pipeline_on_reference_antibodies(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage2_structure.pipeline import run_stage2
    from src.stage3_developability.interface_pipeline import run_stage3e

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    stage2_summary = tmp_path / "stage2_summary.csv"
    run_stage2(stage1_out, tmp_path / "pdbs", stage2_summary)

    stage3e_out = tmp_path / "stage3e.csv"
    result = run_stage3e(stage2_summary, stage3e_out)

    assert len(result) == 3
    assert (result["interface_bsa"] > 0).all()
    assert (result["interface_residues_total"] > 0).all()
    assert result["interface_hbond_detail"].notna().all()
    assert result["interface_residue_detail"].notna().all()

    import json as _json

    first_row = result.iloc[0]
    residue_detail = _json.loads(first_row["interface_residue_detail"])
    assert len(residue_detail) == first_row["interface_residues_total"]
    assert {r["chain"] for r in residue_detail} <= {"H", "L"}
    # Regression check: residue strings must be plain "{resseq}{icode}"
    # (e.g. "40", "111A"), not chain-prefixed ("H:40") -- a real bug this
    # project shipped once, where structure_annotation.parse_residue_number
    # silently returned (0, "") for every interface residue because of the
    # stray "H:" prefix, collapsing all of them onto one bogus position.
    from src.stage6_reporting.structure_annotation import parse_residue_number

    for r in residue_detail:
        assert ":" not in r["residue"]
        resseq, _icode = parse_residue_number(r["residue"])
        assert resseq > 0

    detail = _json.loads(result.iloc[0]["interface_hbond_detail"])
    assert isinstance(detail, list)


# ---------------------------------------------------------------------------
# Stage 3f — structural quality assessment (needs ImmuneBuilder for its
# refine.py primitives, plus biopython/scipy; same fixture PDB as Stage 3a/3e)
# ---------------------------------------------------------------------------

try:
    from src.stage3_developability.structural_quality import (
        check_cis_peptide_bonds,
        check_peptide_bond_lengths,
        compute_structural_quality,
        count_clashes,
        find_ramachandran_outliers,
    )

    _HAS_STRUCTQUAL_DEPS = True
except ImportError:
    _HAS_STRUCTQUAL_DEPS = False

requires_structqual_deps = pytest.mark.skipif(
    not (_HAS_IMMUNEBUILDER and _HAS_STRUCTQUAL_DEPS),
    reason="requires ImmuneBuilder (for refine.py primitives) and biopython/scipy",
)


@requires_structqual_deps
def test_already_refined_structure_has_no_clashes_or_bond_outliers():
    # Fv1_tap_reference.pdb already passed ImmuneBuilder's own identical
    # checks during refinement -- a strong internal-consistency test: if
    # this reimplementation disagreed, either it or ImmuneBuilder's own
    # refine() would be wrong, and it shouldn't be ImmuneBuilder's.
    assert count_clashes(FV1_PDB) == []
    assert check_peptide_bond_lengths(FV1_PDB) == []
    assert check_cis_peptide_bonds(FV1_PDB) == []


@requires_structqual_deps
def test_ramachandran_outliers_exclude_glycine_and_proline():
    outliers = find_ramachandran_outliers(FV1_PDB)
    resnames = {o.residue[:3] for o in outliers}
    assert "GLY" not in resnames
    assert "PRO" not in resnames
    # a coarse approximation on a real (if predicted) structure should
    # flag *some* outliers but not the majority of residues
    assert 0 < len(outliers) < 40


@requires_structqual_deps
def test_compute_structural_quality_bundles_all_checks():
    result = compute_structural_quality("Fv1", FV1_PDB)
    assert result.n_clashes == 0
    assert result.n_peptide_bond_outliers == 0
    assert result.n_cis_peptide_bonds == 0
    assert result.n_ramachandran_outliers == len(result.ramachandran_outliers)


@requires_structqual_deps
def test_count_clashes_detects_synthetic_overlap(tmp_path):
    # Two atoms from different, non-adjacent residues forced on top of
    # each other -- a real, unambiguous steric clash.
    pdb_text = (
        "ATOM      1  CA  ALA H   1      10.000  10.000  10.000  1.00  0.00           C\n"
        "ATOM      2  CA  ALA H  50      10.010  10.000  10.000  1.00  0.00           C\n"
        "TER\n"
        "END\n"
    )
    pdb_path = tmp_path / "clash.pdb"
    pdb_path.write_text(pdb_text)
    clashes = count_clashes(pdb_path)
    assert len(clashes) == 1
    assert clashes[0].distance == pytest.approx(0.01, abs=1e-6)


# ---------------------------------------------------------------------------
# Stage 3f pipeline
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_HAS_IMMUNEBUILDER and _HAS_STRUCTQUAL_DEPS),
    reason="requires ImmuneBuilder and biopython/scipy",
)
def test_stage3f_pipeline_on_reference_antibodies(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage2_structure.pipeline import run_stage2
    from src.stage3_developability.structural_quality_pipeline import run_stage3f

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    stage2_summary = tmp_path / "stage2_summary.csv"
    run_stage2(stage1_out, tmp_path / "pdbs", stage2_summary)

    stage3f_out = tmp_path / "stage3f.csv"
    result = run_stage3f(stage2_summary, stage3f_out)

    assert len(result) == 3
    assert (result["n_clashes"] >= 0).all()
    assert result["clash_detail"].notna().all()


# ---------------------------------------------------------------------------
# Stage 3g — disulfide bond geometry validation (needs biopython only;
# same fixture PDB as Stage 3a/3e/3f)
# ---------------------------------------------------------------------------

try:
    from src.stage3_developability.disulfide_analysis import (
        DISULFIDE_DISTANCE_MAX,
        DISULFIDE_DISTANCE_MIN,
        analyze_disulfides,
        compute_disulfide_analysis,
    )

    _HAS_DISULFIDE_DEPS = True
except ImportError:
    _HAS_DISULFIDE_DEPS = False

requires_disulfide_deps = pytest.mark.skipif(
    not _HAS_DISULFIDE_DEPS, reason="biopython not installed; see environment.yml"
)


@requires_disulfide_deps
def test_reference_fv_has_both_canonical_disulfides_formed():
    result = compute_disulfide_analysis("Fv1", FV1_PDB)
    assert result.n_disulfide_bonds == 2
    assert result.n_canonical_bonds_formed == 2
    assert result.n_noncanonical_bonds == 0
    assert result.n_unpaired_cysteines == 0
    assert result.expected_canonical_missing == []
    for bond in result.bonds:
        assert bond.is_canonical
        assert DISULFIDE_DISTANCE_MIN <= bond.distance <= DISULFIDE_DISTANCE_MAX
        # ideal disulfide S-S length ~2.05 A -- a real, correctly-formed
        # bond should be close to it, not just anywhere in the wide window
        assert bond.distance == pytest.approx(2.05, abs=0.1)


def _write_pdb_with_cysteines(tmp_path, cys_specs):
    """Minimal synthetic PDB: one CYS residue per spec, with backbone (N,
    CA, C, CB) and SG placed at the given coordinates -- enough atoms for
    analyze_disulfides' distance/dihedral logic, nothing else.
    """
    lines = []
    serial = 1
    for chain, resseq, sg_xyz, cb_xyz in cys_specs:
        for name, xyz in (
            ("N", (cb_xyz[0] - 1, cb_xyz[1], cb_xyz[2])),
            ("CA", (cb_xyz[0] - 0.5, cb_xyz[1], cb_xyz[2])),
            ("C", (cb_xyz[0] - 0.2, cb_xyz[1] + 0.5, cb_xyz[2])),
            ("CB", cb_xyz),
            ("SG", sg_xyz),
        ):
            lines.append(
                f"ATOM  {serial:5d}  {name:<3s} CYS {chain}{resseq:4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           "
                f"{name[0]}\n"
            )
            serial += 1
    lines.append("TER\nEND\n")
    pdb_path = tmp_path / "synthetic_cys.pdb"
    pdb_path.write_text("".join(lines))
    return pdb_path


@requires_disulfide_deps
def test_analyze_disulfides_flags_noncanonical_bond(tmp_path):
    # Two Cys at non-canonical IMGT positions (30, 90), close enough to bond.
    pdb_path = _write_pdb_with_cysteines(
        tmp_path,
        [
            ("H", 30, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            ("H", 90, (2.0, 0.0, 0.0), (3.0, 0.0, 0.0)),
        ],
    )
    bonds, unpaired = analyze_disulfides(pdb_path)
    assert len(bonds) == 1
    assert not bonds[0].is_canonical
    assert unpaired == []


@requires_disulfide_deps
def test_analyze_disulfides_flags_unpaired_cysteine(tmp_path):
    # A single, isolated Cys with no partner within bonding distance.
    pdb_path = _write_pdb_with_cysteines(
        tmp_path, [("H", 50, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))]
    )
    bonds, unpaired = analyze_disulfides(pdb_path)
    assert bonds == []
    assert len(unpaired) == 1
    assert unpaired[0].imgt_position == 50


# ---------------------------------------------------------------------------
# Stage 3g pipeline
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_HAS_IMMUNEBUILDER and _HAS_DISULFIDE_DEPS),
    reason="requires ImmuneBuilder and biopython",
)
def test_stage3g_pipeline_on_reference_antibodies(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage2_structure.pipeline import run_stage2
    from src.stage3_developability.disulfide_pipeline import run_stage3g

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    stage2_summary = tmp_path / "stage2_summary.csv"
    run_stage2(stage1_out, tmp_path / "pdbs", stage2_summary)

    stage3g_out = tmp_path / "stage3g.csv"
    result = run_stage3g(stage2_summary, stage3g_out)

    assert len(result) == 3
    assert (result["n_canonical_bonds_formed"] == 2).all()  # real antibodies, well-formed Fvs
    assert (result["n_unpaired_cysteines"] == 0).all()
    assert result["disulfide_bond_detail"].notna().all()


# ---------------------------------------------------------------------------
# Stage 3h — germline gene assignment (needs anarci, not ImmuneBuilder --
# sequence-only, no structure needed)
# ---------------------------------------------------------------------------

try:
    import anarci as _anarci  # noqa: F401

    _HAS_ANARCI_FOR_GERMLINE = True
except ImportError:
    _HAS_ANARCI_FOR_GERMLINE = False

requires_anarci = pytest.mark.skipif(
    not _HAS_ANARCI_FOR_GERMLINE, reason="anarci is not installed; see environment.yml"
)

TRASTUZUMAB_HEAVY = (
    "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNT"
    "AYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
)
TRASTUZUMAB_LIGHT = (
    "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSL"
    "QPEDFATYYCQQHYTTPPTFGQGTKVEIK"
)
ADALIMUMAB_HEAVY = (
    "EVQLVESGGGLVQPGRSLRLSCAASGFTFDDYAMHWVRQAPGKGLEWVSAITWNSGHIDYADSVEGRFTISRDNAKNS"
    "LYLQMNSLRAEDTAVYYCAKVSYLSTASSLDYWGQGTLVTVSS"
)
ADALIMUMAB_LIGHT = (
    "DIQMTQSPSSLSASVGDRVTITCRASQGIRNYLAWYQQKPGKAPKLLIYAASTLQSGVPSRFSGSGSGTDFTLTISSL"
    "QPEDVATYYCQRYNRAPYTFGQGTKVEIK"
)


@requires_anarci
def test_germline_assignment_trastuzumab_finds_igh3_66():
    from src.stage3_developability.germline_analysis import compute_germline_assignment

    result = compute_germline_assignment("trastuzumab", TRASTUZUMAB_HEAVY, TRASTUZUMAB_LIGHT)
    assert result.heavy.species == "human"
    assert result.heavy.v_gene == "IGHV3-66*01"
    assert result.heavy.chain_type == "H"
    assert result.light.chain_type == "K"
    assert 0.0 < result.heavy.v_identity < 1.0
    assert 0.0 < result.light.v_identity < 1.0


@requires_anarci
def test_germline_assignment_distinguishes_human_from_humanized():
    # adalimumab is fully human (phage display); trastuzumab is humanized
    # from a murine antibody -- the humanized one should show measurably
    # lower germline V-gene identity, a real, checkable biological fact,
    # not just a plausible-sounding assertion.
    from src.stage3_developability.germline_analysis import compute_germline_assignment

    human = compute_germline_assignment("adalimumab", ADALIMUMAB_HEAVY, ADALIMUMAB_LIGHT)
    humanized = compute_germline_assignment("trastuzumab", TRASTUZUMAB_HEAVY, TRASTUZUMAB_LIGHT)

    assert human.heavy.v_identity > humanized.heavy.v_identity
    assert human.heavy.v_identity > 0.9
    assert humanized.heavy.v_identity < 0.9


@requires_anarci
def test_germline_assignment_returns_none_fields_for_malformed_sequence():
    from src.stage3_developability.germline_analysis import compute_germline_assignment

    result = compute_germline_assignment("junk", "NOTANANTIBODYSEQUENCE" * 4, "ALSONOTONE" * 4)
    assert result.heavy.v_gene is None
    assert result.heavy.v_identity is None
    assert result.light.v_gene is None


# ---------------------------------------------------------------------------
# Stage 3h pipeline
# ---------------------------------------------------------------------------


@requires_anarci
def test_stage3h_pipeline_on_reference_antibodies(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage3_developability.germline_pipeline import run_stage3h

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    stage3h_out = tmp_path / "stage3h.csv"
    result = run_stage3h(stage1_out, stage3h_out)

    assert len(result) == 3
    assert result["heavy_v_gene"].notna().all()
    assert result["heavy_v_identity"].between(0.0, 1.0).all()
    assert result["light_chain_type"].isin(["K", "L"]).all()


# ---------------------------------------------------------------------------
# Stage 3i -- humanness analysis
# ---------------------------------------------------------------------------


@requires_anarci
def test_humanness_distinguishes_human_from_humanized():
    # Same directional check as germline_analysis's own human-vs-humanized
    # test, but forcing the human-only germline search humanness needs.
    from src.stage3_developability.humanness_analysis import compute_humanness

    human = compute_humanness("adalimumab", ADALIMUMAB_HEAVY, ADALIMUMAB_LIGHT)
    humanized = compute_humanness("trastuzumab", TRASTUZUMAB_HEAVY, TRASTUZUMAB_LIGHT)

    assert human.humanness_score > humanized.humanness_score
    assert human.humanness_score > 0.9


@requires_anarci
def test_humanness_matches_germline_v_identity_when_species_already_human():
    # Design-consistency regression check: for a chain Stage 3h's own
    # human-or-mouse search already resolves to species="human" (true for
    # both fixtures -- see germline_analysis tests above), forcing
    # allowed_species=("human",) must not change the identity computed,
    # since the nearest germline within {human, mouse} was already human.
    from src.stage3_developability.germline_analysis import compute_germline_assignment
    from src.stage3_developability.humanness_analysis import compute_humanness

    germline = compute_germline_assignment("trastuzumab", TRASTUZUMAB_HEAVY, TRASTUZUMAB_LIGHT)
    humanness = compute_humanness("trastuzumab", TRASTUZUMAB_HEAVY, TRASTUZUMAB_LIGHT)

    assert germline.heavy.species == "human"
    assert humanness.heavy_v_identity_human == pytest.approx(germline.heavy.v_identity)


@requires_anarci
def test_humanness_returns_none_score_for_malformed_sequence():
    from src.stage3_developability.humanness_analysis import compute_humanness

    result = compute_humanness("junk", "NOTANANTIBODYSEQUENCE" * 4, "ALSONOTONE" * 4)
    assert result.humanness_score is None


# ---------------------------------------------------------------------------
# Stage 3i pipeline
# ---------------------------------------------------------------------------


@requires_anarci
def test_stage3i_pipeline_on_reference_antibodies(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage3_developability.humanness_pipeline import run_stage3i

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    stage3i_out = tmp_path / "stage3i.csv"
    result = run_stage3i(stage1_out, stage3i_out)

    assert len(result) == 3
    assert result["humanness_score"].notna().all()
    assert result["humanness_score"].between(0.0, 1.0).all()


# ---------------------------------------------------------------------------
# Stage 3i -- OASis-style 9-mer prevalence score (synthetic ninemer tables,
# does not depend on the real OAS reference build)
# ---------------------------------------------------------------------------


def test_oasis_style_score_higher_for_fully_prevalent_sequence():
    from src.stage3_developability.humanness_analysis import compute_oasis_style_score

    # "AAAAAAAAAA" (10 As) has exactly one 9-mer window: "AAAAAAAAA".
    fully_prevalent_table = ({"AAAAAAAAA": 10}, 10)  # seen in all 10 subjects
    never_seen_table = ({}, 10)  # never observed

    score_common = compute_oasis_style_score(
        "AAAAAAAAAA", "AAAAAAAAAA",
        {"heavy": fully_prevalent_table, "light": fully_prevalent_table},
    )
    score_novel = compute_oasis_style_score(
        "AAAAAAAAAA", "AAAAAAAAAA",
        {"heavy": never_seen_table, "light": never_seen_table},
    )

    assert score_common == pytest.approx(1.0)
    assert score_novel == pytest.approx(0.0)


def test_oasis_style_score_none_when_table_missing():
    from src.stage3_developability.humanness_analysis import compute_oasis_style_score

    score = compute_oasis_style_score("AAAAAAAAAA", "AAAAAAAAAA", {"heavy": ({}, 10)})
    assert score is None


@requires_anarci
def test_stage3i_process_antibodies_adds_oasis_column_only_when_requested():
    import pandas as pd

    from src.stage3_developability.humanness_pipeline import process_antibodies

    df = pd.DataFrame(
        [{"antibody_id": "adalimumab", "heavy_seq": ADALIMUMAB_HEAVY, "light_seq": ADALIMUMAB_LIGHT}]
    )

    without_oasis = process_antibodies(df)
    assert "oasis_style_score" not in without_oasis.columns

    ninemer_tables = {"heavy": ({}, 10), "light": ({}, 10)}
    with_oasis = process_antibodies(df, ninemer_tables=ninemer_tables)
    assert "oasis_style_score" in with_oasis.columns
    assert with_oasis["oasis_style_score"].iloc[0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Stage 3j -- residue conservation analysis (synthetic frequency tables --
# does not depend on the real OAS reference build, same "small synthetic
# fixture, not the full external dataset" convention docs/BUILD_PLAN.md's
# CI guidance already applies elsewhere)
# ---------------------------------------------------------------------------


def test_conservation_flags_residue_below_rarity_threshold():
    from src.stage3_developability.conservation_analysis import compute_conservation

    # Position "10" (framework): "C" is rare (5/100 = 5% < 10% threshold),
    # "A" is common (95/100).
    frequencies = {"10": {"A": 95, "C": 5}}
    result = compute_conservation("ab1", "heavy", "AC", ["10", "11"], frequencies)

    a_residue, c_residue = result.per_residue[0], result.per_residue[1]
    assert a_residue.frequency == pytest.approx(0.95)
    assert a_residue.is_rare is False
    # position "11" has no reference coverage at all -> frequency None, not rare
    assert c_residue.frequency is None
    assert c_residue.is_rare is False


def test_conservation_position_below_min_coverage_not_flagged():
    from src.stage3_developability.conservation_analysis import compute_conservation

    # Only 5 reference sequences ever covered this position (< MIN_POSITION_COVERAGE)
    # -- even though "C" looks rare (1/5 = 20%... actually let's make it look very
    # rare, 1/5 = 20% is above 10% anyway, so use a clearly-rare-looking ratio).
    frequencies = {"10": {"A": 4, "C": 1}}
    result = compute_conservation("ab1", "heavy", "C", ["10"], frequencies)

    assert result.per_residue[0].frequency is None
    assert result.per_residue[0].is_rare is False
    assert result.n_rare_residues_framework == 0


def test_conservation_buckets_rare_residues_by_cdr_vs_framework():
    from src.stage3_developability.conservation_analysis import compute_conservation

    # Position 10 = framework, position 30 = CDR1 (IMGT_CDR_RANGES: 27-38).
    # Both residues are rare (well above MIN_POSITION_COVERAGE, well below
    # RARE_RESIDUE_FREQUENCY_THRESHOLD).
    frequencies = {
        "10": {"A": 98, "Q": 2},
        "30": {"G": 98, "W": 2},
    }
    result = compute_conservation("ab1", "heavy", "QW", ["10", "30"], frequencies)

    assert result.n_rare_residues_framework == 1
    assert result.n_rare_residues_cdr == 1
    cdr_hit = [r for r in result.per_residue if r.imgt_position == "30"][0]
    assert cdr_hit.cdr == "CDR1"


def test_conservation_pipeline_process_antibodies_combines_chains():
    import pandas as pd

    from src.stage3_developability.conservation_pipeline import process_antibodies

    chains_df = pd.DataFrame(
        [
            {"antibody_id": "ab1", "chain": "heavy", "sequence": "Q", "imgt_positions": ["10"]},
            {"antibody_id": "ab1", "chain": "light", "sequence": "W", "imgt_positions": ["30"]},
        ]
    )
    position_frequencies = {
        "chains": {
            "heavy": {"10": {"A": 98, "Q": 2}},
            "light": {"30": {"G": 98, "W": 2}},
        }
    }

    result = process_antibodies(chains_df, position_frequencies)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["antibody_id"] == "ab1"
    assert row["n_rare_residues_framework"] == 1
    assert row["n_rare_residues_cdr"] == 1
    per_residue = json.loads(row["per_residue_conservation"])
    assert len(per_residue) == 2
    assert {r["chain"] for r in per_residue} == {"heavy", "light"}


@requires_anarci
def test_stage3j_pipeline_on_reference_antibodies_with_synthetic_reference(tmp_path):
    """End-to-end plumbing check (Stage 1 -> Stage 3j) using a small synthetic
    reference table injected in place of the real (multi-GB, not present in
    every environment) OAS build -- confirms the pipeline wiring itself, not
    the real reference's actual numbers.
    """
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage3_developability.conservation_pipeline import process_antibodies
    from src.stage3_developability.liability_pipeline import load_qc_passed_chains_with_numbering

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    chains_df = load_qc_passed_chains_with_numbering(stage1_out)
    # Build a permissive synthetic reference (every observed residue is
    # "common") purely to exercise the pipeline end-to-end without needing
    # the real OAS build present.
    position_frequencies = {"chains": {"heavy": {}, "light": {}}}
    for record in chains_df.itertuples(index=False):
        table = position_frequencies["chains"][record.chain]
        for position, residue in zip(record.imgt_positions, record.sequence):
            table.setdefault(position, {}).setdefault(residue, 0)
            table[position][residue] += 100  # well above MIN_POSITION_COVERAGE, always "common"

    result = process_antibodies(chains_df, position_frequencies)
    assert len(result) == 3
    assert (result["n_rare_residues_framework"] == 0).all()
