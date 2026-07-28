"""Tests for stage6 (see corresponding module under src/stage6_*/).

Uses the reference-antibody fixtures in tests/fixtures/ (e.g. trastuzumab,
adalimumab, pembrolizumab) for sanity checks, per docs/BUILD_PLAN.md §9.1.
None of these tests require ImmuneBuilder/ANARCI/Aggrescan3D to run — Stage
6 only consumes already-computed Stage 1-4 output tables and a PDB file
(tests/fixtures/Fv1_tap_reference.pdb stands in for a real Stage 2 output),
so its tests use fabricated small tables instead of running the earlier
stages.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src.stage6_reporting.charts import (
    bar_chart_svg,
    correlation_heatmap_svg,
    histogram_svg,
    scatter_svg,
    sequence_track_svg,
)
from src.stage6_reporting.exports import build_json_export
from src.stage6_reporting.risk_summary import (
    RiskFlag,
    compute_developability_scorecard,
    flag_outliers,
    summarize_flags,
)


def test_build_json_export_excludes_rendered_blobs_keeps_data():
    context = {
        "antibody_id": "ab1",
        "structure_html": "<div>huge py3dmol blob</div>",
        "hotspot": {"aggregation_track_svg": "<svg>...</svg>"},
        "surface_mapping": {"hydrophobicity_track_svg": "<svg>...</svg>"},
        "scorecard_tier": "Low",
        "descriptor_rows": [{"label": "psh", "value": 1.0, "percentile": 50.0}],
    }
    exported = build_json_export(context)
    assert exported == {
        "antibody_id": "ab1",
        "scorecard_tier": "Low",
        "descriptor_rows": [{"label": "psh", "value": 1.0, "percentile": 50.0}],
    }

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# risk_summary.py — cohort-relative outlier flagging, pure pandas
# ---------------------------------------------------------------------------


def _cohort_df(psh_values, solubility_values, novelty_values):
    n = len(psh_values)
    return pd.DataFrame(
        {
            "antibody_id": [f"ab{i}" for i in range(n)],
            "psh": psh_values,
            "solubility_score": solubility_values,
            "novelty_knn_distance": novelty_values,
        }
    )


def test_flag_outliers_flags_two_sided_extreme_low():
    # 20 antibodies, psh uniformly spread 0..19; ab0's psh=0 is the minimum
    # (0th percentile) and should be flagged as an extreme low outlier.
    cohort = _cohort_df(
        psh_values=list(range(20)),
        solubility_values=[0.5] * 20,
        novelty_values=[0.5] * 20,
    )
    row = cohort.iloc[0]
    flags = flag_outliers(cohort, row)
    flagged_columns = {f.column for f in flags}
    assert "psh" in flagged_columns


def test_flag_outliers_no_flags_for_middle_of_cohort():
    cohort = _cohort_df(
        psh_values=list(range(20)),
        solubility_values=[0.5] * 20,
        novelty_values=[0.5] * 20,
    )
    row = cohort.iloc[10]  # roughly the median -> shouldn't be an outlier
    flags = flag_outliers(cohort, row)
    assert flags == []


def test_flag_outliers_low_solubility_flagged_as_risk():
    cohort = _cohort_df(
        psh_values=[5.0] * 20,
        solubility_values=list(range(20)),  # ab0 has the lowest (worst) solubility
        novelty_values=[0.5] * 20,
    )
    row = cohort.iloc[0]
    flags = flag_outliers(cohort, row)
    assert any(f.column == "solubility_score" for f in flags)
    # High solubility (ab19, the max) should NOT be flagged -- only low is risk.
    flags_high = flag_outliers(cohort, cohort.iloc[19])
    assert not any(f.column == "solubility_score" for f in flags_high)


def test_flag_outliers_skips_missing_columns():
    # 20 rows so the middle value (ab10) isn't trivially in an extreme tail;
    # solubility_score/novelty_knn_distance are absent entirely.
    cohort = pd.DataFrame({"antibody_id": [f"ab{i}" for i in range(20)], "psh": list(range(20))})
    flags = flag_outliers(cohort, cohort.iloc[10])
    assert flags == []  # solubility_score/novelty columns absent -> silently skipped


def test_summarize_flags_empty_is_reassuring():
    text = summarize_flags([])
    assert "no" in text.lower() or "unremarkable" in text.lower()


def test_summarize_flags_nonempty_mentions_count():
    flags = [RiskFlag("psh", "high psh", 9.0, 97.0, "serious")]
    text = summarize_flags(flags)
    assert "1" in text


# ---------------------------------------------------------------------------
# compute_developability_scorecard -- transparent Low/Medium/High tier
# ---------------------------------------------------------------------------


def test_scorecard_is_low_with_no_signals():
    result = compute_developability_scorecard([], {})
    assert result.tier == "Low"
    assert "no cohort-outlier flags" in result.rationale[0]


def test_scorecard_single_high_liability_hit_is_medium_not_high():
    # A single high-risk liability motif (e.g. one NG deamidation hotspot)
    # is common even in approved therapeutics -- shouldn't alone trigger
    # the most alarming tier (see risk_summary.py's docstring).
    result = compute_developability_scorecard([], {"high": 1})
    assert result.tier == "Medium"
    assert any("1 high-risk sequence liability" in r for r in result.rationale)


def test_scorecard_three_high_liability_hits_is_high():
    result = compute_developability_scorecard([], {"high": 3})
    assert result.tier == "High"


def test_scorecard_two_serious_flags_is_high():
    flags = [
        RiskFlag("psh", "high psh", 9.0, 97.0, "serious"),
        RiskFlag("solubility_score", "low solubility", -2.0, 2.0, "serious"),
    ]
    result = compute_developability_scorecard(flags, {})
    assert result.tier == "High"


def test_scorecard_one_serious_flag_is_medium():
    flags = [RiskFlag("psh", "high psh", 9.0, 97.0, "serious")]
    result = compute_developability_scorecard(flags, {})
    assert result.tier == "Medium"


def test_scorecard_three_warning_flags_is_medium():
    flags = [
        RiskFlag("psh", "x", 1.0, 80.0, "warning"),
        RiskFlag("ppc", "y", 1.0, 80.0, "warning"),
        RiskFlag("pnc", "z", 1.0, 80.0, "warning"),
    ]
    result = compute_developability_scorecard(flags, {})
    assert result.tier == "Medium"


def test_scorecard_rationale_always_lists_every_contributing_factor():
    flags = [RiskFlag("psh", "x", 1.0, 96.0, "warning")]
    result = compute_developability_scorecard(flags, {"medium": 2})
    assert len(result.rationale) == 2
    assert any("warning" not in r and "outside the typical range" in r for r in result.rationale)
    assert any("medium-risk sequence liability" in r for r in result.rationale)


# ---------------------------------------------------------------------------
# charts.py — SVG generation, no external dependency
# ---------------------------------------------------------------------------


def test_correlation_heatmap_svg_contains_expected_cells():
    svg = correlation_heatmap_svg(
        descriptors=["psh", "ppc"],
        assays=["hic", "tm1"],
        rho_lookup={("psh", "hic"): 0.5, ("psh", "tm1"): float("nan"), ("ppc", "hic"): -0.3},
    )
    assert svg.startswith("<svg")
    assert svg.count("<rect") >= 4  # 2 descriptors x 2 assays
    assert "psh" in svg and "hic" in svg


def test_histogram_svg_handles_empty_and_normal_input():
    empty_svg = histogram_svg([])
    assert "<svg" in empty_svg

    svg = histogram_svg([0.1, 0.2, 0.2, 0.5, 0.9], n_bins=5, x_label="novelty")
    assert svg.startswith("<svg")
    assert "novelty" in svg


def test_bar_chart_svg_renders_all_labels():
    svg = bar_chart_svg(["bin_0", "bin_1", "bin_2"], [0.1, 0.3, 0.2])
    for label in ("bin_0", "bin_1", "bin_2"):
        assert label in svg


def test_sequence_track_svg_one_cell_per_position():
    svg = sequence_track_svg([1.0, -1.0, 0.5, None])
    assert svg.startswith("<svg")
    assert svg.count("<rect") == 4  # one cell per residue, no cdr_ranges given


def test_sequence_track_svg_marks_cdr_ranges():
    svg = sequence_track_svg([0.1] * 20, cdr_ranges=[(5, 10)])
    assert svg.count("<rect") == 21  # 20 residue cells + 1 CDR marker
    assert "CDR 6-10" in svg


# ---------------------------------------------------------------------------
# structure_annotation.py -- mapping per-residue scores onto B-factors
# ---------------------------------------------------------------------------

from src.stage6_reporting.structure_annotation import (  # noqa: E402
    aggregation_scores_by_residue,
    parse_residue_label,
    parse_residue_number,
    render_pdb_with_bfactor_override,
    residue_ca_coordinates,
    residue_scores_from_ordered_profile,
)


def test_parse_residue_number_with_and_without_insertion_code():
    assert parse_residue_number("27") == (27, "")
    assert parse_residue_number("111A") == (111, "A")


def test_parse_residue_number_falls_back_on_garbage():
    assert parse_residue_number("not-a-position") == (0, "")


def test_aggregation_scores_by_residue_parses_stage3b_json():
    per_residue_json = json.dumps(
        [["H", "27", "A", 1.5], ["H", "111A", "G", -0.3], ["L", "50", "S", 0.0]]
    )
    scores = aggregation_scores_by_residue(per_residue_json)
    assert scores[("H", 27, "")] == 1.5
    assert scores[("H", 111, "A")] == -0.3
    assert scores[("L", 50, "")] == 0.0


def test_render_pdb_with_bfactor_override_writes_scores_into_bfactor_column():
    pdb_path = FIXTURES_DIR / "Fv1_tap_reference.pdb"
    # Give every heavy-chain residue a distinctive score, light chain none.
    from Bio.PDB import PDBParser

    structure = PDBParser(QUIET=True).get_structure("x", str(pdb_path))
    heavy_residues = list(next(structure.get_models())["H"])
    scores = {("H", r.id[1], r.id[2].strip()): 9.0 for r in heavy_residues}

    pdb_text = render_pdb_with_bfactor_override(pdb_path, scores, default_bfactor=-1.0)

    import io as _io

    rewritten = PDBParser(QUIET=True).get_structure("y", _io.StringIO(pdb_text))
    model = next(rewritten.get_models())
    for atom in model["H"].get_atoms():
        assert atom.get_bfactor() == pytest.approx(9.0)
    for atom in model["L"].get_atoms():
        assert atom.get_bfactor() == pytest.approx(-1.0)


def test_parse_residue_label_strips_resname_prefix():
    assert parse_residue_label("CYS23A") == (23, "A")
    assert parse_residue_label("SER111") == (111, "")


def test_parse_residue_label_falls_back_on_garbage():
    assert parse_residue_label("??") == (0, "")


def test_residue_ca_coordinates_covers_every_residue():
    pdb_path = FIXTURES_DIR / "Fv1_tap_reference.pdb"
    coords = residue_ca_coordinates(pdb_path)

    from Bio.PDB import PDBParser

    structure = PDBParser(QUIET=True).get_structure("x", str(pdb_path))
    model = next(structure.get_models())
    n_residues_with_ca = sum(1 for chain in model for r in chain if "CA" in r)

    assert len(coords) == n_residues_with_ca
    assert all(len(v) == 3 for v in coords.values())
    # First heavy-chain residue's CA should match Bio.PDB's own coordinate.
    first_h = next(iter(model["H"]))
    key = ("H", first_h.id[1], first_h.id[2].strip())
    assert coords[key] == pytest.approx(tuple(float(c) for c in first_h["CA"].coord))


def test_residue_scores_from_ordered_profile_zips_positionally():
    pdb_path = FIXTURES_DIR / "Fv1_tap_reference.pdb"
    from Bio.PDB import PDBParser

    structure = PDBParser(QUIET=True).get_structure("x", str(pdb_path))
    model = next(structure.get_models())
    n_heavy = len(list(model["H"]))
    n_light = len(list(model["L"]))

    heavy_profile = [float(i) for i in range(n_heavy)]
    light_profile = [float(i) for i in range(n_light)]
    scores = residue_scores_from_ordered_profile(
        pdb_path, {"H": heavy_profile, "L": light_profile}
    )

    first_h = next(iter(model["H"]))
    key = ("H", first_h.id[1], first_h.id[2].strip())
    assert scores[key] == pytest.approx(0.0)
    last_h = list(model["H"])[-1]
    key_last = ("H", last_h.id[1], last_h.id[2].strip())
    assert scores[key_last] == pytest.approx(float(n_heavy - 1))


def test_residue_scores_from_ordered_profile_skips_length_mismatch():
    pdb_path = FIXTURES_DIR / "Fv1_tap_reference.pdb"
    # Deliberately wrong-length profile for the heavy chain -- should be
    # skipped entirely rather than mis-zipped against the wrong residues.
    scores = residue_scores_from_ordered_profile(pdb_path, {"H": [1.0, 2.0]})
    assert not any(k[0] == "H" for k in scores)


# ---------------------------------------------------------------------------
# structure_viewer.py -- py3Dmol HTML embedding
# ---------------------------------------------------------------------------

from src.stage6_reporting.structure_viewer import embed_structure_html_from_text  # noqa: E402


def test_embed_structure_html_without_lines_has_no_cylinder_call():
    pdb_text = (FIXTURES_DIR / "Fv1_tap_reference.pdb").read_text()
    html = embed_structure_html_from_text(pdb_text)
    assert "addCylinder" not in html


def test_embed_structure_html_with_lines_draws_cylinder_between_coordinates():
    pdb_text = (FIXTURES_DIR / "Fv1_tap_reference.pdb").read_text()
    html = embed_structure_html_from_text(
        pdb_text,
        lines=[{"start": (1.0, 2.0, 3.0), "end": (4.0, 5.0, 6.0), "color": "yellow"}],
    )
    assert "addCylinder" in html
    assert "1.0" in html and "4.0" in html


def test_sequence_track_svg_handles_empty_input():
    svg = sequence_track_svg([])
    assert svg.startswith("<svg")


def test_scatter_svg_renders_reference_and_query_points():
    reference_points = [(0.0, 0.0), (1.0, 1.0), (-1.0, -1.0)]
    query_points = [("candidate1", 0.5, 0.5)]
    svg = scatter_svg(reference_points, query_points)
    assert svg.startswith("<svg")
    assert svg.count("<circle") == 4  # 3 reference + 1 query
    assert "candidate1" in svg


def test_scatter_svg_highlighted_points_draw_lines_and_circles():
    reference_points = [(0.0, 0.0), (1.0, 1.0), (-1.0, -1.0)]
    query_points = [("candidate1", 0.5, 0.5)]
    highlighted = [("neighbor1", 1.0, 1.0), ("neighbor2", -1.0, -1.0)]

    svg = scatter_svg(reference_points, query_points, highlighted_points=highlighted)

    assert svg.count("<line") == 2
    assert "neighbor1" in svg and "neighbor2" in svg
    # 3 reference + 2 highlighted + 1 query = 6 circles
    assert svg.count("<circle") == 6


def test_scatter_svg_without_highlighted_points_draws_no_lines():
    svg = scatter_svg([(0.0, 0.0)], [("candidate1", 0.5, 0.5)])
    assert "<line" not in svg


def test_scatter_svg_labels_every_query_point_in_a_batch():
    reference_points = [(0.0, 0.0)]
    query_points = [("ab1", 1.0, 1.0), ("ab2", -1.0, -1.0), ("ab3", 2.0, 0.0)]
    svg = scatter_svg(reference_points, query_points)
    for aid in ("ab1", "ab2", "ab3"):
        assert aid in svg


def test_scatter_svg_handles_empty_reference():
    svg = scatter_svg([], [("ab1", 0.0, 0.0)])
    assert svg.startswith("<svg")
    assert "ab1" in svg


def test_scatter_svg_handles_all_empty():
    svg = scatter_svg([], [])
    assert svg.startswith("<svg")


# ---------------------------------------------------------------------------
# data_loader.py + pipeline.py — end-to-end on fabricated small tables
# ---------------------------------------------------------------------------


def _write_stage_tables(tmp_path: Path, pdb_source: Path) -> dict[str, Path]:
    antibody_ids = ["trastuzumab", "adalimumab"]
    heavy_seqs = {
        "trastuzumab": "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
        "adalimumab": "EVQLVESGGGLVQPGRSLRLSCAASGFTFDDYAMHWVRQAPGKGLEWVSAITWNSGHIDYADSVEGRFTISRDNAKNSLYLQMNSLRAEDTAVYYCAKVSYLSTASSLDYWGQGTLVTVSS",
    }
    light_seqs = {
        "trastuzumab": "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK",
        "adalimumab": "DIQMTQSPSSLSASVGDRVTITCRASQGIRNYLAWYQQKPGKAPKLLIYAASTLQSGVPSRFSGSGSGTDFTLTISSLQPEDVATYYCQRYNRAPYTFGQGTKVEIK",
    }

    stage1_rows = []
    for aid in antibody_ids:
        stage1_rows.append({"antibody_id": aid, "chain": "heavy", "sequence": heavy_seqs[aid], "qc_pass": True})
        stage1_rows.append({"antibody_id": aid, "chain": "light", "sequence": light_seqs[aid], "qc_pass": True})
    stage1_path = tmp_path / "stage1.csv"
    pd.DataFrame(stage1_rows).to_csv(stage1_path, index=False)

    pdb_dir = tmp_path / "pdbs"
    pdb_dir.mkdir()
    stage2_rows = []
    for aid in antibody_ids:
        pdb_path = pdb_dir / f"{aid}.pdb"
        pdb_path.write_text(pdb_source.read_text())
        stage2_rows.append(
            {"antibody_id": aid, "pdb_path": str(pdb_path), "mean_error_estimate": 0.5, "per_residue_error_estimate": "[]"}
        )
    stage2_path = tmp_path / "stage2.csv"
    pd.DataFrame(stage2_rows).to_csv(stage2_path, index=False)

    residue_properties = json.dumps(
        [["27", "TYR", 1.63, 0.0, True], ["28", "ASP", 1.0, -1.0, True], ["50", "LYS", 1.05, 1.0, False]]
    )
    stage3a_path = tmp_path / "stage3a.csv"
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "cdr_length_total": 60, "psh": 3.0, "ppc": 1.0, "pnc": 1.5,
             "sfvcsp": 0.2, "net_heavy_charge": 1.0, "net_light_charge": -1.0,
             "n_cdr_vicinity_residues": 40, "n_salt_bridges": 2,
             "heavy_residue_properties": residue_properties, "light_residue_properties": residue_properties},
            {"antibody_id": "adalimumab", "cdr_length_total": 55, "psh": 8.0, "ppc": 0.5, "pnc": 0.5,
             "sfvcsp": -0.1, "net_heavy_charge": 0.0, "net_light_charge": 0.0,
             "n_cdr_vicinity_residues": 35, "n_salt_bridges": 1,
             "heavy_residue_properties": residue_properties, "light_residue_properties": residue_properties},
        ]
    ).to_csv(stage3a_path, index=False)

    per_residue_scores = json.dumps(
        [["H", "27", "A", 0.5], ["H", "28", "L", -1.2], ["L", "50", "S", 0.8]]
    )
    stage3b_path = tmp_path / "stage3b.csv"
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "total_agg_score": 10.0, "avg_agg_score": 0.1, "min_agg_score": -1.0,
             "max_agg_score": 1.0, "heavy_total_agg_score": 6.0, "heavy_avg_agg_score": 0.1,
             "light_total_agg_score": 4.0, "light_avg_agg_score": 0.1, "per_residue_scores": per_residue_scores},
            {"antibody_id": "adalimumab", "total_agg_score": 50.0, "avg_agg_score": 0.9, "min_agg_score": -0.5,
             "max_agg_score": 2.0, "heavy_total_agg_score": 30.0, "heavy_avg_agg_score": 0.9,
             "light_total_agg_score": 20.0, "light_avg_agg_score": 0.9, "per_residue_scores": per_residue_scores},
        ]
    ).to_csv(stage3b_path, index=False)

    stage3c_path = tmp_path / "stage3c.csv"
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "solubility_score": 0.4, "heavy_solubility_score": 0.3, "light_solubility_score": 0.5,
             "heavy_solubility_profile": json.dumps([0.2, -0.5]), "light_solubility_profile": json.dumps([0.1])},
            {"antibody_id": "adalimumab", "solubility_score": -0.2, "heavy_solubility_score": -0.1, "light_solubility_score": -0.3,
             "heavy_solubility_profile": json.dumps([0.2, -0.5]), "light_solubility_profile": json.dumps([0.1])},
        ]
    ).to_csv(stage3c_path, index=False)

    nearest_references = json.dumps(
        [{"antibody_id": "pertuzumab", "distance": 0.12}, {"antibody_id": "margetuximab", "distance": 0.25}]
    )
    stage4_path = tmp_path / "stage4.csv"
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "novelty_knn_distance": 0.3, "novelty_mahalanobis_distance": 4.0,
             "nearest_references": nearest_references},
            {"antibody_id": "adalimumab", "novelty_knn_distance": 0.9, "novelty_mahalanobis_distance": 9.0,
             "nearest_references": nearest_references},
        ]
    ).to_csv(stage4_path, index=False)

    return {
        "stage1": stage1_path,
        "stage2": stage2_path,
        "stage3a": stage3a_path,
        "stage3b": stage3b_path,
        "stage3c": stage3c_path,
        "stage4": stage4_path,
    }


py3dmol = pytest.importorskip("py3Dmol", reason="py3Dmol not installed; see environment.yml")


def test_run_stage6_writes_dashboard_and_report_cards(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    result = run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    assert len(result) == 2
    assert (output_dir / "index.html").exists()
    for aid in ("trastuzumab", "adalimumab"):
        card_path = output_dir / "antibodies" / f"{aid}.html"
        assert card_path.exists()
        card_html = card_path.read_text()
        assert aid in card_html
        assert "3dmolviewer" in card_html  # structure viewer embedded
        assert "Developability scorecard" in card_html
        assert any(tier in card_html for tier in ("Low", "Medium", "High"))
        assert "Per-residue hotspot mapping" in card_html
        assert "Electrostatic &amp; hydrophobic surface mapping" in card_html
        # four distinct viewer instances: main confidence-colored structure,
        # aggregation hotspot, hydrophobicity, and charge
        viewer_ids = set(re.findall(r'id="(3dmolviewer_\d+)"', card_html))
        assert len(viewer_ids) == 4
        assert f'href="{aid}.json"' in card_html
        assert f'href="{aid}.pdf"' in card_html

        json_path = output_dir / "antibodies" / f"{aid}.json"
        assert json_path.exists()
        exported = json.loads(json_path.read_text())
        assert exported["antibody_id"] == aid
        assert "structure_html" not in exported
        assert "hotspot" not in exported
        assert "descriptor_rows" in exported
        assert "scorecard_tier" in exported

        pdf_path = output_dir / "antibodies" / f"{aid}.pdf"
        assert pdf_path.exists()
        assert pdf_path.read_bytes().startswith(b"%PDF")
        assert "Reference antibody comparison" in card_html
        assert "pertuzumab" in card_html
        assert "margetuximab" in card_html

    dashboard_html = (output_dir / "index.html").read_text()
    assert "2 antibodies profiled" in dashboard_html
    assert "Developability scorecard" in dashboard_html
    assert "trastuzumab.json" in dashboard_html
    assert "trastuzumab.pdf" in dashboard_html


def test_run_stage6_flags_show_up_for_extreme_antibody(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    # adalimumab has the higher agg score, lower solubility, higher novelty
    # of the two-antibody cohort -- with only two rows every descriptor is
    # trivially in one extreme tail or the other, so its card should carry
    # more (or equally severe) flags than trastuzumab's, not fewer.
    adalimumab_html = (output_dir / "antibodies" / "adalimumab.html").read_text()
    assert "badge-warning" in adalimumab_html or "badge-serious" in adalimumab_html


def test_reference_comparison_context_returns_none_without_nearest_references():
    from src.stage6_reporting.pipeline import _reference_comparison_context

    row = pd.Series({"antibody_id": "ab1"})
    assert _reference_comparison_context(row, None) is None


def test_reference_comparison_context_enriches_with_metadata():
    from src.stage6_reporting.pipeline import _reference_comparison_context

    row = pd.Series(
        {
            "antibody_id": "ab1",
            "heavy_seq": "EVQLVESGGGLVQPGG",
            "light_seq": "DIQMTQSPSSLSASVG",
            "nearest_references": json.dumps(
                [{"antibody_id": "pertuzumab", "distance": 0.1}, {"antibody_id": "unknown_ab", "distance": 0.5}]
            ),
        }
    )
    metadata = pd.DataFrame(
        [
            {
                "antibody_id": "pertuzumab",
                "target": "HER2",
                "format": "IgG1",
                "highest_clinical_trial": "Approved",
                "heavy_seq": "EVQLVESGGGLVQPGG",
                "light_seq": "DIQMTQSPSSLSASVA",
            }
        ]
    )
    context = _reference_comparison_context(row, metadata)
    assert context["nearest"][0] == {
        "antibody_id": "pertuzumab",
        "distance": 0.1,
        "target": "HER2",
        "format": "IgG1",
        "highest_clinical_trial": "Approved",
        "heavy_identity_pct": pytest.approx(100.0),
        "light_identity_pct": pytest.approx(15 / 16 * 100.0),
    }
    # unknown_ab isn't in the metadata table -- degrades to id+distance only
    assert context["nearest"][1]["antibody_id"] == "unknown_ab"
    assert context["nearest"][1]["target"] is None
    assert context["nearest"][1]["heavy_identity_pct"] is None


def test_sequence_identity_pct_handles_equal_and_missing_sequences():
    from src.stage6_reporting.pipeline import _sequence_identity_pct

    assert _sequence_identity_pct("EVQLVESGG", "EVQLVESGG") == pytest.approx(100.0)
    assert _sequence_identity_pct("EVQLVESGG", None) is None
    assert _sequence_identity_pct(None, "EVQLVESGG") is None
    assert _sequence_identity_pct("", "EVQLVESGG") is None


def test_sequence_identity_pct_partial_match_below_100():
    from src.stage6_reporting.pipeline import _sequence_identity_pct

    identity = _sequence_identity_pct("EVQLVESGGGLVQPGG", "EVQLVESGGGLVQPAA")
    assert 0.0 < identity < 100.0


# ---------------------------------------------------------------------------
# New 3D hotspot-mapping fields (CamSol, liability, conservation, interface)
# ---------------------------------------------------------------------------

_FV1_PDB = FIXTURES_DIR / "Fv1_tap_reference.pdb"


def _fv1_chain_lengths():
    from Bio.PDB import PDBParser

    structure = PDBParser(QUIET=True).get_structure("x", str(_FV1_PDB))
    model = next(structure.get_models())
    return len(list(model["H"])), len(list(model["L"]))


def test_hotspot_context_adds_solubility_structure_html():
    from src.stage6_reporting.pipeline import _hotspot_context

    n_heavy, n_light = _fv1_chain_lengths()
    row = pd.Series(
        {
            "pdb_path": str(_FV1_PDB),
            "per_residue_scores": json.dumps([["H", "1", "E", 0.5], ["L", "3", "D", -0.2]]),
            "heavy_solubility_profile": json.dumps([0.1] * n_heavy),
            "light_solubility_profile": json.dumps([0.2] * n_light),
        }
    )
    ctx = _hotspot_context(row)
    assert ctx["solubility_structure_html"] is not None
    assert "<svg" in ctx["solubility_structure_html"] or "3dmol" in ctx["solubility_structure_html"].lower()


def test_hotspot_context_solubility_structure_html_none_when_length_mismatches():
    from src.stage6_reporting.pipeline import _hotspot_context

    row = pd.Series(
        {
            "pdb_path": str(_FV1_PDB),
            "per_residue_scores": json.dumps([["H", "1", "E", 0.5]]),
            "heavy_solubility_profile": json.dumps([0.1, 0.2]),  # deliberately wrong length
            "light_solubility_profile": json.dumps([0.2, 0.3]),
        }
    )
    ctx = _hotspot_context(row)
    assert ctx["solubility_structure_html"] is None


def test_liability_context_adds_liability_structure_html():
    from src.stage6_reporting.pipeline import _liability_context

    hits = [
        {
            "chain": "heavy",
            "liability_type": "deamidation",
            "motif": "NG",
            "imgt_position": "27",
            "cdr": "CDR1",
            "risk": "high",
        }
    ]
    row = pd.Series({"pdb_path": str(_FV1_PDB), "liability_hits": json.dumps(hits)})
    ctx = _liability_context(row)
    assert ctx["liability_structure_html"] is not None


def test_liability_context_liability_structure_html_none_without_hits():
    from src.stage6_reporting.pipeline import _liability_context

    row = pd.Series({"pdb_path": str(_FV1_PDB), "liability_hits": json.dumps([])})
    ctx = _liability_context(row)
    assert ctx["liability_structure_html"] is None


def test_conservation_context_adds_conservation_structure_html():
    from src.stage6_reporting.pipeline import _conservation_context

    per_residue = [
        {"chain": "heavy", "imgt_position": "1", "residue": "E", "cdr": None, "frequency": 0.9, "is_rare": False},
        {"chain": "light", "imgt_position": "3", "residue": "D", "cdr": None, "frequency": 0.02, "is_rare": True},
    ]
    row = pd.Series(
        {
            "pdb_path": str(_FV1_PDB),
            "per_residue_conservation": json.dumps(per_residue),
            "n_rare_residues_framework": 1,
            "n_rare_residues_cdr": 0,
        }
    )
    ctx = _conservation_context(row)
    assert ctx["conservation_structure_html"] is not None


def test_interface_context_adds_interface_structure_html_with_correct_positions():
    from src.stage6_reporting.pipeline import _interface_context
    from src.stage6_reporting.structure_annotation import residue_ca_coordinates

    ca_coords = residue_ca_coordinates(_FV1_PDB)
    # Plain "{resseq}{icode}" residue strings -- the fixed convention (see
    # interface_analysis.py's regression-tested chain-prefix-stripping fix).
    row = pd.Series(
        {
            "pdb_path": str(_FV1_PDB),
            "interface_bsa": 1500.0,
            "interface_residues_heavy": 1,
            "interface_residues_light": 1,
            "interface_residues_total": 2,
            "interface_hydrogen_bonds": 1,
            "interface_hbond_detail": json.dumps(
                [{"donor_chain": "H", "donor_residue": "GLU1", "acceptor_chain": "L", "acceptor_residue": "ASP3",
                  "distance": 2.1, "angle": 150.0}]
            ),
            "interface_residue_detail": json.dumps(
                [{"chain": "H", "residue": "1"}, {"chain": "L", "residue": "3"}]
            ),
        }
    )
    ctx = _interface_context(row)
    assert ctx["interface_structure_html"] is not None
    # The H-bond line should actually connect the two real CA coordinates,
    # not (0,0,0)-ish garbage from a mis-parsed "H:1"-style residue string.
    assert str(round(ca_coords[("H", 1, "")][0], 1)) in ctx["interface_structure_html"]


def test_interface_context_respects_structure_view_size_override():
    # Regression check for the "small box" UI complaint: src/streamlit_app/
    # requests a larger viewer than the static report's default (420, 360)
    # -- confirm the override actually reaches the generated py3Dmol HTML,
    # not just get silently ignored by one of the intermediate call sites.
    from src.stage6_reporting.pipeline import _interface_context

    row = pd.Series(
        {
            "pdb_path": str(_FV1_PDB),
            "interface_bsa": 1500.0,
            "interface_residues_heavy": 1,
            "interface_residues_light": 0,
            "interface_residues_total": 1,
            "interface_hydrogen_bonds": 0,
            "interface_residue_detail": json.dumps([{"chain": "H", "residue": "1"}]),
        }
    )
    default_ctx = _interface_context(row)
    large_ctx = _interface_context(row, structure_view_size=(999, 888))

    # "width: 999px" (not a bare "999" substring search) -- raw PDB atom
    # coordinate text can coincidentally contain "999"-like digit runs
    # regardless of the requested viewer size, so match the specific CSS
    # the viewer div's size actually renders as.
    assert "width: 999px; height: 888px" in large_ctx["interface_structure_html"]
    assert "width: 999px; height: 888px" not in default_ctx["interface_structure_html"]


def test_interface_context_interface_structure_html_none_without_detail_columns():
    from src.stage6_reporting.pipeline import _interface_context

    row = pd.Series(
        {
            "pdb_path": str(_FV1_PDB),
            "interface_bsa": 1500.0,
            "interface_residues_heavy": 0,
            "interface_residues_light": 0,
            "interface_residues_total": 0,
            "interface_hydrogen_bonds": 0,
        }
    )
    ctx = _interface_context(row)
    assert ctx["interface_structure_html"] is None


def test_reference_comparison_context_works_without_metadata_at_all():
    from src.stage6_reporting.pipeline import _reference_comparison_context

    row = pd.Series(
        {"antibody_id": "ab1", "nearest_references": json.dumps([{"antibody_id": "pertuzumab", "distance": 0.1}])}
    )
    context = _reference_comparison_context(row, None)
    assert context["nearest"][0]["antibody_id"] == "pertuzumab"
    assert context["nearest"][0]["target"] is None


def test_surface_mapping_context_returns_none_without_residue_properties():
    from src.stage6_reporting.pipeline import _surface_mapping_context

    row = pd.Series({"antibody_id": "ab1"})
    assert _surface_mapping_context(row) is None


def test_surface_mapping_context_recenters_hydrophobicity():
    from src.stage6_reporting.pipeline import _surface_mapping_context

    # Ile-like max hydrophobicity (2.0, should recenter to +0.5 -> red) and
    # Arg-like min (1.0, should recenter to -0.5 -> blue); no charge, no PDB.
    entries = json.dumps([["27", "ILE", 2.0, 0.0, True], ["28", "ARG", 1.0, 1.0, True]])
    row = pd.Series(
        {
            "antibody_id": "ab1",
            "heavy_residue_properties": entries,
            "light_residue_properties": "[]",
            "pdb_path": None,
        }
    )
    context = _surface_mapping_context(row)
    assert context is not None
    assert context["hydrophobicity_structure_html"] is None  # no pdb_path -> no 3D view
    assert "position 1: 0.50" in context["hydrophobicity_track_svg"]  # 2.0 - 1.5 midpoint
    assert "position 2: -0.50" in context["hydrophobicity_track_svg"]  # 1.0 - 1.5 midpoint
    assert "svg" in context["charge_track_svg"]


def test_run_stage6_without_stage3d_omits_liability_section(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    card_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Sequence liability report" not in card_html


def test_run_stage6_with_stage3d_shows_liability_hits(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    stage3d_path = tmp_path / "stage3d.csv"
    pd.DataFrame(
        [
            {
                "antibody_id": "trastuzumab",
                "n_deamidation_motifs": 1,
                "n_deamidation_motifs_cdr": 1,
                "n_isomerization_motifs": 0,
                "n_isomerization_motifs_cdr": 0,
                "n_oxidation_motifs": 0,
                "n_oxidation_motifs_cdr": 0,
                "n_glycosylation_motifs": 0,
                "n_glycosylation_motifs_cdr": 0,
                "n_unpaired_cysteines": 0,
                "liability_hits": json.dumps(
                    [
                        {
                            "chain": "heavy",
                            "liability_type": "deamidation",
                            "motif": "NG",
                            "sequence_index": 10,
                            "imgt_position": "30",
                            "cdr": "CDR1",
                            "risk": "high",
                        }
                    ]
                ),
            },
            {
                "antibody_id": "adalimumab",
                "n_deamidation_motifs": 0,
                "n_deamidation_motifs_cdr": 0,
                "n_isomerization_motifs": 0,
                "n_isomerization_motifs_cdr": 0,
                "n_oxidation_motifs": 0,
                "n_oxidation_motifs_cdr": 0,
                "n_glycosylation_motifs": 0,
                "n_glycosylation_motifs_cdr": 0,
                "n_unpaired_cysteines": 0,
                "liability_hits": json.dumps([]),
            },
        ]
    ).to_csv(stage3d_path, index=False)

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
        stage3d_path=stage3d_path,
    )

    trastuzumab_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Sequence liability report" in trastuzumab_html
    assert "1 hit" in trastuzumab_html
    assert "high-risk" in trastuzumab_html
    assert "CDR1" in trastuzumab_html

    adalimumab_html = (output_dir / "antibodies" / "adalimumab.html").read_text()
    assert "No known liability motifs found" in adalimumab_html


def test_run_stage6_with_stage3e_shows_interface_analysis(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    hbond_detail = json.dumps(
        [
            {
                "donor_chain": "H",
                "donor_residue": "GLN44",
                "acceptor_chain": "L",
                "acceptor_residue": "GLN44",
                "distance": 1.85,
                "angle": 166.9,
            }
        ]
    )
    stage3e_path = tmp_path / "stage3e.csv"
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "interface_bsa": 1650.4, "interface_residues_heavy": 23,
             "interface_residues_light": 22, "interface_residues_total": 45, "interface_hydrogen_bonds": 1,
             "interface_hbond_detail": hbond_detail},
            {"antibody_id": "adalimumab", "interface_bsa": 1500.0, "interface_residues_heavy": 20,
             "interface_residues_light": 19, "interface_residues_total": 39, "interface_hydrogen_bonds": 0,
             "interface_hbond_detail": json.dumps([])},
        ]
    ).to_csv(stage3e_path, index=False)

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
        stage3e_path=stage3e_path,
    )

    trastuzumab_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "VH" in trastuzumab_html and "interface analysis" in trastuzumab_html
    assert "1650" in trastuzumab_html
    assert "GLN44" in trastuzumab_html

    adalimumab_html = (output_dir / "antibodies" / "adalimumab.html").read_text()
    assert "interface analysis" in adalimumab_html  # section present even with 0 h-bonds


def test_run_stage6_without_stage3e_omits_interface_section(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    card_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "interface analysis" not in card_html.lower()


def test_run_stage6_with_stage3f_shows_structural_quality(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    stage3f_path = tmp_path / "stage3f.csv"
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "n_clashes": 0, "n_peptide_bond_outliers": 0,
             "n_cis_peptide_bonds": 0, "n_ramachandran_outliers": 3,
             "clash_detail": json.dumps([]), "peptide_bond_outlier_detail": json.dumps([]),
             "cis_peptide_bond_detail": json.dumps([]),
             "ramachandran_outlier_detail": json.dumps(
                 [{"chain": "H", "residue": "VAL71", "phi": -130.0, "psi": -11.0}]
             )},
            {"antibody_id": "adalimumab", "n_clashes": 1, "n_peptide_bond_outliers": 0,
             "n_cis_peptide_bonds": 0, "n_ramachandran_outliers": 0,
             "clash_detail": json.dumps(
                 [{"chain_a": "H", "residue_a": "LEU5", "atom_a": "CD1", "chain_b": "H",
                   "residue_b": "TRP40", "atom_b": "CH2", "distance": 1.9}]
             ),
             "peptide_bond_outlier_detail": json.dumps([]), "cis_peptide_bond_detail": json.dumps([]),
             "ramachandran_outlier_detail": json.dumps([])},
        ]
    ).to_csv(stage3f_path, index=False)

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
        stage3f_path=stage3f_path,
    )

    trastuzumab_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Structural quality assessment" in trastuzumab_html
    assert "refinement succeeded cleanly" in trastuzumab_html  # 0 clash/bond/cis issues

    adalimumab_html = (output_dir / "antibodies" / "adalimumab.html").read_text()
    assert "LEU5" in adalimumab_html
    assert "TRP40" in adalimumab_html


def test_run_stage6_with_stage3g_shows_disulfide_validation(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    stage3g_path = tmp_path / "stage3g.csv"
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "n_disulfide_bonds": 2, "n_canonical_bonds_formed": 2,
             "n_noncanonical_bonds": 0, "n_unpaired_cysteines": 0, "n_expected_canonical_missing": 0,
             "expected_canonical_missing": json.dumps([]),
             "disulfide_bond_detail": json.dumps(
                 [{"chain_a": "H", "residue_a": "CYS23", "imgt_position_a": 23, "chain_b": "H",
                   "residue_b": "CYS104", "imgt_position_b": 104, "distance": 2.04, "dihedral": 73.0,
                   "is_canonical": True}]
             ),
             "unpaired_cysteine_detail": json.dumps([])},
            {"antibody_id": "adalimumab", "n_disulfide_bonds": 1, "n_canonical_bonds_formed": 0,
             "n_noncanonical_bonds": 0, "n_unpaired_cysteines": 1, "n_expected_canonical_missing": 1,
             "expected_canonical_missing": json.dumps(["H"]),
             "disulfide_bond_detail": json.dumps([]),
             "unpaired_cysteine_detail": json.dumps(
                 [{"chain": "H", "residue": "CYS23", "imgt_position": 23}]
             )},
        ]
    ).to_csv(stage3g_path, index=False)

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
        stage3g_path=stage3g_path,
    )

    trastuzumab_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Disulfide bond validation" in trastuzumab_html
    assert "Both canonical disulfides formed as expected" in trastuzumab_html

    adalimumab_html = (output_dir / "antibodies" / "adalimumab.html").read_text()
    assert "missing" in adalimumab_html
    assert "unpaired" in adalimumab_html
    assert "CYS23" in adalimumab_html


def test_run_stage6_without_stage3g_omits_disulfide_section(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    card_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Disulfide bond validation" not in card_html


def test_run_stage6_with_stage3h_shows_germline_assignment(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    stage3h_path = tmp_path / "stage3h.csv"
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "heavy_germline_species": "human", "heavy_v_gene": "IGHV3-66*01",
             "heavy_v_identity": 0.8247, "heavy_j_gene": "IGHJ4*01", "heavy_j_identity": 0.9286,
             "light_chain_type": "K", "light_germline_species": "human", "light_v_gene": "IGKV1-39*01",
             "light_v_identity": 0.8696, "light_j_gene": "IGKJ1*01", "light_j_identity": 0.9167},
            {"antibody_id": "adalimumab", "heavy_germline_species": "human", "heavy_v_gene": "IGHV3-9*01",
             "heavy_v_identity": 0.9293, "heavy_j_gene": "IGHJ4*01", "heavy_j_identity": 0.9286,
             "light_chain_type": "K", "light_germline_species": "human", "light_v_gene": "IGKV1-27*01",
             "light_v_identity": 0.9674, "light_j_gene": "IGKJ1*01", "light_j_identity": 0.9167},
        ]
    ).to_csv(stage3h_path, index=False)

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
        stage3h_path=stage3h_path,
    )

    trastuzumab_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Germline gene assignment" in trastuzumab_html
    assert "IGHV3-66*01" in trastuzumab_html
    assert "82.5%" in trastuzumab_html

    adalimumab_html = (output_dir / "antibodies" / "adalimumab.html").read_text()
    assert "IGHV3-9*01" in adalimumab_html
    assert "92.9%" in adalimumab_html


def test_run_stage6_without_stage3h_omits_germline_section(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    card_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Germline gene assignment" not in card_html


def test_run_stage6_with_stage3i_shows_humanness_analysis(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    stage3i_path = tmp_path / "stage3i.csv"
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "heavy_v_identity_human": 0.8247,
             "light_v_identity_human": 0.8696, "humanness_score": 0.84715, "oasis_style_score": 0.612},
            {"antibody_id": "adalimumab", "heavy_v_identity_human": 0.9293,
             "light_v_identity_human": 0.9674, "humanness_score": 0.94835, "oasis_style_score": 0.783},
        ]
    ).to_csv(stage3i_path, index=False)

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
        stage3i_path=stage3i_path,
    )

    trastuzumab_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Humanness analysis" in trastuzumab_html
    assert "84.7%" in trastuzumab_html
    assert "OASis-style score" in trastuzumab_html
    assert "61.2%" in trastuzumab_html

    dashboard_html = (output_dir / "index.html").read_text()
    assert "Humanness" in dashboard_html


def test_run_stage6_without_stage3i_omits_humanness_section(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    card_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Humanness analysis" not in card_html


def test_run_stage6_with_stage3j_shows_conservation_analysis(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    stage3j_path = tmp_path / "stage3j.csv"
    per_residue = [
        {"chain": "heavy", "imgt_position": "10", "residue": "Q", "cdr": None, "frequency": 0.03, "is_rare": True},
        {"chain": "heavy", "imgt_position": "30", "residue": "W", "cdr": "CDR1", "frequency": 0.02, "is_rare": True},
        {"chain": "light", "imgt_position": "15", "residue": "A", "cdr": None, "frequency": 0.5, "is_rare": False},
    ]
    pd.DataFrame(
        [
            {"antibody_id": "trastuzumab", "n_rare_residues_framework": 1, "n_rare_residues_cdr": 1,
             "per_residue_conservation": json.dumps(per_residue)},
            {"antibody_id": "adalimumab", "n_rare_residues_framework": 0, "n_rare_residues_cdr": 0,
             "per_residue_conservation": json.dumps([])},
        ]
    ).to_csv(stage3j_path, index=False)

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
        stage3j_path=stage3j_path,
    )

    trastuzumab_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Residue conservation analysis" in trastuzumab_html
    assert "CDR1" in trastuzumab_html

    dashboard_html = (output_dir / "index.html").read_text()
    assert "Rare framework residues" in dashboard_html


def test_run_stage6_without_stage3j_omits_conservation_section(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    card_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "Residue conservation analysis" not in card_html


def test_run_stage6_dashboard_shows_descriptor_redundancy(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    stage5_dir = tmp_path / "stage5_out"
    stage5_dir.mkdir()
    pd.DataFrame(
        [
            {"descriptor_a": "psh", "descriptor_b": "avg_agg_score", "n": 2, "rho": 0.95,
             "p_value": 0.05, "ci_low": 0.1, "ci_high": 1.0},
            {"descriptor_a": "psh", "descriptor_b": "solubility_score", "n": 2, "rho": 0.1,
             "p_value": 0.9, "ci_low": -0.5, "ci_high": 0.6},
        ]
    ).to_csv(stage5_dir / "descriptor_correlation_matrix.csv", index=False)
    pd.DataFrame(
        [{"descriptor_a": "psh", "descriptor_b": "avg_agg_score", "n": 2, "rho": 0.95,
          "p_value": 0.05, "ci_low": 0.1, "ci_high": 1.0}]
    ).to_csv(stage5_dir / "redundant_descriptor_pairs.csv", index=False)

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
        stage5_dir=stage5_dir,
    )

    dashboard_html = (output_dir / "index.html").read_text()
    assert "Descriptor redundancy" in dashboard_html
    assert "avg_agg_score" in dashboard_html
    assert "0.95" in dashboard_html


def test_run_stage6_dashboard_omits_redundancy_section_without_stage5_dir(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    dashboard_html = (output_dir / "index.html").read_text()
    assert "Descriptor redundancy" not in dashboard_html


def test_run_stage6_shows_ad_scatter_when_reference_projection_available(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    # add novelty_pc1/pc2 to the existing stage4 output
    stage4_df = pd.read_csv(paths["stage4"])
    stage4_df["novelty_pc1"] = [0.5, -0.3]
    stage4_df["novelty_pc2"] = [0.2, 0.6]
    stage4_df.to_csv(paths["stage4"], index=False)

    # write the reference-projection sibling files write_reference_projection produces
    stage4_path = Path(paths["stage4"])
    pd.DataFrame(
        {"antibody_id": ["ref1", "ref2", "ref3"], "pc1": [0.0, 1.0, -1.0], "pc2": [0.0, 1.0, -1.0]}
    ).to_csv(stage4_path.with_name("stage4_reference_projection.csv"), index=False)
    stage4_path.with_name("stage4_projection_metadata.json").write_text(
        json.dumps({"explained_variance_ratio": 0.25})
    )

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    dashboard_html = (output_dir / "index.html").read_text()
    assert "Applicability-domain 2D projection" in dashboard_html
    assert "25%" in dashboard_html

    trastuzumab_html = (output_dir / "antibodies" / "trastuzumab.html").read_text()
    assert "2D PCA projection" in trastuzumab_html
    assert "trastuzumab" in trastuzumab_html


def test_run_stage6_omits_ad_scatter_without_reference_projection(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    dashboard_html = (output_dir / "index.html").read_text()
    assert "Applicability-domain 2D projection" not in dashboard_html


def test_run_stage6_shows_clustering_section_when_cluster_columns_present(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")

    stage4_df = pd.read_csv(paths["stage4"])
    stage4_df["novelty_pc1"] = [0.5, -0.3]
    stage4_df["novelty_pc2"] = [0.2, 0.6]
    stage4_df["cluster_id"] = [0, 1]
    stage4_df["nearest_neighbor_within_batch_distance"] = [1.2, 1.2]
    stage4_df.to_csv(paths["stage4"], index=False)

    stage4_path = Path(paths["stage4"])
    pd.DataFrame(
        {"antibody_id": ["ref1", "ref2", "ref3"], "pc1": [0.0, 1.0, -1.0], "pc2": [0.0, 1.0, -1.0]}
    ).to_csv(stage4_path.with_name("stage4_reference_projection.csv"), index=False)
    stage4_path.with_name("stage4_projection_metadata.json").write_text(
        json.dumps({"explained_variance_ratio": 0.25})
    )

    output_dir = tmp_path / "report"
    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    dashboard_html = (output_dir / "index.html").read_text()
    assert "Clustering &amp; diversity" in dashboard_html
    assert "trastuzumab" in dashboard_html and "adalimumab" in dashboard_html


def test_run_stage6_omits_clustering_section_without_cluster_columns(tmp_path):
    from src.stage6_reporting.pipeline import run_stage6

    paths = _write_stage_tables(tmp_path, FIXTURES_DIR / "Fv1_tap_reference.pdb")
    output_dir = tmp_path / "report"

    run_stage6(
        paths["stage1"], paths["stage2"], paths["stage3a"], paths["stage3b"], paths["stage3c"], paths["stage4"],
        output_dir,
    )

    dashboard_html = (output_dir / "index.html").read_text()
    assert "Clustering &amp; diversity" not in dashboard_html


