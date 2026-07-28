"""Stage 6 orchestration: Stage 1-4 (+ optional Stage 5) outputs -> HTML report.

Produces, per docs/BUILD_PLAN.md §6:
  - one per-antibody "report card" (structure viz, descriptor panel, AD flag,
    plain-language risk summary) under ``<output_dir>/antibodies/``
  - one aggregate dashboard (benchmark correlation plot, novelty-score
    distribution, summary statistics) at ``<output_dir>/index.html``

Stage 5's benchmark tables (correlation matrix, applicability-domain
validation, scaffold-fold spread) are optional inputs — if not provided,
the dashboard degrades gracefully to descriptor/novelty-only sections
rather than failing, since Stage 6 should also work on an antibody set
that was never run through the GDPa1 benchmark.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from src.stage5_benchmark.pipeline import (
    ALL_DESCRIPTOR_COLUMNS,
    NOVELTY_COLUMN,
    STAGE3D_DESCRIPTOR_COLUMNS,
)

from .charts import bar_chart_svg, correlation_heatmap_svg, histogram_svg, scatter_svg, sequence_track_svg
from .data_loader import load_report_table
from .exports import build_json_export
from .pdf_export import generate_pdf_report
from .risk_summary import compute_developability_scorecard, flag_outliers, percentile_rank, summarize_flags
from .structure_annotation import (
    aggregation_scores_by_chain_in_order,
    aggregation_scores_by_residue,
    parse_residue_label,
    parse_residue_number,
    render_pdb_with_bfactor_override,
    residue_ca_coordinates,
    residue_scores_from_ordered_profile,
)
from .structure_viewer import embed_structure_html, embed_structure_html_from_text

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

_DISPLAY_OVERRIDES = {
    "psh": "PSH (surface hydrophobic patch)",
    "ppc": "PPC (positive patch)",
    "pnc": "PNC (negative patch)",
    "sfvcsp": "SFvCSP (Fv charge symmetry)",
    "cdr_length_total": "CDR length (total)",
    "n_cdr_vicinity_residues": "CDR-vicinity residues (n)",
    "n_salt_bridges": "Salt bridges (n)",
    "total_agg_score": "Aggrescan3D total score",
    "avg_agg_score": "Aggrescan3D avg score",
    "min_agg_score": "Aggrescan3D min score",
    "max_agg_score": "Aggrescan3D max score",
    "heavy_total_agg_score": "Aggrescan3D total score (heavy)",
    "heavy_avg_agg_score": "Aggrescan3D avg score (heavy)",
    "light_total_agg_score": "Aggrescan3D total score (light)",
    "light_avg_agg_score": "Aggrescan3D avg score (light)",
    "solubility_score": "CamSol-style solubility score",
    "heavy_solubility_score": "CamSol-style solubility score (heavy)",
    "light_solubility_score": "CamSol-style solubility score (light)",
    "net_heavy_charge": "Net heavy-chain charge",
    "net_light_charge": "Net light-chain charge",
}


def _display_name(column: str) -> str:
    if column in _DISPLAY_OVERRIDES:
        return _DISPLAY_OVERRIDES[column]
    if column.startswith("cdr_length_"):
        return f"{column[len('cdr_length_'):]} length"
    return column.replace("_", " ").strip().capitalize()


def ordinal(n: float | int) -> str:
    n = int(round(n))
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


_LIABILITY_TYPE_LABELS = {
    "deamidation": "Deamidation (Asn)",
    "isomerization": "Isomerization (Asp)",
    "oxidation": "Oxidation (Met/Trp)",
    "n_glycosylation": "N-glycosylation sequon",
    "unpaired_cysteine": "Unpaired cysteine",
}
_LIABILITY_RISK_TO_SEVERITY = {"high": "serious", "medium": "warning", "low": "good"}

# Every *_structure_html field below defaults to this size, matching the
# static report card's own narrow-column layout. build_antibody_context's
# structure_view_size param overrides it for other consumers with more
# screen real estate to work with (src/streamlit_app/, a wide-layout
# dashboard) -- the static report never passes an override, so its own
# appearance is unchanged by this parameter existing.
_DEFAULT_STRUCTURE_VIEW_SIZE = (420, 360)


def _liability_context(row: pd.Series, structure_view_size: tuple[int, int] = _DEFAULT_STRUCTURE_VIEW_SIZE) -> dict | None:
    """None if Stage 3d wasn't merged into this report table (its columns
    absent) -- lets the report card degrade gracefully, same convention as
    every other optional Stage 6 input.
    """
    if "liability_hits" not in row.index or pd.isna(row.get("liability_hits")):
        return None

    hits = json.loads(row["liability_hits"])
    counts = {col: int(row[col]) for col in STAGE3D_DESCRIPTOR_COLUMNS if col in row.index}
    hit_rows = [
        {
            "chain": h["chain"],
            "type_label": _LIABILITY_TYPE_LABELS.get(h["liability_type"], h["liability_type"]),
            "motif": h["motif"],
            "imgt_position": h["imgt_position"] or "—",
            "cdr": h["cdr"] or "framework",
            "risk": h["risk"],
            "severity": _LIABILITY_RISK_TO_SEVERITY.get(h["risk"], "warning"),
        }
        for h in hits
    ]
    # Highest-risk hits first, so the most actionable findings aren't
    # buried at the bottom of a long list.
    risk_order = {"high": 0, "medium": 1, "low": 2}
    hit_rows.sort(key=lambda r: risk_order.get(r["risk"], 1))

    risk_counts = {
        risk: sum(1 for r in hit_rows if r["risk"] == risk) for risk in ("high", "medium", "low")
    }

    liability_structure_html = None
    pdb_path = row.get("pdb_path")
    if pdb_path and hits:
        # heavy/light -> H/L: liability hits carry Stage 1's own chain
        # label convention ("heavy"/"light"), not the PDB's single-letter
        # chain.id -- see load_qc_passed_chains_with_numbering.
        severity_weight = {"high": 1.0, "medium": 0.6, "low": 0.3}
        residue_scores: dict[tuple[str, int, str], float] = {}
        for h in hits:
            if not h["imgt_position"]:
                continue
            chain_letter = "H" if h["chain"] == "heavy" else "L"
            resseq, icode = parse_residue_number(h["imgt_position"])
            weight = severity_weight.get(h["risk"], 0.3)
            key = (chain_letter, resseq, icode)
            # A residue with more than one hit keeps its highest severity,
            # not the last one encountered.
            residue_scores[key] = max(residue_scores.get(key, 0.0), weight)
        if residue_scores:
            pdb_text = render_pdb_with_bfactor_override(pdb_path, residue_scores)
            liability_structure_html = embed_structure_html_from_text(
                pdb_text, gradient="rwb", color_min=0.0, color_max=1.0,
                width=structure_view_size[0], height=structure_view_size[1],
            )

    return {
        "counts": counts,
        "risk_counts": risk_counts,
        "n_total": len(hits),
        "n_high_risk": risk_counts["high"],
        "hits": hit_rows,
        "liability_structure_html": liability_structure_html,
    }


def _flatten_hc_lc(by_chain: dict[str, list[float]]) -> list[float]:
    """Heavy-chain values followed by light-chain values, matching the
    order the sequence-track chart (one strip per antibody, not per chain)
    is rendered in on the report card.
    """
    return list(by_chain.get("H", [])) + list(by_chain.get("L", []))


def _hotspot_context(row: pd.Series, structure_view_size: tuple[int, int] = _DEFAULT_STRUCTURE_VIEW_SIZE) -> dict | None:
    """None if Stage 3b's per-residue data isn't available (column absent,
    or present but empty -- e.g. src/webapp/pipeline_runner.py's fallback
    when Aggrescan3D itself wasn't configured) -- degrades gracefully like
    every other optional Stage 6 section.
    """
    per_residue_json = row.get("per_residue_scores")
    if per_residue_json is None or pd.isna(per_residue_json):
        return None
    agg_by_chain = aggregation_scores_by_chain_in_order(per_residue_json)
    if not agg_by_chain:
        return None

    aggregation_values = _flatten_hc_lc(agg_by_chain)
    aggregation_track_svg = sequence_track_svg(aggregation_values)

    solubility_track_svg = None
    heavy_profile_json = row.get("heavy_solubility_profile")
    light_profile_json = row.get("light_solubility_profile")
    if pd.notna(heavy_profile_json) and pd.notna(light_profile_json):
        heavy_profile = json.loads(heavy_profile_json)
        light_profile = json.loads(light_profile_json)
        # Sign-flipped: CamSol's own convention is positive = soluble (good),
        # negative = insoluble (risk) -- the opposite of Aggrescan3D's
        # positive-is-risk convention. Flipping here keeps "red = higher
        # risk" consistent across both tracks (see charts.sequence_track_svg
        # docstring) rather than each track needing its own reading.
        solubility_values = [-v for v in heavy_profile + light_profile]
        solubility_track_svg = sequence_track_svg(solubility_values)

    hotspot_structure_html = None
    solubility_structure_html = None
    pdb_path = row.get("pdb_path")
    if pdb_path:
        residue_scores = aggregation_scores_by_residue(per_residue_json)
        if residue_scores:
            max_abs = max(abs(v) for v in residue_scores.values()) or 1.0
            pdb_text = render_pdb_with_bfactor_override(pdb_path, residue_scores)
            hotspot_structure_html = embed_structure_html_from_text(
                pdb_text, gradient="rwb", color_min=-max_abs, color_max=max_abs,
                width=structure_view_size[0], height=structure_view_size[1],
            )

        if pd.notna(heavy_profile_json) and pd.notna(light_profile_json):
            # CamSol's profile is sequence-only (no IMGT-tagged positions of
            # its own) -- positionally zip against the PDB's own residue
            # order instead of Stage 1 numbering, see
            # structure_annotation.residue_scores_from_ordered_profile.
            # Same sign flip as solubility_values above, so red = risk here too.
            solubility_scores = residue_scores_from_ordered_profile(
                pdb_path, {"H": [-v for v in heavy_profile], "L": [-v for v in light_profile]}
            )
            if solubility_scores:
                max_abs = max(abs(v) for v in solubility_scores.values()) or 1.0
                pdb_text = render_pdb_with_bfactor_override(pdb_path, solubility_scores)
                solubility_structure_html = embed_structure_html_from_text(
                    pdb_text, gradient="rwb", color_min=-max_abs, color_max=max_abs,
                    width=structure_view_size[0], height=structure_view_size[1],
                )

    return {
        "aggregation_track_svg": aggregation_track_svg,
        "solubility_track_svg": solubility_track_svg,
        "hotspot_structure_html": hotspot_structure_html,
        "solubility_structure_html": solubility_structure_html,
    }


# Kyte-Doolittle-normalized hydrophobicity (tap_style_panel.normalized_hydrophobicity)
# is always in [1, 2] -- an unsigned magnitude, not a signed quantity like charge or
# aggregation score. Re-centering on the scale's own midpoint before handing it to the
# diverging red/blue track (built for signed values) lets "above-average hydrophobicity
# for this scale" read as red and "below-average" as blue, rather than everything
# reading as one solid color because nothing in [1, 2] is ever negative.
_HYDROPHOBICITY_SCALE_MIDPOINT = 1.5


def _residue_scores_from_properties(
    entries: list[list], chain_label: str, value_index: int
) -> dict[tuple[str, int, str], float]:
    from .structure_annotation import parse_residue_number

    scores = {}
    for entry in entries:
        resseq, icode = parse_residue_number(entry[0])
        scores[(chain_label, resseq, icode)] = entry[value_index]
    return scores


def _surface_mapping_context(row: pd.Series, structure_view_size: tuple[int, int] = _DEFAULT_STRUCTURE_VIEW_SIZE) -> dict | None:
    """None if Stage 3a's per-residue hydrophobicity/charge profiles aren't
    available (older Stage 3a output predating this column, or the column
    present but empty) -- degrades gracefully like every other optional
    Stage 6 section.
    """
    heavy_json = row.get("heavy_residue_properties")
    light_json = row.get("light_residue_properties")
    if pd.isna(heavy_json) or pd.isna(light_json):
        return None

    heavy_entries = json.loads(heavy_json)
    light_entries = json.loads(light_json)
    if not heavy_entries and not light_entries:
        return None
    all_entries = heavy_entries + light_entries

    hydrophobicity_values = [e[2] - _HYDROPHOBICITY_SCALE_MIDPOINT for e in all_entries]
    charge_values = [e[3] for e in all_entries]  # already signed (-1, 0, +1, +0.1 for His)

    hydrophobicity_structure_html = None
    charge_structure_html = None
    pdb_path = row.get("pdb_path")
    if pdb_path:
        hydrophobicity_scores = _residue_scores_from_properties(heavy_entries, "H", 2)
        hydrophobicity_scores.update(_residue_scores_from_properties(light_entries, "L", 2))
        hydrophobicity_scores = {
            k: v - _HYDROPHOBICITY_SCALE_MIDPOINT for k, v in hydrophobicity_scores.items()
        }
        charge_scores = _residue_scores_from_properties(heavy_entries, "H", 3)
        charge_scores.update(_residue_scores_from_properties(light_entries, "L", 3))

        if hydrophobicity_scores:
            max_abs = max(abs(v) for v in hydrophobicity_scores.values()) or 1.0
            pdb_text = render_pdb_with_bfactor_override(pdb_path, hydrophobicity_scores)
            hydrophobicity_structure_html = embed_structure_html_from_text(
                pdb_text, gradient="rwb", color_min=-max_abs, color_max=max_abs,
                width=structure_view_size[0], height=structure_view_size[1],
            )
        if charge_scores:
            max_abs = max(abs(v) for v in charge_scores.values()) or 1.0
            pdb_text = render_pdb_with_bfactor_override(pdb_path, charge_scores)
            charge_structure_html = embed_structure_html_from_text(
                pdb_text, gradient="rwb", color_min=-max_abs, color_max=max_abs,
                width=structure_view_size[0], height=structure_view_size[1],
            )

    return {
        "hydrophobicity_track_svg": sequence_track_svg(hydrophobicity_values),
        "charge_track_svg": sequence_track_svg(charge_values),
        "hydrophobicity_structure_html": hydrophobicity_structure_html,
        "charge_structure_html": charge_structure_html,
    }


def load_reference_metadata() -> pd.DataFrame | None:
    """Thera-SAbDab's own metadata (target, format, clinical stage) for
    enriching Stage 4's nearest-reference lookup beyond a bare antibody_id
    -- loaded from the local cached spreadsheet only (never triggers a
    download from Stage 6), so this degrades to id-only comparisons if the
    file isn't already present (e.g. Stage 4 was never run locally).
    """
    from src.stage4_applicability_domain.reference_data import (
        DEFAULT_REFERENCE_PATH,
        load_thera_sabdab_reference,
    )

    if not Path(DEFAULT_REFERENCE_PATH).exists():
        return None
    return load_thera_sabdab_reference(DEFAULT_REFERENCE_PATH)


def _sequence_identity_pct(seq_a: str | None, seq_b: str | None) -> float | None:
    """Real alignment-based percent identity (global alignment, Needleman-
    Wunsch-style; Biopython, already a hard dependency for structure
    parsing elsewhere in Stage 6, so no new dependency) -- not a naive
    positional comparison, which would be wrong for antibodies of
    different lengths (CDR3 length varies a lot between antibodies).
    """
    if not seq_a or not seq_b:
        return None
    from Bio.Align import PairwiseAligner

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(seq_a, seq_b)[0]
    aligned_a, aligned_b = str(alignment[0]), str(alignment[1])
    if not aligned_a:
        return None
    matches = sum(1 for a, b in zip(aligned_a, aligned_b) if a == b and a != "-")
    return matches / len(aligned_a) * 100.0


def _reference_comparison_context(row: pd.Series, reference_metadata: pd.DataFrame | None) -> dict | None:
    """None if Stage 4 wasn't run with reference_ids (older output predating
    this column) -- degrades gracefully like every other optional section.
    """
    nearest_json = row.get("nearest_references")
    if pd.isna(nearest_json):
        return None
    nearest = json.loads(nearest_json)
    if not nearest:
        return None

    metadata_by_id = (
        reference_metadata.set_index("antibody_id").to_dict("index")
        if reference_metadata is not None
        else {}
    )
    query_heavy = row.get("heavy_seq")
    query_light = row.get("light_seq")
    rows = []
    for entry in nearest:
        meta = metadata_by_id.get(entry["antibody_id"], {})
        rows.append(
            {
                "antibody_id": entry["antibody_id"],
                "distance": entry["distance"],
                "target": meta.get("target"),
                "format": meta.get("format"),
                "highest_clinical_trial": meta.get("highest_clinical_trial"),
                "heavy_identity_pct": _sequence_identity_pct(query_heavy, meta.get("heavy_seq")),
                "light_identity_pct": _sequence_identity_pct(query_light, meta.get("light_seq")),
            }
        )
    return {"nearest": rows}


def _interface_context(row: pd.Series, structure_view_size: tuple[int, int] = _DEFAULT_STRUCTURE_VIEW_SIZE) -> dict | None:
    """None if Stage 3e wasn't merged into this report table -- degrades
    gracefully like every other optional Stage 6 section.
    """
    if "interface_bsa" not in row.index or pd.isna(row.get("interface_bsa")):
        return None

    hbond_json = row.get("interface_hbond_detail")
    hbonds = json.loads(hbond_json) if pd.notna(hbond_json) else []
    residue_json = row.get("interface_residue_detail")
    interface_residues = json.loads(residue_json) if pd.notna(residue_json) else []

    interface_structure_html = None
    pdb_path = row.get("pdb_path")
    if pdb_path and (interface_residues or hbonds):
        residue_scores = {
            (r["chain"], *parse_residue_number(r["residue"])): 1.0 for r in interface_residues
        }
        pdb_text = render_pdb_with_bfactor_override(pdb_path, residue_scores, default_bfactor=0.0)

        ca_coords = residue_ca_coordinates(pdb_path) if hbonds else {}
        lines = []
        for hb in hbonds:
            donor_key = (hb["donor_chain"], *parse_residue_label(hb["donor_residue"]))
            acceptor_key = (hb["acceptor_chain"], *parse_residue_label(hb["acceptor_residue"]))
            if donor_key in ca_coords and acceptor_key in ca_coords:
                lines.append(
                    {"start": ca_coords[donor_key], "end": ca_coords[acceptor_key], "color": "yellow"}
                )

        interface_structure_html = embed_structure_html_from_text(
            pdb_text, gradient="rwb", color_min=0.0, color_max=1.0, lines=lines,
            width=structure_view_size[0], height=structure_view_size[1],
        )

    return {
        "buried_surface_area": float(row["interface_bsa"]),
        "interface_residues_heavy": int(row["interface_residues_heavy"]),
        "interface_residues_light": int(row["interface_residues_light"]),
        "interface_residues_total": int(row["interface_residues_total"]),
        "n_hydrogen_bonds": int(row["interface_hydrogen_bonds"]),
        "hydrogen_bonds": hbonds,
        "interface_structure_html": interface_structure_html,
    }


_STRUCTQUAL_DETAIL_COLUMNS = {
    "n_clashes": "clash_detail",
    "n_peptide_bond_outliers": "peptide_bond_outlier_detail",
    "n_cis_peptide_bonds": "cis_peptide_bond_detail",
    "n_ramachandran_outliers": "ramachandran_outlier_detail",
}


def _structural_quality_context(row: pd.Series) -> dict | None:
    """None if Stage 3f wasn't merged into this report table -- degrades
    gracefully like every other optional Stage 6 section.
    """
    if "n_clashes" not in row.index or pd.isna(row.get("n_clashes")):
        return None

    counts = {count_col: int(row[count_col]) for count_col in _STRUCTQUAL_DETAIL_COLUMNS}
    detail = {
        count_col: (json.loads(row[detail_col]) if pd.notna(row.get(detail_col)) else [])
        for count_col, detail_col in _STRUCTQUAL_DETAIL_COLUMNS.items()
    }
    n_total_issues = counts["n_clashes"] + counts["n_peptide_bond_outliers"] + counts["n_cis_peptide_bonds"]

    return {
        "n_clashes": counts["n_clashes"],
        "n_peptide_bond_outliers": counts["n_peptide_bond_outliers"],
        "n_cis_peptide_bonds": counts["n_cis_peptide_bonds"],
        "n_ramachandran_outliers": counts["n_ramachandran_outliers"],
        "n_total_issues": n_total_issues,
        "clashes": detail["n_clashes"],
        "peptide_bond_outliers": detail["n_peptide_bond_outliers"],
        "cis_peptide_bonds": detail["n_cis_peptide_bonds"],
        "ramachandran_outliers": detail["n_ramachandran_outliers"],
    }


def _disulfide_context(row: pd.Series) -> dict | None:
    """None if Stage 3g wasn't merged into this report table -- degrades
    gracefully like every other optional Stage 6 section.
    """
    if "n_disulfide_bonds" not in row.index or pd.isna(row.get("n_disulfide_bonds")):
        return None

    bonds_json = row.get("disulfide_bond_detail")
    bonds = json.loads(bonds_json) if pd.notna(bonds_json) else []
    unpaired_json = row.get("unpaired_cysteine_detail")
    unpaired = json.loads(unpaired_json) if pd.notna(unpaired_json) else []
    missing_json = row.get("expected_canonical_missing")
    missing_chains = json.loads(missing_json) if pd.notna(missing_json) else []

    return {
        "n_disulfide_bonds": int(row["n_disulfide_bonds"]),
        "n_canonical_bonds_formed": int(row["n_canonical_bonds_formed"]),
        "n_noncanonical_bonds": int(row["n_noncanonical_bonds"]),
        "n_unpaired_cysteines": int(row["n_unpaired_cysteines"]),
        "expected_canonical_missing": missing_chains,
        "bonds": bonds,
        "unpaired": unpaired,
        "all_clear": (
            int(row["n_noncanonical_bonds"]) == 0
            and int(row["n_unpaired_cysteines"]) == 0
            and not missing_chains
        ),
    }


def _germline_context(row: pd.Series) -> dict | None:
    """None if Stage 3h wasn't merged into this report table -- degrades
    gracefully like every other optional Stage 6 section.
    """
    if "heavy_v_gene" not in row.index or pd.isna(row.get("heavy_v_gene")):
        return None

    def _pct(value) -> float | None:
        return None if pd.isna(value) else float(value) * 100.0

    return {
        "heavy": {
            "species": row.get("heavy_germline_species"),
            "v_gene": row.get("heavy_v_gene"),
            "v_identity_pct": _pct(row.get("heavy_v_identity")),
            "j_gene": row.get("heavy_j_gene"),
            "j_identity_pct": _pct(row.get("heavy_j_identity")),
        },
        "light": {
            "chain_type": row.get("light_chain_type"),
            "species": row.get("light_germline_species"),
            "v_gene": row.get("light_v_gene"),
            "v_identity_pct": _pct(row.get("light_v_identity")),
            "j_gene": row.get("light_j_gene"),
            "j_identity_pct": _pct(row.get("light_j_identity")),
        },
    }


def _humanness_context(row: pd.Series) -> dict | None:
    """None if Stage 3i wasn't merged into this report table -- degrades
    gracefully like every other optional Stage 6 section.
    """
    if "humanness_score" not in row.index or pd.isna(row.get("humanness_score")):
        return None

    def _pct(value) -> float | None:
        return None if pd.isna(value) else float(value) * 100.0

    return {
        "heavy_v_identity_human_pct": _pct(row.get("heavy_v_identity_human")),
        "light_v_identity_human_pct": _pct(row.get("light_v_identity_human")),
        "humanness_score_pct": _pct(row.get("humanness_score")),
        "oasis_style_score_pct": _pct(row.get("oasis_style_score")),
    }


def _conservation_context(row: pd.Series, structure_view_size: tuple[int, int] = _DEFAULT_STRUCTURE_VIEW_SIZE) -> dict | None:
    """None if Stage 3j wasn't merged into this report table -- degrades
    gracefully like every other optional Stage 6 section.
    """
    if "per_residue_conservation" not in row.index or pd.isna(row.get("per_residue_conservation")):
        return None

    per_residue = json.loads(row["per_residue_conservation"])
    rare_rows = [
        {
            "chain": r["chain"].capitalize(),
            "imgt_position": r["imgt_position"],
            "residue": r["residue"],
            "cdr": r["cdr"] or "framework",
            "frequency_pct": None if r["frequency"] is None else r["frequency"] * 100.0,
        }
        for r in per_residue
        if r["is_rare"]
    ]
    # Framework rarity first (the mutation-intolerance signal this project
    # actually flags), CDR rarity after (reported for context, expected --
    # see conservation_analysis.py's module docstring).
    rare_rows.sort(key=lambda r: (r["cdr"] != "framework", r["chain"], r["imgt_position"]))

    conservation_structure_html = None
    pdb_path = row.get("pdb_path")
    if pdb_path:
        # Uses every residue, not just rare_rows above -- a complete
        # "1 - frequency" heat map, so common residues still render (as
        # cool/background), not just the rare ones in isolation.
        residue_scores = {
            ("H" if r["chain"] == "heavy" else "L", *parse_residue_number(r["imgt_position"])): (
                1.0 - r["frequency"] if r["frequency"] is not None else 0.0
            )
            for r in per_residue
        }
        if residue_scores:
            pdb_text = render_pdb_with_bfactor_override(pdb_path, residue_scores, default_bfactor=0.0)
            conservation_structure_html = embed_structure_html_from_text(
                pdb_text, gradient="rwb", color_min=0.0, color_max=1.0,
                width=structure_view_size[0], height=structure_view_size[1],
            )

    return {
        "n_rare_residues_framework": int(row["n_rare_residues_framework"]),
        "n_rare_residues_cdr": int(row["n_rare_residues_cdr"]),
        "rare_residues": rare_rows,
        "conservation_structure_html": conservation_structure_html,
    }


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _load_stage5_tables(stage5_dir: str | Path | None) -> dict[str, pd.DataFrame]:
    if stage5_dir is None:
        return {}
    stage5_dir = Path(stage5_dir)
    tables = {}
    for name, filename in (
        ("correlation_matrix", "correlation_matrix.csv"),
        ("ad_summary", "applicability_domain_summary.csv"),
        ("scaffold_fold_spread", "scaffold_fold_spread.csv"),
        ("jain_correlation_matrix", "jain_correlation_matrix.csv"),
        ("gdpa1_jain_cross_dataset_consistency", "gdpa1_jain_cross_dataset_consistency.csv"),
        ("descriptor_correlation_matrix", "descriptor_correlation_matrix.csv"),
        ("redundant_descriptor_pairs", "redundant_descriptor_pairs.csv"),
    ):
        path = stage5_dir / filename
        if path.exists():
            tables[name] = pd.read_csv(path)
    return tables


def _load_reference_projection(stage4_path: str | Path) -> tuple[pd.DataFrame | None, float | None]:
    """Loads the reference cloud's 2D PCA coordinates + explained-variance
    metadata written as siblings of Stage 4's output
    (write_reference_projection) -- returns (None, None) gracefully if
    they're missing (e.g. Stage 4 output predating this feature), same
    convention as every other optional Stage 6 section.
    """
    stage4_path = Path(stage4_path)
    projection_path = stage4_path.with_name(f"{stage4_path.stem}_reference_projection.csv")
    metadata_path = stage4_path.with_name(f"{stage4_path.stem}_projection_metadata.json")
    if not projection_path.exists() or not metadata_path.exists():
        return None, None
    projection_df = pd.read_csv(projection_path)
    metadata = json.loads(metadata_path.read_text())
    return projection_df, metadata.get("explained_variance_ratio")


def _ad_scatter_context(
    row: pd.Series,
    reference_projection_df: pd.DataFrame | None,
    projection_explained_variance: float | None,
    nearest_reference_ids: list[str] | None = None,
) -> dict | None:
    """None if Stage 4 wasn't run with 2D-projection output, or the
    reference-projection sibling files weren't found -- degrades
    gracefully like every other optional Stage 6 section.

    ``nearest_reference_ids``, if given (the antibody_ids from
    _reference_comparison_context's own "nearest" list, computed by the
    caller so the k-NN JSON isn't parsed twice), highlights those specific
    points in the reference cloud -- otherwise this scatter shows *only*
    "here's the whole cloud and where the candidate sits", with no way to
    tell which precedented antibodies it's actually closest to without
    cross-referencing the separate reference-comparison table by eye.
    """
    if reference_projection_df is None or "novelty_pc1" not in row.index or pd.isna(row.get("novelty_pc1")):
        return None
    reference_points = list(
        zip(reference_projection_df["pc1"], reference_projection_df["pc2"])
    )
    query_points = [(row["antibody_id"], float(row["novelty_pc1"]), float(row["novelty_pc2"]))]

    highlighted_points = None
    if nearest_reference_ids:
        projection_by_id = reference_projection_df.set_index("antibody_id")
        highlighted_points = [
            (antibody_id, float(projection_by_id.loc[antibody_id, "pc1"]), float(projection_by_id.loc[antibody_id, "pc2"]))
            for antibody_id in nearest_reference_ids
            if antibody_id in projection_by_id.index
        ]

    return {
        "svg": scatter_svg(reference_points, query_points, highlighted_points=highlighted_points),
        "explained_variance_ratio": projection_explained_variance,
    }


def build_antibody_context(
    report_df: pd.DataFrame,
    row: pd.Series,
    assay_columns: list[str],
    generated_at: str,
    reference_metadata: pd.DataFrame | None = None,
    reference_projection_df: pd.DataFrame | None = None,
    projection_explained_variance: float | None = None,
    structure_view_size: tuple[int, int] = _DEFAULT_STRUCTURE_VIEW_SIZE,
) -> dict:
    descriptor_rows = []
    for column in ALL_DESCRIPTOR_COLUMNS:
        if column not in report_df.columns:
            continue
        value = row.get(column)
        value = None if pd.isna(value) else float(value)
        pct = percentile_rank(report_df[column], value) if value is not None else None
        pct = None if pct is None or pd.isna(pct) else pct
        descriptor_rows.append({"label": _display_name(column), "value": value, "percentile": pct})

    flags = flag_outliers(report_df, row)
    flag_dicts = [
        {"label": f.label, "value": f.value, "percentile": f.percentile, "severity": f.severity}
        for f in flags
    ]

    liability = _liability_context(row, structure_view_size)
    scorecard = compute_developability_scorecard(
        flags, liability["risk_counts"] if liability else None
    )
    _TIER_TO_SEVERITY = {"Low": "good", "Medium": "warning", "High": "critical"}
    overall_severity = _TIER_TO_SEVERITY[scorecard.tier]
    overall_label = f"{scorecard.tier} developability concern"

    novelty_knn = float(row.get(NOVELTY_COLUMN)) if pd.notna(row.get(NOVELTY_COLUMN)) else float("nan")
    novelty_mahalanobis = (
        float(row.get("novelty_mahalanobis_distance"))
        if pd.notna(row.get("novelty_mahalanobis_distance"))
        else float("nan")
    )
    novelty_pct = percentile_rank(report_df[NOVELTY_COLUMN], novelty_knn)
    novelty_pct = None if novelty_pct is None or pd.isna(novelty_pct) else novelty_pct

    assay_rows = []
    for column in assay_columns:
        if column in report_df.columns:
            value = row.get(column)
            assay_rows.append(
                {"label": column, "value": None if pd.isna(value) else float(value)}
            )
    has_ground_truth = any(r["value"] is not None for r in assay_rows)

    reference_comparison = _reference_comparison_context(row, reference_metadata)
    nearest_reference_ids = (
        [r["antibody_id"] for r in reference_comparison["nearest"]] if reference_comparison else None
    )

    return {
        "antibody_id": row["antibody_id"],
        "heavy_len": len(row["heavy_seq"]),
        "light_len": len(row["light_seq"]),
        "hc_subtype": row.get("hc_subtype"),
        "lc_subtype": row.get("lc_subtype"),
        "mean_error_estimate": float(row["mean_error_estimate"]),
        "novelty_knn": novelty_knn,
        "novelty_mahalanobis": novelty_mahalanobis,
        "novelty_percentile": novelty_pct,
        "cohort_size": len(report_df),
        "descriptor_rows": descriptor_rows,
        "flags": flag_dicts,
        "risk_summary_text": summarize_flags(flags),
        "overall_severity": overall_severity,
        "overall_label": overall_label,
        "scorecard_tier": scorecard.tier,
        "scorecard_rationale": scorecard.rationale,
        "assay_rows": assay_rows if has_ground_truth else [],
        "liability": liability,
        "hotspot": _hotspot_context(row, structure_view_size),
        "surface_mapping": _surface_mapping_context(row, structure_view_size),
        "reference_comparison": reference_comparison,
        "interface": _interface_context(row, structure_view_size),
        "structural_quality": _structural_quality_context(row),
        "disulfide": _disulfide_context(row),
        "germline": _germline_context(row),
        "humanness": _humanness_context(row),
        "conservation": _conservation_context(row, structure_view_size),
        "ad_scatter": _ad_scatter_context(
            row, reference_projection_df, projection_explained_variance, nearest_reference_ids
        ),
        "generated_at": generated_at,
    }


def run_stage6(
    stage1_path: str | Path,
    stage2_path: str | Path,
    stage3a_path: str | Path,
    stage3b_path: str | Path,
    stage3c_path: str | Path,
    stage4_path: str | Path,
    output_dir: str | Path,
    gdpa1_path: str | Path | None = None,
    stage5_dir: str | Path | None = None,
    dataset_name: str | None = None,
    stage3d_path: str | Path | None = None,
    stage3e_path: str | Path | None = None,
    stage3f_path: str | Path | None = None,
    stage3g_path: str | Path | None = None,
    stage3h_path: str | Path | None = None,
    stage3i_path: str | Path | None = None,
    stage3j_path: str | Path | None = None,
) -> pd.DataFrame:
    report_df = load_report_table(
        stage1_path,
        stage2_path,
        stage3a_path,
        stage3b_path,
        stage3c_path,
        stage4_path,
        gdpa1_path,
        stage3d_path=stage3d_path,
        stage3e_path=stage3e_path,
        stage3f_path=stage3f_path,
        stage3g_path=stage3g_path,
        stage3h_path=stage3h_path,
        stage3i_path=stage3i_path,
        stage3j_path=stage3j_path,
    )
    stage5_tables = _load_stage5_tables(stage5_dir)

    from src.stage5_benchmark.gdpa1_data import assay_columns_clean

    assay_columns = assay_columns_clean() if gdpa1_path is not None else []

    output_dir = Path(output_dir)
    (output_dir / "antibodies").mkdir(parents=True, exist_ok=True)

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)), autoescape=select_autoescape(["html", "j2"])
    )
    env.filters["ordinal"] = ordinal
    card_template = env.get_template("report_card.html.j2")
    dashboard_template = env.get_template("dashboard.html.j2")

    generated_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    reference_metadata = load_reference_metadata()
    reference_projection_df, projection_explained_variance = _load_reference_projection(stage4_path)

    antibody_index = []
    for _, row in report_df.iterrows():
        context = build_antibody_context(
            report_df, row, assay_columns, generated_at, reference_metadata,
            reference_projection_df, projection_explained_variance,
        )
        context["structure_html"] = embed_structure_html(row["pdb_path"])
        card_html = card_template.render(**context)
        (output_dir / "antibodies" / f"{row['antibody_id']}.html").write_text(card_html)

        antibody_id = context["antibody_id"]
        (output_dir / "antibodies" / f"{antibody_id}.json").write_text(
            json.dumps(build_json_export(context), indent=2)
        )
        generate_pdf_report(context, output_dir / "antibodies" / f"{antibody_id}.pdf")

        liability_ctx = context.get("liability")
        interface_ctx = context.get("interface")
        disulfide_ctx = context.get("disulfide")
        germline_ctx = context.get("germline")
        humanness_ctx = context.get("humanness")
        conservation_ctx = context.get("conservation")
        antibody_index.append(
            {
                "antibody_id": context["antibody_id"],
                "mean_error_estimate": context["mean_error_estimate"],
                "novelty_knn": context["novelty_knn"],
                "scorecard_tier": context["scorecard_tier"],
                "overall_severity": context["overall_severity"],
                "n_flags": len(context["flags"]),
                "n_liability_hits": liability_ctx["n_total"] if liability_ctx else None,
                "interface_bsa": interface_ctx["buried_surface_area"] if interface_ctx else None,
                "disulfide_all_clear": disulfide_ctx["all_clear"] if disulfide_ctx else None,
                "heavy_v_identity_pct": germline_ctx["heavy"]["v_identity_pct"] if germline_ctx else None,
                "humanness_score_pct": humanness_ctx["humanness_score_pct"] if humanness_ctx else None,
                "n_rare_residues_framework": (
                    conservation_ctx["n_rare_residues_framework"] if conservation_ctx else None
                ),
            }
        )

    correlation_heatmap = None
    if "correlation_matrix" in stage5_tables:
        corr_df = stage5_tables["correlation_matrix"]
        rho_lookup = {
            (r.descriptor, r.assay): r.rho for r in corr_df.itertuples(index=False)
        }
        descriptors_present = [d for d in ALL_DESCRIPTOR_COLUMNS if d in set(corr_df["descriptor"])]
        assays_present = sorted(set(corr_df["assay"]))
        correlation_heatmap = correlation_heatmap_svg(descriptors_present, assays_present, rho_lookup)

    novelty_hist = histogram_svg(
        report_df[NOVELTY_COLUMN].tolist(), x_label="novelty_knn_distance"
    )

    ad_scatter_svg = None
    ad_scatter_explained_variance = None
    if reference_projection_df is not None and "novelty_pc1" in report_df.columns:
        reference_points = list(zip(reference_projection_df["pc1"], reference_projection_df["pc2"]))
        query_points = [
            (r.antibody_id, float(r.novelty_pc1), float(r.novelty_pc2))
            for r in report_df.itertuples(index=False)
            if pd.notna(r.novelty_pc1)
        ]
        ad_scatter_svg = scatter_svg(reference_points, query_points)
        ad_scatter_explained_variance = projection_explained_variance

    # Clustering & diversity (Stage 4 extension, clustering.py) -- rides on
    # columns process_antibodies already adds to the same Stage 4 output
    # table (cluster_id, nearest_neighbor_within_batch_distance), no
    # separate optional-stage-path plumbing needed unlike Stage 3d-3j.
    cluster_scatter_svg = None
    cluster_table_rows = None
    near_duplicate_rows = None
    if "cluster_id" in report_df.columns and report_df["cluster_id"].notna().any():
        if reference_projection_df is not None and "novelty_pc1" in report_df.columns:
            cluster_query_points = [
                (r.antibody_id, float(r.novelty_pc1), float(r.novelty_pc2))
                for r in report_df.itertuples(index=False)
                if pd.notna(r.novelty_pc1)
            ]
            cluster_color_key = [
                int(r.cluster_id)
                for r in report_df.itertuples(index=False)
                if pd.notna(r.novelty_pc1)
            ]
            cluster_scatter_svg = scatter_svg(
                reference_points, cluster_query_points, color_key=cluster_color_key
            )
        cluster_table_rows = (
            report_df[["antibody_id", "cluster_id", "nearest_neighbor_within_batch_distance"]]
            .sort_values(["cluster_id", "antibody_id"])
            .to_dict("records")
        )
        # Near-duplicate flag: the closest pair(s) in this batch's embedding
        # space, worth a second look before treating both as independent
        # library entries -- not a fixed absolute distance threshold (this
        # project doesn't invent one), just the smallest gaps in this run,
        # for a human to judge.
        near_duplicate_rows = (
            report_df[["antibody_id", "nearest_neighbor_within_batch_distance"]]
            .dropna()
            .nsmallest(5, "nearest_neighbor_within_batch_distance")
            .to_dict("records")
        )

    ad_bar_svg = None
    ad_table_rows = None
    if "ad_summary" in stage5_tables:
        ad_df = stage5_tables["ad_summary"]
        ad_bar_svg = bar_chart_svg(ad_df["novelty_bin"].tolist(), ad_df["mean_abs_rho"].tolist())
        ad_table_rows = ad_df.to_dict("records")

    scaffold_spread_rows = None
    if "scaffold_fold_spread" in stage5_tables:
        scaffold_spread_rows = (
            stage5_tables["scaffold_fold_spread"].head(10).to_dict("records")
        )

    cross_dataset_rows = None
    if "gdpa1_jain_cross_dataset_consistency" in stage5_tables:
        cross_dataset_rows = stage5_tables["gdpa1_jain_cross_dataset_consistency"].to_dict("records")

    descriptor_redundancy_heatmap = None
    redundant_descriptor_rows = None
    if "descriptor_correlation_matrix" in stage5_tables:
        desc_corr_df = stage5_tables["descriptor_correlation_matrix"]
        descriptors_in_matrix = sorted(set(desc_corr_df["descriptor_a"]) | set(desc_corr_df["descriptor_b"]))
        rho_lookup = {}
        for r in desc_corr_df.itertuples(index=False):
            rho_lookup[(r.descriptor_a, r.descriptor_b)] = r.rho
            rho_lookup[(r.descriptor_b, r.descriptor_a)] = r.rho
        for d in descriptors_in_matrix:
            rho_lookup[(d, d)] = 1.0
        descriptor_redundancy_heatmap = correlation_heatmap_svg(
            descriptors_in_matrix, descriptors_in_matrix, rho_lookup
        )
    if "redundant_descriptor_pairs" in stage5_tables:
        redundant_descriptor_rows = stage5_tables["redundant_descriptor_pairs"].to_dict("records")

    _TIER_RANK = {"High": 0, "Medium": 1, "Low": 2}
    ranked_antibody_index = sorted(
        antibody_index,
        # tier first, then flag count descending (more flags = more attention-worthy
        # within the same tier), alphabetical only as the final tie-break --
        # this is the default sort the static table loads with; the client-side
        # sortable-column JS lets a viewer re-sort by any other column live.
        key=lambda a: (_TIER_RANK.get(a["scorecard_tier"], 1), -a["n_flags"], a["antibody_id"]),
    )
    # Only show a ranking-table column if at least one antibody in this run
    # actually has that optional Stage 3d-h data -- an all-"—" column is
    # noise, not a useful ranking dimension.
    show_liability_column = any(a["n_liability_hits"] is not None for a in ranked_antibody_index)
    show_interface_column = any(a["interface_bsa"] is not None for a in ranked_antibody_index)
    show_disulfide_column = any(a["disulfide_all_clear"] is not None for a in ranked_antibody_index)
    show_germline_column = any(a["heavy_v_identity_pct"] is not None for a in ranked_antibody_index)
    show_humanness_column = any(a["humanness_score_pct"] is not None for a in ranked_antibody_index)
    show_conservation_column = any(
        a["n_rare_residues_framework"] is not None for a in ranked_antibody_index
    )

    dashboard_html = dashboard_template.render(
        n_antibodies=len(report_df),
        dataset_name=dataset_name,
        generated_at=generated_at,
        correlation_heatmap_svg=correlation_heatmap,
        novelty_histogram_svg=novelty_hist,
        ad_bar_svg=ad_bar_svg,
        ad_table_rows=ad_table_rows,
        scaffold_spread_rows=scaffold_spread_rows,
        cross_dataset_rows=cross_dataset_rows,
        descriptor_redundancy_heatmap_svg=descriptor_redundancy_heatmap,
        ad_scatter_svg=ad_scatter_svg,
        ad_scatter_explained_variance=ad_scatter_explained_variance,
        redundant_descriptor_rows=redundant_descriptor_rows,
        antibody_index=ranked_antibody_index,
        show_liability_column=show_liability_column,
        show_interface_column=show_interface_column,
        show_disulfide_column=show_disulfide_column,
        show_germline_column=show_germline_column,
        show_humanness_column=show_humanness_column,
        show_conservation_column=show_conservation_column,
        cluster_scatter_svg=cluster_scatter_svg,
        cluster_table_rows=cluster_table_rows,
        near_duplicate_rows=near_duplicate_rows,
    )
    (output_dir / "index.html").write_text(dashboard_html)

    return report_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 6: HTML report generation.")
    parser.add_argument("--stage1", required=True)
    parser.add_argument("--stage2", required=True)
    parser.add_argument("--stage3a", required=True)
    parser.add_argument("--stage3b", required=True)
    parser.add_argument("--stage3c", required=True)
    parser.add_argument("--stage4", required=True)
    parser.add_argument(
        "--stage3d", default=None, help="Optional Stage 3d (liability scan) output table path"
    )
    parser.add_argument(
        "--stage3e", default=None, help="Optional Stage 3e (VH-VL interface analysis) output table path"
    )
    parser.add_argument(
        "--stage3f", default=None, help="Optional Stage 3f (structural quality) output table path"
    )
    parser.add_argument(
        "--stage3g", default=None, help="Optional Stage 3g (disulfide bond validation) output table path"
    )
    parser.add_argument(
        "--stage3h", default=None, help="Optional Stage 3h (germline assignment) output table path"
    )
    parser.add_argument(
        "--stage3i", default=None, help="Optional Stage 3i (humanness analysis) output table path"
    )
    parser.add_argument(
        "--stage3j", default=None, help="Optional Stage 3j (residue conservation) output table path"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--gdpa1", default=None, help="Optional GDPa1 CSV path, for ground-truth enrichment")
    parser.add_argument(
        "--stage5-dir", default=None, help="Optional Stage 5 output dir (correlation_matrix.csv etc.)"
    )
    parser.add_argument("--dataset-name", default=None)
    args = parser.parse_args()

    result = run_stage6(
        args.stage1,
        args.stage2,
        args.stage3a,
        args.stage3b,
        args.stage3c,
        args.stage4,
        args.output_dir,
        gdpa1_path=args.gdpa1,
        stage5_dir=args.stage5_dir,
        dataset_name=args.dataset_name,
        stage3d_path=args.stage3d,
        stage3e_path=args.stage3e,
        stage3f_path=args.stage3f,
        stage3g_path=args.stage3g,
        stage3h_path=args.stage3h,
        stage3i_path=args.stage3i,
        stage3j_path=args.stage3j,
    )
    print(f"Stage 6 complete: {len(result)} report cards + dashboard -> {args.output_dir}/index.html")


if __name__ == "__main__":
    main()
