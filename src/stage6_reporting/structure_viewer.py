"""Embeds a predicted structure (Stage 2 PDB) into a report card via py3Dmol.

py3Dmol's ``view.write_html()`` returns a self-contained ``<div>``+``<script>``
snippet that loads 3Dmol.js from a CDN and renders the structure client-side
— per docs/BUILD_PLAN.md §5 ("py3Dmol is lighter-weight and embeds directly
in HTML reports"). Colored by the per-residue error estimate ImmuneBuilder
already writes into the B-factor column (src/stage2_structure/predictor.py),
so viewers see prediction confidence directly on the structure without
needing a separate legend/table for it.
"""

from __future__ import annotations

from pathlib import Path


def embed_structure_html_from_text(
    pdb_text: str,
    width: int = 420,
    height: int = 360,
    gradient: str = "roygb",
    color_min: float = 0,
    color_max: float = 3,
) -> str:
    """Returns an HTML snippet rendering the antibody structure, cartoon
    representation colored by whatever's currently in the PDB's B-factor
    column.

    Default parameters color by the per-residue error estimate ImmuneBuilder
    itself writes into B-factor (low error = high confidence = blue, high
    error = low confidence = red — the standard AlphaFold-style pLDDT-like
    convention, inverted since here lower means better). Stage 6's hotspot-
    mapping view reuses this same function against *different* PDB text
    (see structure_annotation.render_pdb_with_bfactor_override) whose
    B-factors have been overwritten with a per-residue developability score
    instead, passing a diverging red/white/blue gradient and a symmetric
    min/max around zero.
    """
    import py3Dmol

    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_text, "pdb")
    view.setStyle(
        {},
        {
            "cartoon": {
                "colorscheme": {
                    "prop": "b",
                    "gradient": gradient,
                    "min": color_min,
                    "max": color_max,
                }
            }
        },
    )
    view.zoomTo()
    return view.write_html()


def embed_structure_html(pdb_path: str | Path, width: int = 420, height: int = 360) -> str:
    """File-path convenience wrapper around embed_structure_html_from_text
    for the default confidence-coloring view (the only place Stage 6 reads
    a PDB straight from disk rather than already having its text/an
    overridden copy in memory)."""
    return embed_structure_html_from_text(Path(pdb_path).read_text(), width=width, height=height)
