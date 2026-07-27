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


def embed_structure_html(pdb_path: str | Path, width: int = 420, height: int = 360) -> str:
    """Returns an HTML snippet rendering the antibody structure, cartoon
    representation colored by B-factor (per-residue error estimate, low
    error = high confidence = blue, high error = low confidence = red —
    the standard AlphaFold-style pLDDT-like convention, inverted since
    here lower means better).
    """
    import py3Dmol

    pdb_text = Path(pdb_path).read_text()

    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_text, "pdb")
    view.setStyle(
        {},
        {
            "cartoon": {
                "colorscheme": {
                    "prop": "b",
                    "gradient": "roygb",
                    "min": 0,
                    "max": 3,
                }
            }
        },
    )
    view.zoomTo()
    return view.write_html()
