"""Stage 3c — Intrinsic solubility score.

Reimplementation of the CamSol intrinsic-solubility formula (Sormanni et
al. 2015, https://doi.org/10.1016/j.jmb.2014.09.026) from the published
per-residue hydrophobicity/charge/pattern methodology. The CamSol web
server may only be used for small-scale manual spot-checks (docs/BUILD_PLAN.md
§6, Stage 3c Option B) — never as a production pipeline dependency.
"""
