"""Thera-SAbDab reference set: download + load for Stage 4 applicability-domain scoring.

Thera-SAbDab (Raybould et al. 2019, NAR, https://doi.org/10.1093/nar/gkz827)
is the "known good" reference cloud of clinical-stage/approved therapeutic
antibody sequences used to score how novel a query antibody is relative to
precedented ones — docs/BUILD_PLAN.md §4, §6 (Stage 4).

The dataset browser UI at opig.stats.ox.ac.uk was redesigned into a new
"SAbDab2" single-page app that doesn't expose an obvious download endpoint
for the therapeutics table (confirmed by inspecting its JS bundle's API
routes — none of the `/api/download/*` endpoints are therapeutics-specific,
only general PDB-structure ones). The underlying spreadsheet is still
served directly from the pre-redesign static path, confirmed by fetching
it and inspecting real content (1133 rows, 24 columns including sequences,
format, clinical stage, target), not just a 200 status (the SPA returns
200 with its own HTML shell for *any* unmatched path, a false positive we
checked for and ruled out).

Citation required by the database's own terms of use: Raybould, M.I.J.,
Marks, C. et al. (2019) Nucleic Acids Res. gkz827 — see docs/BUILD_PLAN.md
References #9 and LICENSES.md.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

THERA_SABDAB_URL = (
    "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/"
    "static/downloads/TheraSAbDab_SeqStruc_OnlineDownload.xlsx"
)

DEFAULT_REFERENCE_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "reference" / "TheraSAbDab_SeqStruc_OnlineDownload.xlsx"
)


def download_thera_sabdab(dest_path: str | Path = DEFAULT_REFERENCE_PATH, force: bool = False) -> Path:
    """Download the Thera-SAbDab spreadsheet if not already present."""
    dest_path = Path(dest_path)
    if dest_path.exists() and not force:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(THERA_SABDAB_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()

    content_type = response.headers.get("Content-Type", "")
    if "spreadsheetml" not in content_type and "octet-stream" not in content_type:
        raise RuntimeError(
            f"Thera-SAbDab download at {THERA_SABDAB_URL} returned unexpected "
            f"Content-Type {content_type!r} — the site may have changed; "
            "expected an .xlsx spreadsheet, not (e.g.) an HTML app-shell fallback."
        )

    dest_path.write_bytes(data)
    return dest_path


def load_thera_sabdab_reference(path: str | Path = DEFAULT_REFERENCE_PATH) -> pd.DataFrame:
    """Load Thera-SAbDab, filtered to entries with both a heavy and light chain
    sequence (single-domain/nanobody-only formats are dropped — this project's
    embedding approach is VH+VL paired, per docs/BUILD_PLAN.md Stage 4 step 1).

    Returns columns: antibody_id (the therapeutic's INN — unique in the
    dataset, 1104/1104 as of the 19-02-2025 snapshot), heavy_seq, light_seq,
    plus a few metadata columns useful for interpreting novelty results
    (format, target, highest clinical trial stage, estimated status).
    """
    path = Path(path)
    df = pd.read_excel(path, sheet_name=0)

    def _is_valid(series: pd.Series) -> pd.Series:
        return series.notna() & (series.astype(str).str.strip().str.lower() != "na")

    valid = _is_valid(df["HeavySequence"]) & _is_valid(df["LightSequence"])
    clean = df.loc[valid, :].copy()

    clean = clean.rename(
        columns={
            "Therapeutic": "antibody_id",
            "HeavySequence": "heavy_seq",
            "LightSequence": "light_seq",
            "Format": "format",
            "Target": "target",
            "Highest_Clin_Trial (Feb '25)": "highest_clinical_trial",
            "Est. Status": "estimated_status",
        }
    )
    clean["heavy_seq"] = clean["heavy_seq"].str.strip().str.upper()
    clean["light_seq"] = clean["light_seq"].str.strip().str.upper()

    columns = [
        "antibody_id",
        "heavy_seq",
        "light_seq",
        "format",
        "target",
        "highest_clinical_trial",
        "estimated_status",
    ]
    return clean[columns].reset_index(drop=True)
