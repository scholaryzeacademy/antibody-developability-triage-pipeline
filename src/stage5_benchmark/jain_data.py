"""Load the Jain et al. 2017 PNAS supplementary dataset (137 clinical-stage
antibodies, 12 biophysical assays) — docs/BUILD_PLAN.md §4's secondary/
cross-validation set, used per §9.5 to check cross-dataset consistency
against GDPa1 for any overlapping antibodies or property types.

Unlike GDPa1 this dataset isn't gated, but PNAS blocks automated scraping
of its supplementary-materials listing page, and guessing the direct file
URL pattern (the standard pnas.<doi-suffix>.sdNN.xlsx convention) failed
when tried programmatically. The user downloaded the three files manually
and placed them in data/raw/ (gitignored):
  - pnas.1616408114.sd01.xlsx  "Antibody-list"        (137 rows: name, format, clinical status)
  - pnas.1616408114.sd02.xlsx  "Sequence-information"  (137 rows: VH/VL sequences)
  - pnas.1616408114.sd03.xlsx  "Results-12-assays"     (137 rows + 1 footnote row: the 12 assays)

SD01 and SD02's "Name" columns match exactly (verified: zero set
difference). SD03 has one extra non-antibody row (a footnote row that
pandas reads with the footnote text in the Name column and every other
column NaN) — dropped automatically by the inner join on Name below,
same as it would be for any name that doesn't match a real antibody.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
DEFAULT_SD01_PATH = _DATA_DIR / "pnas.1616408114.sd01.xlsx"
DEFAULT_SD02_PATH = _DATA_DIR / "pnas.1616408114.sd02.xlsx"
DEFAULT_SD03_PATH = _DATA_DIR / "pnas.1616408114.sd03.xlsx"

ASSAY_COLUMNS = (
    "HEK Titer (mg/L)",
    "Fab Tm by DSF (°C)",
    "SGAC-SINS AS100 ((NH4)2SO4 mM)",
    "HIC Retention Time (Min)a",
    "SMAC Retention Time (Min)a",
    "Slope for Accelerated Stability",
    "Poly-Specificity Reagent (PSR) SMP Score (0-1)",
    "Affinity-Capture Self-Interaction Nanoparticle Spectroscopy (AC-SINS) ∆λmax (nm) Average",
    "CIC Retention Time (Min)",
    "CSI-BLI Delta Response (nm)",
    "ELISA",
    "BVP ELISA",
)

_ASSAY_COLUMN_RENAME = {
    "HEK Titer (mg/L)": "hek_titer_mg_l",
    "Fab Tm by DSF (°C)": "fab_tm_dsf_c",
    "SGAC-SINS AS100 ((NH4)2SO4 mM)": "sgac_sins_as100_mm",
    "HIC Retention Time (Min)a": "hic_retention_min",
    "SMAC Retention Time (Min)a": "smac_retention_min",
    "Slope for Accelerated Stability": "accelerated_stability_slope",
    "Poly-Specificity Reagent (PSR) SMP Score (0-1)": "psr_smp_score",
    "Affinity-Capture Self-Interaction Nanoparticle Spectroscopy (AC-SINS) ∆λmax (nm) Average": "ac_sins_delta_lambda_max_nm",
    "CIC Retention Time (Min)": "cic_retention_min",
    "CSI-BLI Delta Response (nm)": "csi_bli_delta_response_nm",
    "ELISA": "elisa",
    "BVP ELISA": "bvp_elisa",
}


def clean_assay_column_name(raw_name: str) -> str:
    return _ASSAY_COLUMN_RENAME.get(raw_name, raw_name.lower())


def assay_columns_clean() -> list[str]:
    return [clean_assay_column_name(c) for c in ASSAY_COLUMNS]


def _require(path: Path, sd_number: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Jain et al. 2017 supplementary file {sd_number} not found at {path}. "
            "Download the three supplementary files (sd01: antibody list, sd02: "
            "sequences, sd03: 12-assay results) from the paper's PNAS page "
            "(doi.org/10.1073/pnas.1616408114, 'Supporting Information') and "
            "place them in data/raw/."
        )


def load_jain(
    sd01_path: str | Path = DEFAULT_SD01_PATH,
    sd02_path: str | Path = DEFAULT_SD02_PATH,
    sd03_path: str | Path = DEFAULT_SD03_PATH,
) -> pd.DataFrame:
    """Load and merge Jain et al. 2017's three supplementary files, keyed by
    antibody_id = the antibody's common/INN name (consistent with every
    other stage/dataset's antibody_id convention in this pipeline).
    """
    sd01_path, sd02_path, sd03_path = Path(sd01_path), Path(sd02_path), Path(sd03_path)
    _require(sd01_path, "sd01 (Antibody-list)")
    _require(sd02_path, "sd02 (Sequence-information)")
    _require(sd03_path, "sd03 (Results-12-assays)")

    sd01 = pd.read_excel(sd01_path, sheet_name=0)
    sd02 = pd.read_excel(sd02_path, sheet_name=0)
    sd03 = pd.read_excel(sd03_path, sheet_name=0)

    merged = sd02.merge(sd01, on="Name", how="inner", suffixes=("", "_sd01"))
    merged = merged.merge(sd03, on="Name", how="inner", suffixes=("", "_sd03"))

    merged = merged.rename(
        columns={
            "Name": "antibody_id",
            "VH": "heavy_seq",
            "VL": "light_seq",
            "LC Class": "lc_class",
            "Clinical Status": "clinical_status",
            "Original mAb Isotype or Format": "isotype_format",
        }
    )
    merged = merged.rename(columns={c: clean_assay_column_name(c) for c in ASSAY_COLUMNS})

    merged["heavy_seq"] = merged["heavy_seq"].str.strip().str.upper()
    merged["light_seq"] = merged["light_seq"].str.strip().str.upper()

    columns = (
        ["antibody_id", "heavy_seq", "light_seq", "lc_class", "clinical_status", "isotype_format"]
        + assay_columns_clean()
    )
    return merged[columns].reset_index(drop=True)
