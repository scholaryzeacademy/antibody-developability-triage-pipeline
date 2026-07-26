"""Load the GDPa1 benchmark dataset (Ginkgo Datapoints, PROPHET-Ab).

GDPa1 (huggingface.co/datasets/ginkgo-datapoints/GDPa1) is a *gated*
dataset: downloading it requires a Hugging Face account, accepting a
"CC-BY-with-restrictions" license (submitting name/company/work email),
and a personal access token — none of which this pipeline can do on a
user's behalf. This module therefore does not download GDPa1; it loads
the CSV from a local path (default: data/raw/GDPa1_v1.2_20250814.csv,
gitignored) that the user places there themselves after accepting the
dataset's terms. See LICENSES.md.

docs/BUILD_PLAN.md §4 estimated "246 clinical-stage antibodies, 9
developability properties" — the actual file has 246 rows (matches) and
13 assay columns (Titer, Purity, SEC %Monomer, SMAC, HIC, HAC, PR_CHO,
PR_Ova, AC-SINS_pH6.0, AC-SINS_pH7.4, Tonset, Tm1, Tm2; some of these,
e.g. Titer/Purity, are production/QC metrics rather than strictly
"developability" properties in the aggregation/solubility/viscosity
sense, but are included here since BUILD_PLAN §9.2 calls for correlating
against "the corresponding measured assay value" broadly, not a
pre-filtered subset).

The dataset also ships pre-computed cluster/fold assignments
(hierarchical_cluster_fold, random_fold,
hierarchical_cluster_IgG_isotype_stratified_fold) — used directly for
docs/BUILD_PLAN.md §9.3's scaffold-aware validation split, rather than
us re-deriving germline clusters ourselves.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_GDPA1_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "raw" / "GDPa1_v1.2_20250814.csv"
)

ASSAY_COLUMNS = (
    "Titer",
    "Purity",
    "SEC %Monomer",
    "SMAC",
    "HIC",
    "HAC",
    "PR_CHO",
    "PR_Ova",
    "AC-SINS_pH6.0",
    "AC-SINS_pH7.4",
    "Tonset",
    "Tm1",
    "Tm2",
)

FOLD_COLUMNS = (
    "hierarchical_cluster_fold",
    "random_fold",
    "hierarchical_cluster_IgG_isotype_stratified_fold",
)

# Assay column names -> a clean snake_case name safe for use as a DataFrame
# column / CSV header without quoting (spaces, %, dots, dashes all cause
# friction downstream in shells and some parquet/CSV round-trips).
_ASSAY_COLUMN_RENAME = {
    "SEC %Monomer": "sec_pct_monomer",
    "AC-SINS_pH6.0": "ac_sins_ph6_0",
    "AC-SINS_pH7.4": "ac_sins_ph7_4",
}


def clean_assay_column_name(raw_name: str) -> str:
    return _ASSAY_COLUMN_RENAME.get(raw_name, raw_name.lower())


def load_gdpa1(path: str | Path = DEFAULT_GDPA1_PATH) -> pd.DataFrame:
    """Load GDPa1, keyed by antibody_id = the antibody's common/INN name
    (e.g. "abagovomab", "trastuzumab") for consistency with every other
    stage's antibody_id convention (and to allow cross-referencing with
    Stage 4's Thera-SAbDab reference set, which uses the same naming).
    GDPa1's own ID (e.g. "GDPa1-001") is kept as gdpa1_id.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"GDPa1 data not found at {path}. This is a gated dataset — "
            "download it yourself from "
            "https://huggingface.co/datasets/ginkgo-datapoints/GDPa1 "
            "(requires an HF account and accepting its license terms) and "
            "place the CSV at this path."
        )
    df = pd.read_csv(path)

    rename = {"antibody_id": "gdpa1_id", "antibody_name": "antibody_id"}
    rename.update({col: clean_assay_column_name(col) for col in ASSAY_COLUMNS})
    df = df.rename(columns=rename)

    df["heavy_seq"] = df["vh_protein_sequence"].str.strip().str.upper()
    df["light_seq"] = df["vl_protein_sequence"].str.strip().str.upper()

    columns = (
        ["antibody_id", "gdpa1_id", "heavy_seq", "light_seq", "hc_subtype", "lc_subtype"]
        + list(FOLD_COLUMNS)
        + [clean_assay_column_name(c) for c in ASSAY_COLUMNS]
    )
    return df[columns].reset_index(drop=True)


def assay_columns_clean() -> list[str]:
    """The assay column names as they appear in load_gdpa1()'s output."""
    return [clean_assay_column_name(c) for c in ASSAY_COLUMNS]
