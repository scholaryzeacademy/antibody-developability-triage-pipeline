"""Tests for Stage 1 (src/stage1_qc_numbering/).

Uses the reference-antibody fixtures in tests/fixtures/ (trastuzumab,
adalimumab, pembrolizumab) for sanity checks, per docs/BUILD_PLAN.md §9.1.
Numbering/QC tests that require ANARCI (and its HMMER/germline-data
dependencies) are skipped if anarci is not importable, so the rest of the
suite still runs in environments where it hasn't been installed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.stage1_qc_numbering.io import load_input, read_csv, read_paired_fasta
from src.stage1_qc_numbering.pipeline import process_antibodies
from src.stage1_qc_numbering.qc import (
    check_conserved_cysteines,
    check_length,
    check_non_standard_residues,
)

anarci = pytest.importorskip(
    "anarci", reason="anarci is not installed; see environment.yml"
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# io.py
# ---------------------------------------------------------------------------


def test_read_csv_reference_fixtures():
    df = read_csv(FIXTURES_DIR / "reference_antibodies.csv")
    assert list(df.columns) == ["antibody_id", "heavy_seq", "light_seq"]
    assert set(df["antibody_id"]) == {"trastuzumab", "adalimumab", "pembrolizumab"}
    assert (df["heavy_seq"].str.len() > 0).all()
    assert (df["light_seq"].str.len() > 0).all()


def test_read_csv_accepts_alias_column_names(tmp_path):
    csv_path = tmp_path / "aliased.csv"
    csv_path.write_text("id,VH,VL\nab1,EVQLVESGGG,DIQMTQSPSS\n")
    df = read_csv(csv_path)
    assert list(df.columns) == ["antibody_id", "heavy_seq", "light_seq"]
    assert df.iloc[0]["antibody_id"] == "ab1"


def test_read_paired_fasta(tmp_path):
    fasta_path = tmp_path / "paired.fasta"
    fasta_path.write_text(
        ">ab1_H\nEVQLVESGGG\n>ab1_L\nDIQMTQSPSS\n"
    )
    df = read_paired_fasta(fasta_path)
    assert df.iloc[0]["antibody_id"] == "ab1"
    assert df.iloc[0]["heavy_seq"] == "EVQLVESGGG"
    assert df.iloc[0]["light_seq"] == "DIQMTQSPSS"


def test_read_paired_fasta_unpaired_record_raises(tmp_path):
    fasta_path = tmp_path / "unpaired.fasta"
    fasta_path.write_text(">ab1_H\nEVQLVESGGG\n")
    with pytest.raises(ValueError, match="missing light chain"):
        read_paired_fasta(fasta_path)


def test_load_input_dispatches_on_extension():
    df = load_input(FIXTURES_DIR / "reference_antibodies.csv")
    assert len(df) == 3


# ---------------------------------------------------------------------------
# qc.py (checks that don't need ANARCI numbering output)
# ---------------------------------------------------------------------------


def test_check_non_standard_residues_flags_bad_chars():
    assert check_non_standard_residues("EVQLVESGGG") == []
    flags = check_non_standard_residues("EVQLVXESGGGZ")
    assert len(flags) == 1
    assert "X" in flags[0] and "Z" in flags[0]


def test_check_length_flags_too_short_and_too_long():
    assert check_length("E" * 110) == []
    assert check_length("E" * 10) != []
    assert check_length("E" * 200) != []


def test_check_conserved_cysteines_missing():
    numbered = {(1, ""): "E", (23, ""): "A", (104, ""): "C"}
    flags = check_conserved_cysteines(numbered)
    assert flags == ["missing_conserved_cysteine:23"]


def test_check_conserved_cysteines_present():
    numbered = {(23, ""): "C", (104, ""): "C"}
    assert check_conserved_cysteines(numbered) == []


# ---------------------------------------------------------------------------
# End-to-end: reference antibodies should number cleanly and pass QC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("antibody_id", ["trastuzumab", "adalimumab", "pembrolizumab"])
def test_reference_antibody_passes_qc(antibody_id):
    df = read_csv(FIXTURES_DIR / "reference_antibodies.csv")
    row = df[df["antibody_id"] == antibody_id]
    result = process_antibodies(row)

    assert len(result) == 2  # heavy + light
    for _, chain_row in result.iterrows():
        assert chain_row["qc_pass"], (
            f"{antibody_id} {chain_row['chain']} chain failed QC: "
            f"{chain_row['qc_flags']}"
        )

    heavy = result[result["chain"] == "heavy"].iloc[0]
    light = result[result["chain"] == "light"].iloc[0]
    assert heavy["anarci_chain_type"] == "H"
    assert light["anarci_chain_type"] in ("K", "L")


def test_malformed_sequence_fails_qc():
    df = pd.DataFrame(
        [{"antibody_id": "junk", "heavy_seq": "NOTANANTIBODYSEQUENCE", "light_seq": "ALSONOTONE"}]
    )
    result = process_antibodies(df)
    assert not result["qc_pass"].any()
    assert (result["qc_flags"].str.contains("anarci_numbering_failed")).all()
