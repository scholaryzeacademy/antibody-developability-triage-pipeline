"""Tests for Stage 2 (src/stage2_structure/).

io.py tests are pure-pandas and always run. The end-to-end prediction test
requires ImmuneBuilder (and its downloaded model weights) and is skipped
if unavailable, since that's a heavy optional dependency.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.stage2_structure.io import load_qc_passed_antibodies


# ---------------------------------------------------------------------------
# io.py — pivoting/filtering Stage 1 output, no ImmuneBuilder required
# ---------------------------------------------------------------------------


def _stage1_like_table(rows):
    return pd.DataFrame(
        rows,
        columns=["antibody_id", "chain", "sequence", "qc_pass"],
    )


def test_load_qc_passed_antibodies_keeps_fully_passed(tmp_path):
    df = _stage1_like_table(
        [
            ("ab1", "heavy", "EVQLVESGGG", True),
            ("ab1", "light", "DIQMTQSPSS", True),
        ]
    )
    path = tmp_path / "stage1_output.csv"
    df.to_csv(path, index=False)

    result = load_qc_passed_antibodies(path)
    assert len(result) == 1
    assert result.iloc[0]["antibody_id"] == "ab1"
    assert result.iloc[0]["heavy_seq"] == "EVQLVESGGG"
    assert result.iloc[0]["light_seq"] == "DIQMTQSPSS"


def test_load_qc_passed_antibodies_drops_partial_failure(tmp_path):
    df = _stage1_like_table(
        [
            ("ab1", "heavy", "EVQLVESGGG", True),
            ("ab1", "light", "DIQMTQSPSS", False),  # light chain failed QC
            ("ab2", "heavy", "EVQLVESGGG", True),
            ("ab2", "light", "DIQMTQSPSS", True),
        ]
    )
    path = tmp_path / "stage1_output.csv"
    df.to_csv(path, index=False)

    result = load_qc_passed_antibodies(path)
    assert list(result["antibody_id"]) == ["ab2"]


def test_load_qc_passed_antibodies_drops_missing_chain(tmp_path):
    df = _stage1_like_table(
        [
            ("ab1", "heavy", "EVQLVESGGG", True),
            # ab1 has no light-chain row at all
        ]
    )
    path = tmp_path / "stage1_output.csv"
    df.to_csv(path, index=False)

    result = load_qc_passed_antibodies(path)
    assert len(result) == 0


# ---------------------------------------------------------------------------
# End-to-end: predict a real structure for one reference antibody
# ---------------------------------------------------------------------------

immunebuilder = pytest.importorskip(
    "ImmuneBuilder", reason="ImmuneBuilder is not installed; see environment.yml"
)


def test_predict_structure_trastuzumab(tmp_path):
    from src.stage2_structure.predictor import predict_structure

    heavy = (
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNT"
        "AYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
    )
    light = (
        "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSL"
        "QPEDFATYYCQQHYTTPPTFGQGTKVEIK"
    )

    result = predict_structure("trastuzumab", heavy, light, tmp_path)

    assert result.pdb_path.exists()
    assert result.pdb_path.read_text().startswith(("ATOM", "HEADER", "REMARK", "MODEL"))
    assert len(result.per_residue_error) == len(heavy) + len(light)
    assert result.mean_error >= 0
