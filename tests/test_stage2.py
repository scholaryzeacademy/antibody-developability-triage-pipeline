"""Tests for Stage 2 (src/stage2_structure/).

io.py tests are pure-pandas and always run. The end-to-end prediction test
requires ImmuneBuilder (and its downloaded model weights) and is skipped
if unavailable, since that's a heavy optional dependency.
"""

from __future__ import annotations

from pathlib import Path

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

# ---------------------------------------------------------------------------
# process_antibodies -- a single antibody's prediction failure shouldn't
# abort the rest of the batch (see pipeline.py's docstring: this happens in
# practice for malformed/truncated sequences that Stage 1 QC didn't catch,
# and previously crashed the entire subprocess batch of up to --batch-size
# antibodies).
# ---------------------------------------------------------------------------


def test_process_antibodies_continues_past_a_single_failure(tmp_path, monkeypatch):
    from src.stage2_structure.pipeline import process_antibodies, split_successes_and_failures

    def fake_predict_structure(antibody_id, heavy_seq, light_seq, output_dir):
        from src.stage2_structure.predictor import StructureResult

        if antibody_id == "bad":
            raise AssertionError("Sequence missing too many residues to model correctly")
        path = Path(output_dir) / f"{antibody_id}.pdb"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ATOM fake pdb")
        return StructureResult(antibody_id=antibody_id, pdb_path=path, per_residue_error=[0.1], mean_error=0.1)

    monkeypatch.setattr("src.stage2_structure.pipeline.predict_structure", fake_predict_structure)

    df = pd.DataFrame(
        [
            {"antibody_id": "good1", "heavy_seq": "EVQLV", "light_seq": "DIQMTQ"},
            {"antibody_id": "bad", "heavy_seq": "EVQLV", "light_seq": "DIQMTQ"},
            {"antibody_id": "good2", "heavy_seq": "EVQLV", "light_seq": "DIQMTQ"},
        ]
    )
    result = process_antibodies(df, tmp_path)
    assert len(result) == 3  # every row present, failure included with an error message

    succeeded, failed = split_successes_and_failures(result)
    assert list(succeeded["antibody_id"]) == ["good1", "good2"]
    assert list(failed["antibody_id"]) == ["bad"]
    assert "missing too many residues" in failed.iloc[0]["error"]
    assert "error" not in succeeded.columns


def test_split_successes_and_failures_no_error_column():
    from src.stage2_structure.pipeline import split_successes_and_failures

    df = pd.DataFrame([{"antibody_id": "ab1", "pdb_path": "x.pdb"}])
    succeeded, failed = split_successes_and_failures(df)
    assert len(succeeded) == 1
    assert len(failed) == 0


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
