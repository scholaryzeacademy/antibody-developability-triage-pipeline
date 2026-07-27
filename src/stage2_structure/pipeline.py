"""Stage 2 orchestration: QC-passed antibodies -> predicted structures + confidence table.

Reads the Stage 1 output table, predicts a structure for every antibody
that passed QC on both chains, writes one PDB per antibody plus a summary
table (antibody_id, pdb_path, mean_error, per-residue error JSON) keyed by
antibody ID, matching the shared intermediate-format convention
(docs/BUILD_PLAN.md §3).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import tempfile
from pathlib import Path

import pandas as pd

from .io import load_qc_passed_antibodies
from .predictor import predict_structure


def process_antibodies(df: pd.DataFrame, pdb_output_dir: str | Path) -> pd.DataFrame:
    """Predict a structure for every row of ``df`` (antibody_id, heavy_seq, light_seq).

    A single antibody failing structure prediction (e.g. an edge case
    ImmuneBuilder itself rejects that Stage 1 QC didn't catch) does not
    abort the rest of the batch -- its row gets ``pdb_path=None`` and a
    non-null ``error`` message instead, so a caller can filter it out
    (``df["error"].isna()``) and continue with everything that did
    succeed. Without this, one bad antibody in a batch of up to
    ``batch_size`` (see ``process_antibodies_batched``) would take down
    every other antibody in that same subprocess batch too.
    """
    rows = []
    for record in df.itertuples(index=False):
        try:
            result = predict_structure(
                record.antibody_id, record.heavy_seq, record.light_seq, pdb_output_dir
            )
        except Exception as exc:  # noqa: BLE001 -- any ImmuneBuilder failure is per-antibody, not fatal to the batch
            rows.append(
                {
                    "antibody_id": record.antibody_id,
                    "pdb_path": None,
                    "mean_error_estimate": None,
                    "per_residue_error_estimate": None,
                    "error": str(exc),
                }
            )
            continue
        rows.append(
            {
                "antibody_id": result.antibody_id,
                "pdb_path": str(result.pdb_path),
                "mean_error_estimate": result.mean_error,
                "per_residue_error_estimate": json.dumps(result.per_residue_error),
                "error": None,
            }
        )
    return pd.DataFrame(rows)


def _predict_batch_worker(
    records: list[tuple[str, str, str]], pdb_output_dir: str, out_path: str
) -> None:
    """Runs in a fresh subprocess (see ``process_antibodies_batched``)."""
    chunk_df = pd.DataFrame(records, columns=["antibody_id", "heavy_seq", "light_seq"])
    result = process_antibodies(chunk_df, pdb_output_dir)
    result.to_csv(out_path, index=False)


def process_antibodies_batched(
    df: pd.DataFrame, pdb_output_dir: str | Path, batch_size: int = 10
) -> pd.DataFrame:
    """Same result as ``process_antibodies``, but predicts in fixed-size
    batches, each run in its own subprocess.

    ABodyBuilder2's OpenMM-based refinement step (ImmuneBuilder/refine.py:
    a fresh System/Context per refine_once call, up to `tries * n` of them
    per antibody) leaks native memory that Python's GC never reclaims —
    confirmed empirically by predicting 8 antibodies in one long-lived
    process and watching RSS climb by ~300-400MB per antibody with no
    plateau. A single process predicting all of GDPa1 (246) or Jain (137)
    would exhaust memory well before finishing. Restarting the worker
    process every ``batch_size`` antibodies bounds peak memory to one
    batch's worth of leaked memory instead of the whole dataset's, while
    still amortizing the ~10s model-load cost across each batch rather
    than paying it per antibody.
    """
    ctx = mp.get_context("spawn")
    pdb_output_dir = str(pdb_output_dir)
    results = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for start in range(0, len(df), batch_size):
            chunk = df.iloc[start : start + batch_size]
            records = list(
                chunk[["antibody_id", "heavy_seq", "light_seq"]].itertuples(
                    index=False, name=None
                )
            )
            out_path = Path(tmp_dir) / f"batch_{start}.csv"
            process = ctx.Process(
                target=_predict_batch_worker,
                args=(records, pdb_output_dir, str(out_path)),
            )
            process.start()
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(
                    f"Stage 2 batch starting at row {start} failed "
                    f"(worker subprocess exit code {process.exitcode})"
                )
            results.append(pd.read_csv(out_path))
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame(
        columns=["antibody_id", "pdb_path", "mean_error_estimate", "per_residue_error_estimate", "error"]
    )


def split_successes_and_failures(result: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits ``process_antibodies``/``process_antibodies_batched`` output into
    (successes, failures) -- the former safe to hand to Stage 3+, the latter
    for surfacing to whoever's running the pipeline (see run_stage2's CLI
    output and src/webapp/pipeline_runner.py's warnings list).
    """
    if "error" not in result.columns:
        return result, result.iloc[0:0]
    failed = result[result["error"].notna()]
    succeeded = result[result["error"].isna()].drop(columns=["error"])
    return succeeded, failed


def write_output(result: pd.DataFrame, summary_output_path: str | Path) -> None:
    summary_output_path = Path(summary_output_path)
    summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_output_path.suffix.lower() == ".parquet":
        result.to_parquet(summary_output_path, index=False)
    else:
        result.to_csv(summary_output_path, index=False)


def run_stage2(
    stage1_output_path: str | Path,
    pdb_output_dir: str | Path,
    summary_output_path: str | Path,
    batch_size: int = 10,
) -> pd.DataFrame:
    df = load_qc_passed_antibodies(stage1_output_path)
    result = process_antibodies_batched(df, pdb_output_dir, batch_size=batch_size)
    succeeded, failed = split_successes_and_failures(result)
    write_output(succeeded, summary_output_path)
    if len(failed):
        failures_path = Path(summary_output_path).with_name(
            Path(summary_output_path).stem + "_failures" + Path(summary_output_path).suffix
        )
        write_output(failed, failures_path)
        print(
            f"Stage 2: {len(failed)} antibody(ies) failed structure prediction and were "
            f"excluded -- see {failures_path}: {', '.join(failed['antibody_id'])}"
        )
    return succeeded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 2: structure prediction (ABodyBuilder2 / ImmuneBuilder)."
    )
    parser.add_argument("--stage1-output", required=True, help="Stage 1 output table path")
    parser.add_argument("--pdb-output-dir", required=True, help="Directory to write per-antibody PDB files")
    parser.add_argument("--summary-output", required=True, help="Summary table path (.parquet or .csv)")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Antibodies predicted per worker subprocess before it's restarted, bounding "
        "the memory ABodyBuilder2's OpenMM refinement step leaks per prediction (default: 10)",
    )
    args = parser.parse_args()

    result = run_stage2(args.stage1_output, args.pdb_output_dir, args.summary_output, args.batch_size)
    print(f"Stage 2 complete: {len(result)} structures predicted -> {args.pdb_output_dir}")


if __name__ == "__main__":
    main()
