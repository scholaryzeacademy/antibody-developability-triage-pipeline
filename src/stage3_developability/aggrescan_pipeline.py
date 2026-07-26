"""Stage 3b orchestration: Stage 2 structures -> Aggrescan3D aggregation scores.

A separate module from stage3_developability/pipeline.py (Stage 3a) since
this one shells out to the isolated Python 2.7 Aggrescan3D environment
(envs/environment-aggrescan3d.yml) rather than running in-process.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .aggrescan3d_wrapper import run_aggrescan3d


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def process_antibodies(
    stage2_summary: pd.DataFrame, work_dir: str | Path, aggrescan_bin: str | None = None
) -> pd.DataFrame:
    """Run Aggrescan3D for every antibody in the Stage 2 summary table."""
    work_dir = Path(work_dir)
    rows = []
    for record in stage2_summary.itertuples(index=False):
        antibody_work_dir = work_dir / record.antibody_id
        result = run_aggrescan3d(
            record.antibody_id, record.pdb_path, antibody_work_dir, aggrescan_bin=aggrescan_bin
        )
        stats = result.chain_stats
        rows.append(
            {
                "antibody_id": result.antibody_id,
                "total_agg_score": stats["All"]["total_value"],
                "avg_agg_score": stats["All"]["avg_value"],
                "min_agg_score": stats["All"]["min_value"],
                "max_agg_score": stats["All"]["max_value"],
                "heavy_total_agg_score": stats.get("H", {}).get("total_value"),
                "heavy_avg_agg_score": stats.get("H", {}).get("avg_value"),
                "light_total_agg_score": stats.get("L", {}).get("total_value"),
                "light_avg_agg_score": stats.get("L", {}).get("avg_value"),
                "per_residue_scores": json.dumps(
                    [
                        [r.chain, r.residue_number, r.residue_one_letter, r.score]
                        for r in result.per_residue
                    ]
                ),
            }
        )
    return pd.DataFrame(rows)


def write_output(result: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".parquet":
        result.to_parquet(output_path, index=False)
    else:
        result.to_csv(output_path, index=False)


def run_stage3b(
    stage2_summary_path: str | Path,
    work_dir: str | Path,
    output_path: str | Path,
    aggrescan_bin: str | None = None,
) -> pd.DataFrame:
    stage2_summary = _read_table(stage2_summary_path)
    result = process_antibodies(stage2_summary, work_dir, aggrescan_bin=aggrescan_bin)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3b: aggregation propensity via Aggrescan3D standalone."
    )
    parser.add_argument("--stage2-summary", required=True, help="Stage 2 summary table path")
    parser.add_argument(
        "--work-dir", required=True, help="Directory for per-antibody Aggrescan3D run output"
    )
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    parser.add_argument(
        "--aggrescan-bin",
        default=None,
        help="Path to the 'aggrescan' executable (isolated Python 2.7 env); "
        "falls back to $AGGRESCAN3D_BIN, then PATH",
    )
    args = parser.parse_args()

    result = run_stage3b(
        args.stage2_summary, args.work_dir, args.output, aggrescan_bin=args.aggrescan_bin
    )
    print(f"Stage 3b complete: {len(result)} antibodies profiled -> {args.output}")


if __name__ == "__main__":
    main()
