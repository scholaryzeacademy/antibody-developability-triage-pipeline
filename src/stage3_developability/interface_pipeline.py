"""Stage 3e orchestration: Stage 2 structures -> VH-VL interface analysis table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .interface_analysis import compute_interface_analysis


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def process_antibodies(stage2_summary: pd.DataFrame) -> pd.DataFrame:
    """Compute the VH-VL interface analysis for every antibody in the Stage 2 summary table."""
    rows = []
    for record in stage2_summary.itertuples(index=False):
        result = compute_interface_analysis(record.antibody_id, record.pdb_path)
        rows.append(
            {
                "antibody_id": result.antibody_id,
                "interface_bsa": result.buried_surface_area,
                "interface_residues_heavy": result.interface_residues_heavy,
                "interface_residues_light": result.interface_residues_light,
                "interface_residues_total": result.interface_residues_heavy + result.interface_residues_light,
                "interface_hydrogen_bonds": result.n_hydrogen_bonds,
                "interface_hbond_detail": json.dumps(
                    [
                        {
                            "donor_chain": hb.donor_chain,
                            "donor_residue": hb.donor_residue,
                            "acceptor_chain": hb.acceptor_chain,
                            "acceptor_residue": hb.acceptor_residue,
                            "distance": hb.distance,
                            "angle": hb.angle,
                        }
                        for hb in result.hydrogen_bonds
                    ]
                ),
                "interface_residue_detail": json.dumps(
                    [{"chain": "H", "residue": key} for key in result.interface_residue_keys_heavy]
                    + [{"chain": "L", "residue": key} for key in result.interface_residue_keys_light]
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


def run_stage3e(stage2_summary_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    stage2_summary = _read_table(stage2_summary_path)
    result = process_antibodies(stage2_summary)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3e: VH-VL interface analysis.")
    parser.add_argument("--stage2-summary", required=True, help="Stage 2 summary table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage3e(args.stage2_summary, args.output)
    print(f"Stage 3e complete: {len(result)} antibodies profiled -> {args.output}")


if __name__ == "__main__":
    main()
