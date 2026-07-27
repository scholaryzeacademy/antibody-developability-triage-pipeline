"""Stage 3a orchestration: Stage 2 structures -> TAP-style descriptor table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .tap_style_panel import compute_tap_panel


def _read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def process_antibodies(stage2_summary: pd.DataFrame) -> pd.DataFrame:
    """Compute the TAP-style panel for every antibody in the Stage 2 summary table."""
    rows = []
    for record in stage2_summary.itertuples(index=False):
        panel = compute_tap_panel(record.antibody_id, record.pdb_path)
        rows.append(
            {
                "antibody_id": panel.antibody_id,
                "cdr_length_total": panel.cdr_lengths["total"],
                **{f"cdr_length_{k}": v for k, v in panel.cdr_lengths.items() if k != "total"},
                "psh": panel.psh,
                "ppc": panel.ppc,
                "pnc": panel.pnc,
                "sfvcsp": panel.sfvcsp,
                "net_heavy_charge": panel.net_heavy_charge,
                "net_light_charge": panel.net_light_charge,
                "n_cdr_vicinity_residues": panel.n_cdr_vicinity_residues,
                "n_salt_bridges": panel.n_salt_bridges,
                # Per-residue hydrophobicity/charge (JSON list of
                # [imgt_position, resname, hydrophobicity, charge,
                # surface_exposed] per chain) -- for Stage 6's electrostatic/
                # hydrophobic surface mapping, same convention as Stage 3b's
                # per_residue_scores column.
                "heavy_residue_properties": json.dumps(
                    [
                        [p["imgt_position"], p["resname"], p["hydrophobicity"], p["charge"], p["surface_exposed"]]
                        for p in panel.residue_properties.get("H", [])
                    ]
                ),
                "light_residue_properties": json.dumps(
                    [
                        [p["imgt_position"], p["resname"], p["hydrophobicity"], p["charge"], p["surface_exposed"]]
                        for p in panel.residue_properties.get("L", [])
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


def run_stage3a(stage2_summary_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    stage2_summary = _read_table(stage2_summary_path)
    result = process_antibodies(stage2_summary)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3a: TAP-style structural descriptor panel."
    )
    parser.add_argument("--stage2-summary", required=True, help="Stage 2 summary table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    args = parser.parse_args()

    result = run_stage3a(args.stage2_summary, args.output)
    print(f"Stage 3a complete: {len(result)} antibodies profiled -> {args.output}")


if __name__ == "__main__":
    main()
