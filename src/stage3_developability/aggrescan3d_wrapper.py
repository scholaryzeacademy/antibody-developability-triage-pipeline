"""Stage 3b — Aggregation propensity via Aggrescan3D.

Calls the Aggrescan3D standalone tool as a subprocess in its own Python 2.7
Conda environment (envs/environment-aggrescan3d.yml) rather than importing
it into this Python 3 codebase — see docs/BUILD_PLAN.md §5, §6.

Confirmed (by installing and running the real tool, not just reading its
docs) that it handles our Stage 2 PDBs — multi-chain, explicit hydrogens,
OpenMM-refined — without any preprocessing. Its own per-chain aggregate
stats file (tmp/<model>_stats) is only kept at verbosity > 3, so we
recompute the same aggregation (min/max/total/avg per chain, an "All"
pseudo-chain) directly from its always-written A3D.csv instead of relying
on that ephemeral file.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

AGGRESCAN_BIN_ENV_VAR = "AGGRESCAN3D_BIN"


def _find_sibling_conda_env_aggrescan_bin() -> str | None:
    """Last-resort fallback: scan sibling conda environments (same envs/
    root as the currently-active env, i.e. ``Path(sys.prefix).parent``) for
    any env with a ``bin/aggrescan`` executable, regardless of what that
    env happens to be named. The isolated environment's declared name in
    envs/environment-aggrescan3d.yml (``antibody-developability-triage-
    aggrescan3d``) is only a suggestion -- a user is free to (and in
    practice does) create it under a different name (e.g.
    ``aggrescan3d-py27``), so matching on name would be brittle. Returns
    None (not raise) if nothing is found, so the caller's own error
    message -- which explains how to create the environment in the first
    place -- is what a user actually sees when it's genuinely missing.
    """
    envs_root = Path(sys.prefix).parent
    if not envs_root.is_dir():
        return None
    for candidate in sorted(envs_root.glob("*/bin/aggrescan")):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def resolve_aggrescan_bin(explicit: str | None = None) -> str:
    """Locate the `aggrescan` executable from the isolated Python 2.7 env.

    Resolution order: explicit argument, $AGGRESCAN3D_BIN, `aggrescan` on
    PATH (works if that env happens to already be active/on PATH), then a
    sibling-conda-env scan (see _find_sibling_conda_env_aggrescan_bin) --
    this last step means a webapp/streamlit process launched from the main
    env still finds an already-created isolated env without the user
    needing to remember to export $AGGRESCAN3D_BIN every session.
    """
    if explicit:
        return explicit
    from_env = os.environ.get(AGGRESCAN_BIN_ENV_VAR)
    if from_env:
        return from_env
    found = shutil.which("aggrescan")
    if found:
        return found
    found = _find_sibling_conda_env_aggrescan_bin()
    if found:
        return found
    raise FileNotFoundError(
        "Could not locate the 'aggrescan' executable. Create the isolated "
        "environment (conda env create -f envs/environment-aggrescan3d.yml) "
        f"and either put its bin/ on PATH or set ${AGGRESCAN_BIN_ENV_VAR} to "
        "the full path of its 'aggrescan' executable."
    )


@dataclass(frozen=True)
class ResidueScore:
    chain: str
    residue_number: str  # kept as Aggrescan3D reports it (IMGT insertion codes aren't guaranteed numeric)
    residue_one_letter: str
    score: float


@dataclass(frozen=True)
class Aggrescan3DResult:
    antibody_id: str
    per_residue: list[ResidueScore]
    chain_stats: dict[str, dict[str, float]]  # chain -> {min,max,total,avg}, plus an "All" pseudo-chain


def parse_a3d_csv(path: Path) -> list[ResidueScore]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return [
            ResidueScore(
                chain=row["chain"],
                residue_number=row["residue"],
                residue_one_letter=row["residue_name"],
                score=float(row["score"]),
            )
            for row in reader
        ]


def compute_chain_stats(per_residue: list[ResidueScore]) -> dict[str, dict[str, float]]:
    by_chain: dict[str, list[float]] = {}
    for r in per_residue:
        by_chain.setdefault(r.chain, []).append(r.score)
        by_chain.setdefault("All", []).append(r.score)

    return {
        chain: {
            "min_value": min(values),
            "max_value": max(values),
            "total_value": sum(values),
            "avg_value": sum(values) / len(values),
        }
        for chain, values in by_chain.items()
    }


def run_aggrescan3d(
    antibody_id: str,
    pdb_path: str | Path,
    work_dir: str | Path,
    aggrescan_bin: str | None = None,
    timeout: float = 600,
) -> Aggrescan3DResult:
    """Run Aggrescan3D standalone on one predicted structure (Stage 2 PDB).

    ``work_dir`` must not already exist non-empty. Aggrescan3D's own
    --overwrite flag has effectively-inverted semantics (it *refuses* to
    run if the dir already contains an output.pdb and the flag is set), so
    we sidestep it entirely by always giving Aggrescan3D a fresh directory
    rather than passing --overwrite.
    """
    bin_path = resolve_aggrescan_bin(aggrescan_bin)
    work_dir = Path(work_dir)
    if work_dir.exists() and any(work_dir.iterdir()):
        raise FileExistsError(
            f"Aggrescan3D work_dir {work_dir} already exists and is non-empty; "
            "use a fresh directory per antibody."
        )
    work_dir.mkdir(parents=True, exist_ok=True)

    cmd = [bin_path, "-i", str(pdb_path), "-w", str(work_dir), "-v", "2"]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(
            f"Aggrescan3D failed for {antibody_id} (exit {result.returncode}).\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )

    csv_path = work_dir / "A3D.csv"
    if not csv_path.exists():
        raise RuntimeError(
            f"Aggrescan3D reported success for {antibody_id} but {csv_path} is missing.\n"
            f"stdout:\n{result.stdout}"
        )

    per_residue = parse_a3d_csv(csv_path)
    return Aggrescan3DResult(
        antibody_id=antibody_id,
        per_residue=per_residue,
        chain_stats=compute_chain_stats(per_residue),
    )
