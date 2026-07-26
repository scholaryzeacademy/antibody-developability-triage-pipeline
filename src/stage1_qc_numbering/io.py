"""Read raw VH/VL sequence input (CSV or paired FASTA) into a common table.

Downstream code only depends on this module producing a DataFrame with
columns ``antibody_id``, ``heavy_seq``, ``light_seq`` — see
docs/BUILD_PLAN.md §6 (Stage 1) for the input contract.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("antibody_id", "heavy_seq", "light_seq")

_ID_ALIASES = ("antibody_id", "id", "name", "antibody", "antibody_name")
_HEAVY_ALIASES = ("heavy_seq", "vh", "heavy", "h_seq", "heavy_chain")
_LIGHT_ALIASES = ("light_seq", "vl", "light", "l_seq", "light_chain")


def _resolve_column(columns: list[str], aliases: tuple[str, ...], role: str) -> str:
    lowered = {c.lower(): c for c in columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    raise ValueError(
        f"Could not find a {role} column in {columns!r}; "
        f"expected one of {aliases!r}"
    )


def read_csv(path: str | Path) -> pd.DataFrame:
    """Load antibody_id/heavy_seq/light_seq from a CSV with flexible column names."""
    df = pd.read_csv(path, dtype=str)
    columns = list(df.columns)
    id_col = _resolve_column(columns, _ID_ALIASES, "antibody ID")
    heavy_col = _resolve_column(columns, _HEAVY_ALIASES, "heavy-chain sequence")
    light_col = _resolve_column(columns, _LIGHT_ALIASES, "light-chain sequence")

    out = df[[id_col, heavy_col, light_col]].copy()
    out.columns = list(REQUIRED_COLUMNS)
    for col in ("heavy_seq", "light_seq"):
        out[col] = out[col].str.strip().str.upper()
    out["antibody_id"] = out["antibody_id"].str.strip()
    return out.reset_index(drop=True)


def read_paired_fasta(path: str | Path) -> pd.DataFrame:
    """Load a FASTA file where each antibody contributes two records, a heavy
    and a light chain, distinguished by a ``_H``/``_HEAVY``/``_VH`` or
    ``_L``/``_LIGHT``/``_VL`` suffix on the record ID (case-insensitive),
    e.g. ``>trastuzumab_H`` / ``>trastuzumab_L``.
    """
    from Bio import SeqIO

    heavy_by_id: dict[str, str] = {}
    light_by_id: dict[str, str] = {}

    for record in SeqIO.parse(str(path), "fasta"):
        header = record.id
        seq = str(record.seq).strip().upper()
        matched = False
        for suffix in ("_HEAVY", "_H", "_VH"):
            if header.upper().endswith(suffix):
                heavy_by_id[header[: -len(suffix)]] = seq
                matched = True
                break
        if matched:
            continue
        for suffix in ("_LIGHT", "_L", "_VL"):
            if header.upper().endswith(suffix):
                light_by_id[header[: -len(suffix)]] = seq
                matched = True
                break
        if not matched:
            raise ValueError(
                f"FASTA record {header!r} does not end with a recognized "
                "heavy (_H/_HEAVY/_VH) or light (_L/_LIGHT/_VL) chain suffix"
            )

    antibody_ids = sorted(set(heavy_by_id) | set(light_by_id))
    missing_heavy = [a for a in antibody_ids if a not in heavy_by_id]
    missing_light = [a for a in antibody_ids if a not in light_by_id]
    if missing_heavy or missing_light:
        raise ValueError(
            f"Unpaired FASTA records — missing heavy chain for {missing_heavy}, "
            f"missing light chain for {missing_light}"
        )

    return pd.DataFrame(
        {
            "antibody_id": antibody_ids,
            "heavy_seq": [heavy_by_id[a] for a in antibody_ids],
            "light_seq": [light_by_id[a] for a in antibody_ids],
        }
    )


def load_input(path: str | Path) -> pd.DataFrame:
    """Load antibody input, dispatching on file extension (.csv vs .fasta/.fa/.fna)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv(path)
    if suffix in (".fasta", ".fa", ".fna"):
        return read_paired_fasta(path)
    raise ValueError(f"Unsupported input file extension: {suffix!r} ({path})")
