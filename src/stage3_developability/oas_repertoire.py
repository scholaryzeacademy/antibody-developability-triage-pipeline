"""Natural human antibody repertoire reference (a locally-curated OAS subset)
for Stage 3i (humanness, OASis-style score) and Stage 3j (residue
conservation).

Observed Antibody Space (OAS; Olsen, Boyles & Deane 2021, Protein Science;
Kovaltsuk et al. 2018, J. Immunol.) is CC-BY 4.0 (verified live on
opig.stats.ox.ac.uk/webapps/oas -- see LICENSES.md) -- unlike Thera-SAbDab
(1,104 therapeutic antibodies), OAS gives a natural, non-therapeutic-biased
human repertoire, which is the statistically appropriate reference for "is
this residue/peptide seen in real human antibodies" questions.

**This project's subset, not the full OAS corpus**: the data actually
present under ``data/raw/heavy`` / ``data/raw/light`` (gitignored, per
docs/BUILD_PLAN.md §7) is a specific bulk-download selection -- Gidoni et
al. 2019 (10.1038/s41467-019-08489-3), human, PBMC, naive B cells, heavy
chain isotype IGHM, ~10 donor subjects for heavy and a similarly-sized set
for light (paired by the same study, not by the same individual sequence).
This is a real, checkable, citable subset of OAS, not a synthetic sample --
but it is a handful of donor repertoires, not OASis's own published
reference corpus of hundreds of studies. Every score this module feeds
(oasis_style_score in humanness_pipeline.py, conservation_analysis.py) must
be read as directionally informative at this project's scale, not a
calibrated absolute percentage -- consistent with docs/BUILD_PLAN.md
Sec 1.2's stated non-goal of calibrated absolute risk scoring, and stated
explicitly in every report-card section that surfaces it.

Each OAS bulk-download CSV already carries ANARCI (IMGT) numbering as a
column (``ANARCI_numbering``, a Python-literal dict of
{region_name: {imgt_position: residue}}) -- computed once by OAS itself, so
this module never re-runs ANARCI over these sequences, only parses OAS's
own output. Region names (e.g. "fwh1"/"cdrh1" for heavy, "fwl1"/"cdrl1" for
light regardless of kappa/lambda) are flattened away here since this
project buckets by "heavy"/"light" only, the same convention Stage 1 (and
everything built on it) already uses -- not kappa/lambda-specific.

Both reference artifacts this module builds -- the per-IMGT-position
amino-acid frequency table (Stage 3j) and the per-subject 9-mer prevalence
table (Stage 3i) -- are built in one streaming pass over these
multi-gigabyte files (the expensive part), then cached to
``data/reference/`` and never recomputed unless forced, the same
"build once, cache to disk" convention stage4_applicability_domain/
pipeline.py already uses for its ESM-2 reference embeddings.
"""

from __future__ import annotations

import ast
import csv
import gzip
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HEAVY_DIR = _REPO_ROOT / "data" / "raw" / "heavy"
DEFAULT_LIGHT_DIR = _REPO_ROOT / "data" / "raw" / "light"
DEFAULT_POSITION_FREQUENCY_CACHE = _REPO_ROOT / "data" / "reference" / "oas_position_frequencies.json"
DEFAULT_NINEMER_CACHE_DIR = _REPO_ROOT / "data" / "reference"

PEPTIDE_LENGTH = 9
CHAINS = ("heavy", "light")

# Only sequences that are in-frame, have no stop codon, are annotated
# "productive" by OAS's own IgBLAST-based AIRR pipeline, and cover a
# complete V(D)J rearrangement -- the standard "clean read" QC any
# repertoire-frequency analysis applies before treating a sequence as
# informative, not a pipeline-specific invention.
_QC_COLUMNS_REQUIRE_T = ("productive", "vj_in_frame", "complete_vdj")
_QC_COLUMNS_REQUIRE_F = ("stop_codon",)


def _ninemer_cache_path(chain: str, cache_dir: str | Path = DEFAULT_NINEMER_CACHE_DIR) -> Path:
    return Path(cache_dir) / f"oas_9mer_prevalence_{chain}.npz"


def _read_oas_metadata(path: Path) -> dict:
    with gzip.open(path, "rt", newline="") as f:
        first_row = next(csv.reader(f))
    return json.loads(first_row[0])


def _iter_oas_rows(path: Path):
    """Streams data rows as dicts, skipping OAS's own metadata line and
    using its header line -- never loads the whole (multi-GB) file at once.
    """
    with gzip.open(path, "rt", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # metadata JSON line
        header = next(reader)
        yield from csv.DictReader(f, fieldnames=header)


def discover_run_files(directory: str | Path) -> list[Path]:
    """One file per OAS "Run" (donor/subject), skipping accidental
    duplicate downloads (this project's data/raw/light has a couple of
    "(1)"-suffixed re-downloads of the same Run) -- first file found for a
    given Run id wins, sorted by filename for determinism.
    """
    seen_runs: dict[str, Path] = {}
    for path in sorted(Path(directory).glob("*.csv.gz")):
        try:
            metadata = _read_oas_metadata(path)
        except (OSError, json.JSONDecodeError, StopIteration):
            continue
        run_id = metadata.get("Run")
        if run_id is None or run_id in seen_runs:
            continue
        seen_runs[run_id] = path
    return list(seen_runs.values())


def _passes_qc(row: dict) -> bool:
    return all(row.get(c) == "T" for c in _QC_COLUMNS_REQUIRE_T) and all(
        row.get(c) == "F" for c in _QC_COLUMNS_REQUIRE_F
    )


def parse_anarci_numbering(raw: str) -> dict[str, str]:
    """Flattens OAS's ``{region_name: {imgt_position: residue}}`` into a
    single ``{imgt_position.strip(): residue}`` -- region name is discarded
    (see module docstring on the heavy/light-only, not kappa/lambda,
    bucketing convention).
    """
    regions = ast.literal_eval(raw)
    flattened: dict[str, str] = {}
    for position_map in regions.values():
        for position, residue in position_map.items():
            flattened[position.strip()] = residue
    return flattened


def sliding_9mers(sequence: str) -> set[str]:
    seq = sequence.strip().upper()
    if len(seq) < PEPTIDE_LENGTH:
        return set()
    return {seq[i : i + PEPTIDE_LENGTH] for i in range(len(seq) - PEPTIDE_LENGTH + 1)}


@dataclass(frozen=True)
class OASReferenceStats:
    n_subjects: dict[str, int]
    n_usable_sequences: dict[str, int]


def build_oas_reference(
    heavy_dir: str | Path = DEFAULT_HEAVY_DIR,
    light_dir: str | Path = DEFAULT_LIGHT_DIR,
    position_frequency_cache_path: str | Path = DEFAULT_POSITION_FREQUENCY_CACHE,
    ninemer_cache_dir: str | Path = DEFAULT_NINEMER_CACHE_DIR,
    force_recompute: bool = False,
) -> OASReferenceStats:
    """Streams every OAS heavy/light run file once, building the
    per-IMGT-position amino-acid frequency table and the per-subject 9-mer
    prevalence table together, then caching both to disk. Returns build
    stats (subject/sequence counts) whether freshly built or loaded from an
    existing cache, for a caller to log/sanity-check.

    This is the slow step (streaming and parsing multi-GB CSVs) -- expect
    it to take minutes, not seconds; that's why it's cached and only
    recomputed when ``force_recompute=True`` or a cache file is missing,
    the same convention stage4_applicability_domain/pipeline.py uses for
    its ESM-2 reference embeddings.
    """
    position_cache_path = Path(position_frequency_cache_path)
    ninemer_paths = {chain: _ninemer_cache_path(chain, ninemer_cache_dir) for chain in CHAINS}
    caches_exist = position_cache_path.exists() and all(p.exists() for p in ninemer_paths.values())
    if caches_exist and not force_recompute:
        with open(position_cache_path) as f:
            cached = json.load(f)
        metadata = cached["metadata"]
        return OASReferenceStats(
            n_subjects={c: metadata[f"{c}_n_subjects"] for c in CHAINS},
            n_usable_sequences={c: metadata[f"{c}_n_usable_sequences"] for c in CHAINS},
        )

    position_counts: dict[str, dict[str, Counter]] = {"heavy": {}, "light": {}}
    ninemer_subject_counts: dict[str, Counter] = {"heavy": Counter(), "light": Counter()}
    n_subjects = {"heavy": 0, "light": 0}
    n_usable_sequences = {"heavy": 0, "light": 0}

    for chain, directory in (("heavy", heavy_dir), ("light", light_dir)):
        for path in discover_run_files(directory):
            subject_peptides: set[str] = set()
            n_usable = 0
            for row in _iter_oas_rows(path):
                if not _passes_qc(row):
                    continue
                numbering_raw = row.get("ANARCI_numbering")
                if not numbering_raw:
                    continue
                try:
                    numbering = parse_anarci_numbering(numbering_raw)
                except (ValueError, SyntaxError):
                    continue

                n_usable += 1
                chain_position_counts = position_counts[chain]
                for position, residue in numbering.items():
                    chain_position_counts.setdefault(position, Counter())[residue] += 1

                subject_peptides.update(sliding_9mers(row.get("sequence_alignment_aa") or ""))

            if n_usable == 0:
                continue
            for peptide in subject_peptides:
                ninemer_subject_counts[chain][peptide] += 1
            n_subjects[chain] += 1
            n_usable_sequences[chain] += n_usable

    position_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(position_cache_path, "w") as f:
        json.dump(
            {
                "chains": {
                    chain: {pos: dict(counts) for pos, counts in position_counts[chain].items()}
                    for chain in CHAINS
                },
                "metadata": {
                    **{f"{c}_n_subjects": n_subjects[c] for c in CHAINS},
                    **{f"{c}_n_usable_sequences": n_usable_sequences[c] for c in CHAINS},
                    "source": "Observed Antibody Space (Olsen et al. 2021, Protein Sci.; CC-BY 4.0)",
                },
            },
            f,
        )

    Path(ninemer_cache_dir).mkdir(parents=True, exist_ok=True)
    for chain in CHAINS:
        counts = ninemer_subject_counts[chain]
        peptides = np.array(list(counts.keys()))
        n_subjects_observed = np.array(list(counts.values()), dtype=np.uint16)
        np.savez_compressed(
            ninemer_paths[chain],
            peptides=peptides,
            n_subjects_observed=n_subjects_observed,
            total_subjects=np.array(n_subjects[chain]),
        )

    return OASReferenceStats(n_subjects=n_subjects, n_usable_sequences=n_usable_sequences)


def oas_reference_cache_exists(
    position_frequency_cache_path: str | Path = DEFAULT_POSITION_FREQUENCY_CACHE,
    ninemer_cache_dir: str | Path = DEFAULT_NINEMER_CACHE_DIR,
) -> bool:
    """Cheap existence check, no building -- callers on a live request path
    (e.g. webapp/pipeline_runner.py) use this to skip Stage 3j/the OASis
    humanness score gracefully rather than triggering build_oas_reference's
    multi-minute streaming build inline inside a web request, the same
    "degrade gracefully instead of blocking" convention pipeline_runner.py
    already uses for Aggrescan3D (Stage 3b).
    """
    position_cache_path = Path(position_frequency_cache_path)
    ninemer_paths = [_ninemer_cache_path(chain, ninemer_cache_dir) for chain in CHAINS]
    return position_cache_path.exists() and all(p.exists() for p in ninemer_paths)


def load_position_frequencies(cache_path: str | Path = DEFAULT_POSITION_FREQUENCY_CACHE) -> dict:
    """{"chains": {"heavy": {imgt_position: {residue: count}}, "light": {...}}, "metadata": {...}}"""
    with open(cache_path) as f:
        return json.load(f)


def load_ninemer_prevalence(
    chain: str, cache_dir: str | Path = DEFAULT_NINEMER_CACHE_DIR
) -> tuple[dict[str, int], int]:
    """(peptide -> number of subjects it was observed in, total subjects)."""
    cached = np.load(_ninemer_cache_path(chain, cache_dir), allow_pickle=False)
    peptides = cached["peptides"]
    counts = cached["n_subjects_observed"]
    total_subjects = int(cached["total_subjects"])
    return dict(zip(peptides.tolist(), counts.tolist())), total_subjects
