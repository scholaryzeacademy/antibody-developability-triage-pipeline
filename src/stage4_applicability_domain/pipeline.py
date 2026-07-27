"""Stage 4 orchestration: QC-passed sequences -> applicability-domain novelty scores.

Sequence-only, like Stage 3c — reads directly from Stage 1's output
(reusing Stage 2's QC-passed-pair loader) rather than needing a predicted
structure. The Thera-SAbDab reference set's embeddings are the expensive,
input-independent part of this stage (~1100 antibodies x 2 chains through
ESM-2), so they're cached to disk (.npz) and only recomputed when missing
or explicitly forced — recomputing embeddings is by far the slowest step
if run once per pipeline invocation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.stage2_structure.io import load_qc_passed_antibodies

from .embeddings import embed_antibodies
from .novelty_score import knn_nearest_reference_indices, knn_novelty_scores, mahalanobis_novelty_scores
from .reference_data import DEFAULT_REFERENCE_PATH, download_thera_sabdab, load_thera_sabdab_reference

DEFAULT_REFERENCE_EMBEDDINGS_CACHE = (
    Path(__file__).resolve().parents[2] / "data" / "reference" / "thera_sabdab_esm2_embeddings.npz"
)


def get_reference_embeddings(
    reference_data_path: str | Path = DEFAULT_REFERENCE_PATH,
    cache_path: str | Path = DEFAULT_REFERENCE_EMBEDDINGS_CACHE,
    force_recompute: bool = False,
) -> tuple[list[str], np.ndarray]:
    """(antibody_ids, embedding_matrix) for the Thera-SAbDab reference set,
    cached to ``cache_path`` after the first (slow) computation.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force_recompute:
        cached = np.load(cache_path, allow_pickle=False)
        return [str(a) for a in cached["antibody_ids"]], cached["embeddings"]

    download_thera_sabdab(reference_data_path)
    reference_df = load_thera_sabdab_reference(reference_data_path)
    antibodies = {
        row.antibody_id: (row.heavy_seq, row.light_seq)
        for row in reference_df.itertuples(index=False)
    }
    embeddings_map = embed_antibodies(antibodies)
    antibody_ids = list(embeddings_map.keys())
    matrix = np.stack([embeddings_map[i] for i in antibody_ids])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Native fixed-width unicode dtype (numpy infers "<U.." from the string
    # list), not dtype=object -- object arrays need allow_pickle=True to
    # reload, which we deliberately avoid (arbitrary code execution risk
    # from an untrusted/corrupted .npz file).
    np.savez_compressed(cache_path, antibody_ids=np.array(antibody_ids), embeddings=matrix)
    return antibody_ids, matrix


def process_antibodies(
    query_df: pd.DataFrame,
    reference_embeddings: np.ndarray,
    k: int = 5,
    reference_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Compute novelty scores for every antibody in ``query_df`` (columns:
    antibody_id, heavy_seq, light_seq) against a pre-computed reference
    embedding matrix.

    ``reference_ids`` (the Thera-SAbDab antibody_id for each row of
    ``reference_embeddings``, same order) is optional — if given, each
    query also gets a ``nearest_references`` JSON column (list of
    {antibody_id, distance}, closest first): which known therapeutics its
    embedding actually landed nearest to, not just the aggregate novelty
    distance. Omitting it reproduces the exact previous output schema.
    """
    query_antibodies = {
        row.antibody_id: (row.heavy_seq, row.light_seq) for row in query_df.itertuples(index=False)
    }
    query_embeddings_map = embed_antibodies(query_antibodies)
    query_ids = list(query_embeddings_map.keys())
    query_matrix = np.stack([query_embeddings_map[i] for i in query_ids])

    knn_scores = knn_novelty_scores(query_matrix, reference_embeddings, k=k)
    mahalanobis_scores = mahalanobis_novelty_scores(query_matrix, reference_embeddings)

    result = pd.DataFrame(
        {
            "antibody_id": query_ids,
            "novelty_knn_distance": knn_scores,
            "novelty_mahalanobis_distance": mahalanobis_scores,
        }
    )

    if reference_ids is not None:
        indices, distances = knn_nearest_reference_indices(query_matrix, reference_embeddings, k=k)
        result["nearest_references"] = [
            json.dumps(
                [
                    {"antibody_id": reference_ids[idx], "distance": float(dist)}
                    for idx, dist in zip(row_indices, row_distances)
                ]
            )
            for row_indices, row_distances in zip(indices, distances)
        ]

    return result


def write_output(result: pd.DataFrame, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".parquet":
        result.to_parquet(output_path, index=False)
    else:
        result.to_csv(output_path, index=False)


def run_stage4(
    stage1_output_path: str | Path,
    output_path: str | Path,
    reference_data_path: str | Path = DEFAULT_REFERENCE_PATH,
    reference_cache_path: str | Path = DEFAULT_REFERENCE_EMBEDDINGS_CACHE,
    k: int = 5,
) -> pd.DataFrame:
    query_df = load_qc_passed_antibodies(stage1_output_path)
    reference_ids, reference_matrix = get_reference_embeddings(reference_data_path, reference_cache_path)
    result = process_antibodies(query_df, reference_matrix, k=k, reference_ids=reference_ids)
    write_output(result, output_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4: applicability-domain novelty scoring (ESM-2 + Thera-SAbDab)."
    )
    parser.add_argument("--stage1-output", required=True, help="Stage 1 output table path")
    parser.add_argument("--output", required=True, help="Output table path (.parquet or .csv)")
    parser.add_argument(
        "--k", type=int, default=5, help="Number of nearest neighbors for the KNN novelty metric"
    )
    parser.add_argument(
        "--force-recompute-reference",
        action="store_true",
        help="Recompute and overwrite the cached Thera-SAbDab reference embeddings",
    )
    args = parser.parse_args()

    if args.force_recompute_reference:
        get_reference_embeddings(force_recompute=True)

    result = run_stage4(args.stage1_output, args.output, k=args.k)
    print(f"Stage 4 complete: {len(result)} antibodies profiled -> {args.output}")


if __name__ == "__main__":
    main()
