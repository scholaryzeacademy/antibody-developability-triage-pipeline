"""Stage 4 extension — clustering & diversity analysis.

Cohort-relative, like Stage 6's outlier flags: only meaningful across a
batch of antibodies run together, since it reuses the query ESM-2 embedding
matrix process_antibodies (pipeline.py) already computes for novelty
scoring and would otherwise discard -- no new embedding cost. Useful for
antibody-library screening (docs/BUILD_PLAN.md's "Clustering & Diversity"
Phase 3 feature): which candidates cluster together (likely redundant,
similar developability profile) vs. which are genuinely distinct.

Uses scikit-learn/scipy, both already hard dependencies (environment.yml,
already used by novelty_score.py for PCA/kNN) -- no new tool or license
review needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

# Below this many antibodies, clustering/silhouette scoring isn't
# meaningful (silhouette score is undefined for fewer than 2 clusters,
# and 2 clusters need at least 3 points to ever beat a trivial 1-cluster
# solution) -- degrade to a single cluster, same "cohort too small, skip
# gracefully" convention pipeline_runner.py already uses elsewhere for a
# single-antibody submission.
MIN_ANTIBODIES_FOR_CLUSTERING = 3


def cluster_batch(query_matrix: np.ndarray, max_k: int = 10) -> np.ndarray:
    """0-indexed cluster label per row of ``query_matrix`` (ward-linkage
    agglomerative clustering; the number of clusters ``k`` is chosen by
    silhouette score, searched over ``k=2..min(max_k, n-1)``).

    Returns all-zeros (a single cluster) when ``query_matrix`` has fewer
    than MIN_ANTIBODIES_FOR_CLUSTERING rows.
    """
    n = query_matrix.shape[0]
    if n < MIN_ANTIBODIES_FOR_CLUSTERING:
        return np.zeros(n, dtype=int)

    upper_k = min(max_k, n - 1)
    best_labels = np.zeros(n, dtype=int)
    best_score = -1.0
    for k in range(2, upper_k + 1):
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(query_matrix)
        score = silhouette_score(query_matrix, labels)
        if score > best_score:
            best_score = score
            best_labels = labels

    return best_labels


@dataclass(frozen=True)
class DiversityMetrics:
    nearest_neighbor_distance: np.ndarray  # per-antibody, nearest *other* antibody in the batch
    mean_pairwise_distance: float | None  # single cohort-level summary; None if n < 2


def diversity_metrics(query_matrix: np.ndarray) -> DiversityMetrics:
    """Euclidean nearest-neighbor-within-batch distance per antibody (a
    small value flags a likely near-duplicate -- redundant for library
    screening purposes) plus the batch's mean pairwise distance (a single
    "how diverse is this whole set" summary number). Euclidean to match
    novelty_score.knn_novelty_scores's own metric, for consistency within
    the same embedding space.
    """
    n = query_matrix.shape[0]
    if n < 2:
        return DiversityMetrics(
            nearest_neighbor_distance=np.full(n, np.nan), mean_pairwise_distance=None
        )

    # k=2: the nearest neighbor of every point in its own reference set is
    # itself (distance 0) -- the second column is the nearest *other* point.
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(query_matrix)
    distances, _indices = nn.kneighbors(query_matrix)
    nearest_neighbor_distance = distances[:, 1]

    mean_pairwise_distance = float(pdist(query_matrix, metric="euclidean").mean())

    return DiversityMetrics(
        nearest_neighbor_distance=nearest_neighbor_distance,
        mean_pairwise_distance=mean_pairwise_distance,
    )
