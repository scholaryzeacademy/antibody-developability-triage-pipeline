"""Applicability-domain novelty scoring: distance from the ESM-2 embedding
of a query antibody to the Thera-SAbDab reference cloud.

docs/BUILD_PLAN.md §6 Stage 4 step 3 names two candidate metrics ("a
distance/density metric (k-nearest-neighbor distance, or a Mahalanobis
distance in a PCA-reduced embedding space)") without picking one — we
implement both, since they make different assumptions (KNN is
nonparametric/local; Mahalanobis-in-PCA assumes a roughly Gaussian
reference cloud but captures global density) and Stage 5's planned
validation (§9.4: does the novelty score actually predict where our own
descriptor predictions are less trustworthy?) is the right place to find
out empirically which one correlates better with prediction error, rather
than guessing now.

Higher score = more novel = farther from precedented therapeutic
antibodies, for both metrics.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

DEFAULT_K = 5
DEFAULT_PCA_COMPONENTS = 50


def knn_novelty_scores(
    query_embeddings: np.ndarray, reference_embeddings: np.ndarray, k: int = DEFAULT_K
) -> np.ndarray:
    """Mean Euclidean distance from each query to its k nearest reference embeddings."""
    k = min(k, len(reference_embeddings))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(reference_embeddings)
    distances, _ = nn.kneighbors(query_embeddings)
    return distances.mean(axis=1)


def knn_nearest_reference_indices(
    query_embeddings: np.ndarray, reference_embeddings: np.ndarray, k: int = DEFAULT_K
) -> tuple[np.ndarray, np.ndarray]:
    """(indices, distances) of each query's k nearest reference embeddings —
    the same k-NN fit knn_novelty_scores uses, but returning *which*
    reference antibodies were closest (for Stage 6's "nearest known
    therapeutic" comparison) rather than just the mean distance.
    """
    k = min(k, len(reference_embeddings))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(reference_embeddings)
    distances, indices = nn.kneighbors(query_embeddings)
    return indices, distances


def mahalanobis_novelty_scores(
    query_embeddings: np.ndarray,
    reference_embeddings: np.ndarray,
    n_components: int = DEFAULT_PCA_COMPONENTS,
) -> np.ndarray:
    """Mahalanobis distance from each query to the reference cloud's centroid,
    in a PCA-reduced embedding space.

    PCA is fit on the reference set only (the query shouldn't influence
    what "normal" looks like). Mahalanobis distance in a PCA-decorrelated
    space reduces to the Euclidean norm of the per-component-standardized
    (whitened) coordinates, since PCA components are uncorrelated by
    construction — this avoids inverting a (possibly singular, if
    n_reference < embedding_dim) full covariance matrix directly.
    """
    n_components = min(n_components, len(reference_embeddings) - 1, reference_embeddings.shape[1])
    pca = PCA(n_components=n_components)
    reference_pca = pca.fit_transform(reference_embeddings)
    query_pca = pca.transform(query_embeddings)

    std = reference_pca.std(axis=0, ddof=1)
    std[std == 0] = 1.0  # guard degenerate zero-variance components
    centroid = reference_pca.mean(axis=0)

    whitened = (query_pca - centroid) / std
    return np.sqrt((whitened**2).sum(axis=1))
