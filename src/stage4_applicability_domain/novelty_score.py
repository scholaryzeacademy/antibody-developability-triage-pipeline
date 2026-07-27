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


PCA_2D_RANDOM_STATE = 0  # fixed so independent fits on the same reference cloud are reproducible


def project_2d(
    query_embeddings: np.ndarray, reference_embeddings: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """2D PCA projection of query and reference embeddings, for Stage 6's
    applicability-domain visualization (docs/BUILD_PLAN.md §9.4's
    "where does this candidate sit relative to known therapeutics",
    made visual rather than just a single novelty-distance number).

    Same convention as mahalanobis_novelty_scores: PCA is fit on the
    reference cloud only (query never influences what "normal" looks
    like), so a query's 2D position is purely a *projection* onto
    reference-derived axes, not axes it helped define. Only 2 components
    are kept here (vs. mahalanobis_novelty_scores's 50) since this is for
    a 2D scatter plot, not a distance metric — 2D PCA is a real
    information loss (see the returned explained-variance figure) and
    the report must say so rather than imply the plot is a faithful
    picture of the full 480-dim ESM-2 space.

    ``random_state`` is fixed (PCA_2D_RANDOM_STATE) so that a *separate*
    fit on the same reference_embeddings (e.g. compute_reference_projection_2d,
    called once and cached rather than repeated per query) reproduces
    these exact same reference axes — confirmed empirically
    (max abs difference 0.0 across independent fits) rather than assumed,
    since sklearn's randomized SVD solver (used automatically for this
    matrix shape) is only reproducible with a fixed random_state.

    Returns (query_2d, reference_2d, explained_variance_ratio) where the
    last is the fraction of the reference cloud's total variance these
    2 components capture — low values mean the picture is a much
    simplified view of a higher-dimensional reality.
    """
    pca = PCA(n_components=2, random_state=PCA_2D_RANDOM_STATE)
    reference_2d = pca.fit_transform(reference_embeddings)
    query_2d = pca.transform(query_embeddings)
    explained_variance_ratio = float(pca.explained_variance_ratio_.sum())
    return query_2d, reference_2d, explained_variance_ratio


def compute_reference_projection_2d(reference_embeddings: np.ndarray) -> tuple[np.ndarray, float]:
    """2D PCA projection of the reference cloud alone (no query embeddings
    needed) — same fit as project_2d's internal reference fit (same fixed
    random_state, same input), so results from this function and any
    project_2d call against the same reference_embeddings land on
    identical axes and can be plotted together safely.
    """
    pca = PCA(n_components=2, random_state=PCA_2D_RANDOM_STATE)
    reference_2d = pca.fit_transform(reference_embeddings)
    explained_variance_ratio = float(pca.explained_variance_ratio_.sum())
    return reference_2d, explained_variance_ratio
