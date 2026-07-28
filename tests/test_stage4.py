"""Tests for Stage 4 (src/stage4_applicability_domain/).

novelty_score.py tests are pure numpy/scikit-learn (no network, no ESM-2)
and always run. reference_data.py's filtering logic is tested against a
small synthetic spreadsheet built in-test (deterministic, no network); a
separate test does hit the real Thera-SAbDab URL but is best-effort and
skips rather than fails if the network/site is unavailable, since CI
shouldn't be brittle against a third-party site's uptime. embeddings.py
and the full pipeline need fair-esm+torch (a ~30MB model download on
first use) and are gated accordingly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.stage4_applicability_domain.novelty_score import (
    compute_reference_projection_2d,
    knn_nearest_reference_indices,
    knn_novelty_scores,
    mahalanobis_novelty_scores,
    project_2d,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# novelty_score.py — pure numpy/sklearn, synthetic embeddings
# ---------------------------------------------------------------------------


def _make_reference_cloud(rng, n=200, dim=16, center=0.0, scale=1.0):
    return rng.normal(loc=center, scale=scale, size=(n, dim))


def test_knn_novelty_scores_separates_near_from_far():
    rng = np.random.default_rng(0)
    reference = _make_reference_cloud(rng)
    near_query = reference[:5].mean(axis=0, keepdims=True)  # inside the cloud
    far_query = np.full((1, reference.shape[1]), 50.0)  # far outside

    near_score = knn_novelty_scores(near_query, reference, k=5)[0]
    far_score = knn_novelty_scores(far_query, reference, k=5)[0]

    assert near_score < far_score
    assert near_score >= 0


def test_knn_novelty_scores_clips_k_to_reference_size():
    rng = np.random.default_rng(1)
    reference = _make_reference_cloud(rng, n=3)
    query = _make_reference_cloud(rng, n=1)
    # k=100 >> reference size (3); should not raise, just clip
    scores = knn_novelty_scores(query, reference, k=100)
    assert scores.shape == (1,)


def test_knn_nearest_reference_indices_finds_the_true_closest():
    rng = np.random.default_rng(3)
    reference = _make_reference_cloud(rng, n=50)
    # Query is an exact copy of reference row 10 -> its own nearest neighbor
    # should be index 10 at distance ~0.
    query = reference[10:11]
    indices, distances = knn_nearest_reference_indices(query, reference, k=3)
    assert indices.shape == (1, 3)
    assert indices[0, 0] == 10
    assert distances[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert (distances[0] >= 0).all()
    assert list(distances[0]) == sorted(distances[0])  # closest first


def test_project_2d_shapes_and_explained_variance_range():
    rng = np.random.default_rng(5)
    reference = _make_reference_cloud(rng, n=100, dim=16)
    query = _make_reference_cloud(rng, n=4, dim=16)

    query_2d, reference_2d, evr = project_2d(query, reference)
    assert query_2d.shape == (4, 2)
    assert reference_2d.shape == (100, 2)
    assert 0.0 <= evr <= 1.0


def test_project_2d_reference_projection_matches_standalone_computation():
    # The reference cloud's 2D coordinates from project_2d (computed
    # alongside some query) must exactly match compute_reference_projection_2d
    # called separately on the same reference matrix -- otherwise a cached
    # reference-only projection (get_reference_projection_2d) would show
    # points on different axes than a query computed via a later project_2d
    # call, making the two impossible to plot together meaningfully.
    rng = np.random.default_rng(6)
    reference = _make_reference_cloud(rng, n=80, dim=12)
    query = _make_reference_cloud(rng, n=2, dim=12)

    _query_2d, reference_2d_a, evr_a = project_2d(query, reference)
    reference_2d_b, evr_b = compute_reference_projection_2d(reference)

    assert np.allclose(reference_2d_a, reference_2d_b)
    assert evr_a == pytest.approx(evr_b)


def test_mahalanobis_novelty_scores_separates_near_from_far():
    rng = np.random.default_rng(2)
    reference = _make_reference_cloud(rng, n=200, dim=16)
    near_query = reference[:5].mean(axis=0, keepdims=True)
    far_query = np.full((1, reference.shape[1]), 50.0)

    near_score = mahalanobis_novelty_scores(near_query, reference, n_components=8)[0]
    far_score = mahalanobis_novelty_scores(far_query, reference, n_components=8)[0]

    assert near_score < far_score
    assert near_score >= 0


def test_mahalanobis_handles_degenerate_zero_variance_component():
    # A reference cloud with one constant dimension (zero variance) should
    # not raise a divide-by-zero error.
    rng = np.random.default_rng(3)
    reference = _make_reference_cloud(rng, n=50, dim=4)
    reference[:, 0] = 7.0  # constant column
    query = _make_reference_cloud(rng, n=2, dim=4)

    scores = mahalanobis_novelty_scores(query, reference, n_components=3)
    assert np.all(np.isfinite(scores))


# ---------------------------------------------------------------------------
# clustering.py — pure numpy/sklearn/scipy, synthetic embeddings
# ---------------------------------------------------------------------------

from src.stage4_applicability_domain.clustering import (  # noqa: E402
    MIN_ANTIBODIES_FOR_CLUSTERING,
    cluster_batch,
    diversity_metrics,
)


def test_cluster_batch_recovers_two_obvious_blobs():
    rng = np.random.default_rng(4)
    blob_a = rng.normal(loc=0.0, scale=0.5, size=(6, 8))
    blob_b = rng.normal(loc=50.0, scale=0.5, size=(6, 8))
    matrix = np.vstack([blob_a, blob_b])

    labels = cluster_batch(matrix)

    assert len(set(labels)) == 2
    # every point within a blob shares a label; the two blobs differ
    assert len(set(labels[:6])) == 1
    assert len(set(labels[6:])) == 1
    assert labels[0] != labels[6]


def test_cluster_batch_degrades_below_min_antibodies():
    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(MIN_ANTIBODIES_FOR_CLUSTERING - 1, 8))

    labels = cluster_batch(matrix)

    assert np.all(labels == 0)


def test_diversity_metrics_flags_near_duplicate_pair():
    rng = np.random.default_rng(6)
    spread_out = rng.normal(loc=0.0, scale=10.0, size=(4, 8))
    near_duplicate = spread_out[0] + 1e-3  # essentially identical to point 0
    matrix = np.vstack([spread_out, near_duplicate])

    result = diversity_metrics(matrix)

    assert result.nearest_neighbor_distance[0] == pytest.approx(result.nearest_neighbor_distance[-1], abs=1e-6)
    assert result.nearest_neighbor_distance[0] < result.nearest_neighbor_distance[1:3].min()
    assert result.mean_pairwise_distance > 0


def test_diversity_metrics_degrades_for_single_antibody():
    matrix = np.zeros((1, 8))
    result = diversity_metrics(matrix)

    assert np.isnan(result.nearest_neighbor_distance[0])
    assert result.mean_pairwise_distance is None


# ---------------------------------------------------------------------------
# reference_data.py — filtering logic against a small synthetic spreadsheet
# ---------------------------------------------------------------------------

openpyxl = pytest.importorskip("openpyxl", reason="openpyxl is not installed; see environment.yml")
pandas = pytest.importorskip("pandas", reason="pandas is not installed; see environment.yml")

from src.stage4_applicability_domain.reference_data import (  # noqa: E402
    THERA_SABDAB_URL,
    download_thera_sabdab,
    load_thera_sabdab_reference,
)


def _write_synthetic_thera_sabdab_xlsx(path: Path) -> None:
    import pandas as pd

    df = pd.DataFrame(
        [
            {
                "Therapeutic": "Fakuzumab",
                "Format": "Whole mAb",
                "HeavySequence": "evqlvesggglvqpggslrlscaasgftfssyamswvrqapgkglewvsaisgsggstyyadsvkgrftisrdnsknslylqmnslraedtavyycakGDYWGQGTLVTVSS".upper(),
                "LightSequence": "diqmtqspsslsasvgdrvtitcrasqsissylnwyqqkpgkapklliyaastlqsgvpsrfsgsgsgtdftltisslqpedfatyycqqsysstptfgqgtkveik".upper(),
                "Target": "FAKE1",
                "Highest_Clin_Trial (Feb '25)": "Approved",
                "Est. Status": "NFD",
            },
            {
                # Missing light chain (e.g. a nanobody/single-domain format) -> must be dropped
                "Therapeutic": "Nobodyzumab",
                "Format": "Nanobody",
                "HeavySequence": "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNSLYLQMNSLRAEDTAVYYCAKGDYWGQGTLVTVSS",
                "LightSequence": "na",
                "Target": "FAKE2",
                "Highest_Clin_Trial (Feb '25)": "Preclinical",
                "Est. Status": "TBC",
            },
            {
                # Missing heavy chain entirely (null) -> must be dropped
                "Therapeutic": "Halfbodyzumab",
                "Format": "Whole mAb",
                "HeavySequence": None,
                "LightSequence": "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASTLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSSTPTFGQGTKVEIK",
                "Target": "FAKE3",
                "Highest_Clin_Trial (Feb '25)": "Phase-I",
                "Est. Status": "TBC",
            },
        ]
    )
    df.to_excel(path, sheet_name="TheraSAbDab_test", index=False)


def _write_larger_synthetic_reference_xlsx(path: Path) -> None:
    """A handful of complete (H+L) entries — enough for PCA/Mahalanobis to
    be well-defined (needs > 1 reference antibody), unlike
    _write_synthetic_thera_sabdab_xlsx's single valid row.
    """
    import pandas as pd

    # Real VH/VL pairs (already used elsewhere in this test suite as fixtures)
    # with slight variations, just to give the PCA something non-degenerate.
    base = [
        (
            "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
            "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK",
        ),
        (
            "EVQLVESGGGLVQPGRSLRLSCAASGFTFDDYAMHWVRQAPGKGLEWVSAITWNSGHIDYADSVEGRFTISRDNAKNSLYLQMNSLRAEDTAVYYCAKVSYLSTASSLDYWGQGTLVTVSS",
            "DIQMTQSPSSLSASVGDRVTITCRASQGIRNYLAWYQQKPGKAPKLLIYAASTLQSGVPSRFSGSGSGTDFTLTISSLQPEDVATYYCQRYNRAPYTFGQGTKVEIK",
        ),
        (
            "QVQLVQSGVEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMGGINPSNGGTNFNEKFKNRVTLTTDSSTTTAYMELKSLQFDDTAVYYCARRDYRFDMGFDYWGQGTTVTVSS",
            "EIVLTQSPATLSLSPGERATLSCRASKGVSTSGYSYLHWYQQKPGQAPRLLIYLASYLESGVPARFSGSGSGTDFTLTISSLEPEDFAVYYCQHSRDLPLTFGGGTKVEIK",
        ),
    ]
    rows = []
    for i, (h, l) in enumerate(base):
        rows.append(
            {
                "Therapeutic": f"Referencezumab{i}",
                "Format": "Whole mAb",
                "HeavySequence": h,
                "LightSequence": l,
                "Target": "FAKE",
                "Highest_Clin_Trial (Feb '25)": "Approved",
                "Est. Status": "NFD",
            }
        )
    pd.DataFrame(rows).to_excel(path, sheet_name="TheraSAbDab_test", index=False)


def test_load_thera_sabdab_reference_filters_incomplete_rows(tmp_path):
    xlsx_path = tmp_path / "synthetic_thera_sabdab.xlsx"
    _write_synthetic_thera_sabdab_xlsx(xlsx_path)

    df = load_thera_sabdab_reference(xlsx_path)

    assert list(df["antibody_id"]) == ["Fakuzumab"]
    assert df.iloc[0]["heavy_seq"].startswith("EVQLVESGGG")
    assert df.iloc[0]["light_seq"].startswith("DIQMTQSPSS")
    assert df.iloc[0]["target"] == "FAKE1"


def test_download_thera_sabdab_real_url_best_effort(tmp_path):
    """Best-effort: hits the real Thera-SAbDab URL. Skips (doesn't fail) if
    the network or the third-party site is unavailable, since CI shouldn't
    be brittle against an external site's uptime — but if it *does*
    succeed, checks the file is a real xlsx, not an HTML fallback page
    (download_thera_sabdab itself checks Content-Type; this also checks
    the file signature as a second, independent verification).
    """
    dest = tmp_path / "thera_sabdab.xlsx"
    try:
        path = download_thera_sabdab(dest)
    except Exception as e:
        pytest.skip(f"Thera-SAbDab download unavailable (network or site issue): {e}")

    assert path.exists()
    # .xlsx files are zip archives; the zip local-file-header magic bytes are "PK".
    assert path.read_bytes()[:2] == b"PK"


def test_thera_sabdab_url_is_the_legacy_static_path():
    # Regression guard: the redesigned SAbDab2 SPA returns HTTP 200 with its
    # own HTML shell for *any* unmatched path, so a naive "200 == success"
    # check would silently accept a broken URL. See reference_data.py
    # module docstring for how this was actually verified (Content-Type +
    # byte-content inspection, not just status code).
    assert THERA_SABDAB_URL.endswith(".xlsx")
    assert "sabdab-sabpred/static/downloads" in THERA_SABDAB_URL


# ---------------------------------------------------------------------------
# embeddings.py — needs fair-esm + torch (downloads a ~30MB model on first use)
# ---------------------------------------------------------------------------

try:
    import esm  # noqa: F401
    import torch  # noqa: F401

    _HAS_ESM = True
except ImportError:
    _HAS_ESM = False

requires_esm = pytest.mark.skipif(not _HAS_ESM, reason="fair-esm/torch not installed; see environment.yml")


@requires_esm
def test_embed_sequences_shape_and_determinism():
    from src.stage4_applicability_domain.embeddings import embed_sequences

    seqs = {"a": "EVQLVESGGGLVQPGGSLRLSCAAS", "b": "DIQMTQSPSSLSASVGDRVTITC"}
    out1 = embed_sequences(seqs)
    out2 = embed_sequences(seqs)

    assert set(out1.keys()) == {"a", "b"}
    assert out1["a"].shape == (480,)  # esm2_t12_35M_UR50D hidden dim
    np.testing.assert_array_equal(out1["a"], out2["a"])  # deterministic in eval mode


@requires_esm
def test_embed_antibodies_concatenates_heavy_and_light():
    from src.stage4_applicability_domain.embeddings import embed_antibodies

    antibodies = {"ab1": ("EVQLVESGGGLVQPGGSLRLSCAAS", "DIQMTQSPSSLSASVGDRVTITC")}
    out = embed_antibodies(antibodies)

    assert out["ab1"].shape == (960,)  # 480 (heavy) + 480 (light)


# ---------------------------------------------------------------------------
# Full pipeline: Stage 1 -> Stage 4, against a small synthetic reference set
# (not the full ~1100-antibody Thera-SAbDab download, to keep this fast —
# the real reference set was validated separately: trastuzumab/adalimumab/
# pembrolizumab, all real approved therapeutics already in Thera-SAbDab,
# scored near-zero KNN novelty distance against the real downloaded data).
# ---------------------------------------------------------------------------

try:
    import anarci  # noqa: F401

    _HAS_ANARCI = True
except ImportError:
    _HAS_ANARCI = False


@pytest.mark.skipif(
    not (_HAS_ANARCI and _HAS_ESM), reason="requires both anarci and fair-esm/torch"
)
def test_full_pipeline_stage1_to_stage4(tmp_path):
    from src.stage1_qc_numbering.pipeline import run_stage1
    from src.stage4_applicability_domain.pipeline import run_stage4

    stage1_out = tmp_path / "stage1.csv"
    run_stage1(FIXTURES_DIR / "reference_antibodies.csv", stage1_out)

    reference_xlsx = tmp_path / "reference.xlsx"
    _write_larger_synthetic_reference_xlsx(reference_xlsx)

    stage4_out = tmp_path / "stage4.csv"
    result = run_stage4(
        stage1_out,
        stage4_out,
        reference_data_path=reference_xlsx,
        reference_cache_path=tmp_path / "reference_embeddings.npz",
        reference_projection_cache_path=tmp_path / "reference_projection.npz",
    )

    assert len(result) == 3
    assert result["novelty_knn_distance"].notna().all()
    assert result["novelty_mahalanobis_distance"].notna().all()
    assert (result["novelty_knn_distance"] >= 0).all()
    assert "novelty_pc1" in result.columns
    assert "novelty_pc2" in result.columns
    assert result["novelty_pc1"].notna().all()

    import json as _json
    import pandas as _pd

    reference_projection_path = tmp_path / "stage4_reference_projection.csv"
    assert reference_projection_path.exists()
    reference_projection_df = _pd.read_csv(reference_projection_path)
    assert {"antibody_id", "pc1", "pc2"}.issubset(reference_projection_df.columns)

    metadata_path = tmp_path / "stage4_projection_metadata.json"
    assert metadata_path.exists()
    metadata = _json.loads(metadata_path.read_text())
    # small synthetic reference sets can push the float32-summed ratio
    # fractionally past 1.0 due to floating-point rounding -- allow that
    assert 0.0 <= metadata["explained_variance_ratio"] <= 1.0 + 1e-5

    assert "nearest_references" in result.columns
    for _, row in result.iterrows():
        nearest = _json.loads(row["nearest_references"])
        assert len(nearest) > 0
        assert all("antibody_id" in n and "distance" in n for n in nearest)
        distances = [n["distance"] for n in nearest]
        assert distances == sorted(distances)
