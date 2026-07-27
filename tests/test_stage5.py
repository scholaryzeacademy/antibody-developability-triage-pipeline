"""Tests for Stage 5 (src/stage5_benchmark/).

correlation_analysis.py, scaffold_validation.py, and
applicability_domain_validation.py are pure pandas/scipy/numpy and are
tested against small synthetic tables with known, constructed
correlation structure (so we know what the "right answer" is) — no
network, no GDPa1 access needed. gdpa1_data.py and the full pipeline are
tested against the real user-provided GDPa1 CSV (data/raw/, gitignored,
requires accepting the dataset's gated license terms — see
gdpa1_data.py's module docstring) and skip if it isn't present, since CI
won't have it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.stage5_benchmark.applicability_domain_validation import (
    bin_by_novelty,
    correlation_by_novelty_bin,
    summarize_ad_validation,
)
from src.stage5_benchmark.correlation_analysis import compute_correlation_matrix, spearman_with_ci
from src.stage5_benchmark.descriptor_correlation import (
    compute_descriptor_correlation_matrix,
    flag_redundant_pairs,
)
from src.stage5_benchmark.scaffold_validation import fold_correlation_spread, per_fold_correlation

FIXTURES_DIR = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------------------
# correlation_analysis.py
# ---------------------------------------------------------------------------


def test_spearman_with_ci_perfect_positive_correlation():
    x = np.arange(20)
    y = np.arange(20) * 2 + 1
    result = spearman_with_ci(x, y)
    assert result.rho == pytest.approx(1.0)
    assert result.n == 20
    assert result.ci_low > 0.9  # CI should be tight and high for a perfect rank correlation


def test_spearman_with_ci_perfect_negative_correlation():
    x = np.arange(20)
    y = -np.arange(20)
    result = spearman_with_ci(x, y)
    assert result.rho == pytest.approx(-1.0)
    assert result.ci_high < -0.9


def test_spearman_with_ci_no_correlation_ci_straddles_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    y = rng.normal(size=100)  # independent of x
    result = spearman_with_ci(x, y)
    assert result.ci_low < 0 < result.ci_high


def test_spearman_with_ci_drops_nan_pairs():
    x = np.array([1, 2, 3, 4, 5, np.nan, 7, 8])
    y = np.array([1, 2, 3, 4, 5, 6, np.nan, 8])
    result = spearman_with_ci(x, y)
    assert result.n == 6  # rows 5 (x nan) and 6 (y nan) dropped


def test_spearman_with_ci_returns_none_for_too_few_points():
    x = np.array([1, 2, 3])
    y = np.array([1, 2, 3])
    assert spearman_with_ci(x, y) is None


def test_compute_correlation_matrix_shape_and_honest_reporting():
    # descriptor_a correlates strongly with assay_x; descriptor_b is pure
    # noise relative to assay_x -- the matrix must report BOTH honestly,
    # not just the strong one (docs/BUILD_PLAN.md §9.2).
    rng = np.random.default_rng(1)
    n = 50
    df = pd.DataFrame(
        {
            "descriptor_a": np.arange(n),
            "descriptor_b": rng.normal(size=n),
            "assay_x": np.arange(n) + rng.normal(scale=0.1, size=n),
        }
    )
    matrix = compute_correlation_matrix(df, ["descriptor_a", "descriptor_b"], ["assay_x"])

    assert len(matrix) == 2
    strong = matrix[matrix["descriptor"] == "descriptor_a"].iloc[0]
    weak = matrix[matrix["descriptor"] == "descriptor_b"].iloc[0]
    assert strong["rho"] > 0.9
    assert abs(weak["rho"]) < 0.5  # near-zero, and it's still in the output


# ---------------------------------------------------------------------------
# descriptor_correlation.py -- descriptor-vs-descriptor redundancy, not
# descriptor-vs-assay (that's correlation_analysis.py above)
# ---------------------------------------------------------------------------


def test_compute_descriptor_correlation_matrix_no_self_correlation_no_duplicate_pairs():
    df = pd.DataFrame(
        {
            "d1": np.arange(20),
            "d2": np.arange(20) * 2,
            "d3": np.random.default_rng(0).normal(size=20),
        }
    )
    matrix = compute_descriptor_correlation_matrix(df, ["d1", "d2", "d3"])
    pairs = set(zip(matrix["descriptor_a"], matrix["descriptor_b"]))
    # exactly the 3 unique unordered pairs from 3 descriptors, never (d1, d1)
    assert len(matrix) == 3
    assert ("d1", "d1") not in pairs
    assert ("d1", "d2") in pairs or ("d2", "d1") in pairs


def test_compute_descriptor_correlation_matrix_detects_perfect_redundancy():
    df = pd.DataFrame({"d1": np.arange(30), "d2": np.arange(30) * 3 + 1})
    matrix = compute_descriptor_correlation_matrix(df, ["d1", "d2"])
    assert matrix.iloc[0]["rho"] == pytest.approx(1.0)


def test_flag_redundant_pairs_only_returns_pairs_above_threshold():
    matrix = pd.DataFrame(
        [
            {"descriptor_a": "d1", "descriptor_b": "d2", "n": 30, "rho": 0.95, "p_value": 0.0, "ci_low": 0.9, "ci_high": 0.98},
            {"descriptor_a": "d1", "descriptor_b": "d3", "n": 30, "rho": 0.2, "p_value": 0.3, "ci_low": -0.1, "ci_high": 0.4},
            {"descriptor_a": "d2", "descriptor_b": "d3", "n": 30, "rho": -0.75, "p_value": 0.0, "ci_low": -0.85, "ci_high": -0.6},
        ]
    )
    flagged = flag_redundant_pairs(matrix, threshold=0.7)
    assert len(flagged) == 2
    # sorted by |rho| descending -- the 0.95 pair (d1,d2) before -0.75 (d2,d3)
    assert flagged.iloc[0]["descriptor_a"] == "d1" and flagged.iloc[0]["descriptor_b"] == "d2"
    assert flagged.iloc[1]["descriptor_a"] == "d2" and flagged.iloc[1]["descriptor_b"] == "d3"


def test_flag_redundant_pairs_empty_when_nothing_meets_threshold():
    matrix = pd.DataFrame(
        [{"descriptor_a": "d1", "descriptor_b": "d2", "n": 30, "rho": 0.3, "p_value": 0.1, "ci_low": 0.0, "ci_high": 0.5}]
    )
    flagged = flag_redundant_pairs(matrix, threshold=0.7)
    assert len(flagged) == 0


def test_flag_redundant_pairs_skips_undefined_correlations():
    matrix = pd.DataFrame(
        [
            {"descriptor_a": "d1", "descriptor_b": "d2", "n": 2, "rho": np.nan, "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan},
            {"descriptor_a": "d1", "descriptor_b": "d3", "n": 30, "rho": 0.9, "p_value": 0.0, "ci_low": 0.8, "ci_high": 0.95},
        ]
    )
    flagged = flag_redundant_pairs(matrix, threshold=0.7)
    assert len(flagged) == 1
    assert flagged.iloc[0]["descriptor_b"] == "d3"


# ---------------------------------------------------------------------------
# scaffold_validation.py
# ---------------------------------------------------------------------------


def test_per_fold_correlation_includes_pooled_and_each_fold():
    rng = np.random.default_rng(2)
    n = 60
    df = pd.DataFrame(
        {
            "antibody_id": [f"ab{i}" for i in range(n)],
            "descriptor": np.arange(n),
            "assay": np.arange(n) + rng.normal(scale=0.5, size=n),
            "fold": [i % 3 for i in range(n)],
        }
    )
    result = per_fold_correlation(df, ["descriptor"], ["assay"], fold_column="fold")

    assert set(result["fold"]) == {"pooled", "0", "1", "2"}
    assert len(result) == 4  # 1 pooled + 3 folds, x1 descriptor x1 assay pair


def test_fold_correlation_spread_flags_inconsistent_pair():
    # descriptor_consistent correlates the same way in every fold;
    # descriptor_inconsistent correlates well in fold 0 but not at all in
    # fold 1 -- the spread metric should surface the second one as riskier.
    rows = []
    rng = np.random.default_rng(3)
    for fold in (0, 1):
        n = 30
        assay = np.arange(n) + rng.normal(scale=0.2, size=n)
        consistent = np.arange(n) + rng.normal(scale=0.2, size=n)
        inconsistent = np.arange(n) if fold == 0 else rng.normal(size=n)
        for i in range(n):
            rows.append(
                {
                    "antibody_id": f"ab{fold}_{i}",
                    "descriptor_consistent": consistent[i],
                    "descriptor_inconsistent": inconsistent[i],
                    "assay": assay[i],
                    "fold": fold,
                }
            )
    df = pd.DataFrame(rows)
    per_fold = per_fold_correlation(
        df, ["descriptor_consistent", "descriptor_inconsistent"], ["assay"], fold_column="fold"
    )
    spread = fold_correlation_spread(per_fold)

    inconsistent_row = spread[spread["descriptor"] == "descriptor_inconsistent"].iloc[0]
    consistent_row = spread[spread["descriptor"] == "descriptor_consistent"].iloc[0]
    assert inconsistent_row["fold_rho_range"] > consistent_row["fold_rho_range"]


# ---------------------------------------------------------------------------
# applicability_domain_validation.py
# ---------------------------------------------------------------------------


def test_bin_by_novelty_creates_roughly_equal_sized_bins():
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"novelty": rng.uniform(size=90)})
    binned = bin_by_novelty(df, "novelty", n_bins=3, labels=["low", "mid", "high"])
    counts = binned["novelty_bin"].value_counts()
    assert set(counts.index) == {"low", "mid", "high"}
    assert counts.min() >= 28  # roughly 30 each, quantile-based


def test_ad_validation_detects_correlation_degradation_at_high_novelty():
    """Construct data where the descriptor-assay relationship is clean for
    low-novelty antibodies and pure noise for high-novelty ones -- exactly
    the failure mode docs/BUILD_PLAN.md §9.4 wants the AD score to catch.
    Verify summarize_ad_validation's mean |rho| actually declines from the
    low-novelty bin to the high-novelty bin.
    """
    rng = np.random.default_rng(5)
    n_per_bin = 40
    rows = []
    for bin_idx, novelty_range in enumerate([(0, 1), (10, 11), (20, 21)]):
        for i in range(n_per_bin):
            x = rng.uniform(0, 100)
            if bin_idx == 0:  # low novelty: clean signal
                y = x + rng.normal(scale=1)
            elif bin_idx == 1:  # medium: noisier
                y = x + rng.normal(scale=30)
            else:  # high novelty: pure noise, no relationship at all
                y = rng.normal(scale=100)
            rows.append(
                {
                    "antibody_id": f"ab{bin_idx}_{i}",
                    "descriptor": x,
                    "assay": y,
                    "novelty": rng.uniform(*novelty_range),
                }
            )
    df = pd.DataFrame(rows)

    by_bin = correlation_by_novelty_bin(df, ["descriptor"], ["assay"], "novelty", n_bins=3)
    summary = summarize_ad_validation(by_bin)

    # novelty_bin values are stringified pandas Interval labels from qcut,
    # sorted here by their left edge to get low->high novelty order.
    summary = summary.assign(
        _left_edge=summary["novelty_bin"].str.extract(r"\(([-\d.]+)").astype(float)
    ).sort_values("_left_edge")
    means = summary["mean_abs_rho"].tolist()
    assert means[0] > means[1] > means[2]  # strictly declining, low -> high novelty
    assert means[0] > 0.8  # low-novelty bin: near-perfect signal
    assert means[2] < 0.5  # high-novelty bin: should look close to noise


# ---------------------------------------------------------------------------
# gdpa1_data.py + full pipeline — need the real, user-provided GDPa1 CSV
# ---------------------------------------------------------------------------

from src.stage5_benchmark.gdpa1_data import DEFAULT_GDPA1_PATH, assay_columns_clean, load_gdpa1  # noqa: E402

requires_gdpa1 = pytest.mark.skipif(
    not DEFAULT_GDPA1_PATH.exists(),
    reason=f"GDPa1 not found at {DEFAULT_GDPA1_PATH} (gated dataset, user must provide it locally)",
)


@requires_gdpa1
def test_load_gdpa1_real_data():
    df = load_gdpa1()
    assert len(df) == 246
    assert df["antibody_id"].is_unique
    assert set(assay_columns_clean()).issubset(df.columns)
    assert df["heavy_seq"].str.len().gt(0).all()
    assert df["light_seq"].str.len().gt(0).all()
    assert set(df["hierarchical_cluster_fold"].unique()) <= {0, 1, 2, 3, 4}


def test_load_gdpa1_missing_file_raises_clear_error(tmp_path):
    # Independent of whether the real default file exists -- this always
    # points at a path that doesn't.
    with pytest.raises(FileNotFoundError, match="gated"):
        load_gdpa1(tmp_path / "does_not_exist.csv")


# ---------------------------------------------------------------------------
# pipeline.py — merge + full orchestration, against small synthetic
# per-stage tables shaped like the real Stage 3a/3b/3c/4/GDPa1 outputs.
# Doesn't need the real GDPa1 file, ImmuneBuilder, Aggrescan3D, or ESM-2 --
# the real full-stack integration (raw sequences -> Stage 1-5, on a real
# 15-antibody GDPa1 subset spanning all 5 scaffold folds) was run manually
# during development; this test locks in pipeline.py's own merge/orchestration
# logic so it stays fast enough to run on every push.
# ---------------------------------------------------------------------------

from src.stage5_benchmark.pipeline import (  # noqa: E402
    ALL_DESCRIPTOR_COLUMNS,
    STAGE3D_DESCRIPTOR_COLUMNS,
    STAGE3E_DESCRIPTOR_COLUMNS,
    STAGE3F_DESCRIPTOR_COLUMNS,
    STAGE3G_DESCRIPTOR_COLUMNS,
    STAGE3H_DESCRIPTOR_COLUMNS,
    merge_descriptors_and_ground_truth,
    run_stage5,
)


def _synthetic_stage_outputs(antibody_ids):
    rng = np.random.default_rng(42)
    n = len(antibody_ids)

    stage3a = pd.DataFrame({"antibody_id": antibody_ids})
    for col in [
        "cdr_length_total", "cdr_length_CDR-H1", "cdr_length_CDR-H2", "cdr_length_CDR-H3",
        "cdr_length_CDR-L1", "cdr_length_CDR-L2", "cdr_length_CDR-L3", "psh", "ppc", "pnc",
        "sfvcsp", "net_heavy_charge", "net_light_charge", "n_cdr_vicinity_residues", "n_salt_bridges",
    ]:
        stage3a[col] = rng.normal(size=n)

    stage3b = pd.DataFrame({"antibody_id": antibody_ids})
    for col in [
        "total_agg_score", "avg_agg_score", "min_agg_score", "max_agg_score",
        "heavy_total_agg_score", "heavy_avg_agg_score", "light_total_agg_score", "light_avg_agg_score",
    ]:
        stage3b[col] = rng.normal(size=n)

    stage3c = pd.DataFrame(
        {
            "antibody_id": antibody_ids,
            "solubility_score": rng.normal(size=n),
            "heavy_solubility_score": rng.normal(size=n),
            "light_solubility_score": rng.normal(size=n),
        }
    )

    stage4 = pd.DataFrame(
        {
            "antibody_id": antibody_ids,
            "novelty_knn_distance": rng.uniform(0, 5, size=n),
            "novelty_mahalanobis_distance": rng.uniform(0, 10, size=n),
        }
    )
    return stage3a, stage3b, stage3c, stage4


def _synthetic_gdpa1_clean(antibody_ids):
    """A synthetic table already in load_gdpa1()'s *output* format (for
    tests that call merge_descriptors_and_ground_truth directly with an
    already-loaded DataFrame, bypassing load_gdpa1/the CSV entirely).
    """
    rng = np.random.default_rng(7)
    n = len(antibody_ids)
    df = pd.DataFrame(
        {
            "antibody_id": antibody_ids,
            "gdpa1_id": [f"GDPa1-{i:03d}" for i in range(n)],
            "hierarchical_cluster_fold": [i % 5 for i in range(n)],
            "random_fold": [i % 5 for i in range(n)],
            "hierarchical_cluster_IgG_isotype_stratified_fold": [i % 5 for i in range(n)],
        }
    )
    for col in assay_columns_clean():
        df[col] = rng.normal(size=n)
    return df


def _synthetic_gdpa1_raw(antibody_ids):
    """A synthetic table in GDPa1's *raw* CSV column format (matching
    GDPa1_v1.2_20250814.csv exactly), suitable for writing to a CSV that
    load_gdpa1() can read directly -- avoids needing the real gated file.
    """
    from src.stage5_benchmark.gdpa1_data import ASSAY_COLUMNS

    rng = np.random.default_rng(7)
    n = len(antibody_ids)
    df = pd.DataFrame(
        {
            "antibody_id": [f"GDPa1-{i:03d}" for i in range(n)],
            "antibody_name": antibody_ids,
            "hc_subtype": "IgG1",
            "lc_subtype": "Kappa",
            "vh_protein_sequence": "EVQLVESGGGLVQPGGSLRLSCAAS",
            "vl_protein_sequence": "DIQMTQSPSSLSASVGDRVTITC",
            "hierarchical_cluster_fold": [i % 5 for i in range(n)],
            "random_fold": [i % 5 for i in range(n)],
            "hierarchical_cluster_IgG_isotype_stratified_fold": [i % 5 for i in range(n)],
        }
    )
    for col in ASSAY_COLUMNS:
        df[col] = rng.normal(size=n)
    return df


def test_merge_descriptors_and_ground_truth_inner_joins_on_antibody_id():
    ids_full = [f"ab{i}" for i in range(10)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids_full)
    gdpa1 = _synthetic_gdpa1_clean(ids_full)

    # Stage 3b is missing one antibody (e.g. it failed QC upstream) -- the
    # merge should drop it everywhere, not silently fill it with NaN.
    stage3b_partial = stage3b.iloc[1:].reset_index(drop=True)

    merged = merge_descriptors_and_ground_truth(stage3a, stage3b_partial, stage3c, stage4, gdpa1)

    assert len(merged) == 9
    assert "ab0" not in set(merged["antibody_id"])
    assert set(ALL_DESCRIPTOR_COLUMNS).issubset(merged.columns)


def test_run_stage5_writes_expected_output_files(tmp_path):
    ids = [f"ab{i}" for i in range(30)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    raw_gdpa1 = _synthetic_gdpa1_raw(ids)

    stage3a_path = tmp_path / "stage3a.csv"
    stage3b_path = tmp_path / "stage3b.csv"
    stage3c_path = tmp_path / "stage3c.csv"
    stage4_path = tmp_path / "stage4.csv"
    gdpa1_path = tmp_path / "gdpa1.csv"
    stage3a.to_csv(stage3a_path, index=False)
    stage3b.to_csv(stage3b_path, index=False)
    stage3c.to_csv(stage3c_path, index=False)
    stage4.to_csv(stage4_path, index=False)
    raw_gdpa1.to_csv(gdpa1_path, index=False)

    output_dir = tmp_path / "stage5_out"
    results = run_stage5(
        stage3a_path,
        stage3b_path,
        stage3c_path,
        stage4_path,
        output_dir,
        gdpa1_path=gdpa1_path,
        include_jain=False,  # isolate from whatever Jain files happen to be present locally
    )

    assert len(results["merged"]) == 30
    assert "jain_merged" not in results
    assert "descriptor_correlation_matrix" in results
    assert "redundant_descriptor_pairs" in results
    assert len(results["descriptor_correlation_matrix"]) > 0
    assert set(results["descriptor_correlation_matrix"].columns) == {
        "descriptor_a", "descriptor_b", "n", "rho", "p_value", "ci_low", "ci_high",
    }
    for filename in [
        "correlation_matrix.csv",
        "descriptor_correlation_matrix.csv",
        "redundant_descriptor_pairs.csv",
        "scaffold_fold_correlation.csv",
        "scaffold_fold_spread.csv",
        "applicability_domain_correlation_by_bin.csv",
        "applicability_domain_summary.csv",
        "merged_descriptors_and_ground_truth.csv",
    ]:
        assert (output_dir / filename).exists()


def _synthetic_stage3d_outputs(antibody_ids):
    rng = np.random.default_rng(99)
    n = len(antibody_ids)
    return pd.DataFrame(
        {
            "antibody_id": antibody_ids,
            **{col: rng.integers(0, 5, size=n) for col in STAGE3D_DESCRIPTOR_COLUMNS},
        }
    )


def test_merge_descriptors_and_ground_truth_stage3d_is_optional():
    ids = [f"ab{i}" for i in range(10)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    gdpa1 = _synthetic_gdpa1_clean(ids)

    # Omitting stage3d_df entirely reproduces the exact pre-Stage-3d column set.
    merged_without = merge_descriptors_and_ground_truth(stage3a, stage3b, stage3c, stage4, gdpa1)
    assert not set(STAGE3D_DESCRIPTOR_COLUMNS).intersection(merged_without.columns)

    stage3d = _synthetic_stage3d_outputs(ids)
    merged_with = merge_descriptors_and_ground_truth(
        stage3a, stage3b, stage3c, stage4, gdpa1, stage3d_df=stage3d
    )
    assert set(STAGE3D_DESCRIPTOR_COLUMNS).issubset(merged_with.columns)
    assert len(merged_with) == len(merged_without) == 10


def test_run_stage5_includes_liability_columns_when_stage3d_provided(tmp_path):
    ids = [f"ab{i}" for i in range(30)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    stage3d = _synthetic_stage3d_outputs(ids)
    raw_gdpa1 = _synthetic_gdpa1_raw(ids)

    stage3a_path = tmp_path / "stage3a.csv"
    stage3b_path = tmp_path / "stage3b.csv"
    stage3c_path = tmp_path / "stage3c.csv"
    stage3d_path = tmp_path / "stage3d.csv"
    stage4_path = tmp_path / "stage4.csv"
    gdpa1_path = tmp_path / "gdpa1.csv"
    stage3a.to_csv(stage3a_path, index=False)
    stage3b.to_csv(stage3b_path, index=False)
    stage3c.to_csv(stage3c_path, index=False)
    stage3d.to_csv(stage3d_path, index=False)
    stage4.to_csv(stage4_path, index=False)
    raw_gdpa1.to_csv(gdpa1_path, index=False)

    output_dir = tmp_path / "stage5_out"
    results = run_stage5(
        stage3a_path,
        stage3b_path,
        stage3c_path,
        stage4_path,
        output_dir,
        gdpa1_path=gdpa1_path,
        include_jain=False,
        stage3d_path=stage3d_path,
    )

    assert len(results["merged"]) == 30
    assert set(STAGE3D_DESCRIPTOR_COLUMNS).issubset(results["merged"].columns)
    correlation_descriptors = set(results["correlation_matrix"]["descriptor"])
    assert set(STAGE3D_DESCRIPTOR_COLUMNS).issubset(correlation_descriptors)


def _synthetic_stage3e_outputs(antibody_ids):
    rng = np.random.default_rng(101)
    n = len(antibody_ids)
    return pd.DataFrame(
        {
            "antibody_id": antibody_ids,
            "interface_bsa": rng.uniform(800, 2000, size=n),
            "interface_residues_heavy": rng.integers(10, 30, size=n),
            "interface_residues_light": rng.integers(10, 30, size=n),
            "interface_residues_total": rng.integers(20, 60, size=n),
            "interface_hydrogen_bonds": rng.integers(0, 12, size=n),
        }
    )


def test_merge_descriptors_and_ground_truth_stage3e_is_optional():
    ids = [f"ab{i}" for i in range(10)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    gdpa1 = _synthetic_gdpa1_clean(ids)

    merged_without = merge_descriptors_and_ground_truth(stage3a, stage3b, stage3c, stage4, gdpa1)
    assert not set(STAGE3E_DESCRIPTOR_COLUMNS).intersection(merged_without.columns)

    stage3e = _synthetic_stage3e_outputs(ids)
    merged_with = merge_descriptors_and_ground_truth(
        stage3a, stage3b, stage3c, stage4, gdpa1, stage3e_df=stage3e
    )
    assert set(STAGE3E_DESCRIPTOR_COLUMNS).issubset(merged_with.columns)
    assert len(merged_with) == len(merged_without) == 10


def test_run_stage5_includes_interface_columns_when_stage3e_provided(tmp_path):
    ids = [f"ab{i}" for i in range(30)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    stage3e = _synthetic_stage3e_outputs(ids)
    raw_gdpa1 = _synthetic_gdpa1_raw(ids)

    stage3a_path = tmp_path / "stage3a.csv"
    stage3b_path = tmp_path / "stage3b.csv"
    stage3c_path = tmp_path / "stage3c.csv"
    stage3e_path = tmp_path / "stage3e.csv"
    stage4_path = tmp_path / "stage4.csv"
    gdpa1_path = tmp_path / "gdpa1.csv"
    stage3a.to_csv(stage3a_path, index=False)
    stage3b.to_csv(stage3b_path, index=False)
    stage3c.to_csv(stage3c_path, index=False)
    stage3e.to_csv(stage3e_path, index=False)
    stage4.to_csv(stage4_path, index=False)
    raw_gdpa1.to_csv(gdpa1_path, index=False)

    output_dir = tmp_path / "stage5_out"
    results = run_stage5(
        stage3a_path,
        stage3b_path,
        stage3c_path,
        stage4_path,
        output_dir,
        gdpa1_path=gdpa1_path,
        include_jain=False,
        stage3e_path=stage3e_path,
    )

    assert len(results["merged"]) == 30
    assert set(STAGE3E_DESCRIPTOR_COLUMNS).issubset(results["merged"].columns)
    correlation_descriptors = set(results["correlation_matrix"]["descriptor"])
    assert set(STAGE3E_DESCRIPTOR_COLUMNS).issubset(correlation_descriptors)


def _synthetic_stage3f_outputs(antibody_ids):
    rng = np.random.default_rng(103)
    n = len(antibody_ids)
    return pd.DataFrame(
        {
            "antibody_id": antibody_ids,
            "n_clashes": rng.integers(0, 3, size=n),
            "n_peptide_bond_outliers": rng.integers(0, 2, size=n),
            "n_cis_peptide_bonds": rng.integers(0, 2, size=n),
            "n_ramachandran_outliers": rng.integers(0, 15, size=n),
        }
    )


def test_merge_descriptors_and_ground_truth_stage3f_is_optional():
    ids = [f"ab{i}" for i in range(10)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    gdpa1 = _synthetic_gdpa1_clean(ids)

    merged_without = merge_descriptors_and_ground_truth(stage3a, stage3b, stage3c, stage4, gdpa1)
    assert not set(STAGE3F_DESCRIPTOR_COLUMNS).intersection(merged_without.columns)

    stage3f = _synthetic_stage3f_outputs(ids)
    merged_with = merge_descriptors_and_ground_truth(
        stage3a, stage3b, stage3c, stage4, gdpa1, stage3f_df=stage3f
    )
    assert set(STAGE3F_DESCRIPTOR_COLUMNS).issubset(merged_with.columns)
    assert len(merged_with) == len(merged_without) == 10


def test_run_stage5_includes_structural_quality_columns_when_stage3f_provided(tmp_path):
    ids = [f"ab{i}" for i in range(30)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    stage3f = _synthetic_stage3f_outputs(ids)
    raw_gdpa1 = _synthetic_gdpa1_raw(ids)

    stage3a_path = tmp_path / "stage3a.csv"
    stage3b_path = tmp_path / "stage3b.csv"
    stage3c_path = tmp_path / "stage3c.csv"
    stage3f_path = tmp_path / "stage3f.csv"
    stage4_path = tmp_path / "stage4.csv"
    gdpa1_path = tmp_path / "gdpa1.csv"
    stage3a.to_csv(stage3a_path, index=False)
    stage3b.to_csv(stage3b_path, index=False)
    stage3c.to_csv(stage3c_path, index=False)
    stage3f.to_csv(stage3f_path, index=False)
    stage4.to_csv(stage4_path, index=False)
    raw_gdpa1.to_csv(gdpa1_path, index=False)

    output_dir = tmp_path / "stage5_out"
    results = run_stage5(
        stage3a_path,
        stage3b_path,
        stage3c_path,
        stage4_path,
        output_dir,
        gdpa1_path=gdpa1_path,
        include_jain=False,
        stage3f_path=stage3f_path,
    )

    assert len(results["merged"]) == 30
    assert set(STAGE3F_DESCRIPTOR_COLUMNS).issubset(results["merged"].columns)
    correlation_descriptors = set(results["correlation_matrix"]["descriptor"])
    assert set(STAGE3F_DESCRIPTOR_COLUMNS).issubset(correlation_descriptors)


def _synthetic_stage3g_outputs(antibody_ids):
    rng = np.random.default_rng(105)
    n = len(antibody_ids)
    return pd.DataFrame(
        {
            "antibody_id": antibody_ids,
            "n_disulfide_bonds": [2] * n,
            "n_canonical_bonds_formed": [2] * n,
            "n_noncanonical_bonds": rng.integers(0, 2, size=n),
            "n_unpaired_cysteines": rng.integers(0, 2, size=n),
            "n_expected_canonical_missing": [0] * n,
        }
    )


def test_merge_descriptors_and_ground_truth_stage3g_is_optional():
    ids = [f"ab{i}" for i in range(10)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    gdpa1 = _synthetic_gdpa1_clean(ids)

    merged_without = merge_descriptors_and_ground_truth(stage3a, stage3b, stage3c, stage4, gdpa1)
    assert not set(STAGE3G_DESCRIPTOR_COLUMNS).intersection(merged_without.columns)

    stage3g = _synthetic_stage3g_outputs(ids)
    merged_with = merge_descriptors_and_ground_truth(
        stage3a, stage3b, stage3c, stage4, gdpa1, stage3g_df=stage3g
    )
    assert set(STAGE3G_DESCRIPTOR_COLUMNS).issubset(merged_with.columns)
    assert len(merged_with) == len(merged_without) == 10


def test_run_stage5_includes_disulfide_columns_when_stage3g_provided(tmp_path):
    ids = [f"ab{i}" for i in range(30)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    stage3g = _synthetic_stage3g_outputs(ids)
    raw_gdpa1 = _synthetic_gdpa1_raw(ids)

    stage3a_path = tmp_path / "stage3a.csv"
    stage3b_path = tmp_path / "stage3b.csv"
    stage3c_path = tmp_path / "stage3c.csv"
    stage3g_path = tmp_path / "stage3g.csv"
    stage4_path = tmp_path / "stage4.csv"
    gdpa1_path = tmp_path / "gdpa1.csv"
    stage3a.to_csv(stage3a_path, index=False)
    stage3b.to_csv(stage3b_path, index=False)
    stage3c.to_csv(stage3c_path, index=False)
    stage3g.to_csv(stage3g_path, index=False)
    stage4.to_csv(stage4_path, index=False)
    raw_gdpa1.to_csv(gdpa1_path, index=False)

    output_dir = tmp_path / "stage5_out"
    results = run_stage5(
        stage3a_path,
        stage3b_path,
        stage3c_path,
        stage4_path,
        output_dir,
        gdpa1_path=gdpa1_path,
        include_jain=False,
        stage3g_path=stage3g_path,
    )

    assert len(results["merged"]) == 30
    assert set(STAGE3G_DESCRIPTOR_COLUMNS).issubset(results["merged"].columns)
    correlation_descriptors = set(results["correlation_matrix"]["descriptor"])
    assert set(STAGE3G_DESCRIPTOR_COLUMNS).issubset(correlation_descriptors)


def _synthetic_stage3h_outputs(antibody_ids):
    rng = np.random.default_rng(107)
    n = len(antibody_ids)
    return pd.DataFrame(
        {
            "antibody_id": antibody_ids,
            "heavy_germline_species": ["human"] * n,
            "heavy_v_gene": ["IGHV3-66*01"] * n,
            "heavy_v_identity": rng.uniform(0.7, 0.99, size=n),
            "heavy_j_gene": ["IGHJ4*01"] * n,
            "heavy_j_identity": rng.uniform(0.7, 0.99, size=n),
            "light_chain_type": ["K"] * n,
            "light_germline_species": ["human"] * n,
            "light_v_gene": ["IGKV1-39*01"] * n,
            "light_v_identity": rng.uniform(0.7, 0.99, size=n),
            "light_j_gene": ["IGKJ1*01"] * n,
            "light_j_identity": rng.uniform(0.7, 0.99, size=n),
        }
    )


def test_merge_descriptors_and_ground_truth_stage3h_is_optional():
    ids = [f"ab{i}" for i in range(10)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    gdpa1 = _synthetic_gdpa1_clean(ids)

    merged_without = merge_descriptors_and_ground_truth(stage3a, stage3b, stage3c, stage4, gdpa1)
    assert not set(STAGE3H_DESCRIPTOR_COLUMNS).intersection(merged_without.columns)

    stage3h = _synthetic_stage3h_outputs(ids)
    merged_with = merge_descriptors_and_ground_truth(
        stage3a, stage3b, stage3c, stage4, gdpa1, stage3h_df=stage3h
    )
    assert set(STAGE3H_DESCRIPTOR_COLUMNS).issubset(merged_with.columns)
    assert len(merged_with) == len(merged_without) == 10


def test_run_stage5_includes_germline_columns_when_stage3h_provided(tmp_path):
    ids = [f"ab{i}" for i in range(30)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    stage3h = _synthetic_stage3h_outputs(ids)
    raw_gdpa1 = _synthetic_gdpa1_raw(ids)

    stage3a_path = tmp_path / "stage3a.csv"
    stage3b_path = tmp_path / "stage3b.csv"
    stage3c_path = tmp_path / "stage3c.csv"
    stage3h_path = tmp_path / "stage3h.csv"
    stage4_path = tmp_path / "stage4.csv"
    gdpa1_path = tmp_path / "gdpa1.csv"
    stage3a.to_csv(stage3a_path, index=False)
    stage3b.to_csv(stage3b_path, index=False)
    stage3c.to_csv(stage3c_path, index=False)
    stage3h.to_csv(stage3h_path, index=False)
    stage4.to_csv(stage4_path, index=False)
    raw_gdpa1.to_csv(gdpa1_path, index=False)

    output_dir = tmp_path / "stage5_out"
    results = run_stage5(
        stage3a_path,
        stage3b_path,
        stage3c_path,
        stage4_path,
        output_dir,
        gdpa1_path=gdpa1_path,
        include_jain=False,
        stage3h_path=stage3h_path,
    )

    assert len(results["merged"]) == 30
    assert set(STAGE3H_DESCRIPTOR_COLUMNS).issubset(results["merged"].columns)
    correlation_descriptors = set(results["correlation_matrix"]["descriptor"])
    assert set(STAGE3H_DESCRIPTOR_COLUMNS).issubset(correlation_descriptors)


# ---------------------------------------------------------------------------
# jain_data.py — needs the real, user-provided Jain PNAS supplementary files
# ---------------------------------------------------------------------------

from src.stage5_benchmark.jain_data import (  # noqa: E402
    DEFAULT_SD01_PATH,
    DEFAULT_SD02_PATH,
    DEFAULT_SD03_PATH,
)
from src.stage5_benchmark.jain_data import assay_columns_clean as jain_assay_columns_clean  # noqa: E402
from src.stage5_benchmark.jain_data import load_jain  # noqa: E402

requires_jain = pytest.mark.skipif(
    not (DEFAULT_SD01_PATH.exists() and DEFAULT_SD02_PATH.exists() and DEFAULT_SD03_PATH.exists()),
    reason="Jain et al. 2017 supplementary files not found in data/raw/ (user must provide them)",
)


@requires_jain
def test_load_jain_real_data():
    df = load_jain()
    assert len(df) == 137
    assert df["antibody_id"].is_unique
    assert set(jain_assay_columns_clean()).issubset(df.columns)
    assert df["heavy_seq"].str.len().gt(0).all()
    assert df["light_seq"].str.len().gt(0).all()
    assert df[jain_assay_columns_clean()].isna().sum().sum() == 0  # fully complete, unlike GDPa1


def test_load_jain_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="sd01"):
        load_jain(
            tmp_path / "missing_sd01.xlsx",
            tmp_path / "missing_sd02.xlsx",
            tmp_path / "missing_sd03.xlsx",
        )


@requires_jain
@requires_gdpa1
def test_gdpa1_jain_overlap_is_substantial():
    # Regression guard for the number this pipeline's cross-dataset check
    # depends on being meaningful -- verified as 135/137 during development.
    jain = load_jain()
    gdpa1 = load_gdpa1()
    overlap = set(jain["antibody_id"]) & set(gdpa1["antibody_id"])
    assert len(overlap) > 100


# ---------------------------------------------------------------------------
# cross_dataset_consistency.py
# ---------------------------------------------------------------------------

from src.stage5_benchmark.cross_dataset_consistency import (  # noqa: E402
    cross_dataset_assay_correlation,
    merge_overlapping_antibodies,
)


def test_merge_overlapping_antibodies_inner_joins():
    gdpa1 = pd.DataFrame({"antibody_id": ["a", "b", "c"], "gdpa1_val": [1, 2, 3]})
    jain = pd.DataFrame({"antibody_id": ["b", "c", "d"], "jain_val": [10, 20, 30]})
    merged = merge_overlapping_antibodies(gdpa1, jain)
    assert set(merged["antibody_id"]) == {"b", "c"}


def test_cross_dataset_assay_correlation_detects_agreement():
    # Two "platforms" measuring the same underlying property for the same
    # antibodies should show a strong correlation between their assay
    # columns for the shared antibodies.
    rng = np.random.default_rng(9)
    n = 40
    ids = [f"ab{i}" for i in range(n)]
    true_property = rng.uniform(0, 10, size=n)

    gdpa1 = pd.DataFrame({"antibody_id": ids})
    for col in assay_columns_clean():
        gdpa1[col] = rng.normal(size=n)
    gdpa1["hic"] = true_property + rng.normal(scale=0.2, size=n)  # platform A measurement

    jain = pd.DataFrame({"antibody_id": ids})
    for col in jain_assay_columns_clean():
        jain[col] = rng.normal(size=n)
    jain["hic_retention_min"] = true_property + rng.normal(scale=0.2, size=n)  # platform B measurement

    result = cross_dataset_assay_correlation(gdpa1, jain)
    matching_pair = result[
        (result["gdpa1_assay"] == "hic") & (result["jain_assay"] == "hic_retention_min")
    ].iloc[0]
    assert matching_pair["rho"] > 0.9
    assert matching_pair["n"] == n


# ---------------------------------------------------------------------------
# Full pipeline with Jain cross-dataset consistency enabled
# ---------------------------------------------------------------------------


def _synthetic_jain_raw_files(antibody_ids, tmp_path):
    """Writes synthetic sd01/sd02/sd03 xlsx files in Jain's raw column
    format so run_stage5's Jain branch can be exercised without the real
    (user-provided) files.
    """
    from src.stage5_benchmark.jain_data import ASSAY_COLUMNS as JAIN_RAW_ASSAY_COLUMNS

    rng = np.random.default_rng(11)
    n = len(antibody_ids)

    sd01 = pd.DataFrame(
        {
            "Name": antibody_ids,
            "Light chain class": "kappa",
            "Type": "HU",
            "Original mAb Isotype or Format": "IgG1",
            "Clinical Status": "Approved",
        }
    )
    sd02 = pd.DataFrame(
        {
            "Name": antibody_ids,
            "VH": "EVQLVESGGGLVQPGGSLRLSCAAS",
            "VL": "DIQMTQSPSSLSASVGDRVTITC",
            "LC Class": "kappa",
        }
    )
    sd03 = pd.DataFrame({"Name": antibody_ids})
    for col in JAIN_RAW_ASSAY_COLUMNS:
        sd03[col] = rng.normal(size=n)

    sd01_path = tmp_path / "sd01.xlsx"
    sd02_path = tmp_path / "sd02.xlsx"
    sd03_path = tmp_path / "sd03.xlsx"
    sd01.to_excel(sd01_path, index=False)
    sd02.to_excel(sd02_path, index=False)
    sd03.to_excel(sd03_path, index=False)
    return sd01_path, sd02_path, sd03_path


def test_run_stage5_with_jain_produces_cross_dataset_outputs(tmp_path):
    openpyxl = pytest.importorskip("openpyxl", reason="openpyxl is not installed; see environment.yml")

    ids = [f"ab{i}" for i in range(20)]
    stage3a, stage3b, stage3c, stage4 = _synthetic_stage_outputs(ids)
    raw_gdpa1 = _synthetic_gdpa1_raw(ids)

    stage3a_path, stage3b_path, stage3c_path, stage4_path = (
        tmp_path / "stage3a.csv",
        tmp_path / "stage3b.csv",
        tmp_path / "stage3c.csv",
        tmp_path / "stage4.csv",
    )
    stage3a.to_csv(stage3a_path, index=False)
    stage3b.to_csv(stage3b_path, index=False)
    stage3c.to_csv(stage3c_path, index=False)
    stage4.to_csv(stage4_path, index=False)

    gdpa1_path = tmp_path / "gdpa1.csv"
    raw_gdpa1.to_csv(gdpa1_path, index=False)

    sd01_path, sd02_path, sd03_path = _synthetic_jain_raw_files(ids, tmp_path)

    output_dir = tmp_path / "stage5_out"
    results = run_stage5(
        stage3a_path,
        stage3b_path,
        stage3c_path,
        stage4_path,
        output_dir,
        gdpa1_path=gdpa1_path,
        jain_sd01_path=sd01_path,
        jain_sd02_path=sd02_path,
        jain_sd03_path=sd03_path,
    )

    assert "jain_merged" in results
    assert len(results["jain_merged"]) == 20
    for filename in [
        "jain_correlation_matrix.csv",
        "gdpa1_jain_cross_dataset_consistency.csv",
        "jain_merged_descriptors_and_ground_truth.csv",
    ]:
        assert (output_dir / filename).exists()
