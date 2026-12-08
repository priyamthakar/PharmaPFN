"""Tests for frozen benchmark splits, metrics, and conventional baselines."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from release_pfn.baselines import (
    LightGBMBaseline, MeanCurveBaseline, MechanisticCurveFitBaseline,
    ResidualRidgeBaseline, RidgeBaseline, XGBoostBaseline,
)
from release_pfn.datasets import (
    ReleaseDataset, audit_split_leakage, build_eval_splits, load_release_dataset,
    save_release_dataset,
)
from release_pfn.metrics import (
    compute_fda_f2, conformal_f2_lower_bound, evaluate_curve_predictions,
    group_clustered_bootstrap_ci, paired_wilcoxon_test,
)


def test_f2_explicit_scale_and_formula():
    np.testing.assert_equal(compute_fda_f2([0, 0.4, 1.07], [0, 0.4, 1.07]), 100.0)
    result = compute_fda_f2([0, 20, 30], [10, 30, 40], scale="percent")
    # A ten percentage point error is approximately 50, with an exact
    # threshold at sqrt(99) percentage points in the standard equation.
    assert result == pytest.approx(100 - 25 * np.log10(101))
    assert round(result) == 50
    assert compute_fda_f2([0], [np.sqrt(99)], scale="percent") == pytest.approx(50.0)
    assert compute_fda_f2([0, 0.2, 0.3], [0.1, 0.3, 0.4]) == pytest.approx(result)
    assert np.isnan(compute_fda_f2([0.2], [0.2], times=[0]))


def test_f2_ema85_includes_first_strict_crossing():
    times = [3, 0, 1, 2, 4, 2]
    true = np.array([0.84, 1.07, 0.80, 0.85, 0.98, 1.0], dtype=np.float32)
    pred = np.array([0.86, 1.07, 0.81, 0.85, 0.1, 1.0], dtype=np.float32)
    expected = compute_fda_f2(true[[2, 3, 0]], pred[[2, 3, 0]])
    assert compute_fda_f2(true, pred, times, ema_85_rule=True) == expected
    assert compute_fda_f2(true, pred, times) < expected
    pred[3] = 0.851
    assert np.isnan(compute_fda_f2(true, pred, times, ema_85_rule=True))


def test_curve_evaluation_uses_aligned_positive_grid():
    actual = evaluate_curve_predictions(
        [0.8, 0.3, 0.4, 1], [0.5, 0.35, 0.6, 0], [3, 1, 2, 0],
        q05=[0.3, 0.2, 0.4, 0], q95=[0.7, 0.4, 0.8, 0],
        crps=[0.9, 0.3, 0.6, 99], nll=2.0,
    )
    assert actual["n_points"] == 3
    assert actual["mae"] == pytest.approx(0.55 / 3)
    assert actual["cov90"] == pytest.approx(2 / 3)
    assert actual["width90"] == pytest.approx(1 / 3)
    assert actual["winkler90"] == pytest.approx(1.0)
    assert actual["mono_viol_rate"] == 0.5
    assert actual["crps"] == pytest.approx(0.6)
    assert actual["nll"] == 2.0


def test_conformal_uses_group_count_maxima_and_order_statistic():
    invalid = conformal_f2_lower_bound([13] * 16, [12] * 16, np.repeat(np.arange(8), 2), [80])
    assert invalid["valid"] is False
    assert invalid["q_hat"] == np.inf
    np.testing.assert_array_equal(invalid["lower_bounds"], [-np.inf])

    scores = np.repeat(np.arange(9), 2).astype(float)
    scores[-2] = 20
    valid = conformal_f2_lower_bound(scores + 10, np.full(18, 10), np.repeat(np.arange(9), 2), [80, 30])
    assert valid["valid"] is True
    assert valid["q_hat"] == 20
    np.testing.assert_array_equal(valid["lower_bounds"], [60, 10])
    scores = np.arange(10)
    valid = conformal_f2_lower_bound(scores, scores * 0, scores, [80], alpha=0.2)
    assert valid["q_hat"] == 8


def test_group_level_inference():
    assert group_clustered_bootstrap_ci([2, 2, 2, 8], ["a", "a", "a", "b"]) == (2.0, 8.0)
    assert paired_wilcoxon_test({"a": [1, 3], "b": [5]}, {"a": [2, 2], "b": [5]}) == (0, 1)


@pytest.fixture
def dataset():
    times = np.tile([0, 0.5, 1, 2, 3, 4, 5, 6, 7], 6)
    curves = np.repeat(["a", "b", "c", "d", "e", "f"], 9)
    x = np.column_stack((np.repeat([0, 0, 1, 2, 3, 4], 9),
                         np.full(times.size, np.nan), np.ones(times.size)))
    return ReleaseDataset(
        X_form=x, time_days=times, release_frac=-np.expm1(-times / 5),
        curve_id=curves, group_id=np.repeat(["same", "same", "other", "other", "g3", "g4"], 9),
        source_id=np.repeat("source", times.size), row_id=np.arange(times.size) + 100,
        feature_names=["variable", "missing", "constant"], dataset_name="toy",
    )


def test_dataset_round_trip(tmp_path, dataset):
    path = tmp_path / "portable.npz"
    save_release_dataset(path, dataset)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["curve_id"].dtype.kind == "U"
        assert archive["dataset_name"].dtype.kind == "U"
        assert archive["row_id"].dtype == np.int32
        assert archive["release_frac"].dtype == np.float32
        assert all(archive[key].dtype.kind != "O" for key in archive.files)
    loaded = load_release_dataset(path)
    for key, expected in vars(dataset).items():
        np.testing.assert_array_equal(getattr(loaded, key), expected)


@pytest.mark.parametrize("regime", ["lodgo", "lofo"])
def test_frozen_splits_are_whole_causal_and_disjoint(dataset, regime):
    splits = build_eval_splits(dataset, regime=regime, max_ctx_len=25)
    assert len(splits) == 6 * 5
    assert splits == build_eval_splits(dataset, regime=regime, max_ctx_len=25)
    index = {row: i for i, row in enumerate(dataset.row_id)}
    sources = {}
    for split in splits:
        curve = split["target_curve_id"]
        ids = split["src_row_ids"]
        assert len(ids) <= 20
        assert len(set(ids)) == len(ids)
        assert ids == sources.setdefault(curve, ids)
        rows = [index[row] for row in ids]
        for source in set(dataset.curve_id[rows]):
            assert set(dataset.row_id[dataset.curve_id == source]).issubset(ids)
        has_siblings = regime == "lofo" and curve in "abcd"
        assert split["n_same_group_siblings"] == int(has_siblings)
        excluded = 2 if regime == "lodgo" and curve in "abcd" else 1
        assert split["all_src_row_ids_count"] == 9 * (6 - excluded)
        support, query = split["target_support_row_ids"], split["target_query_row_ids"]
        assert len(support) == split["k_early"]
        times = dataset.time_days[[index[row] for row in support + query]]
        assert np.all(np.diff(times) > 0) and times[0] > 0
    report = audit_split_leakage(dataset, splits)
    assert report["valid"]
    assert report["curve_id_overlap_count"] == report["lodgo_group_id_overlap_count"] == 0
    if regime == "lodgo":
        assert report["static_hash_collision_count"] == 0
    else:
        assert report["static_hash_collision_count"] > 0


def test_external_manifest_uses_separate_source_corpus(dataset):
    external = replace(
        dataset, curve_id=np.char.add("ext-", dataset.curve_id),
        group_id=np.char.add("ext-", dataset.group_id), dataset_name="external",
    )
    splits = build_eval_splits(external, regime="lodgo", max_ctx_len=25, source_ds=dataset)
    assert len(splits) == 30
    assert all(s["source_dataset"] == "toy" for s in splits)
    assert all(s["target_dataset"] == "external" for s in splits)
    assert all(s["all_src_row_ids_count"] == len(dataset.row_id) for s in splits)
    report = audit_split_leakage(external, splits, source_ds=dataset)
    assert report["valid"]
    assert report["static_hash_collision_count"] > 0


@pytest.mark.parametrize("k", [0, 1, 2, 3, 5])
@pytest.mark.parametrize("baseline", [
    MeanCurveBaseline, MechanisticCurveFitBaseline, RidgeBaseline,
    ResidualRidgeBaseline, LightGBMBaseline, XGBoostBaseline,
])
def test_baseline_outputs_are_finite(dataset, baseline, k):
    target = dataset.curve_id == "a"
    t, y = dataset.time_days[target][1:], dataset.release_frac[target][1:]
    use = ~target
    output = baseline().predict(
        dataset.X_form[use], dataset.time_days[use], dataset.release_frac[use],
        dataset.curve_id[use], dataset.X_form[target][0], t[:k], y[:k], t[k:],
    )
    assert output.shape == t[k:].shape
    assert np.isfinite(output).all()

