"""Regression checks for the baseline runner and publication reports."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import false_discovery_control, norm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
baselines = importlib.import_module("04_run_baselines")
stats = importlib.import_module("06_aggregate_and_stats")

from formulation_pfn.datasets import BenchmarkTask, make_cross_lab_kshot_splits, save_packed_task


@pytest.mark.parametrize("name", ["Ridge", "ExtraTrees", "MLP", "GP"])
def test_pooled_baselines_fit_preprocessing_on_source_only(name, monkeypatch):
    class Estimator:
        def fit(self, x, y):
            np.testing.assert_allclose(x, [
                [-np.sqrt(1.5), 0, 0], [np.sqrt(1.5), -0.00001, 0], [0, 0.00001, 0],
                [10, 0, 10], [0, -10, 0],
            ], atol=1e-12)
            expected = np.array([1, 2, 3, 4, 5])
            if name == "GP":
                expected = (expected - expected.mean()) / expected.std()
            np.testing.assert_allclose(y, expected)
            return self

        def predict(self, x, return_std=False):
            np.testing.assert_allclose(x, [[-10, 10, 0], [0, 0, -10]])
            return (np.zeros(len(x)), np.ones(len(x))) if return_std else np.zeros(len(x))

    monkeypatch.setattr(baselines, "_make_estimator", lambda *args, **kwargs: Estimator())
    source = np.array([[1, 3, np.nan], [3, 2.99999, np.nan], [np.nan, 3.00001, np.nan]])
    support = np.array([[1000, np.nan, 100], [np.nan, -1000, np.nan]])
    query = np.array([[-1000, 500, np.nan], [np.nan, np.nan, -100]])
    pred = baselines._fit_predict_baseline(
        name, source, np.array([1, 2, 3]), support, np.array([4, 5]), query, 42,
    )
    np.testing.assert_allclose(pred, 3 if name == "GP" else 0)


def test_mlp_nonfinite_prediction_is_flagged(monkeypatch):
    estimator = Mock()
    estimator.predict.return_value = [0.0, np.nan]
    monkeypatch.setattr(baselines, "_make_estimator", lambda *a, **k: estimator)
    times = {}
    pred = baselines._fit_predict_baseline(
        "MLP", np.array([[1.], [2.]]), np.array([1., 5.]), np.array([[3.]]), np.array([3.]),
        np.array([[4.], [5.]]), 42, timings=times,
    )
    np.testing.assert_array_equal(pred, [0., 3.])
    assert times["fallback_count"] == 1 and times["interval_status"] == "fallback"
    assert "non-finite point predictions" in times["interval_error"]


@pytest.fixture
def packed(tmp_path):
    name = "size"
    x = np.arange(18, dtype=float).reshape(-1, 1)
    task = BenchmarkTask(name, x, np.sin(x[:, 0]), np.repeat(["a", "b", "c"], 6), ["x"], "y",
                         np.array([f"{i:03}" for i in range(len(x))]), np.repeat("hash", len(x)),
                         np.array([f"pack_{i}" for i in range(len(x))]))
    packed_dir = tmp_path / "packed"
    packed_dir.mkdir()
    save_packed_task(task, packed_dir / f"{name}.npz")
    manifest = make_cross_lab_kshot_splits(task, ks=(0, 1, 3), min_study_rows=4, seeds=(42, 43))
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return task, manifest, packed_dir, path


def test_residual_catboost_fits_each_source_once_and_shrinks_support(packed, monkeypatch):
    task, manifest, _, _ = packed
    fitted = []

    class CatBoost:
        def fit(self, x, y):
            fitted.append(x[:, 0].copy())
            return self

        def predict(self, x):
            return x[:, 0] + 2

    monkeypatch.setattr(baselines, "OPTIONAL_PACKAGES", {})
    monkeypatch.setattr(baselines, "_make_estimator", lambda *a, **k: CatBoost())
    rows, predictions = baselines._run_model(
        "ResidualCatBoost", manifest["splits"], {task.name: task}, {"n_jobs": 1, "tabicl_batch_size": 2},
    )
    assert rows["status"].eq("ok").all()
    assert len(fitted) == 6
    assert rows.loc[rows["k"].eq(0), "source_fit_seconds"].gt(0).all()
    assert rows.loc[rows["k"].ne(0), "source_fit_seconds"].eq(0).all()
    assert rows["fit_seconds"].ge(rows["source_fit_seconds"]).all()
    for split in manifest["splits"]:
        support, query = split["support_indices"], split["query_indices"]
        delta = 0.0
        if support:
            delta = (task.y[support] - task.X[support, 0] - 2).mean() * len(support) / (len(support) + 2)
        actual = predictions.loc[predictions["fold"].eq(split["fold"]), "y_pred"]
        np.testing.assert_allclose(actual, task.X[query, 0] + 2 + delta)


def test_gp_intervals_and_gaussian_scores():
    x = np.linspace(-1, 1, 12).reshape(-1, 1)
    y = 4.0 + 2 * np.sin(x[:, 0]) + 0.2 * (-1.0) ** np.arange(len(x))
    query = np.array([[-0.45], [-0.2], [0.35], [0.55]])
    truth = np.array([2.0, 4.0, 5.0, 7.0])
    timings = {}
    mean, details = baselines._fit_predict_baseline(
        "GP", x[:10], y[:10], x[10:], y[10:], query, 42,
        y_query=truth, return_details=True, timings=timings,
    )
    std = details["std"]
    assert timings["interval_status"] == "ok" and (std > 0).all()
    model = baselines._make_estimator("GP", 42)
    x_src, rest = baselines._safe_preprocess(x[:10], np.vstack([x[10:], query]))
    expected_mean, expected_std = model.fit(
        np.vstack([x_src, rest[:2]]), (y - y.mean()) / y.std(),
    ).predict(rest[2:], return_std=True)
    np.testing.assert_allclose(mean, y.mean() + expected_mean * y.std())
    np.testing.assert_allclose(std, expected_std * y.std())
    assert (std >= np.sqrt(model.kernel_.k2.noise_level) * y.std() - 1e-10).all()
    f = norm(loc=mean, scale=std)
    np.testing.assert_allclose(f.cdf(details["q95"]) - f.cdf(details["q05"]), 0.9, atol=1e-12)
    np.testing.assert_allclose(details["q50"], mean)
    observed = mean + std * np.array([-2.0, -1.0, 0.0, 2.0])
    calibration = baselines.compute_regression_metrics(observed, mean, details["q05"], details["q95"])
    assert calibration["coverage_90"] == 0.5
    np.testing.assert_allclose(details["nll"], -f.logpdf(truth), atol=1e-12)
    for point, mu, sigma, score in zip(truth, mean, std, details["crps"]):
        cdf = norm(loc=mu, scale=sigma).cdf
        integrated = quad(lambda v: cdf(v)**2, -np.inf, point)[0]
        integrated += quad(lambda v: (1 - cdf(v))**2, point, np.inf)[0]
        assert score == pytest.approx(integrated, abs=1e-10)


@pytest.mark.parametrize("situation", ["ok", "crossing", "unavailable"])
def test_tabicl_adapter_tracks_quantiles_and_sync(situation, monkeypatch):
    events = []

    class TabICL:
        def __init__(self, *, device, n_estimators, batch_size):
            assert (device, n_estimators, batch_size) == ("cuda", 8, 3)

        def fit(self, x, y):
            events.append("fit")

        def predict(self, x, output_type="mean", alphas=None):
            events.append("predict")
            mean = np.arange(len(x), dtype=float)
            assert output_type == ["mean", "quantiles"] and alphas == [0.05, 0.5, 0.95]
            q95 = mean + 1 if situation == "ok" else mean - 2
            return {"mean": mean, "quantiles": np.column_stack([mean - 1, mean, q95])}

    if situation == "unavailable":
        def predict(self, x):
            events.append("predict")
            return np.arange(len(x), dtype=float)
        TabICL.predict = predict
    monkeypatch.setitem(sys.modules, "tabicl", SimpleNamespace(TabICLRegressor=TabICL))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    timings = {}
    pred, details = baselines._fit_predict_baseline(
        "TabICLv2", np.array([[1.], [2.]]), np.array([1., 5.]), np.empty((0, 1)),
        np.empty(0), np.array([[4.], [5.]]), 42, timings=timings, return_details=True, tabicl_batch_size=3,
    )
    assert timings["interval_status"] == ("failed" if situation == "crossing" else situation)
    np.testing.assert_array_equal(pred, [0., 1.])
    if situation == "ok":
        np.testing.assert_array_equal(details["q50"], pred)
    else:
        assert details["q05"] is None and details["q95"] is None
    assert events == ["sync", "fit", "sync", "sync", "predict", "sync"]


def test_atomic_shards_resume_and_merge(packed, tmp_path, monkeypatch, capsys):
    _, manifest, packed_dir, manifest_path = packed
    out = tmp_path / "single"
    options = ["--benchmark-dir", str(packed_dir), "--splits-in", str(manifest_path)]
    invoke = [*options, "--out-dir", str(out), "--models", "DummyMedian", "Ridge"]
    baselines.main(invoke)
    scope = json.loads((out / "baselines_provenance.json").read_text())
    assert scope["expected_fold_count"] == len(manifest["splits"])
    assert scope["manifest_sha256"] == baselines._file_digest(manifest_path)
    assert [row["ok"] for row in scope["completion"]] == [len(manifest["splits"])] * 2

    run_model = baselines._run_model
    spy = Mock(wraps=run_model)
    monkeypatch.setattr(baselines, "_run_model", spy)
    baselines.main([*invoke, "--resume"])
    spy.assert_not_called()
    assert "[RESUME] Ridge" in capsys.readouterr().out

    shard_dir = out / "shards"
    split_file = shard_dir / "Ridge.csv"
    marker = shard_dir / "Ridge.json"
    metrics = pd.read_csv(split_file)
    metrics.loc[0, "fold"] = "forged_fold"
    metrics.to_csv(split_file, index=False)
    meta = json.loads(marker.read_text())
    meta["sha256"][split_file.name] = baselines._file_digest(split_file)
    marker.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="fold keys"):
        baselines.main(["--merge-shards", str(shard_dir), "--out-dir", str(tmp_path / "bad")])
    baselines.main([*invoke, "--resume"])
    assert [c.args[0] for c in spy.call_args_list] == ["Ridge"]

    separate = tmp_path / "separate"
    baselines.main([*options, "--shard-dir", str(separate), "--models", "DummyMedian"])
    baselines.main([*options, "--shard-dir", str(separate), "--models", "Ridge"])
    merged = tmp_path / "merged"
    baselines.main(["--merge-shards", str(separate), "--out-dir", str(merged)])
    for filename in ("per_split_metrics.csv", "summary_by_task_k.csv", "predictions.csv.gz"):
        left, right = (pd.read_csv(directory / filename) for directory in (out, merged))
        cols = [col for col in left if "_seconds" not in col]
        pd.testing.assert_frame_equal(left[cols], right[cols])
    dtype = {"query_row_id": str}
    predictions = pd.read_csv(merged / "predictions.csv.gz", dtype=dtype)
    assert predictions.columns.tolist() == baselines.PREDICTION_COLUMNS
    assert predictions["query_row_id"].str.len().eq(3).all()
    assert len(predictions) == 2 * sum(len(split["query_indices"]) for split in manifest["splits"])

    before = split_file.read_bytes()

    def interrupted(temp):
        temp.write_text("partial")
        raise OSError("interrupted write")

    with pytest.raises(OSError, match="interrupted"):
        baselines._atomic_write(split_file, interrupted)
    assert split_file.read_bytes() == before
    assert not list(shard_dir.glob(".Ridge.csv.*"))

    manifest_path.write_text(manifest_path.read_text() + "\n", encoding="utf-8")
    spy.reset_mock()
    baselines.main([*invoke, "--resume"])
    assert [c.args[0] for c in spy.call_args_list] == ["DummyMedian", "Ridge"]


@pytest.fixture
def publication_inputs(tmp_path):
    directory = tmp_path / "results"
    directory.mkdir()
    task_studies = {
        "size_nm": ["10.345/common", "10.345/only-size", "10.345/third"],
        stats.common.VISCOSITY_TASK: ["10.345/common", "SF_S0035"],
    }
    arms = {"generic": 3.0, "mixture_only": 2.5, "batch_only": 2.8, "full": 1.0}
    models = {**arms, "GP": 1.5, "DummyMedian": 4.0, "ResidualCatBoost": 3.5,
              "full_seed43": 5.0, "full_seed44": 5.4, "full_3seed_ensemble": 5.1, "flagship_13m": 5.2}
    rows = []
    for task, studies in task_studies.items():
        viscosity = task == stats.common.VISCOSITY_TASK
        scale = 1.0 if viscosity else 100.0
        for i, study in enumerate(studies):
            study_id = f"{study}::{task}" if study != "SF_S0035" else study
            if study == "10.345/common" and viscosity:
                study_id = f"https://doi.org/{study_id}"
            for seed in (42, 43):
                for k in (0, 1):
                    for model, factor in models.items():
                        if model == "GP" and i == 2 and seed == 43:
                            continue
                        mae = factor * scale
                        if viscosity and model == "full":
                            mae = 2.0
                        if model == "GP":
                            mae += 0.1 * i * scale
                        rho = 0.9 if model == "full" else 0.8 if model == "GP" else 0.3
                        if model == "DummyMedian" or (model == "GP" and i == 0 and seed == 42):
                            rho = np.nan
                        status = "error" if model == "full_seed43" and seed == 42 else "ok"
                        row = dict(
                            run_name=model, task_name=task, target_study=study_id, seed=seed, k=k,
                            eval_regime=stats.common.STUDY_DISJOINT, fold=f"{task}/{study}/{seed}/{k}",
                            status=status, mae=mae, rmse=mae * 1.1, spearman_rho=rho,
                            n_query=8, n_query_dedup=7, n_query_dedup_full_ctx=6, n_query_raw_hash_unknown=1,
                            mae_dedup=mae + 0.2, mae_dedup_full_ctx=mae + 0.5,
                            fit_seconds=0.2, predict_seconds=0.1, fallback_count=int(model == "ResidualCatBoost"),
                        )
                        if model in {*arms, "GP"}:
                            row.update(nll=mae / scale + i / 10, crps=mae / 2,
                                       coverage_90=0.88, interval_width_90=mae * 4, interval_status="ok")
                        rows.append(row)
                        if study == "SF_S0035" and model in {"full", "GP"}:
                            regime = "target_antibody_adaptation" if k else "unseen_antibody_zero_shot"
                            rows.append(dict(row, eval_regime=regime, fold=f"{row['fold']}/{regime}", mae=mae + 0.1))
    for regime, group in pd.DataFrame(rows).groupby("eval_regime"):
        path = directory / f"eval_{regime}" / "per_split_metrics.csv"
        path.parent.mkdir()
        group.to_csv(path, index=False)

    al_steps, auc_rows = [], []
    for task, studies in task_studies.items():
        for i, study in enumerate(studies):
            for learner, run, gain in [("pfn", "full", 1.0), ("pfn", "generic", 0.0)]:
                for policy in ("uncertainty", "random"):
                    for k in (1, 2):
                        al_steps.append(dict(
                            task_name=task, target_study=study, seed=42, learner=learner, run_name=run,
                            acquisition=policy, k=k, test_ids_sha256=f"hash_{study}", n_test=5,
                            acquired_row_id=f"row{k}", n_pool_remaining=5 - k,
                            mae=4.0 - (k - 1) * (gain if policy == "uncertainty" else 0),
                            rmse=4.5, spearman_rho=0.7, coverage_90=0.9, interval_width_90=5,
                            winkler_90=5, crps=1,
                        ))
            for learner, gain in [("GP", 0.5), ("ExtraTrees", -0.25)]:
                auc_rows.append(dict(learner=learner, task_name=task, target_study=study,
                                     seed=42, k_max=2, uncertainty_auc=4.0 - gain + i, random_auc=4.0 + i))
    al = directory / "active_learning"
    al.mkdir()
    pd.DataFrame(al_steps).to_csv(al / "active_learning_per_step.csv", index=False)
    pd.DataFrame(auc_rows).to_csv(al / "active_learning_auc_summary.csv", index=False)
    audits = [
        dict(task_name=task, fold=f"{task}/sample", k=0, boundary=boundary, n_evaluation_rows=8,
             n_left_raw_hash_unknown=2, both_match_pairs=1, raw_only_pairs=2, packed_only_pairs=3,
             indeterminate_raw_pairs=4, raw_colliding_pairs=3, packed_colliding_pairs=8)
        for task in task_studies for boundary in ("source-support", "source-test", "support-test")
    ]
    pd.DataFrame(audits).to_csv(directory / "rq5_collision_audit.csv", index=False)
    return directory


def test_publication_reports_end_to_end(publication_inputs, tmp_path):
    out = tmp_path / "paper"
    stats.main(["--results-dir", str(publication_inputs), "--out-dir", str(out)])

    def table(stem):
        return pd.read_csv(out / f"{stem}.csv")

    raw = table("table1_main_by_task_k")
    full = raw.query("run_name == 'full' and eval_regime == 'study_disjoint' and k == 0")
    np.testing.assert_array_equal(sorted(full["mae"]), [2., 100.])
    assert full["nll"].notna().all()

    overall = table("table1_overall_by_k")
    row = overall.query("run_name == 'full' and eval_regime == 'study_disjoint' and k == 0").iloc[0]
    assert row["n_studies"] == 4 and row["n_tasks"] == 2
    assert row["rel_mae_vs_dummy"] == pytest.approx(0.375)
    assert row["mean_rank_mae"] == 1.5
    assert row["mean_rank_spearman"] == 1.0 and row["spearman_rho"] == pytest.approx(0.9)
    assert "mae" not in overall
    assert row["rel_mae_vs_dummy_ci95_lo"] <= row["rel_mae_vs_dummy"] <= row["rel_mae_vs_dummy_ci95_hi"]

    factorial = table("table2_rq2_factorial_ablation")
    absolute = factorial.query("analysis == 'arm_absolute'")
    assert set(absolute["run_name"]) == {"generic", "mixture_only", "batch_only", "full"}
    assert absolute["estimate"].notna().all() and absolute["p_value"].isna().all()
    contrasts = factorial.query("analysis == 'contrast'")
    effect = contrasts.query("task_name == 'size_nm' and k == 0 and term == 'mixture_main_effect' and metric == 'nll'").iloc[0]
    assert effect["diff_mean"] == pytest.approx(((2.5 + 1) - (3 + 2.8)) / 2)
    assert effect["diff_ci_low"] == pytest.approx(effect["diff_mean"])
    assert effect["diff_ci_high"] == pytest.approx(effect["diff_mean"])
    assert effect["n_studies"] == 3 and effect["n_matched_folds"] == 6
    assert contrasts["estimate"].isna().all()

    paired = table("table3_paired_wilcoxon_vs_baselines")
    paired_gp = paired.query("task_name == 'size_nm' and k == 0 and baseline == 'GP'")
    nll = paired_gp.query("metric == 'nll'").iloc[0]
    assert nll["n_studies"] == 3 and nll["n_matched_folds"] == 5
    assert nll["diff_mean"] == pytest.approx(-0.6)
    assert nll["diff_ci_low"] < nll["diff_mean"] < nll["diff_ci_high"]
    assert paired_gp.query("metric == 'spearman_rho'").iloc[0]["n_undefined_spearman"] == 1
    assert set(paired.query("metric == 'nll'")["baseline"]) == {"GP"}
    assert "ResidualCatBoost" in set(paired["baseline"])
    for frame in (contrasts, paired):
        for _, family in frame.dropna(subset=["p_value"]).groupby("test_family"):
            expected = pd.Series(
                false_discovery_control(family["p_value"].to_numpy()),
                index=family.index,
            )
            np.testing.assert_allclose(family["p_adj_bh"], expected)

    calibration = table("table4_rq4_calibration_and_al")
    assert calibration.query("analysis == 'calibration' and run_name == 'GP'")["nll"].notna().all()
    auc = calibration.query("analysis == 'fixed_test_mae_auc' and task_name == 'size_nm'")
    assert set(auc["learner"]) == {"pfn", "GP", "ExtraTrees"}
    assert auc.set_index("run_name")["diff_mean"].to_dict() == {
        "full": -0.5, "generic": 0, "GP": -0.5, "ExtraTrees": 0.25,
    }
    assert auc["p_value"].notna().all() and auc["diff_ci_low"].notna().all()

    all_metrics = table("table_s3_all_metrics_by_model_task_k")
    assert all_metrics.query("run_name == 'ResidualCatBoost'")["n_fallback_folds"].gt(0).all()
    assert all_metrics.query("run_name == 'full_seed43'")["n_failed"].gt(0).all()
    collisions = table("table_s5_rq5_collisions_summary")
    boundaries = collisions.query("analysis == 'hash_boundary'")
    assert set(boundaries["boundary"]) == {"source-support", "source-test", "support-test"}
    assert boundaries["disagreeing_known_raw_pairs"].eq(5).all()
    assert boundaries["n_left_raw_hash_unknown"].eq(2).all()
    sensitivity = collisions.query("analysis == 'dedup_sensitivity'")
    np.testing.assert_allclose(sensitivity["mae_full_ctx_minus_source_only"], 0.3)
    antibody = table("table_s6_mab_antibody_disjoint")
    assert set(antibody["target_study"]) == {"ALL_MATCHED_STUDIES", "SF_S0035"}
    assert set(antibody["eval_regime"]) == {"study_disjoint", *stats.common.ANTIBODY_REGIMES}

    for figure in ("fig1_kshot_transfer", "fig2_ablation_forest", "fig3_calibration", "fig4_active_learning"):
        for ext in ("pdf", "svg", "png"):
            assert (out / f"{figure}.{ext}").stat().st_size > 1000
    assert "size_nm" in (out / "fig1_kshot_transfer.svg").read_text(encoding="utf-8")


def test_legacy_auc_summary_can_generate_reports_without_baselines_or_steps(tmp_path):
    path = tmp_path / "active_learning_auc_summary.csv"
    pd.DataFrame([dict(task_name="size_nm", k_max=3, uncertainty_auc=5., random_auc=6.,
                       n_studies=2, wilcoxon_p_value=0.5)]).to_csv(path, index=False)
    out = tmp_path / "out"
    stats.main(["--results-dir", str(tmp_path), "--out-dir", str(out), "--no-plots"])
    summary = pd.read_csv(out / "table4_rq4_calibration_and_al.csv").iloc[0]
    assert summary["learner"] == "pfn" and summary["diff_mean"] == -1
    assert summary["p_value"] == summary["p_adj_bh"] == 0.5
    assert not (out / "table_s6_mab_antibody_disjoint.csv").exists()

