"""Frozen evaluation, ablation, ensemble, and active-learning contracts."""
from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
common = importlib.import_module("03_eval_cross_lab_kshot")
active = importlib.import_module("05_active_learning_sim")
ensemble = importlib.import_module("08_eval_seed_ensemble")

from formulation_pfn.datasets import BenchmarkTask, save_packed_task, validate_split_manifest
from formulation_pfn.model import FormulationPFNModel, FormulationPFNRegressor


@pytest.fixture(autouse=True, scope="module")
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    with threadpool_limits(limits=2):
        yield
    torch.set_num_threads(previous)


@pytest.fixture
def packed(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(42, 3)).astype(np.float32)
    y = (X[:, 0] - X[:, 1] + rng.normal(0, 0.3, 42)).astype(np.float32)
    X[::2, 2] = np.nan
    hashes = np.array([f"hash-{i}" for i in range(len(X))], dtype="U40")
    hashes[:7] = ["source", "support", "source", "support", "", "INDETERMINATE:missing", "novel"]
    task = BenchmarkTask(
        name="test_formulations", X=X, y=y, study_ids=np.repeat(["001", "NA"], 21),
        feature_names=["a", "b", "c"], target_name="y", row_ids=np.array([f"{i:03}" for i in range(len(X))]),
        raw_formulation_hashes=hashes, packed_feature_hashes=np.array([f"packed-{i}" for i in range(len(X))]),
    )
    folder = tmp_path / "benchmarks"
    folder.mkdir()
    save_packed_task(task, folder / "task.npz")
    return folder, task


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model_settings = dict(d_model=16, num_layers=1, num_heads=2, d_ff=32, num_bins=10)
    torch.manual_seed(42)
    model = FormulationPFNModel(**model_settings)
    path = tmp_path / "full.pt"
    torch.save({"config": {"model": model_settings, "prior": {"max_features": 3}}, "model": model.state_dict()}, path)
    return path


@pytest.fixture
def frozen(packed, tmp_path):
    folder, _ = packed
    manifest = tmp_path / "frozen.json"
    args = ["--benchmark-dir", str(folder), "--out-dir", str(tmp_path / "freeze"),
            "--freeze-only", "--splits-out", str(manifest)]
    # A fresh process catches an eager torch import through the package initializer.
    code = """
import importlib.abc, runpy, sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] == 'torch':
            raise AssertionError('freeze-only imported torch')
sys.meta_path.insert(0, BlockTorch())
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts/03_eval_cross_lab_kshot.py"),
                             *args, "--ks", "0", "1", "--seeds", "18", "--max-source-rows", "20"],
                            capture_output=True, text=True, check=True)
    return manifest, args, result.stdout


def test_freeze_only_and_explicit_manifest_settings(packed, frozen, tmp_path):
    manifest, args, stdout = frozen
    parsed = json.loads(manifest.read_bytes())
    assert parsed["schema_version"] == "2.0"
    validate_split_manifest(parsed, packed[1])
    assert "tasks=1 task-studies=2 unique folds=4 seeds=1 [18] Ks=2 [0, 1] cap=20" in stdout
    assert (tmp_path / "freeze/rq5_audit/rq5_collisions_per_fold.csv").is_file()
    replay = tmp_path / "replay.json"
    args[-1] = str(replay)
    args.extend(["--splits-in", str(manifest)])
    common.main([*args, "--ks", "1", "0", "--seeds", "18", "--max-source-rows", "20"])
    assert replay.read_bytes() == manifest.read_bytes()
    for mismatch in (["--ks", "0"], ["--seeds", "42"], ["--max-source-rows", "21"]):
        with pytest.raises(ValueError, match="differs from manifest"):
            common.main([*args, *mismatch])


def test_duplicate_masks_and_retention(packed):
    _, task = packed
    sp = dict(fold="synthetic", task_name=task.name, target_study="NA", seed=18, k=1,
              src_indices=[0], support_indices=[1], query_indices=[2, 3, 4, 5, 6])
    masks = common.query_masks(sp, task)
    row, source = common.split_record("full", sp, task)
    np.testing.assert_array_equal(source, [False, True, True, True, True])
    np.testing.assert_array_equal(masks[1], [False, False, True, True, True])
    np.testing.assert_array_equal(masks[2], [True, True, False, False, True])
    assert (row["n_query_dedup"], row["n_query_dedup_full_ctx"], row["n_query_raw_hash_unknown"]) == (4, 3, 2)
    y = task.y[sp["query_indices"]]
    pred = {"mean": y + [1, 7, 3, 4, 5], **dict.fromkeys(("std", "crps", "nll"), np.ones(5)),
            "q05": y - 1, "q50": y, "q95": y + 1}
    common.finalize_split(row, sp, task, pred)
    assert row["mae_dedup"] == 4.75 and row["mae_dedup_full_ctx"] == 4
    assert row["interval_status"] == "ok"
    frame = common.prediction_frame(row, sp, task, pred, masks)
    assert frame["is_raw_dup_source"].tolist() == [True, False, False, False, False]
    assert frame["is_raw_dup_context"].tolist() == [True, True, False, False, False]
    assert frame["raw_hash_known"].tolist() == [True, True, False, False, True]


def test_independent_metadata_masks_and_logits(packed, checkpoint):
    _, task = packed
    reg = common.load_regressor(checkpoint, query_chunk_size=2)
    X, y, studies = task.X, task.y, task.study_ids
    ctx, qry = np.r_[0:7, 21:28], np.r_[28:33]
    fit_args = (X[ctx], y[ctx], studies[ctx], "NA")
    reg.fit(*fit_args)
    ctx_meta, qry_meta = reg._ctx_meta_.copy(), reg._qry_meta_.copy()
    plain = reg.predict_full(X[qry], y[qry])
    full = reg.predict_full(X[qry], y[qry], return_logits=True)
    assert set(plain) == {"mean", "std", "q05", "q50", "q95", "crps", "nll"}
    assert set(full) - set(plain) == {"logits", "y_mean", "y_std"}
    assert full["logits"].shape == (5, 10) and full["logits"].dtype == np.float32
    assert isinstance(full["y_mean"], float) and isinstance(full["y_std"], float)
    assert reg.predict_full(X[:0], return_logits=True)["logits"].shape == (0, 10)
    for name in plain:
        np.testing.assert_array_equal(plain[name], full[name])
    criterion = reg.model.criterion
    mixture = ensemble.mixture_predictions([criterion] * 2, [full["logits"]] * 2,
                                           [full["y_mean"]] * 2, [full["y_std"]] * 2, y[qry])
    for name in plain:
        np.testing.assert_allclose(mixture[name], plain[name], atol=1e-4, rtol=0)

    for index, keyword, constant in ((0, "mask_target_flag", 0.0), (1, "mask_study_code", 0.5)):
        fitted = reg.fit(*fit_args, **{keyword: True})
        configured = FormulationPFNRegressor(reg.model, max_features=3, query_chunk_size=2,
                                             **{keyword: True}).fit(*fit_args)
        for masked in (fitted, configured):
            np.testing.assert_array_equal(masked._ctx_meta_[:, index], constant)
            np.testing.assert_array_equal(masked._ctx_meta_[:, 1 - index], ctx_meta[:, 1 - index])
            assert masked._qry_meta_[index] == constant
            assert masked._qry_meta_[1 - index] == qry_meta[1 - index]
            np.testing.assert_array_equal(masked.predict(X[qry], target_study_id="NA"), masked.predict(X[qry]))
        np.testing.assert_array_equal(fitted.predict(X[qry]), configured.predict(X[qry]))
    reg.fit(*fit_args)
    np.testing.assert_array_equal(reg.predict(X[qry]), plain["mean"])


def test_shifted_mixture_against_analytic_uniform_mixture():
    criterion = ensemble.FullSupportBarDistribution(num_bins=10)
    logits = np.full((1, criterion.num_bins), -100, dtype=np.float32)
    logits[0, 4] = 0
    lo = criterion.borders[4].item()
    width = criterion.bucket_widths[4].item()
    y = np.array([lo + 0.75 * width])
    stats = ensemble.mixture_predictions([criterion] * 2, [logits] * 2, [0, width / 2], [1, 1], y)
    # In width-normalized coordinates the components are U(0, 1) and U(1/2, 3/2).
    expected = {"mean": y[0], "q05": lo + 0.1 * width, "q50": y[0], "q95": lo + 1.4 * width,
                "nll": np.log(width), "crps": 3 * width / 32}
    for name, value in expected.items():
        np.testing.assert_allclose(stats[name], [value], atol=1e-7, rtol=0)


def test_saved_logits_ensemble_and_validation(packed, checkpoint, frozen, tmp_path):
    manifest, _, _ = frozen
    benchmark = ["--benchmark-dir", str(packed[0]), "--splits-in", str(manifest)]
    eval_dirs = [tmp_path / f"run-{i}" for i in range(2)]
    for i, output in enumerate(eval_dirs):
        common.main([*benchmark, "--out-dir", str(output), "--checkpoint", str(checkpoint),
                     "--save-logits", "--run-name", f"run-{i}", "--fail-on-error"])
    with np.load(eval_dirs[0] / "logits.npz", allow_pickle=False) as archive:
        assert archive["logits_0"].dtype == np.float16
        meta = json.loads(archive["metadata_json"].item())
        assert meta["split_manifest_sha256"] == common.sha256_file(manifest)
    output = tmp_path / "ensemble"
    args = [*benchmark, "--eval-dirs", *map(str, eval_dirs), "--out-dir", str(output)]
    ensemble.main(args)
    for filename in ("predictions.csv.gz", "per_split_metrics.csv", "summary_by_task_k.csv"):
        single, mixed = (pd.read_csv(path / filename) for path in (eval_dirs[0], output))
        assert list(single) == list(mixed)
        assert len(single) == len(mixed) > 0
    single, mixed = (pd.read_csv(path / "predictions.csv.gz") for path in (eval_dirs[0], output))
    for name in ("y_pred", "q05", "q50", "q95", "nll", "crps"):
        np.testing.assert_allclose(single[name], mixed[name], atol=1e-3, rtol=0)
    provenance_path = eval_dirs[1] / "eval_provenance.json"
    provenance = json.loads(provenance_path.read_bytes())
    assert provenance["ok"] == provenance["expected_folds"] == 4
    assert provenance["finite_metric_counts"]["nll"] == 4
    predictions_path = eval_dirs[1] / "predictions.csv.gz"
    original = pd.read_csv(predictions_path, keep_default_na=False, dtype={"query_row_id": str, "target_study": str})
    common.write_csv(original.iloc[::-1], predictions_path, compression="gzip")
    provenance["artifacts"]["predictions.csv.gz"] = common.sha256_file(predictions_path)
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    with pytest.raises(ValueError, match="prediction fold order differs"):
        ensemble.main(args)
    provenance["split_manifest_sha256"] = "wrong"
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        ensemble.main(args)


def test_all_error_evaluation_still_writes_results(packed, frozen, tmp_path):
    manifest, _, _ = frozen
    output = tmp_path / "failed"
    with pytest.raises(SystemExit) as exc:
        common.main(["--benchmark-dir", str(packed[0]), "--splits-in", str(manifest),
                     "--checkpoint", str(tmp_path / "missing.pt"), "--out-dir", str(output), "--no-save-predictions"])
    assert exc.value.code == 1
    assert pd.read_csv(output / "per_split_metrics.csv")["status"].eq("error").all()
    assert json.loads((output / "eval_provenance.json").read_bytes())["error"] == 4
    assert not (output / "predictions.csv.gz").exists()


def test_active_learning_replays_same_episodes_for_all_learners(packed, checkpoint, tmp_path):
    benchmark, task = packed
    manifest = tmp_path / "al.json"
    for learner in ("pfn", "gp", "extratrees"):
        output = tmp_path / learner
        args = ["--benchmark-dir", str(benchmark), "--out-dir", str(output), "--learner", learner]
        if learner == "pfn":
            args.extend(["--checkpoint", str(checkpoint), "--splits-out", str(manifest), "--seeds", "5",
                         "--k-max", "2", "--max-studies", "1", "--max-source-rows", "20"])
        else:
            args.extend(["--splits-in", str(manifest)])
        active.main(args)
        assert manifest.read_bytes() == (output / "active_learning_manifest.json").read_bytes()
        episode, = json.loads(manifest.read_bytes())["episodes"]
        assert len(episode["test_indices"]) == 21 // 2
        assert set(episode["test_indices"]).isdisjoint(episode["initial_pool_indices"])
        steps = pd.read_csv(output / "active_learning_per_step.csv", dtype={"acquired_row_id": str})
        assert steps["learner"].eq(learner).all() and len(steps) == 4
        assert steps["test_ids_sha256"].eq(episode["test_ids_sha256"]).all()
        random = steps.loc[steps["acquisition"].eq("random"), "acquired_row_id"].tolist()
        assert random == task.row_ids[[episode["initial_index"], episode["random_order_indices"][0]]].tolist()
        assert steps["coverage_90"].notna().all()
        assert steps["nll"].notna().all() == (learner != "extratrees")
        assert pd.read_csv(output / "active_learning_auc_summary.csv")["learner"].eq(learner).all()
        assert json.loads((output / "al_provenance.json").read_bytes())["split_manifest_sha256"] == common.sha256_file(manifest)
    legacy = steps.drop(columns=["learner", "run_name"])
    assert active.summarize_auc(legacy)["learner"].eq("pfn").all()
