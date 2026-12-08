"""CPU integration gate for the ReleasePFN command-line pipeline."""

import csv
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "data" / "benchmarks"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def test_cpu_pipeline(tmp_path):
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
        "TMPDIR": str(tmp_path),
    }

    def run(script, *args):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    config = ROOT / "configs" / "smoke.json"
    shards, checkpoints = tmp_path / "shards", tmp_path / "checkpoints"
    run("01_generate_prior_shards.py", "--config", config, "--num-episodes", 4,
        "--seed", 99991, "--arms", "full", "--out-dir", shards)
    val = shards / "val_full.npz"
    with np.load(val, allow_pickle=False) as batch:
        assert batch["x_ctx"].shape == (4, 160, 28)
        assert batch["ctx_valid"].dtype == np.bool_
        assert batch["qry_valid"].any(axis=1).all()

    train_args = (
        "--config", config, "--arm", "full", "--batch-size", 2, "--device", "cpu",
        "--bf16", "--val-shard", val, "--out-dir", checkpoints,
    )
    run("02_train_release_pfn.py", *train_args, "--max-steps", 2)
    latest = checkpoints / "checkpoint_latest.pt"
    final = checkpoints / "checkpoint_final.pt"
    best = checkpoints / "checkpoint_best.pt"
    log = checkpoints / "train_metrics.jsonl"
    assert all(path.is_file() for path in (latest, final, best, log))
    assert torch.load(final, map_location="cpu", weights_only=True)["step"] == 2
    run("02_train_release_pfn.py", *train_args, "--resume", "--max-steps", 3)
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in records] == [1, 2, 3]
    assert all(math.isfinite(r[key]) for r in records for key in ("train_nll", "val_nll"))
    state = torch.load(final, map_location="cpu", weights_only=True)
    assert state["step"] == 3
    assert state["training_config"]["warmup_steps"] == 1
    assert state["training_config"]["eval_every"] == 2
    assert state["scheduler_state_dict"]["last_epoch"] == 3
    best_state = torch.load(best, map_location="cpu", weights_only=True)
    assert best_state["best_val_nll"] == min(r["val_nll"] for r in records)

    model_dir, baseline_dir = tmp_path / "pfn_predictions", tmp_path / "baseline_predictions"
    regime = "lai_bannigan_lodgo"
    split_path = BENCHMARKS / "eval_splits.json"
    benchmark_args = ("--splits", split_path, "--benchmarks-dir", BENCHMARKS)
    requested_splits = (*benchmark_args, "--regimes", regime, "--max-splits-per-regime", 6)
    run("03_eval_release_pfn.py", *requested_splits, "--checkpoint", final, "--tag", "pfn_full",
        "--device", "cpu", "--n-mc-samples", 8, "--out-dir", model_dir)
    columns, model_rows = read_csv(model_dir / "pfn_full_predictions.csv")
    assert len(model_rows) == 12
    assert {(int(r["split_idx"]), r["curve_variant"]) for r in model_rows} == {
        (idx, variant) for idx in range(6) for variant in ("raw", "pava_mono")
    }
    assert all(math.isfinite(float(r[key])) for r in model_rows
               for key in ("mae", "mae_clipped", "crps", "nll", "b_f2_pred"))
    assert all(float(r["mono_viol_rate"]) == 0 for r in model_rows if r["curve_variant"] == "pava_mono")
    pointwise_path = model_dir / "pfn_full_pointwise.csv.gz"
    assert pointwise_path.is_file()
    with gzip.open(pointwise_path, "rt", newline="", encoding="utf-8") as handle:
        pointwise_rows = list(csv.DictReader(handle))
    assert pointwise_rows and all(
        math.isfinite(float(r[key]))
        for r in pointwise_rows
        for key in ("time_days", "y_true", "pred_raw", "pred_pava_mono", "q05", "q50", "q95", "crps", "nll")
    )

    models = ("mean_curve", "mechanistic_fit", "ridge", "residual_ridge", "lightgbm")
    run("04_eval_baselines.py", *requested_splits, "--models", *models, "--out-dir", baseline_dir)
    run("04_eval_baselines.py", *requested_splits, "--models", "mean_curve", "--all-source",
        "--out-dir", baseline_dir)
    for model in (*models, "mean_curve_all_source"):
        baseline_columns, rows = read_csv(baseline_dir / f"{model}_predictions.csv")
        assert columns == baseline_columns
        keys = ("regime", "split_idx", "target_curve_id", "target_group_id", "k_early", "curve_variant")
        assert [tuple(r[key] for key in keys) for r in rows] == [
            tuple(r[key] for key in keys) for r in model_rows
        ]
        assert all(math.isfinite(float(r["mae"])) for r in rows)
        assert all(math.isnan(float(r["nll"])) for r in rows)
    _, matched = read_csv(baseline_dir / "mean_curve_predictions.csv")
    _, all_source = read_csv(baseline_dir / "mean_curve_all_source_predictions.csv")
    assert any(a["mae"] != b["mae"] for a, b in zip(matched, all_source))

    stats_dir = tmp_path / "stats"
    run("05_aggregate_and_stats.py", *benchmark_args, "--pred-dirs", model_dir, baseline_dir,
        "--out-dir", stats_dir, "--n-boot", 25)
    _, summary = read_csv(stats_dir / "summary_by_regime.csv")
    assert summary and all(0 <= int(r["n_eligible_groups"]) <= int(r["n_groups"]) for r in summary)
    _, paired = read_csv(stats_dir / "paired_stats_vs_baselines.csv")
    assert {r["baseline_tag"] for r in paired} == {*models, "mean_curve_all_source"}
    assert all(math.isfinite(float(r["wilcoxon_pvalue"])) for r in paired if r["metric"] == "mae")
    factorial_columns, factorial = read_csv(stats_dir / "factorial_ablation_2x2.csv")
    assert not factorial and {"generic", "kinetics_only", "assay_shift_only", "full"} <= set(factorial_columns)
    conformal = json.loads((stats_dir / "conformal_f2_audit.json").read_text(encoding="utf-8"))
    assert conformal and all(
        not r["valid"] and r["n_calibration_groups"] < 9
        and not set(r["calibration_groups"]).intersection(r["test_groups"])
        for r in conformal
    )
    leakage = json.loads((stats_dir / "leakage_audit.json").read_text(encoding="utf-8"))
    assert leakage[regime]["n_splits"] == 899
    assert all(r["valid"] and r["curve_id_overlap_count"] == 0 for r in leakage.values())

    budget_path = tmp_path / "budget.json"
    stdout = run("06_a100_pilot_and_budget.py", "--config", config, "--device", "cpu", "--bf16",
                 "--pilot-steps", 2, "--warmup-steps", 1, "--out-json", budget_path)
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    assert budget == json.loads(stdout)
    assert budget["device"] == "cpu" and budget["peak_memory_bytes"] is None and not budget["bf16"]
    assert len(budget["seconds_per_step"]) == 2
    assert budget["recommended_max_steps"] == math.floor(
        (budget["available_seconds"] - budget["estimated_overhead_sec"])
        / (4 * budget["conservative_sec_per_step"])
    )
    assert budget["recommended_max_steps"] > 0


def test_alignment_and_matched_group_statistics(monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    import pandas as pd

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    evaluator = import_module("03_eval_release_pfn")
    stats = import_module("05_aggregate_and_stats")
    dataset = SimpleNamespace(
        X_form=np.array([[1, 2], [3, 4]], dtype=np.float32),
        time_days=np.array([0, 8], dtype=np.float32),
    )
    features = evaluator.model_features(dataset, np.array([0, 1]), 24)
    assert features.shape == (2, 25)
    np.testing.assert_array_equal(features[:, :2], dataset.X_form)
    assert np.isnan(features[:, 2:24]).all()
    np.testing.assert_array_equal(features[:, 24], np.log1p(dataset.time_days))

    args = SimpleNamespace(n_boot=20, seed=42)
    stratum = {"regime": "locked", "k_early": 0, "curve_variant": "raw"}
    index = pd.MultiIndex.from_tuples(
        [(f"group_{i:02}", f"curve_{i:02}") for i in range(20)], names=stats.CURVE_KEY,
    )
    by_model = {}
    for arm, value in zip(stats.ARMS, [1.0, 3.0, 4.0, 10.0]):
        by_model["checkpoint-for-" + arm] = pd.DataFrame(
            {metric: value for metric in stats.METRICS}, index=index,
        ).assign(
            training_arm=arm, checkpoint_step=10, training_seed=42, is_final_checkpoint=True,
            training_config_name="test", training_signature="same-plan", b_f2_pred=80.0, f2_all=75.0,
        )
    rows = list(stats.factorial_stats(stratum, by_model, args))
    mae = {row["contrast"]: row["estimate"] for row in rows if row["metric"] == "mae"}
    assert mae == {"kinetics_main": 4.0, "assay_shift_main": 5.0, "interaction": 4.0}
    assert all(row["n_eligible_groups"] == 20 for row in rows)
    full = by_model["checkpoint-for-full"]
    full["checkpoint_step"] = 9
    assert not list(stats.factorial_stats(stratum, by_model, args))

    groups = index.get_level_values(0)
    audit, = stats.conformal_audit(stratum, {"checkpoint-for-full": full}, frozenset(groups[:9]))
    assert audit["valid"] and audit["n_calibration_groups"] == 9 and audit["n_test_groups"] == 11
    assert audit["q_hat"] == 5.0 and audit["group_coverage"] == 1.0
    assert all(row["lower_bound"] == 75.0 for row in audit["test_curves"])
    assert all(math.isfinite(row["wilcoxon_pvalue"]) for row in rows if row["metric"] == "mae")


def test_prefetch_byte_identical_and_grad_accum_exact(monkeypatch):
    from importlib import import_module

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    trainer = import_module("02_train_release_pfn")
    cfg = json.loads((ROOT / "configs" / "smoke.json").read_text(encoding="utf-8-sig"))
    prior = trainer.ReleasePriorConfig(**cfg["prior"])

    with trainer.BatchPrefetcher(prior, "full", 1234, batch_size=2, start_episode=4, num_batches=3, workers=0) as s:
        serial = [s.next_batch() for _ in range(3)]
    with trainer.BatchPrefetcher(prior, "full", 1234, batch_size=2, start_episode=4, num_batches=3, workers=2) as p:
        prefetched = [p.next_batch() for _ in range(3)]
    for b_ser, b_pre in zip(serial, prefetched):
        for key in b_ser:
            assert b_ser[key].tobytes() == b_pre[key].tobytes()

    # Exact query-weighted accumulation: 2 microbatches of 2 equals 1 batch of 4.
    device = torch.device("cpu")
    torch.manual_seed(7)
    m_single = trainer.model_from_config(cfg["model"]).to(device)
    m_accum = trainer.model_from_config(cfg["model"]).to(device)
    m_accum.load_state_dict(m_single.state_dict())
    combined = {key: np.concatenate([serial[0][key], serial[1][key]], axis=0) for key in serial[0]}
    opt_s = torch.optim.SGD(m_single.parameters(), lr=0.01)
    opt_a = torch.optim.SGD(m_accum.parameters(), lr=0.01)
    loss_s = trainer.train_step_from_batches(m_single, opt_s, [combined], device, False)
    loss_a = trainer.train_step_from_batches(m_accum, opt_a, [serial[0], serial[1]], device, False)
    torch.testing.assert_close(loss_a, loss_s, atol=1e-5, rtol=1e-5)


def test_bagged_sensitivity_bag0_matches_frozen_split(monkeypatch):
    from importlib import import_module
    from release_pfn import load_release_dataset

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    bagged = import_module("07_eval_pfn_bagged_sensitivity")
    ds = load_release_dataset(BENCHMARKS / "lai_bannigan.npz")
    manifest = json.loads((BENCHMARKS / "eval_splits.json").read_text(encoding="utf-8-sig"))
    split = manifest["lai_bannigan_lofo"][0]
    bags = bagged.complementary_source_bags(
        ds, split["target_curve_id"], split["target_group_id"], "lofo", max_src_rows=251, max_bags=4,
    )
    assert len(bags) == 4
    assert ds.row_id[bags[0]].tolist() == split["src_row_ids"]
    # Bags must be pairwise disjoint and exclude target curve.
    seen = set()
    for bag in bags:
        assert len(bag) <= 251
        assert np.all(ds.curve_id[bag] != split["target_curve_id"])
        assert not (seen & set(bag.tolist()))
        seen.update(bag.tolist())
