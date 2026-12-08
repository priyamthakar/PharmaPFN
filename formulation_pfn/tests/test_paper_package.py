"""Contract tests for the supporting paper package."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
package = importlib.import_module("09_build_complete_paper_package")
TASK_A = "liposomedb_size_nm"
TASK_B = "liposomedb_pdi"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture
def archive(tmp_path):
    benchmark, results = tmp_path / "benchmarks", tmp_path / "results"
    folds = [
        dict(task_name=task, target_study=f"{study}::{task}", seed=seed, k=k,
             fold=f"{task}/{study}/{seed}/{k}", eval_regime="study_disjoint",
             src_indices=[0], support_indices=[1], query_indices=[3, 4] if seed == 42 else [4, 5])
        for task, study in [(TASK_A, "10.123/shared"), (TASK_A, "10.123/other"), (TASK_B, "10.123/shared")]
        for seed in [42, 43] for k in (1, 3, 10)
    ]
    episodes = [
        dict(task_name=fold["task_name"], target_study=fold["target_study"], seed=fold["seed"],
             test_indices=[4, 5], test_ids_sha256=f"test:{fold['fold']}",
             initial_pool_ids=["one", "two", "three"], initial_row_id="one", random_order_ids=["two", "three"])
        for fold in folds if fold["k"] == 1
    ]
    al_manifest = {"episodes": episodes, "k_max": 2}
    write_json(benchmark / "eval_splits.json", {"max_source_rows": 256, "splits": folds})
    write_json(benchmark / "al_splits.json", al_manifest)
    return benchmark, results, folds, al_manifest


def write_eval(results, folds, directory, scale, *, run_name=None, provenance=None):
    run_name = run_name or directory
    path = results / directory / "per_split_metrics.csv"
    rows = [dict(
        **{key: fold[key] for key in package.PAIR_KEYS}, status="ok", model=run_name, run_name=run_name,
        mae=scale(fold), spearman_rho=0.5, coverage_90=0.9, crps=0.2, nll=1.2,
    ) for fold in folds]
    write_csv(path, rows)
    if provenance is not None:
        write_json(path.with_name("eval_provenance.json"), dict(
            run_name=run_name, split_manifest_sha256=package.sha256(provenance),
            expected_folds=len(rows), ok=len(rows), error=0, skipped=0,
        ))
    return path


def test_cohort_counts_unique_target_queries(archive):
    _, _, folds, al = archive
    inventory = [dict(task_name=task, n_rows=6, n_features=4, n_studies=3, feature_missing_frac=0.25)
                 for task in (TASK_A, TASK_B)]
    table = package.build_cohort(inventory, folds, al["episodes"]).set_index("task_name")
    assert tuple(table.reset_index().columns) == package.COHORT_COLS
    assert table.loc[TASK_A, ["eligible_kshot_studies", "kshot_folds", "unique_query_rows_k10"]].tolist() == [2, 12, 3]
    assert table.loc[TASK_B, ["eligible_al_studies", "al_paired_episodes"]].tolist() == [1, 2]


def test_run_manifest_handles_each_producer(tmp_path):
    for directory, filename, data in [
        ("train", "train_provenance.json", dict(ablation="full", seed=42, total_steps=30, elapsed_seconds=12)),
        ("eval", "eval_provenance.json", dict(
            run_name="full", folds=[{"seed": 43}, {"seed": 42}], expected_folds=3, ok=2, skipped=1,
            error=0, checkpoint_sha256="checkpoint", split_manifest_sha256="eval-digest", device="cuda",
        )),
        ("base", "baselines_provenance.json", dict(
            completion=[dict(model="DummyMedian", ok=3), dict(model="GP", ok=2, error=1)],
            expected_fold_count=3, manifest_sha256="eval-digest",
        )),
        ("al", "al_provenance.json", dict(run_name="full", seeds=[42, 43], n_episodes=2, n_steps=40)),
    ]:
        write_json(tmp_path / directory / filename, data)
    table = package.build_run_manifest(tmp_path)
    assert tuple(table.columns) == package.MANIFEST_COLS
    assert len(table) == 5
    stages = table.query("stage_type != 'baselines'").set_index("stage_type")
    assert stages.loc["pretrain", "total_steps"] == 30
    assert stages.loc["eval", "seed"] == "42,43"
    assert stages.loc["eval", "checkpoint_sha256"] == "checkpoint"
    assert stages.loc["active_learning", "ok_folds"] == 2
    assert table.query("run_name == 'GP'")["error_folds"].iloc[0] == 1


def test_secondary_comparisons_and_optional_runs(archive):
    benchmark, results, folds, al = archive
    frozen = benchmark / "eval_splits.json"
    (results / "eval_secondary_mask_target_flag").mkdir(parents=True)
    write_eval(results, folds, "eval_baselines", lambda _: 2, run_name="DummyMedian")
    write_eval(results, folds, package.FULL, lambda _: 4, provenance=frozen)
    current = package.build_secondary(results, benchmark, folds, al)
    assert set(current["analysis"]) == {package.SCALING}
    write_eval(results, folds, "eval_secondary_ckpt_step22500", lambda _: 3.6)
    write_eval(results, folds, "eval_secondary_mask_study_code",
               lambda fold: 6 if fold["task_name"] == TASK_A else 10)
    write_eval(results, folds, "eval_secondary_full_seed43_step22500", lambda _: 3.4)
    write_eval(results, folds, "eval_secondary_2seed_ensemble_step22500", lambda _: 3.0)
    write_eval(results, folds, "eval_secondary_2seed_ensemble_final", lambda _: 3.5)
    capped = benchmark / "eval_splits_cap1500.json"
    write_json(capped, {"max_source_rows": 1500, "splits": [dict(fold, src_indices=[0, 2]) for fold in folds]})
    write_eval(results, folds, "eval_secondary_cap1500_full", lambda _: 3.75, provenance=capped)
    table = package.build_secondary(results, benchmark, folds, al)
    pooled = table.query("scope == 'overall' and metric == 'rel_mae_vs_dummy' and k == 10").set_index("series")
    masking = pooled.loc["full_study_code"]
    assert masking["diff_mean"] == pytest.approx(2)  # Equal task weights despite unequal study counts.
    assert masking[["n_tasks", "n_studies", "n_matched_folds"]].tolist() == [2, 2, 6]
    assert 0 <= masking["p_value"] <= masking["p_adj_bh"] <= 1
    assert masking["diff_ci_low"] <= masking["diff_mean"] <= masking["diff_ci_high"]
    assert pooled.loc["step_22500", "estimate"] == pytest.approx(1.8)
    assert pooled.loc["matched_ensemble_minus_seed42", "diff_mean"] == pytest.approx(-0.3)
    assert pooled.loc["final_ensemble_minus_seed42", "diff_mean"] == pytest.approx(-0.25)
    assert pooled.loc["full", "diff_mean"] == pytest.approx(-0.125)
    assert set(table.query("analysis == 'checkpoint_scaling'")["metric"]) == set(package.SECONDARY_METRICS)
    assert set(table.query("analysis == 'metadata_masking' and scope == 'task'")["metric"]) >= {"mae"}
    assert set(table.query("analysis == 'metadata_masking' and scope == 'overall'")["metric"]) == {
        package.RELATIVE_MAE,
    }


def test_frozen_fold_mismatch_fails(archive):
    benchmark, results, folds, al = archive
    changed = [dict(fold) for fold in folds]
    changed[-1]["fold"] = "wrong fold"
    write_eval(results, changed, "eval_secondary_mask_target_flag", lambda _: 4)
    with pytest.raises(ValueError, match="fold keys disagree"):
        package.build_secondary(results, benchmark, folds, al)


def test_cap_context_requires_identical_target_rows(archive):
    benchmark, results, folds, al = archive
    changed = [dict(fold) for fold in folds]
    changed[-1]["query_indices"] = [25]
    write_json(benchmark / "eval_splits_cap1500.json", {"max_source_rows": 1500, "splits": changed})
    write_eval(results, folds, "eval_secondary_cap1500_full", lambda _: 4)
    with pytest.raises(ValueError, match="target support/query rows differ"):
        package.build_secondary(results, benchmark, folds, al)


def test_al_checks_exact_episode_identity_and_pairs_policies(archive):
    benchmark, results, _, manifest = archive
    paths = {}
    for arm, initial, next_mae in [("full", 3, {"random": 2, "uncertainty": 1}),
                                   ("batch_only", 5, {"random": 4, "uncertainty": 2})]:
        rows = [dict(
            **{key: episode[key] for key in package.EPISODE_KEYS}, acquisition=policy, k=k,
            n_pool_remaining=3 - k, n_test=2, test_ids_sha256=episode["test_ids_sha256"],
            acquired_row_id="one" if k == 1 else ("two" if policy == "random" else "three"),
            mae=initial if k == 1 else next_mae[policy], learner="pfn", run_name=arm,
        ) for episode in manifest["episodes"] for policy in package.POLICIES for k in (1, 2)]
        paths[arm] = results / f"active_learning_{arm}" / "active_learning_per_step.csv"
        write_csv(paths[arm], rows)

    table = pd.DataFrame(
        package.exploratory_al_rows(results, manifest, benchmark / "al_splits.json")
    )
    assert table.groupby("series")["diff_mean"].first().to_dict() == pytest.approx({
        "uncertainty_minus_random": -1, "uncertainty_batch_only_minus_full": 1.5,
        "random_batch_only_minus_full": 2,
    })
    assert (table.groupby("series")["n_paired_episodes"].sum() == len(manifest["episodes"])).all()
    frame = pd.read_csv(paths["batch_only"])
    frame.loc[0, "test_ids_sha256"] = "tampered"
    write_csv(paths["batch_only"], frame)
    with pytest.raises(ValueError, match="invalid fixed test set"):
        package.exploratory_al_rows(results, manifest, benchmark / "al_splits.json")


@pytest.mark.parametrize(("body", "error"), [
    ("task_name,k\na,3,extra\n", "wrong column count"),
    ('task_name,k\n"bad,3\n', "unexpected end of data"),
    ("task_name,k\na,garbage\n", "invalid number"),
    ("task_name,k,k\na,3,4\n", "duplicate header"),
    ("task_name\na\n", "missing columns"),
])
def test_present_malformed_csv_fails_loudly(tmp_path, body, error):
    path = tmp_path / "metrics.csv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        package.read_csv(path, ("task_name", "k"), numeric=("k",))


def test_dummy_denominator_uses_only_positive_successful_fold_values():
    index = pd.Index(["valid", "zero", "failed"])
    data = pd.DataFrame(3.0, index=index, columns=package.EVAL_METRICS).assign(status="ok")
    dummy = pd.DataFrame({"mae": [2.0, 0.0, 2.0], "status": ["ok", "ok", "error"]}, index=index)
    relative = package.attach_dummy(data, dummy)[package.RELATIVE_MAE]
    assert relative["valid"] == 1.5
    assert relative.iloc[1:].isna().all()


def test_secondary_narrative_uses_estimates_and_adjusted_p_values_from_table():
    rows = [
        dict(analysis=package.SCALING, series="step_7500", checkpoint_step=7500,
             metric=package.RELATIVE_MAE, scope="overall", k=3, estimate=1.321),
        dict(analysis=package.SCALING, series="step_30000", checkpoint_step=30000,
             metric=package.RELATIVE_MAE, scope="overall", k=3, estimate=0.912),
        dict(analysis=package.METADATA, series="full_study_code", metric=package.RELATIVE_MAE,
             scope="overall", k=3, diff_mean=0.123, diff_ci_low=0.009, diff_ci_high=0.201, p_adj_bh=0.042),
    ]
    table = pd.DataFrame(rows, columns=package.SECONDARY_COLS)
    summary = " ".join(package.secondary_summary(table))
    assert "7,500 steps (1.321)" in summary and "30,000 steps (0.912)" in summary
    assert "0.123 [0.009, 0.201] (BH-adjusted p=0.042)" in summary


def test_figure_exports_with_all_secondary_panels(archive, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    benchmark, results, folds, al = archive
    write_eval(results, folds, "eval_baselines", lambda _: 2, run_name="DummyMedian")
    for run in (package.FULL, "eval_secondary_mask_study_code", "eval_secondary_full_seed43_best",
                "eval_secondary_2seed_ensemble_final", "eval_secondary_ckpt_step7500"):
        write_eval(results, folds, run, lambda _: 1)
    for label, name in package.TRAINING.items():
        path = results / name / "train_log.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        values = {metric: 0.9 for metric in package.VALIDATION_METRICS}
        path.write_text(json.dumps(dict(step=1500, **values)) + "\n", encoding="utf-8")
    table = package.build_secondary(results, benchmark, folds, al)
    curves = package.load_training_curves(results)
    assert set(curves) == set(package.TRAINING)
    package.plot_training(curves, tmp_path, plt)
    package.plot_secondary(table, tmp_path, plt)
    for prefix in ("fig_s1_synthetic_validation_curves", "fig_s5_secondary_diagnostics"):
        assert (tmp_path / f"{prefix}.pdf").read_bytes().startswith(b"%PDF")
        assert (tmp_path / f"{prefix}.png").read_bytes().startswith(b"\x89PNG")
        svg = (tmp_path / f"{prefix}.svg").read_text(encoding="utf-8")
        assert "<svg" in svg
        if prefix.startswith("fig_s5"):
            assert all(title in svg for title in ("Checkpoint scaling", "Metadata masking", "Seed stability"))


def test_3seed_matched_30k_and_multi_model_cap1500_baselines(archive):
    benchmark, results, folds, al = archive
    frozen = benchmark / "eval_splits.json"
    capped = benchmark / "eval_splits_cap1500.json"
    write_json(capped, {"max_source_rows": 1500, "splits": [dict(fold, src_indices=[0, 2]) for fold in folds]})

    # Multi-model eval_baselines (DummyMedian + ResidualCatBoost + TabICLv2)
    base_rows = []
    for model_name, mae_val in (("DummyMedian", 2.0), ("ResidualCatBoost", 1.8), ("TabICLv2", 2.2)):
        for fold in folds:
            base_rows.append(dict(
                **{key: fold[key] for key in package.PAIR_KEYS}, status="ok",
                model=model_name, run_name=model_name,
                mae=mae_val, spearman_rho=0.5, coverage_90=0.9, crps=0.2, nll=1.2,
            ))
    write_csv(results / "eval_baselines" / "per_split_metrics.csv", base_rows)

    # Multi-model cap1500 baselines
    cap_base_rows = []
    for model_name, mae_val in (("ResidualCatBoost", 1.6), ("TabICLv2", 2.0)):
        for fold in folds:
            cap_base_rows.append(dict(
                **{key: fold[key] for key in package.PAIR_KEYS}, status="ok",
                model=model_name, run_name=model_name,
                mae=mae_val, spearman_rho=0.5, coverage_90=0.9, crps=0.2, nll=1.2,
            ))
    cap_base_path = results / "eval_secondary_cap1500_baselines" / "per_split_metrics.csv"
    write_csv(cap_base_path, cap_base_rows)
    write_json(cap_base_path.with_name("baselines_provenance.json"), dict(
        manifest_sha256=package.sha256(capped),
        outputs_sha256={"per_split_metrics.csv": package.sha256(cap_base_path)},
    ))

    # 3-seed matched 30k runs + 3-seed ensemble
    write_eval(results, folds, package.FULL, lambda _: 4.0, provenance=frozen)
    write_eval(results, folds, "eval_secondary_full_seed43", lambda _: 3.8, provenance=frozen)
    write_eval(results, folds, "eval_secondary_full_seed44", lambda _: 3.9, provenance=frozen)
    write_eval(results, folds, "eval_secondary_full_3seed_ensemble", lambda _: 3.4, provenance=frozen)

    table = package.build_secondary(results, benchmark, folds, al)
    pooled = table.query("scope == 'overall' and metric == 'rel_mae_vs_dummy' and k == 10").set_index("series")
    assert pooled.loc["matched_30k_seed42", "estimate"] == pytest.approx(2.0)
    assert pooled.loc["matched_30k_seed43", "estimate"] == pytest.approx(1.9)
    assert pooled.loc["matched_30k_seed44", "estimate"] == pytest.approx(1.95)
    assert pooled.loc["matched_30k_ensemble", "estimate"] == pytest.approx(1.7)
    assert pooled.loc["matched_30k_ensemble_minus_seed42", "diff_mean"] == pytest.approx(-0.3)
    assert pooled.loc["ResidualCatBoost", "diff_mean"] == pytest.approx(-0.1)
    assert pooled.loc["TabICLv2", "diff_mean"] == pytest.approx(-0.1)
    summary = " ".join(package.secondary_summary(table))
    assert "matched 30k checkpoint comparison" in summary
    assert "seed44 1.950" in summary



