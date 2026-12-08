"""Build the supporting tables, figures, and results narrative from frozen outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from formulation_pfn.datasets import canonicalize_doi
from formulation_pfn.metrics import compute_al_auc, study_clustered_bootstrap_ci

PAIR_KEYS = ["task_name", "target_study", "seed", "k", "eval_regime", "fold"]
EPISODE_KEYS = ["task_name", "target_study", "seed"]
RELATIVE_MAE = "rel_mae_vs_dummy"
EVAL_METRICS = ["mae", "spearman_rho", "coverage_90", "crps", "nll"]
SECONDARY_METRICS = [RELATIVE_MAE, *EVAL_METRICS[1:]]
METADATA = "metadata_masking"
SCALING = "checkpoint_scaling"
SEEDS = "seed_stability_and_ensemble"
AL = "exploratory_al_batch_only"
CAP = "long_context_cap1500"
FULL = "eval_ablation_full"
PLOT_KS = (1, 3, 10)
POLICIES = ("uncertainty", "random")
STATUSES = ("ok", "error", "skipped")

COHORT = "table_s1_cohort_and_benchmarks.csv"
MANIFEST = "table_s2_run_manifest_and_provenance.csv"
SECONDARY = "table_s7_secondary_analyses.csv"
COHORT_COLS = (
    "task_name", "corpus", "endpoint", "unit", "group_definition", "total_rows", "n_features",
    "missing_fraction", "total_studies", "eligible_kshot_studies", "kshot_folds",
    "unique_query_rows_k10", "eligible_al_studies", "al_paired_episodes",
)
MANIFEST_COLS = (
    "stage_type", "directory", "run_name", "seed", "total_steps", "elapsed_seconds", "device",
    "expected_folds", "ok_folds", "error_folds", "skipped_folds", "checkpoint_sha256",
    "split_manifest_sha256",
)
SECONDARY_COLS = (
    "analysis", "scope", "task_name", "eval_regime", "k", "metric", "series", "run_name",
    "reference_run", "checkpoint_step", "n_tasks", "n_studies", "n_matched_folds",
    "n_paired_episodes", "estimate", "ci95_lo", "ci95_hi", "diff_mean", "diff_ci_low",
    "diff_ci_high", "statistic", "p_value", "p_adj_bh", "test_family",
)
TASK_METADATA = {
    "liposomedb_size_nm": ("LiposomeDB v0.2", "Particle size", "nm", "source_doi"),
    "liposomedb_pdi": ("LiposomeDB v0.2", "Polydispersity index", "unitless", "source_doi"),
    "liposomedb_zeta_mv": ("LiposomeDB v0.2", "Zeta potential", "mV", "source_doi"),
    "liposomedb_ee_pct": ("LiposomeDB v0.2", "Encapsulation efficiency", "%", "source_doi"),
    "lnp_atlas_size_nm": ("LNP-Atlas-712", "Particle size", "nm", "paper_doi, fallback to study"),
    "lnp_atlas_pdi": ("LNP-Atlas-712", "Polydispersity index", "unitless", "paper_doi, fallback to study"),
    "lnp_atlas_ee_pct": ("LNP-Atlas-712", "Encapsulation efficiency", "%", "paper_doi, fallback to study"),
    "lnpdb_luminescence_norm": ("LNPDB", "Normalized luminescence", "unitless", "Publication_PMID"),
    "mabvisc_log10_cp_by_source": ("mAbViscFormDB", "Log viscosity", "log10(cP)", "source_family_id"),
}
PAPER_TEXT = {
    "task_name", "run_name", "eval_regime", "analysis", "term", "metric", "test_family",
    "primary", "baseline", "learner", "boundary", "target_study", "summary_scope",
    "stage_type", "directory", "device", "checkpoint_sha256", "split_manifest_sha256", "seed",
    "corpus", "endpoint", "unit", "group_definition", "scope", "series", "reference_run",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path, required=(), numeric=(), *, paper=False):
    """Reject duplicate headers, ragged records, and invalid numeric fields."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            columns = next(reader, [])
            if not columns or any(not col.strip() for col in columns) or len(set(columns)) != len(columns):
                raise ValueError("missing, empty, or duplicate header")
            if missing := set(required) - set(columns):
                raise ValueError(f"missing columns {sorted(missing)}")
            rows = []
            for row in reader:
                if len(row) != len(columns):
                    raise ValueError(f"wrong column count near line {reader.line_num}")
                rows.append(row)
        frame = pd.DataFrame(rows, columns=columns)
        if paper:
            numeric = set(columns) - PAPER_TEXT
        for column in sorted(set(numeric).intersection(columns)):
            values = frame[column].str.strip()
            numbers = pd.to_numeric(values, errors="coerce").astype(float)
            invalid = values.ne("") & ~np.isfinite(numbers)
            if invalid.any():
                raise ValueError(f"invalid number in {column!r} at record {invalid.to_numpy().nonzero()[0][0] + 1}")
            frame[column] = numbers
        return frame
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def indexed(frame, keys, source):
    if frame[keys].isna().any().any() or frame[keys].eq("").any().any():
        raise ValueError(f"{source}: blank identifying field")
    if frame.duplicated(keys).any():
        raise ValueError(f"{source}: duplicate keys {keys}")
    return frame.set_index(keys).sort_index()


def require_integers(frame, columns, source):
    for column in columns:
        numbers = frame[column]
        if not (numbers.notna() & numbers.ge(0) & numbers.mod(1).eq(0)).all():
            raise ValueError(f"{source}: {column} must contain nonnegative integers")
        frame[column] = numbers.astype(int)


def build_cohort(inventory, folds, episodes):
    rows = []
    for entry in inventory:
        task = entry["task_name"]
        corpus, endpoint, unit, group = TASK_METADATA[task]
        task_folds = [fold for fold in folds if fold["task_name"] == task]
        task_episodes = [episode for episode in episodes if episode["task_name"] == task]
        query_rows = {i for fold in task_folds if fold["k"] == 10 for i in fold["query_indices"]}
        rows.append(dict(
            task_name=task, corpus=corpus, endpoint=endpoint, unit=unit, group_definition=group,
            total_rows=entry["n_rows"], n_features=entry["n_features"],
            missing_fraction=entry["feature_missing_frac"], total_studies=entry["n_studies"],
            eligible_kshot_studies=len({fold["target_study"] for fold in task_folds}),
            kshot_folds=len(task_folds), unique_query_rows_k10=len(query_rows),
            eligible_al_studies=len({episode["target_study"] for episode in task_episodes}),
            al_paired_episodes=len(task_episodes),
        ))
    return pd.DataFrame(rows, columns=COHORT_COLS)


def build_run_manifest(results):
    stages = {
        "train_provenance.json": "pretrain", "eval_provenance.json": "eval",
        "baselines_provenance.json": "baselines", "al_provenance.json": "active_learning",
    }
    rows = []
    for filename, stage in stages.items():
        for path in sorted(results.rglob(filename)):
            provenance = read_json(path)
            # The baseline producer records each model's completion independently.
            completions = provenance["completion"] if stage == "baselines" else [provenance]
            seeds = provenance.get("seeds") or sorted({fold["seed"] for fold in provenance.get("folds", [])})
            for completion in completions:
                run = completion.get("model") or provenance.get("run_name") or provenance.get("ablation")
                expected = provenance.get("expected_folds", provenance.get("expected_fold_count"))
                rows.append(dict(
                    stage_type=stage, directory=path.parent.relative_to(results).as_posix(),
                    run_name=run or path.parent.name,
                    seed=provenance.get("seed", ",".join(map(str, seeds))),
                    total_steps=provenance.get("total_steps"),
                    elapsed_seconds=provenance.get("elapsed_seconds"),
                    device=provenance.get("device"),
                    expected_folds=provenance.get("n_episodes") if stage == "active_learning" else expected,
                    ok_folds=provenance.get("n_episodes") if stage == "active_learning" else completion.get("ok"),
                    error_folds=completion.get("error"), skipped_folds=completion.get("skipped"),
                    checkpoint_sha256=provenance.get("checkpoint_sha256"),
                    split_manifest_sha256=provenance.get("split_manifest_sha256", provenance.get("manifest_sha256")),
                ))
    counts = ("total_steps", "expected_folds", "ok_folds", "error_folds", "skipped_folds")
    return pd.DataFrame(rows, columns=MANIFEST_COLS).astype(dict.fromkeys(counts, "Int64"))


def read_evaluation(path, *, dummy=False, multi_model=False):
    columns = ["run_name", "model", "status", *PAIR_KEYS, *EVAL_METRICS]
    numeric = ["seed", "k", *EVAL_METRICS, "n_src", "n_support", "n_query", "n_query_dedup",
               "fit_seconds", "predict_seconds", "rmse", "r2", "interval_width_90", "winkler_90",
               "mae_dedup", "spearman_dedup", "n_query_dedup_full_ctx", "n_query_raw_hash_unknown",
               "mae_dedup_full_ctx", "spearman_dedup_full_ctx", "fallback_count", "cpu_threads",
               "source_fit_seconds"]
    # Baselines and the evaluator share required columns but have different optional timing fields.
    frame = read_csv(path, columns, numeric=numeric)
    require_integers(frame, ["seed", "k"], path)
    if (
        frame.empty or frame[["run_name", "model"]].eq("").any().any()
        or not frame["status"].isin(STATUSES).all()
        or not frame.loc[frame["status"].eq("ok"), "mae"].ge(0).all()
    ):
        raise ValueError(f"{path}: missing run, invalid status, or invalid successful-fold MAE")
    if multi_model:
        indexed(frame, ["run_name", *PAIR_KEYS], path)
        out = {}
        for model_name, group in frame.groupby("run_name", sort=True):
            if group.duplicated(PAIR_KEYS[:-1]).any() or group["fold"].duplicated().any():
                raise ValueError(f"{path}: conflicting fold identities for {model_name}")
            out[model_name] = indexed(group, PAIR_KEYS, path)
        return out
    if dummy:
        indexed(frame, ["run_name", *PAIR_KEYS], path)
        frame = frame.loc[frame["model"].eq("DummyMedian")]
        if frame.empty:
            raise ValueError(f"{path}: no DummyMedian folds")
    elif frame["run_name"].nunique() != 1:
        raise ValueError(f"{path}: expected a single evaluation run")
    if frame.duplicated(PAIR_KEYS[:-1]).any() or frame["fold"].duplicated().any():
        raise ValueError(f"{path}: conflicting fold identities")
    return indexed(frame, PAIR_KEYS, path)


def check_fold_set(frame, frozen, path):
    if not frame.index.equals(frozen):
        raise ValueError(f"{path}: fold keys disagree with the frozen split manifest")


def attach_dummy(frame, dummy):
    denominator = dummy["mae"].where(dummy["status"].eq("ok") & dummy["mae"].gt(0))
    result = frame[EVAL_METRICS].where(frame["status"].eq("ok"), axis=0).copy()
    result[RELATIVE_MAE] = result["mae"] / denominator.reindex(result.index)
    return result


def publication_id(task, study):
    study = re.sub(r"(?:[|:#/_-]+)" + re.escape(task) + r"$", "", study.strip(), flags=re.I)
    return re.sub(r"^pmid\s*[:=]\s*(?=\d+$)", "", canonicalize_doi(study))


def publication_statistics(frame, paired):
    """Average seeds per publication and endpoint, then weight endpoints equally."""
    frame = frame.assign(publication=[
        publication_id(task, study) for task, study in zip(frame["task_name"], frame["target_study"])
    ])
    keys = ["publication", "task_name"]
    values = frame.groupby([*keys, "seed"])["value"].mean().groupby(level=keys).mean().unstack()
    present = values.notna().to_numpy()
    n_publications, n_tasks = values.shape
    data = values.fillna(0).to_numpy()
    estimate = (data.sum(axis=0) / present.sum(axis=0)).mean()
    rng = np.random.default_rng(42)
    weights = rng.multinomial(n_publications, np.full(n_publications, 1 / n_publications), 1000)
    counts = weights @ present
    complete = counts.all(axis=1)
    draws = (weights[complete] @ data / counts[complete]).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975]) if len(draws) else (np.nan, np.nan)
    test = {}
    if paired:
        # Each publication's contribution to the equal-task mean enters the signed-rank test once.
        contributions = (data / present.sum(axis=0)).sum(axis=1)
        statistic, p_value = signed_rank(contributions)
        test = dict(statistic=statistic, p_value=p_value)
    return estimate, lo, hi, n_publications, n_tasks, test


def signed_rank(differences):
    if not np.any(differences):
        return 0.0, 1.0
    result = wilcoxon(differences, alternative="two-sided")
    return result.statistic, result.pvalue


def summarize_metric(values, metric, identifiers, *, paired=False, overall=True):
    """Summarize aligned fold values or differences at each K."""
    frame = values.rename("value").reset_index()
    group_keys = ["eval_regime", "k", "task_name"]
    groups = [(False, key, group) for key, group in frame.groupby(group_keys)]
    if overall:
        groups += [(True, (*key, "ALL_TASKS"), group)
                   for key, group in frame.groupby(group_keys[:2])]
    rows = []
    for pooled, (regime, k, task), group in groups:
        valid = group.loc[np.isfinite(group["value"])]
        test = {}
        if valid.empty:
            estimate, lo, hi, n_studies, n_tasks = np.nan, np.nan, np.nan, 0, 0
        elif pooled:
            estimate, lo, hi, n_studies, n_tasks, test = publication_statistics(valid, paired)
        else:
            estimate, lo, hi, n_studies = study_clustered_bootstrap_ci(valid, "value")
            n_tasks = 1
            if paired:
                differences = valid.groupby(["target_study", "seed"])["value"].mean().groupby(level=0).mean()
                statistic, p_value = signed_rank(differences.to_numpy())
                test = dict(statistic=statistic, p_value=p_value)
        scope = "overall" if pooled else "task"
        row = dict(
            **identifiers, task_name=task, eval_regime=regime, k=k, metric=metric, scope=scope,
            n_tasks=n_tasks, n_studies=n_studies, **test,
        )
        if identifiers["analysis"] == AL:
            row["n_paired_episodes"] = len(valid)
        else:
            row["n_matched_folds"] = len(valid)
        if paired:
            row.update(diff_mean=estimate, diff_ci_low=lo, diff_ci_high=hi,
                       test_family=f"{identifiers['analysis']}_{scope}")
        else:
            row.update(estimate=estimate, ci95_lo=lo, ci95_hi=hi)
        rows.append(row)
    return rows


def add_evaluation_rows(rows, analysis, series, run, frame, metrics, *, reference=None,
                        reference_frame=None, step=None):
    identifiers = dict(analysis=analysis, series=series, run_name=run,
                       reference_run=reference, checkpoint_step=step)
    for metric in metrics:
        values = frame[metric] if reference_frame is None else frame[metric] - reference_frame[metric]
        pooled = analysis != METADATA or metric == RELATIVE_MAE
        rows.extend(summarize_metric(values, metric, identifiers, paired=reference is not None, overall=pooled))


def read_al(path, episodes, k_max):
    required = [*EPISODE_KEYS, "acquisition", "k", "test_ids_sha256", "acquired_row_id",
                "n_pool_remaining", "n_test", "mae", "learner", "run_name"]
    numeric = ["seed", "k", "n_pool_remaining", "n_test", *EVAL_METRICS,
               "rmse", "interval_width_90", "winkler_90"]
    frame = read_csv(path, required, numeric=numeric)
    require_integers(frame, ["seed", "k", "n_pool_remaining", "n_test"], path)
    indexed(frame, [*EPISODE_KEYS, "acquisition", "k"], path)
    if (
        not frame["mae"].ge(0).all() or frame[["learner", "run_name"]].eq("").any().any()
        or len(frame[["learner", "run_name"]].drop_duplicates()) != 1
    ):
        raise ValueError(f"{path}: expected one learner/run and finite, nonnegative MAEs")
    groups = frame.groupby(EPISODE_KEYS)
    if set(groups.groups) != set(episodes):
        raise ValueError(f"{path}: episode keys disagree with the frozen AL manifest")
    rows = []
    for key, group in groups:
        episode = episodes[key]
        label = f"{path}: episode {key}"
        if (
            not group["test_ids_sha256"].eq(episode["test_ids_sha256"]).all()
            or not group["n_test"].eq(len(episode["test_indices"])).all()
            or set(group["acquisition"]) != set(POLICIES)
        ):
            raise ValueError(f"{label}: invalid fixed test set or acquisition policies")
        aucs, initial = {}, []
        for policy, curve in group.groupby("acquisition"):
            curve = curve.sort_values("k")
            acquired = curve["acquired_row_id"].tolist()
            if (
                curve["k"].tolist() != list(range(1, k_max + 1))
                or len(set(acquired)) != k_max
                or not set(acquired).issubset(episode["initial_pool_ids"])
                or acquired[0] != episode["initial_row_id"]
                or not curve["n_pool_remaining"].eq(len(episode["initial_pool_ids"]) - curve["k"]).all()
                or (policy == "random" and acquired[1:] != episode["random_order_ids"][:k_max - 1])
            ):
                raise ValueError(f"{label}: invalid acquisition trajectory for {policy}")
            initial.append(curve["mae"].iloc[0])
            aucs[policy] = compute_al_auc(curve["k"], curve["mae"])["auc"]
        if abs(initial[0] - initial[1]) > 1e-5:
            raise ValueError(f"{label}: policies disagree on initial MAE")
        rows.append(dict(zip(EPISODE_KEYS, key), **aucs))
    return indexed(pd.DataFrame(rows), EPISODE_KEYS, path)


def exploratory_al_rows(results, manifest, manifest_path):
    batch_path = results / "active_learning_batch_only" / "active_learning_per_step.csv"
    if not batch_path.is_file():
        return []
    episodes = {tuple(episode[key] for key in EPISODE_KEYS): episode for episode in manifest["episodes"]}
    k_max = manifest["k_max"]
    paths = {arm: results / f"active_learning_{arm}" / batch_path.name for arm in ("batch_only", "full")}
    aucs = {}
    for arm, path in paths.items():
        if not path.is_file():
            continue
        aucs[arm] = read_al(path, episodes, k_max)
        provenance = path.with_name("al_provenance.json")
        if provenance.is_file():
            data = read_json(provenance)
            if data["split_manifest_sha256"] != sha256(manifest_path) or data["n_episodes"] != len(episodes):
                raise ValueError(f"{provenance}: AL manifest or episode count mismatch")
    contrasts = [("uncertainty_minus_random", "batch_only:uncertainty", "batch_only:random",
                  aucs["batch_only"]["uncertainty"] - aucs["batch_only"]["random"])]
    if "full" in aucs:
        contrasts.extend((f"{policy}_batch_only_minus_full", f"batch_only:{policy}", f"full:{policy}",
                          aucs["batch_only"][policy] - aucs["full"][policy]) for policy in POLICIES)
    rows = []
    for series, run, reference, values in contrasts:
        values = values.rename("value").reset_index().assign(k=k_max, eval_regime="fixed_test")
        values = values.set_index([*EPISODE_KEYS, "k", "eval_regime"])["value"]
        rows.extend(summarize_metric(values, "mae_auc", dict(
            analysis=AL, series=series, run_name=run, reference_run=reference,
        ), paired=True, overall=False))
    return rows


def adjust_bh(table):
    for _, family in table.dropna(subset=["p_value"]).groupby("test_family"):
        p = family["p_value"].sort_values(kind="stable")
        scaled = p.to_numpy() * len(p) / np.arange(1, len(p) + 1)
        table.loc[p.index, "p_adj_bh"] = np.minimum(1, np.minimum.accumulate(scaled[::-1])[::-1])
    return table

def build_secondary(results, benchmark, folds, al_manifest):
    candidates = {
        FULL, "eval_ablation_batch_only",
        *(f"eval_secondary_mask_{mask}{suffix}" for mask in ("study_code", "target_flag")
          for suffix in ("", "_batch_only")),
        *(f"eval_secondary_ckpt_step{step}" for step in (7500, 15000, 22500)),
        "eval_secondary_full_seed43_step22500", "eval_secondary_2seed_ensemble_step22500",
        "eval_secondary_full_seed43_best", "eval_secondary_2seed_ensemble_final",
        "eval_secondary_full_seed43", "eval_secondary_full_seed44",
        "eval_secondary_full_3seed_ensemble",
    }
    cap_runs = sorted(path.name for path in results.glob("eval_secondary_cap1500_*") if path.is_dir())
    cap_single_runs = [run for run in cap_runs if run != "eval_secondary_cap1500_baselines"]
    cap_controls = {run: "eval_ablation_" + run.removeprefix("eval_secondary_cap1500_")
                    for run in cap_single_runs}
    candidates.update(cap_single_runs, cap_controls.values())
    raw = {}
    frozen = indexed(pd.DataFrame(folds), PAIR_KEYS, "eval_splits.json")
    primary_path = benchmark / "eval_splits.json"
    cap_path = benchmark / "eval_splits_cap1500.json"

    def verify_cap_manifest(path):
        manifest_path = cap_path if cap_path.is_file() else path.with_name("eval_splits.json")
        if not manifest_path.is_file():
            raise ValueError(f"{path}: missing the long-context split manifest")
        cap_manifest = read_json(manifest_path)
        if cap_manifest["max_source_rows"] != 1500:
            raise ValueError(f"{manifest_path}: expected the long-context source cap")
        capped = indexed(pd.DataFrame(cap_manifest["splits"]), PAIR_KEYS, manifest_path)
        check_fold_set(capped, frozen.index, manifest_path)
        stable = ["support_indices", "query_indices"]
        if not capped[stable].equals(frozen[stable]):
            raise ValueError(f"{manifest_path}: target support/query rows differ from the primary manifest")
        return manifest_path

    for run in sorted(candidates):
        path = results / run / "per_split_metrics.csv"
        if not path.is_file():
            continue
        frame = read_evaluation(path)
        check_fold_set(frame, frozen.index, path)
        manifest_path = verify_cap_manifest(path) if run in cap_single_runs else primary_path
        provenance = path.with_name("eval_provenance.json")
        if provenance.is_file():
            data = read_json(provenance)
            if (
                data["split_manifest_sha256"] != sha256(manifest_path)
                or data["expected_folds"] != len(frame)
                or any(data[status] != frame["status"].eq(status).sum() for status in STATUSES)
                or not frame["run_name"].eq(data["run_name"]).all()
            ):
                raise ValueError(f"{provenance}: evaluation CSV or frozen manifest disagrees with provenance")
        raw[run] = frame

    cap_baseline_models = {}
    cap_base_path = results / "eval_secondary_cap1500_baselines" / "per_split_metrics.csv"
    if cap_base_path.is_file():
        manifest_path = verify_cap_manifest(cap_base_path)
        cap_base_prov = cap_base_path.with_name("baselines_provenance.json")
        if cap_base_prov.is_file():
            data = read_json(cap_base_prov)
            if (
                data["manifest_sha256"] != sha256(manifest_path)
                or data["outputs_sha256"][cap_base_path.name] != sha256(cap_base_path)
            ):
                raise ValueError(f"{cap_base_prov}: cap1500 baseline CSV or manifest digest mismatch")
        for model_name, model_frame in read_evaluation(cap_base_path, multi_model=True).items():
            check_fold_set(model_frame, frozen.index, cap_base_path)
            cap_baseline_models[model_name] = model_frame

    baseline_path = results / "eval_baselines" / "per_split_metrics.csv"
    frames = {}
    baseline_frames = {}
    cap_baseline_frames = {}
    if baseline_path.is_file():
        all_baselines = read_evaluation(baseline_path, multi_model=True)
        if "DummyMedian" not in all_baselines:
            raise ValueError(f"{baseline_path}: no DummyMedian folds")
        dummy = all_baselines["DummyMedian"]
        check_fold_set(dummy, frozen.index, baseline_path)
        baseline_provenance = baseline_path.with_name("baselines_provenance.json")
        if baseline_provenance.is_file():
            data = read_json(baseline_provenance)
            if (
                data["manifest_sha256"] != sha256(primary_path)
                or data["outputs_sha256"][baseline_path.name] != sha256(baseline_path)
            ):
                raise ValueError(f"{baseline_provenance}: baseline CSV or frozen manifest digest mismatch")
        frames = {run: attach_dummy(frame, dummy) for run, frame in raw.items()}
        for model_name, model_frame in cap_baseline_models.items():
            cap_baseline_frames[model_name] = attach_dummy(model_frame, dummy)
            if model_name in all_baselines:
                check_fold_set(all_baselines[model_name], frozen.index, baseline_path)
                baseline_frames[model_name] = attach_dummy(all_baselines[model_name], dummy)
    elif raw or cap_baseline_models:
        raise ValueError(f"{baseline_path}: DummyMedian folds are required for relative MAE")

    rows = []
    checkpoints = {7500: "eval_secondary_ckpt_step7500", 15000: "eval_secondary_ckpt_step15000",
                   22500: "eval_secondary_ckpt_step22500", 30000: FULL}
    for step, run in checkpoints.items():
        if run in frames:
            add_evaluation_rows(rows, SCALING, f"step_{step}", run, frames[run], SECONDARY_METRICS, step=step)

    for arm in ("full", "batch_only"):
        control = f"eval_ablation_{arm}"
        for mask in ("study_code", "target_flag"):
            suffix = "_batch_only" if arm == "batch_only" else ""
            run = f"eval_secondary_mask_{mask}{suffix}"
            if run in frames and control in frames:
                add_evaluation_rows(rows, METADATA, f"{arm}_{mask}", run, frames[run],
                                    [*SECONDARY_METRICS, "mae"], reference=control,
                                    reference_frame=frames[control])

    seed_sets = {
        "matched": (
            ("seed42", checkpoints[22500], 22500),
            ("seed43", "eval_secondary_full_seed43_step22500", 22500),
            ("ensemble", "eval_secondary_2seed_ensemble_step22500", 22500),
        ),
        "final": (
            ("seed42", FULL, 30000),
            ("seed43", "eval_secondary_full_seed43_best", 25500),
            ("ensemble", "eval_secondary_2seed_ensemble_final", None),
        ),
        "matched_30k": (
            ("seed42", FULL, 30000),
            ("seed43", "eval_secondary_full_seed43", 30000),
            ("seed44", "eval_secondary_full_seed44", 30000),
            ("ensemble", "eval_secondary_full_3seed_ensemble", 30000),
        ),
    }
    for label, runs in seed_sets.items():
        if not any(run in frames for _, run, _ in runs[1:]):
            continue
        for method, run, step in runs:
            if run in frames:
                add_evaluation_rows(rows, SEEDS, f"{label}_{method}", run, frames[run],
                                    SECONDARY_METRICS, step=step)
        _, control, _ = runs[0]
        _, ensemble, step = runs[-1]
        if control in frames and ensemble in frames:
            add_evaluation_rows(rows, SEEDS, f"{label}_ensemble_minus_seed42", ensemble, frames[ensemble],
                                SECONDARY_METRICS, reference=control, reference_frame=frames[control], step=step)

    for run, reference in cap_controls.items():
        if run in frames and reference in frames:
            add_evaluation_rows(rows, CAP, run.removeprefix("eval_secondary_cap1500_"), run, frames[run],
                                [*SECONDARY_METRICS, "mae"], reference=reference,
                                reference_frame=frames[reference])
    for model_name, cap_frame in sorted(cap_baseline_frames.items()):
        if model_name in baseline_frames:
            add_evaluation_rows(rows, CAP, model_name, f"eval_secondary_cap1500_baselines:{model_name}",
                                cap_frame, [*SECONDARY_METRICS, "mae"],
                                reference=f"eval_baselines:{model_name}",
                                reference_frame=baseline_frames[model_name])

    rows.extend(exploratory_al_rows(results, al_manifest, benchmark / "al_splits.json"))
    counts = ("k", "checkpoint_step", "n_tasks", "n_studies", "n_matched_folds", "n_paired_episodes")
    table = pd.DataFrame(rows, columns=SECONDARY_COLS).astype(dict.fromkeys(counts, "Int64"))
    return adjust_bh(table)


PAPER_SCHEMAS = {
    "table1_overall_by_k.csv": ("run_name", "eval_regime", "k", RELATIVE_MAE, "spearman_rho"),
    "table1_main_by_task_k.csv": ("run_name", "task_name", "eval_regime", "k", "spearman_rho",
                                 "spearman_rho_ci95_lo", "spearman_rho_ci95_hi", "predict_seconds"),
    "table2_rq2_factorial_ablation.csv": ("analysis", "term", "k", "metric", "diff_mean", "p_adj_bh"),
    "table3_paired_wilcoxon_vs_baselines.csv": ("primary", "baseline", "eval_regime", "k", "metric",
                                              "diff_mean", "p_adj_bh"),
    "table4_rq4_calibration_and_al.csv": ("analysis", "run_name", "task_name", "eval_regime", "k", "k_max",
                                         "coverage_90", "n_paired_episodes", "uncertainty_auc",
                                         "random_auc", "diff_mean", "p_adj_bh"),
    "table_s3_all_metrics_by_model_task_k.csv": ("run_name", "task_name", "eval_regime", "k", "mae"),
    "table_s5_rq5_collisions_summary.csv": ("analysis", "task_name", "run_name", "eval_regime", "k",
                                          "row_id_intersection_count", "packed_only_pairs", "raw_only_pairs",
                                          "mae_full_ctx_minus_source_only"),
    "table_s6_mab_antibody_disjoint.csv": ("run_name", "eval_regime", "k", "target_study", "n_studies", "mae"),
    COHORT: COHORT_COLS,
    MANIFEST: MANIFEST_COLS,
    SECONDARY: SECONDARY_COLS,
}


def read_paper_tables(directory):
    return {path.name: read_csv(path, PAPER_SCHEMAS.get(path.name, ()), paper=path.name in PAPER_SCHEMAS)
            for path in sorted(directory.glob("*.csv"))}


def fmt(value, precision=3):
    return f"{value:.{precision}f}" if np.isfinite(value) else "undefined"


def secondary_summary(table):
    parts = []
    pooled = table.loc[table["scope"].eq("overall")]
    scaling = pooled.query("analysis == @SCALING and metric == @RELATIVE_MAE").dropna(subset=["estimate"])
    selected = scaling.loc[scaling["k"].eq(scaling["k"].max())].sort_values("checkpoint_step")
    if len(selected) > 1:
        values = ", ".join(f"{int(row.checkpoint_step):,} steps ({fmt(row.estimate)})"
                           for row in selected.itertuples())
        parts.append(f"At K={int(selected['k'].iloc[0])}, relative MAE by checkpoint was {values}.")
    elif len(selected):
        row = selected.iloc[0]
        parts.append(f"The available checkpoint at {int(row.checkpoint_step):,} optimizer steps had "
                     f"relative MAE {fmt(row.estimate)} at K={int(row.k)}.")
    for analysis, label in ((METADATA, "Metadata masking"), (SEEDS, "Mixture ensemble versus reference seed"),
                            (CAP, "Long-context sensitivity")):
        contrasts = pooled.query("analysis == @analysis and metric == @RELATIVE_MAE").dropna(subset=["diff_mean"])
        if contrasts.empty:
            continue
        selected = contrasts.loc[contrasts["k"].eq(contrasts["k"].max())]
        values = ", ".join(f"{row.series.replace('_', ' ')} {fmt(row.diff_mean)} "
                           f"[{fmt(row.diff_ci_low)}, {fmt(row.diff_ci_high)}] "
                           f"(BH-adjusted p={row.p_adj_bh:.3g})"
                           for row in selected.itertuples())
        parts.append(f"For {label.lower()} at K={int(selected['k'].iloc[0])}, paired Δ relative MAE "
                     f"(with confidence intervals) was {values}.")
    seed_values = pooled.query("analysis == @SEEDS and metric == @RELATIVE_MAE").dropna(subset=["estimate"])
    for comparison in ("matched", "final", "matched_30k"):
        allowed = {f"{comparison}_{m}" for m in ("seed42", "seed43", "seed44", "ensemble")}
        selected = seed_values.loc[seed_values["series"].isin(allowed)]
        selected = selected.loc[selected["k"].eq(selected["k"].max())]
        if len(selected):
            values = ", ".join(f"{row.series.removeprefix(comparison + '_')} {fmt(row.estimate)}"
                               for row in selected.itertuples())
            parts.append(f"In the {comparison.replace('_', ' ')} checkpoint comparison at K={int(selected['k'].iloc[0])}, "
                         f"relative MAE was {values}.")
    al = table.query("analysis == @AL")
    for name, group in al.dropna(subset=["diff_mean"]).groupby("series"):
        lower = group["diff_mean"].lt(0).sum()
        episodes = int(group["n_paired_episodes"].sum())
        parts.append(f"Exploratory active learning ({name.replace('_', ' ')}) had lower MAE-AUC "
                     f"for the first condition on {lower} of {len(group)} tasks across {episodes} paired episodes.")
    return parts or ["Secondary comparison statistics are unavailable."]


def build_summary(tables):
    cohort = tables[COHORT]
    overall = tables["table1_overall_by_k.csv"].query("eval_regime == 'study_disjoint'")
    by_task = tables["table1_main_by_task_k.csv"].query("eval_regime == 'study_disjoint'")
    full = overall.query("run_name == 'full'").sort_values("k")
    first, last = full.iloc[0], full.iloc[-1]
    strongest = overall.loc[overall["k"].eq(last.k)].nsmallest(1, RELATIVE_MAE).iloc[0]
    weak = by_task.query("run_name == 'full' and task_name == 'lnpdb_luminescence_norm' and k == @last.k").iloc[0]
    factorial = tables["table2_rq2_factorial_ablation.csv"].query(
        "analysis == 'contrast' and metric == 'mae' and k == @last.k"
    )
    effects = []
    for term in ("batch_shift_main_effect", "mixture_main_effect", "interaction", "full_vs_generic"):
        values = factorial.loc[factorial["term"].eq(term)].dropna(subset=["diff_mean"])
        adjusted = values["p_adj_bh"].lt(0.05) & values["diff_mean"].lt(0)
        effects.append(f"{term.replace('_', ' ')} ({values['diff_mean'].lt(0).sum()} of {len(values)} "
                       f"negative, {adjusted.sum()} after FDR correction)")
    tabicl = overall.query("run_name == 'TabICLv2' and k == @last.k").iloc[0]
    pair_tests = tables["table3_paired_wilcoxon_vs_baselines.csv"].query(
        "eval_regime == 'study_disjoint' and primary == 'full' and baseline == 'TabICLv2' "
        "and metric == 'mae' and k == @last.k"
    ).dropna(subset=["diff_mean"])
    significant = (pair_tests["diff_mean"].lt(0) & pair_tests["p_adj_bh"].lt(0.05)).sum()
    times = by_task.query("run_name in ['full', 'TabICLv2'] and k == @last.k")
    times = times.groupby("run_name")["predict_seconds"].median()

    calibration = tables["table4_rq4_calibration_and_al.csv"]
    coverage = calibration.query(
        "analysis == 'calibration' and run_name == 'full' and eval_regime == 'study_disjoint' and k == @last.k"
    )["coverage_90"].dropna()
    auc = calibration.query("analysis == 'fixed_test_mae_auc'")
    full_auc = auc.query("run_name == 'full'").dropna(subset=["diff_mean"])
    auc_counts = []
    for policy in POLICIES:
        field = f"{policy}_auc"
        competitors = auc.loc[auc["run_name"].ne("full")].groupby(["task_name", "k_max"])[field].min()
        comparable = full_auc.set_index(["task_name", "k_max"])[field].to_frame("full").join(
            competitors.rename("best_other"), how="inner"
        ).dropna()
        auc_counts.append(f"{policy} ({comparable['full'].lt(comparable['best_other']).sum()} of "
                          f"{len(comparable)} tasks with the lowest absolute MAE-AUC)")
    collisions = tables["table_s5_rq5_collisions_summary.csv"]
    audit = collisions.query("analysis == 'hash_boundary'")
    sensitivity = collisions.query(
        "analysis == 'dedup_sensitivity' and run_name == 'full' and eval_regime == 'study_disjoint' and k == @last.k"
    )["mae_full_ctx_minus_source_only"].dropna()
    antibody = tables["table_s6_mab_antibody_disjoint.csv"].query("run_name == 'full'")
    unseen = antibody.query("eval_regime == 'unseen_antibody_zero_shot' and target_study == 'ALL_MATCHED_STUDIES'").iloc[0]
    focus = antibody.query("eval_regime == 'unseen_antibody_zero_shot' and target_study == 'SF_S0035'").iloc[0]
    return "\n\n".join([
        "# FormulationPFN results",
        f"The frozen benchmarks cover {len(cohort)} endpoints from {cohort['corpus'].nunique()} corpora "
        f"and {int(cohort['kshot_folds'].sum()):,} study-disjoint evaluation folds. "
        "[Cohorts and benchmark splits](table_s1_cohort_and_benchmarks.csv)",
        "## RQ1. Cross-lab transfer",
        f"Full-prior task-balanced MAE relative to DummyMedian was {fmt(first.rel_mae_vs_dummy)} "
        f"at K={int(first.k)} and {fmt(last.rel_mae_vs_dummy)} at K={int(last.k)}. "
        f"The lowest relative MAE at K={int(last.k)} was {fmt(strongest.rel_mae_vs_dummy)} "
        f"for {strongest.run_name}. At K={int(last.k)}, **lnpdb_luminescence_norm** remained a weak-signal "
        f"endpoint for the full prior (Spearman ρ={fmt(weak.spearman_rho)}, "
        f"CI [{fmt(weak.spearman_rho_ci95_lo)}, {fmt(weak.spearman_rho_ci95_hi)}]). "
        "[Overall scores](table1_overall_by_k.csv) · [Endpoint scores](table1_main_by_task_k.csv)",
        "## RQ2. Prior factorial ablation",
        f"At K={int(last.k)}, paired MAE contrasts varied across endpoints for the " + ", ".join(effects)
        + ". [Factorial ablation](table2_rq2_factorial_ablation.csv)",
        "## RQ3. General tabular foundation models",
        f"At K={int(last.k)}, full and TabICLv2 reached relative MAE {fmt(last.rel_mae_vs_dummy)} and "
        f"{fmt(tabicl.rel_mae_vs_dummy)}, respectively, with Spearman ρ {fmt(last.spearman_rho)} and "
        f"{fmt(tabicl.spearman_rho)}. Full had lower paired MAE on {significant} of {len(pair_tests)} "
        f"endpoints after FDR correction. Median endpoint prediction times were "
        f"{fmt(times.get('full', np.nan), 5)} s and {fmt(times.get('TabICLv2', np.nan), 5)} s "
        "per fold, respectively. [Overall scores](table1_overall_by_k.csv) · "
        "[Paired tests](table3_paired_wilcoxon_vs_baselines.csv) · [Timing](table1_main_by_task_k.csv)",
        "## RQ4. Uncertainty and active learning",
        f"At K={int(last.k)}, full-prior empirical prediction interval coverage ranged from "
        f"{fmt(coverage.min())} to {fmt(coverage.max())} across endpoints. Within the full learner, "
        f"uncertainty sampling had lower MAE-AUC on {full_auc['diff_mean'].lt(0).sum()} tasks "
        f"and random sampling had lower MAE-AUC on {full_auc['diff_mean'].gt(0).sum()} tasks "
        f"over {int(full_auc['n_paired_episodes'].sum())} paired episodes, with "
        f"{full_auc['p_adj_bh'].lt(0.05).sum()} policy differences surviving FDR correction. "
        "Across learners, the full prior led on absolute fixed-test MAE-AUC under " + " and ".join(auc_counts)
        + ". [Calibration and active learning](table4_rq4_calibration_and_al.csv)",
        "## RQ5. Leakage and formulation collisions",
        f"The boundary audit counted {int(audit['row_id_intersection_count'].sum()):,} row-ID intersections, "
        f"{int(audit['packed_only_pairs'].sum()):,} packed-only and {int(audit['raw_only_pairs'].sum()):,} "
        f"raw-only matching pairs across audited folds. At K={int(last.k)}, full-context deduplication "
        f"gave higher MAE than source-only deduplication on {sensitivity.gt(0).sum()} of "
        f"{len(sensitivity)} evaluated endpoints. The unseen-antibody zero-shot MAE was {fmt(unseen.mae)} "
        f"across {int(unseen.n_studies)} studies. **SF_S0035** had MAE {fmt(focus.mae)} in the same regime "
        "and is a single-study descriptive result. [Collision audit](table_s5_rq5_collisions_summary.csv) · "
        "[Antibody-disjoint sensitivity](table_s6_mab_antibody_disjoint.csv)",
        "## Secondary analyses",
        *secondary_summary(tables[SECONDARY]),
        "Paired contrasts use shared folds with finite scores. Confidence intervals resample studies, "
        "or publications for overall task-balanced estimates. [Secondary analyses](table_s7_secondary_analyses.csv)",
    ]) + "\n"


TRAINING = {
    "full (seed 42)": "ablation_full_4m",
    "batch_only": "ablation_batch_only_4m",
    "mixture_only": "ablation_mixture_only_4m",
    "generic": "ablation_generic_4m",
    "full_seed43": "secondary_full_4m_seed43",
    "full_seed44": "secondary_full_4m_seed44",
}
VALIDATION_METRICS = {
    "val_nll": "NLL", "val_mae": "MAE", "val_cov90": "90% interval coverage", "val_crps": "CRPS",
}
COLORS = ("#2467a6", "#bd562e", "#008579", "#7d6599", "#865c36", "#c2870e")


def load_training_curves(results):
    curves = {}
    for label, run in TRAINING.items():
        path = results / run / "train_log.jsonl"
        if not path.is_file():
            continue
        records = []
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            try:
                record = json.loads(line)
                step = record["step"]
                metrics = {key: record[key] for key in VALIDATION_METRICS if key in record}
                if not metrics:
                    continue
                if not isinstance(step, int) or step <= 0 or not np.isfinite(list(metrics.values())).all():
                    raise ValueError("invalid validation step or metric")
                records.append(dict(step=step, **metrics))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
        if records:
            curves[label] = pd.DataFrame(records).drop_duplicates("step", keep="last").sort_values("step")
    return curves


def save_figure(figure, stem, plt):
    for suffix in (".pdf", ".svg", ".png"):
        figure.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(figure)


def style_axis(axis, title, ylabel, xlabel):
    axis.set_title(title, loc="left", fontweight="bold")
    axis.set(xlabel=xlabel, ylabel=ylabel)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e0e6ec", linewidth=0.7)
    axis.set_axisbelow(True)


def plot_training(curves, directory, plt):
    figure, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, layout="constrained")
    for letter, axis, (metric, label) in zip("ABCD", axes.flat, VALIDATION_METRICS.items()):
        for (name, curve), color in zip(curves.items(), COLORS):
            if metric in curve:
                axis.plot(curve["step"], curve[metric], color=color, linewidth=1.65, marker="o",
                          markersize=2.5, label=name)
        if metric == "val_cov90":
            axis.axhline(0.90, color="#545d66", linestyle="--", linewidth=1)
        style_axis(axis, f"{letter}  {label}", label, "")
        axis.ticklabel_format(useOffset=False, axis="x", style="plain")
    handles = {}
    for axis in axes.flat:
        artists, labels = axis.get_legend_handles_labels()
        handles.update(zip(labels, artists))
    if handles:
        axes[0, 0].legend(handles.values(), handles.keys(), frameon=False, fontsize=8, ncols=2)
    figure.supxlabel("Optimizer step")
    save_figure(figure, directory / "fig_s1_synthetic_validation_curves", plt)


def plot_series(axis, group, x, color, label, *, paired=False):
    point, lo, hi = ("diff_mean", "diff_ci_low", "diff_ci_high") if paired else ("estimate", "ci95_lo", "ci95_hi")
    axis.vlines(x, group[lo], group[hi], color=color, alpha=0.55, linewidth=1)
    axis.plot(x, group[point], "o-", color=color, label=label, markersize=4, linewidth=1.4)


def plot_secondary(table, directory, plt):
    pooled = table.loc[table["scope"].eq("overall")]
    relative = pooled.loc[pooled["metric"].eq(RELATIVE_MAE)]
    scaling = relative.query("analysis == @SCALING and k in @PLOT_KS").dropna(subset=["estimate"])
    masks = relative.query("analysis == @METADATA and k in @PLOT_KS").dropna(subset=["diff_mean"])
    seed_scores = pooled.query("analysis == @SEEDS and metric in [@RELATIVE_MAE, 'nll']").dropna(subset=["estimate"])
    seed_scores = seed_scores.loc[seed_scores["k"].eq(seed_scores["k"].max())]
    n_axes = int(not scaling.empty) + int(not masks.empty) + 2 * int(not seed_scores.empty)
    if not n_axes:
        return
    columns = min(2, n_axes)
    figure, array = plt.subplots((n_axes + columns - 1) // columns, columns, squeeze=False,
                                 figsize=(4.7 * columns, 3.4 * ((n_axes + columns - 1) // columns)),
                                 layout="constrained")
    axes = list(array.flat)
    if len(axes) > n_axes:
        figure.delaxes(axes.pop())
    axes = iter(axes)
    if not scaling.empty:
        axis = next(axes)
        steps = sorted(scaling["checkpoint_step"].unique())
        for k, color in zip(PLOT_KS, COLORS):
            group = scaling.loc[scaling["k"].eq(k)].set_index("checkpoint_step").reindex(steps)
            if group["estimate"].notna().any():
                plot_series(axis, group, steps, color, f"K={k}")
        axis.axhline(1, color="#545d66", linestyle="--", linewidth=1)
        axis.set_xticks(steps, [f"{step / 1000:g}k" for step in steps])
        axis.legend(frameon=False, fontsize=8)
        style_axis(axis, "A  Checkpoint scaling", "Relative MAE", "Optimizer step")
    if not masks.empty:
        axis = next(axes)
        for series, color in zip(("full_study_code", "full_target_flag", "batch_only_study_code",
                                  "batch_only_target_flag"), COLORS):
            group = masks.loc[masks["series"].eq(series)].set_index("k").reindex(PLOT_KS)
            if group["diff_mean"].notna().any():
                label = series.replace("_study_code", " / study code").replace("_target_flag", " / target flag")
                plot_series(axis, group, PLOT_KS, color, label, paired=True)
        axis.axhline(0, color="#545d66", linestyle="--", linewidth=1)
        axis.set_xticks(PLOT_KS)
        axis.legend(frameon=False, fontsize=8)
        style_axis(axis, "B  Metadata masking", "Δ relative MAE", "Target support (K)")
    if not seed_scores.empty:
        seed_groups = [
            (prefix, label) for prefix, label in (
                ("matched", "Matched 22.5k"),
                ("final", "Final 2-seed"),
                ("matched_30k", "Matched 30k (3-seed)"),
            )
            if seed_scores["series"].isin({f"{prefix}_{m}" for m in ("seed42", "seed43", "seed44", "ensemble")}).any()
        ]
        x_positions = np.arange(len(seed_groups))
        for metric, label, title in ((RELATIVE_MAE, "Relative MAE", "C  Seed stability / Relative MAE"),
                                     ("nll", "NLL", "Seed stability / NLL")):
            axis = next(axes)
            for method, name, color, offset in zip(
                ("seed42", "seed43", "seed44", "ensemble"),
                ("Seed 42", "Seed 43", "Seed 44", "Mixture ensemble"),
                (COLORS[0], COLORS[1], COLORS[5], COLORS[2]),
                (-0.12, -0.04, 0.04, 0.12),
            ):
                series = [f"{prefix}_{method}" for prefix, _ in seed_groups]
                group = seed_scores.loc[seed_scores["metric"].eq(metric)].set_index("series").reindex(series)
                if group["estimate"].notna().any():
                    plot_series(axis, group, x_positions + offset, color, name)
            axis.set_xticks(x_positions, [lbl for _, lbl in seed_groups])
            axis.legend(frameon=False, fontsize=8)
            style_axis(axis, title, label, f"K={int(seed_scores['k'].max())}")
    save_figure(figure, directory / "fig_s5_secondary_diagnostics", plt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, default=ROOT / "data" / "benchmarks")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--paper-dir", type=Path, default=ROOT / "paper")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    tables = read_paper_tables(args.paper_dir)
    inventory = read_json(args.benchmark_dir / "benchmark_inventory.json")
    folds = read_json(args.benchmark_dir / "eval_splits.json")["splits"]
    al = read_json(args.benchmark_dir / "al_splits.json")
    generated = {
        COHORT: build_cohort(inventory, folds, al["episodes"]),
        MANIFEST: build_run_manifest(args.results_dir),
        SECONDARY: build_secondary(args.results_dir, args.benchmark_dir, folds, al),
    }
    summary = build_summary({**tables, **generated})
    args.paper_dir.mkdir(parents=True, exist_ok=True)
    for name, table in generated.items():
        table.to_csv(args.paper_dir / name, index=False, lineterminator="\n")
    (args.paper_dir / "PAPER_RESULTS_SUMMARY.md").write_text(summary, encoding="utf-8")

    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"}):
            plot_training(load_training_curves(args.results_dir), args.paper_dir, plt)
            plot_secondary(generated[SECONDARY], args.paper_dir, plt)

    print(f"Wrote supporting tables and results summary to {args.paper_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
