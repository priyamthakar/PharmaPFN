"""Build publication tables and figures from FormulationPFN cross-lab benchmark results."""
from __future__ import annotations

import argparse
import importlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

common = importlib.import_module("03_eval_cross_lab_kshot")
active = importlib.import_module("05_active_learning_sim")

from formulation_pfn.datasets import canonicalize_doi
from formulation_pfn.metrics import paired_wilcoxon_by_study

ARMS = {
    "generic": ("generic", "pfngenericscm", "ablationgeneric4m"),
    "mixture_only": ("mixtureonly", "pfnmixturephysics", "ablationmixtureonly4m"),
    "batch_only": ("batchonly", "pfnbatchshiftonly", "ablationbatchonly4m"),
    "full": ("ablationfull4m", "full", "formulationpfnfull"),
}
BASELINES = (
    "DummyMedian", "Ridge", "ResidualRidge", "ExtraTrees", "MLP", "XGBoost", "LightGBM",
    "CatBoost", "ResidualCatBoost", "GP", "TabICLv2", "MITRAv2", "TabPFNv2",
)
PAIR_KEYS = ["task_name", "target_study", "seed", "k", "eval_regime", "fold"]
CALIBRATION = ("coverage_90", "interval_width_90", "winkler_90", "crps", "nll")
TEST_METRICS = tuple(dict.fromkeys((*common.REGISTERED_METRICS, "nll")))
DEDUP_METRICS = ("mae_dedup", "spearman_dedup", "mae_dedup_full_ctx", "spearman_dedup_full_ctx")
SCORES = (*TEST_METRICS, *DEDUP_METRICS)
TABLE1_METRICS = (*SCORES, "fit_seconds", "predict_seconds", "total_seconds", "failure_rate")
OVERALL_METRICS = ("rel_mae_vs_dummy", "mean_rank_mae", "mean_rank_spearman", "spearman_rho")
COUNT_FIELDS = ("n_src", "n_support", "n_query", "n_query_dedup", "n_query_dedup_full_ctx",
                "n_query_raw_hash_unknown", "fallback_count")
CONTRASTS = ("mixture_main_effect", "batch_shift_main_effect", "interaction", "full_vs_generic")
PAIR_FIELDS = ("n_studies", "n_matched_folds", "n_undefined_spearman", "diff_mean", "diff_ci_low",
               "diff_ci_high", "mean_a", "mean_b", "median_diff_a_minus_b", "statistic",
               "p_value", "p_adj_bh", "test_family")
AUC_DIFF = "auc_diff_uncertainty_minus_random"
METRIC_LABELS = {
    "spearman_rho": "Spearman ρ", "mae": "MAE", "coverage_90": "90% PI coverage", "crps": "CRPS",
}


def _normalized(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _publication_id(task, study):
    study = re.sub(r"(?:[|:#/_-]+)" + re.escape(task) + r"$", "", study.strip(), flags=re.I)
    return re.sub(r"^pmid\s*[:=]\s*(?=\d+$)", "", canonicalize_doi(study))


def _load_evaluations(paths):
    frames = []
    required = set(PAIR_KEYS) - {"eval_regime"}
    for path in dict.fromkeys(path.resolve() for path in paths):
        df = pd.read_csv(path, keep_default_na=False, dtype=dict.fromkeys(
            ["task_name", "target_study", "fold", "run_name", "model"], str
        ))
        missing = required - set(df)
        if missing or not {"run_name", "model"}.intersection(df):
            raise ValueError(f"{path}: missing evaluation columns {sorted(missing)} or run/model name")
        if "run_name" not in df:
            df["run_name"] = df["model"]
        df["eval_regime"] = df.get("eval_regime", common.STUDY_DISJOINT)
        df["status"] = df.get("status", "ok")
        df["interval_status"] = df.get("interval_status", "unavailable")
        if not df["status"].isin(["ok", "error", "skipped"]).all():
            raise ValueError(f"{path}: invalid evaluation status")
        for col in (*SCORES, "fit_seconds", "predict_seconds", "source_fit_seconds", *COUNT_FIELDS):
            df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
            df[col] = df[col].where(np.isfinite(df[col]))
        df.loc[df["status"] != "ok", list(SCORES)] = np.nan
        df["total_seconds"] = df["fit_seconds"] + df["predict_seconds"]
        df["failure_rate"] = df["status"].map({"ok": 0.0, "error": 1.0})
        frames.append(df)
    columns = ["run_name", *PAIR_KEYS, "status", "interval_status", "source_fit_seconds",
               *COUNT_FIELDS, *TABLE1_METRICS]
    if not frames:
        return pd.DataFrame(columns=columns)
    result = pd.concat(frames, ignore_index=True)
    if result.duplicated(["run_name", *PAIR_KEYS[:-1]]).any():
        raise ValueError("Duplicate run/task/study/seed/K/regime rows in evaluation CSVs")
    return result


def _counts(group):
    return {
        "n_folds": len(group), "n_studies": group["target_study"].nunique(),
        "n_ok": int(group["status"].eq("ok").sum()),
        "n_failed": int(group["status"].eq("error").sum()),
        "n_skipped": int(group["status"].eq("skipped").sum()),
        "n_undefined_spearman": int((group["status"].eq("ok") & group["spearman_rho"].isna()).sum()),
    }


def _table_by_task(evaluations, supplementary=False):
    keys = ["run_name", "task_name", "eval_regime", "k"]
    metrics = TABLE1_METRICS
    if supplementary:
        metrics = (*metrics, "source_fit_seconds")
    rows = []
    for values, group in evaluations.groupby(keys):
        row = {**dict(zip(keys, values)), **_counts(group), **common.bootstrap_columns(group, metrics)}
        if supplementary:
            row.update(group[list(COUNT_FIELDS)].sum(min_count=1).to_dict())
            row["n_interval_ok"] = int(group["interval_status"].eq("ok").sum())
            row["n_interval_failed"] = int(group["interval_status"].eq("failed").sum())
            row["n_fallback_folds"] = int(group["fallback_count"].gt(0).sum())
        rows.append(row)
    extras = [*COUNT_FIELDS, "n_interval_ok", "n_interval_failed", "n_fallback_folds"] if supplementary else []
    return pd.DataFrame(rows, columns=[
        *keys, *_counts(evaluations.iloc[:0]), *common.bootstrap_columns(evaluations.iloc[:0], metrics), *extras,
    ])


def _weighted_task_means(cluster_values, weights):
    """Return bootstrap × task × run means from publication × task × run means."""
    valid = np.isfinite(cluster_values)
    totals = (weights @ np.where(valid, cluster_values, 0).reshape(len(valid), -1))
    counts = weights @ valid.reshape(len(valid), -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (totals / counts).reshape(len(weights), *valid.shape[1:])


def _task_balanced(values):
    observed_tasks = np.isfinite(values[0])
    if not observed_tasks.any():
        return np.full(len(values), np.nan)
    # Retain equal task weights when a resample misses every study for an endpoint.
    return values[:, observed_tasks].mean(axis=1)


def _overall(evaluations):
    keys = ["run_name", "eval_regime", "k"]
    columns = [*keys, *_counts(evaluations.iloc[:0]), "n_tasks",
               *(f"{metric}{suffix}" for metric in OVERALL_METRICS
                 for suffix in ("", "_ci95_lo", "_ci95_hi", "_n_tasks", "_n_studies"))]
    rows = []
    for (regime, k), folds in evaluations.groupby(["eval_regime", "k"]):
        folds = folds.copy()
        folds["publication"] = [_publication_id(task, study)
                                for task, study in zip(folds["task_name"], folds["target_study"])]
        dummy = folds.loc[folds["run_name"].map(_normalized).eq("dummymedian"), [*PAIR_KEYS, "mae"]]
        folds = folds.merge(dummy.rename(columns={"mae": "dummy_mae"}), on=PAIR_KEYS,
                            how="left", validate="many_to_one")
        folds["rel_mae_vs_dummy"] = folds["mae"] / folds["dummy_mae"].where(folds["dummy_mae"].gt(0))

        # Every endpoint from a shared publication receives the same bootstrap weight.
        cluster_keys = ["publication", "task_name", "run_name"]
        components = ["rel_mae_vs_dummy", "mae", "spearman_rho"]
        seed_means = folds.groupby([*cluster_keys, "seed"])[components].mean()
        clusters = seed_means.groupby(level=cluster_keys)[components].mean()
        axes = [sorted(folds[col].unique()) for col in cluster_keys]
        clusters = clusters.reindex(pd.MultiIndex.from_product(axes, names=cluster_keys))
        n_publications = len(axes[0])
        rng = np.random.default_rng(42)
        weights = np.vstack([np.ones(n_publications),
                             rng.multinomial(n_publications, np.full(n_publications, 1 / n_publications), 1000)])
        cubes = {metric: clusters[metric].to_numpy().reshape(*(len(axis) for axis in axes))
                 for metric in components}
        relative, mae, rho = (_weighted_task_means(cubes[metric], weights) for metric in components)
        metrics = {
            "rel_mae_vs_dummy": (relative, cubes["rel_mae_vs_dummy"]),
            "mean_rank_mae": (rankdata(mae, axis=2, nan_policy="omit"), cubes["mae"]),
            "mean_rank_spearman": (rankdata(-rho, axis=2, nan_policy="omit"), cubes["spearman_rho"]),
            "spearman_rho": (rho, cubes["spearman_rho"]),
        }
        by_run = dict(tuple(folds.groupby("run_name")))
        for index, run in enumerate(axes[2]):
            group = by_run[run]
            result = dict(run_name=run, eval_regime=regime, k=k, **_counts(group))
            result.update(n_studies=group["publication"].nunique(), n_tasks=group["task_name"].nunique())
            for metric, (values, cube) in metrics.items():
                draws = _task_balanced(values[:, :, index])
                valid = draws[1:][np.isfinite(draws[1:])]
                lo, hi = np.quantile(valid, [0.025, 0.975]) if len(valid) else (np.nan, np.nan)
                result.update({
                    metric: draws[0], f"{metric}_ci95_lo": lo, f"{metric}_ci95_hi": hi,
                    f"{metric}_n_tasks": int(np.isfinite(values[0, :, index]).sum()),
                    f"{metric}_n_studies": int(np.isfinite(cube[:, :, index]).any(axis=1).sum()),
                })
            rows.append(result)
    return pd.DataFrame(rows, columns=columns)


def _arm_runs(evaluations):
    runs = evaluations.loc[evaluations["eval_regime"].eq(common.STUDY_DISJOINT), "run_name"].unique()
    found = {}
    for arm, aliases in ARMS.items():
        for alias in aliases:
            matches = [run for run in runs if _normalized(run) == alias]
            if len(matches) > 1:
                raise ValueError(f"Multiple evaluation runs match ablation arm {arm}: {matches}")
            if matches:
                found[arm] = matches[0]
                break
    return found


def _primary_run(evaluations, explicit, arm_runs):
    runs = set(evaluations["run_name"])
    if explicit:
        if explicit not in runs:
            raise ValueError(f"Primary run {explicit!r} is absent")
        return explicit
    for name in ("FormulationPFN", arm_runs.get("full"), "FormulationPFN-Full", "FormulationPFN-14M"):
        if name in runs:
            return name
    return None


def _bh(table):
    """Adjust finite two-sided p-values within the declared family."""
    for _, group in table.loc[table["p_value"].notna()].groupby("test_family"):
        p = group["p_value"].sort_values(kind="stable")
        adjusted = p.to_numpy() * len(p) / np.arange(1, len(p) + 1)
        table.loc[p.index, "p_adj_bh"] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return table


def _paired_statistics(frame, a, b, metric):
    valid = np.isfinite(frame[a]) & np.isfinite(frame[b])
    pair = frame.loc[valid]
    test = paired_wilcoxon_by_study(pair, pair.assign(**{a: pair[b]}), a)
    mean, lo, hi, _ = common.study_clustered_bootstrap_ci(pair.assign(delta=pair[a] - pair[b]), "delta")
    return {
        **test, "n_matched_folds": len(pair),
        "n_undefined_spearman": int((~valid).sum()) if metric == "spearman_rho" else 0,
        "diff_mean": mean, "diff_ci_low": lo, "diff_ci_high": hi,
    }


def _factorial(evaluations, arm_runs):
    columns = ["task_name", "k", "metric", "analysis", "term", "run_name",
               "estimate", "ci95_lo", "ci95_hi", *PAIR_FIELDS]
    primary = evaluations.loc[evaluations["eval_regime"].eq(common.STUDY_DISJOINT)]
    rows = []
    for (task, k), folds in primary.groupby(["task_name", "k"]):
        groups = {arm: folds.loc[folds["run_name"].eq(run) & folds["status"].eq("ok")].set_index(PAIR_KEYS)
                  for arm, run in arm_runs.items()}
        for metric in TEST_METRICS:
            identifiers = dict(task_name=task, k=k, metric=metric)
            for arm, group in groups.items():
                mean, lo, hi, n = common.study_clustered_bootstrap_ci(group.reset_index(), metric)
                if n or metric == "spearman_rho":
                    rows.append(dict(**identifiers, analysis="arm_absolute", term=arm, run_name=arm_runs[arm],
                                     estimate=mean, ci95_lo=lo, ci95_hi=hi, n_studies=n,
                                     n_undefined_spearman=int(group[metric].isna().sum())
                                     if metric == "spearman_rho" else 0))
            for term in CONTRASTS:
                needed = ("full", "generic") if term == "full_vs_generic" else tuple(ARMS)
                if not all(arm in groups for arm in needed):
                    continue
                pair = pd.concat([groups[arm][metric].rename(arm) for arm in needed],
                                 axis=1, join="inner").reset_index()
                if term == "mixture_main_effect":
                    a = (pair["mixture_only"] + pair["full"]) / 2
                    b = (pair["generic"] + pair["batch_only"]) / 2
                elif term == "batch_shift_main_effect":
                    a = (pair["batch_only"] + pair["full"]) / 2
                    b = (pair["generic"] + pair["mixture_only"]) / 2
                elif term == "interaction":
                    a = pair["full"] + pair["generic"]
                    b = pair["mixture_only"] + pair["batch_only"]
                else:
                    a, b = pair["full"], pair["generic"]
                if metric != "spearman_rho" and not (a.notna() & b.notna()).any():
                    continue
                rows.append(dict(**identifiers, analysis="contrast", term=term,
                                 test_family="factorial_study_disjoint",
                                 **_paired_statistics(pair.assign(a=a, b=b), "a", "b", metric)))
    return _bh(pd.DataFrame(rows, columns=columns))


def _baseline_tests(evaluations, primary_run):
    keys = ["task_name", "eval_regime", "k"]
    columns = [*keys, "primary", "baseline", "metric", *PAIR_FIELDS]
    ok = evaluations.loc[evaluations["status"].eq("ok")]
    pfn = ok.loc[ok["run_name"].eq(primary_run)]
    allowed = {_normalized(name) for name in BASELINES}
    baselines = {name: group for name, group in ok.groupby("run_name")
                 if name != primary_run and _normalized(name) in allowed}
    rows = []
    for values, group in pfn.groupby(keys):
        for name, other in baselines.items():
            matched = group.merge(other, on=PAIR_KEYS, suffixes=("_pfn", "_baseline"), validate="one_to_one")
            if matched.empty:
                continue
            for metric in TEST_METRICS:
                a, b = f"{metric}_pfn", f"{metric}_baseline"
                if metric != "spearman_rho" and not (matched[a].notna() & matched[b].notna()).any():
                    continue
                rows.append({
                    **dict(zip(keys, values)), "primary": primary_run, "baseline": name, "metric": metric,
                    "test_family": f"baseline_{values[1]}",
                    **_paired_statistics(matched, a, b, metric),
                })
    return _bh(pd.DataFrame(rows, columns=columns))


def _learners(frame):
    learner = frame.get("learner", pd.Series("pfn", index=frame.index)).replace("", np.nan).fillna("pfn")
    run = frame.get("run_name", learner).replace("", np.nan).fillna(learner)
    return frame.assign(learner=learner, run_name=run)


def _load_steps(paths):
    frames = []
    for path in paths:
        df = _learners(pd.read_csv(path, dtype=dict.fromkeys(
            ["task_name", "target_study", "acquired_row_id", "test_ids_sha256", "learner", "run_name"], str
        )))
        missing = set(active.STEP_COLUMNS) - {"nll"} - set(df)
        if missing:
            raise ValueError(f"{path}: missing fixed-test step columns {sorted(missing)}")
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=list(dict.fromkeys([*active.STEP_COLUMNS, "learner", "run_name"])))
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def _active_learning_auc(steps, paths):
    learner_keys = ["learner", "run_name"]
    fresh = [active.summarize_auc(group).assign(learner=learner, run_name=run)
             for (learner, run), group in steps.groupby(learner_keys)]
    episodes, summaries = [], []
    for path in paths:
        data = _learners(pd.read_csv(path, dtype=dict.fromkeys(
            ["task_name", "target_study", *learner_keys], str
        )))
        required = {"task_name", "k_max", "uncertainty_auc", "random_auc"}
        if missing := required - set(data):
            raise ValueError(f"{path}: missing AUC fields {sorted(missing)}")
        for col in ("uncertainty_auc", "random_auc"):
            data[col] = pd.to_numeric(data[col], errors="coerce")
        if {"target_study", "seed"}.issubset(data):
            episodes.append(data)
        else:
            if AUC_DIFF not in data:
                data[AUC_DIFF] = data["uncertainty_auc"] - data["random_auc"]
            summaries.append(data)
    keys = [*learner_keys, "task_name", "k_max"]
    if episodes:
        pairs = pd.concat(episodes, ignore_index=True).drop_duplicates()
        if pairs.duplicated([*keys, "target_study", "seed"]).any():
            raise ValueError("Conflicting acquisition AUCs for the same learner and fixed-test episode")
        policies = ["uncertainty_auc", "random_auc"]
        pairs = pairs.loc[np.isfinite(pairs[policies]).all(axis=1)].copy()
        pairs[AUC_DIFF] = pairs["uncertainty_auc"] - pairs["random_auc"]
        rows = [
            dict(**dict(zip(keys, values)), n_paired_episodes=len(group),
                 **common.bootstrap_columns(group, (*policies, AUC_DIFF)),
                 **_paired_statistics(group, *policies, "mae"))
            for values, group in pairs.groupby(keys)
        ]
        if rows:
            fresh.append(pd.DataFrame(rows))
    fresh.extend(summaries)
    if not fresh:
        return pd.DataFrame(columns=[*keys, AUC_DIFF, "diff_mean", "diff_ci_low", "diff_ci_high",
                                     "p_value", "p_adj_bh"])
    auc = pd.concat(fresh, ignore_index=True).drop_duplicates(keys, keep="first").copy()
    for target, source in dict(diff_mean=AUC_DIFF, diff_ci_low=f"{AUC_DIFF}_ci95_lo",
                               diff_ci_high=f"{AUC_DIFF}_ci95_hi", p_value="wilcoxon_p_value",
                               statistic="wilcoxon_statistic").items():
        values = auc.get(source, pd.Series(np.nan, index=auc.index))
        auc[target] = auc[target].fillna(values) if target in auc else values
    auc["test_family"] = "active_learning"
    auc["p_adj_bh"] = np.nan
    return _bh(auc)


def _table4(per_task, auc):
    metrics = ["n_folds", "n_studies", "n_failed", "n_skipped"]
    for metric in CALIBRATION:
        metrics.extend([metric, f"{metric}_ci95_lo", f"{metric}_ci95_hi", f"{metric}_n_studies"])
    calibration = per_task[["run_name", "task_name", "eval_regime", "k", *metrics]].copy()
    calibration.insert(0, "analysis", "calibration")
    return pd.concat([calibration, auc.assign(analysis="fixed_test_mae_auc")], ignore_index=True)


def _collision_summary(paths, evaluations):
    frames = []
    for path in paths:
        data = pd.read_csv(path, dtype={"task_name": str, "fold": str})
        if not {"task_name", "k", "boundary"}.issubset(data):
            raise ValueError(f"{path}: collision audit requires task_name, k and boundary")
        frames.append(data)
    audit = pd.concat(frames, ignore_index=True).drop_duplicates()
    keys = ["task_name", "k", "boundary"]
    if "eval_regime" in audit:
        keys.insert(1, "eval_regime")
    counts = [col for col in audit.select_dtypes(include=np.number) if col not in {"k", "seed", "row_index"}]
    groups = audit.groupby(keys, dropna=False)
    boundary = groups[counts].sum(min_count=1).join(groups.size().rename("n_fold_boundaries"))
    boundary = boundary.reset_index().assign(analysis="hash_boundary")
    if {"raw_only_pairs", "packed_only_pairs"}.issubset(boundary):
        boundary["disagreeing_known_raw_pairs"] = boundary["raw_only_pairs"] + boundary["packed_only_pairs"]

    sensitivity_fields = ["n_query", "n_query_dedup", "n_query_dedup_full_ctx", "n_query_raw_hash_unknown"]
    keys = ["run_name", "task_name", "eval_regime", "k"]
    rows = []
    for values, group in evaluations.groupby(keys):
        row = {**dict(zip(keys, values)), **group[sensitivity_fields].sum(min_count=1).to_dict(),
               **common.bootstrap_columns(group, DEDUP_METRICS), "analysis": "dedup_sensitivity"}
        row["n_source_only_retained_minus_full_ctx"] = row["n_query_dedup"] - row["n_query_dedup_full_ctx"]
        for metric in ("mae", "spearman"):
            full, src = f"{metric}_dedup_full_ctx", f"{metric}_dedup"
            difference = f"{metric}_full_ctx_minus_source_only"
            row.update(common.bootstrap_columns(group.assign(**{difference: group[full] - group[src]}),
                                                (difference,)))
        rows.append(row)
    return pd.concat([boundary, pd.DataFrame(rows)], ignore_index=True)


def _antibody_summary(evaluations):
    target = evaluations[evaluations["task_name"].eq(common.VISCOSITY_TASK)]
    disjoint = target[target["eval_regime"].isin(common.ANTIBODY_REGIMES)]
    if disjoint.empty:
        return None
    pair_keys = ["run_name", *PAIR_KEYS[:4]]
    standard = target.loc[target["eval_regime"].eq(common.STUDY_DISJOINT)]
    standard = standard.merge(disjoint[pair_keys].drop_duplicates(), on=pair_keys, how="inner")
    matched = pd.concat([standard, disjoint], ignore_index=True)
    focus = matched[matched["target_study"].eq("SF_S0035")]
    return pd.concat([
        _table_by_task(matched, supplementary=True).assign(
            target_study="ALL_MATCHED_STUDIES", summary_scope="multi_study_clustered",
        ),
        _table_by_task(focus, supplementary=True).assign(
            target_study="SF_S0035", summary_scope="single_study_descriptive_only",
        ),
    ], ignore_index=True)


def _plot_figures(out_dir, table1, factorial, steps, auc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    primary = table1.loc[table1["eval_regime"].eq(common.STUDY_DISJOINT)]
    runs = sorted(primary["run_name"].unique())
    palette = plt.get_cmap("tab20").colors
    colors = {run: palette[i % len(palette)] for i, run in enumerate(runs)}

    def store(fig, axes, stem):
        handles = {}
        for axis in axes.flat:
            labels = axis.get_legend_handles_labels()
            handles.update(zip(labels[1], labels[0]))
        if handles:
            fig.legend(handles.values(), handles.keys(), loc="outside lower center",
                       ncols=min(len(handles), 5), fontsize=7, frameon=False)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight", dpi=300)
        plt.close(fig)

    def panels(tasks, columns=2):
        tasks = sorted(set(tasks)) or [""]
        fig, axes = plt.subplots(len(tasks), columns, squeeze=False, layout="constrained",
                                 figsize=(4.5 * columns, 2.65 * len(tasks) + 0.45))
        return fig, axes, tasks

    def series(axis, df, metric, label, *, x="k", low=None, high=None, style="o-", color=None):
        df = df.sort_values(x).loc[lambda rows: rows[metric].notna()]
        if df.empty:
            return
        xs, ys = (df[col].to_numpy(dtype=float) for col in (x, metric))
        line, = axis.plot(xs, ys, style, label=label, markersize=3, color=color)
        low, high = low or f"{metric}_ci95_lo", high or f"{metric}_ci95_hi"
        if {low, high}.issubset(df):
            lo, hi = (df[col].to_numpy(dtype=float) for col in (low, high))
            if len(xs) == 1:
                axis.vlines(xs, lo, hi, color=line.get_color(), linewidth=1)
            else:
                axis.fill_between(xs, lo, hi, color=line.get_color(), alpha=0.13, linewidth=0)

    def format_axis(axis, *, xlabel, ylabel, task, ticks=(), available=None):
        if available is None:
            available = bool(axis.get_legend_handles_labels()[1])
        if not available:
            axis.text(0.5, 0.5, "No results available", transform=axis.transAxes, ha="center")
        axis.set(title=task, xlabel=xlabel, ylabel=ylabel)
        if len(ticks):
            axis.set_xticks(sorted(set(ticks)))

    for metrics, stem in [
        (("spearman_rho", "mae"), "fig1_kshot_transfer"),
        (("coverage_90", "crps"), "fig3_calibration"),
    ]:
        fig, axes, tasks = panels(primary["task_name"])
        for task, row in zip(tasks, axes):
            subset = primary.loc[primary["task_name"].eq(task)]
            for metric, axis in zip(metrics, row):
                for run, group in subset.groupby("run_name"):
                    series(axis, group, metric, run, color=colors[run])
                format_axis(axis, xlabel="Target observations (K)", ylabel=METRIC_LABELS[metric],
                            task=task, ticks=subset["k"])
                if metric == "coverage_90":
                    axis.axhline(0.9, color="0.45", linestyle=":", linewidth=0.8)
                    axis.set_ylim(0, 1)
        store(fig, axes, stem)

    fig, axes, tasks = panels(primary["task_name"])
    for task, (absolute, contrasts) in zip(tasks, axes):
        subset = factorial.loc[factorial["task_name"].eq(task) & factorial["metric"].eq("spearman_rho")]
        for i, (arm, group) in enumerate(subset.loc[subset["analysis"].eq("arm_absolute")].groupby("term")):
            plotted = group.rename(columns={"ci95_lo": "estimate_ci95_lo", "ci95_hi": "estimate_ci95_hi"})
            series(absolute, plotted, "estimate", arm.replace("_", " "), color=palette[2 * i])
        format_axis(absolute, xlabel="Target observations (K)", ylabel="Spearman ρ", task=task, ticks=subset["k"])

        effects = subset.loc[subset["diff_mean"].notna()].sort_values(["k", "term"])
        positions = np.arange(len(effects))
        for i, term in enumerate(CONTRASTS):
            sel = effects["term"].eq(term).to_numpy()
            if not sel.any():
                continue
            entries = effects.loc[sel]
            color = palette[2 * i]
            contrasts.hlines(positions[sel], entries["diff_ci_low"], entries["diff_ci_high"], color=color)
            contrasts.plot(entries["diff_mean"], positions[sel], "o", color=color, markersize=3,
                           label=term.replace("_", " "))
        contrasts.set_yticks(positions, [f"K={k}" for k in effects["k"]], fontsize=7)
        contrasts.invert_yaxis()
        contrasts.axvline(0, color="0.45", linestyle=":", linewidth=0.8)
        format_axis(contrasts, xlabel="Paired change in Spearman ρ", ylabel="", task=task)
    store(fig, axes, "fig2_ablation_forest")

    fig, axes, tasks = panels(set(steps["task_name"]) | set(auc["task_name"]))
    learner_keys = ["learner", "run_name"]
    learners = sorted(set(steps[learner_keys].itertuples(index=False, name=None))
                      | set(auc[learner_keys].itertuples(index=False, name=None)))
    colors = {key: palette[2 * i % len(palette)] for i, key in enumerate(learners)}
    labels = {key: key[1] if sum(learner == key[0] for learner, _ in learners) > 1 else key[0]
              for key in learners}
    for task, (curve_axis, auc_axis) in zip(tasks, axes):
        task_steps = steps.loc[steps["task_name"].eq(task)]
        task_auc = auc.loc[auc["task_name"].eq(task)]
        curves = [
            dict(learner=learner, run_name=run, acquisition=policy, k=k,
                 **common.bootstrap_columns(group, ("mae",)))
            for (learner, run, policy, k), group in task_steps.groupby([*learner_keys, "acquisition", "k"])
        ]
        if curves:
            for (learner, run, policy), group in pd.DataFrame(curves).groupby([*learner_keys, "acquisition"]):
                key = (learner, run)
                series(curve_axis, group, "mae", f"{labels[key]}, {policy}", color=colors[key],
                       style="o-" if policy == "uncertainty" else "o--")
        for key, group in task_auc.groupby(learner_keys):
            series(auc_axis, group, "diff_mean", labels[key], x="k_max", low="diff_ci_low",
                   high="diff_ci_high", color=colors[key])
        auc_axis.axhline(0, color="0.45", linestyle=":", linewidth=0.8)
        format_axis(curve_axis, xlabel="Acquired observations (K)", ylabel="Fixed-test MAE",
                    task=task, ticks=task_steps["k"])
        format_axis(auc_axis, xlabel="Maximum K", ylabel="MAE AUC difference\nUncertainty − random",
                    task=task, ticks=task_auc["k_max"])
    store(fig, axes, "fig4_active_learning")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--eval-csvs", type=Path, nargs="+")
    ap.add_argument("--al-csv", type=Path, nargs="+")
    ap.add_argument("--al-auc-csv", type=Path, nargs="+")
    ap.add_argument("--audit-csvs", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--primary-run")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    paths = args.eval_csvs or sorted(args.results_dir.rglob("per_split_metrics.csv"))
    step_paths = list(args.al_csv) if args.al_csv else sorted(args.results_dir.rglob("active_learning_per_step.csv"))
    if args.al_auc_csv:
        auc_paths = list(args.al_auc_csv)
    elif args.al_csv:
        auc_paths = [
            sibling for path in args.al_csv
            if (sibling := path.with_name("active_learning_auc_summary.csv")).is_file()
        ]
    else:
        auc_paths = sorted(args.results_dir.rglob("active_learning_auc_summary.csv"))
    if not paths and not step_paths and not auc_paths:
        ap.error("no evaluation or fixed-test active learning CSVs found")

    evaluations = _load_evaluations(paths)
    steps = _load_steps(step_paths)
    auc = _active_learning_auc(steps, auc_paths)
    if evaluations.empty and steps.empty and auc.empty:
        ap.error("no evaluation or active learning rows loaded")
    arm_runs = _arm_runs(evaluations)
    primary_run = _primary_run(evaluations, args.primary_run, arm_runs)
    table1 = _table_by_task(evaluations)
    factorial = _factorial(evaluations, arm_runs)
    tables = {
        "table1_main_by_task_k": table1,
        "table1_overall_by_k": _overall(evaluations),
        "table2_rq2_factorial_ablation": factorial,
        "table3_paired_wilcoxon_vs_baselines": _baseline_tests(evaluations, primary_run),
        "table4_rq4_calibration_and_al": _table4(table1, auc),
    }
    if not evaluations.empty:
        tables["table_s3_all_metrics_by_model_task_k"] = _table_by_task(evaluations, supplementary=True)
    if args.audit_csvs:
        audit_files = sorted({p.resolve() for p in args.audit_csvs if p.is_file()})
    else:
        audits = set()
        if args.eval_csvs:
            for path in paths:
                audits.update(path.parent.rglob("rq5_collision_audit.csv"))
                audits.update(path.parent.rglob("rq5_collisions_per_fold.csv"))
        else:
            audits.update(args.results_dir.rglob("rq5_collision_audit.csv"))
            audits.update(args.results_dir.rglob("rq5_collisions_per_fold.csv"))
        audit_files = sorted({p.resolve() for p in audits if p.is_file()})
    if audit_files:
        tables["table_s5_rq5_collisions_summary"] = _collision_summary(
            audit_files, evaluations,
        )
    antibody = _antibody_summary(evaluations)
    if antibody is not None:
        tables["table_s6_mab_antibody_disjoint"] = antibody
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
    if not args.no_plots:
        _plot_figures(args.out_dir, table1, factorial, steps, auc)
    print(f"Wrote {len(tables)} publication tables to {args.out_dir}")


if __name__ == "__main__":
    main()

