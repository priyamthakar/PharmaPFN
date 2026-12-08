"""Aggregate frozen curve predictions and audit group-level comparisons."""

import argparse
from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd

EVAL = import_module("03_eval_release_pfn")
BASELINES = import_module("04_eval_baselines").MODELS

from release_pfn import (
    ARM_PRESETS, audit_split_leakage, conformal_f2_lower_bound, group_clustered_bootstrap_ci,
    paired_wilcoxon_test, sha256_seed,
)

STRATA = ["regime", "k_early", "curve_variant"]
CURVE_KEY = ["target_group_id", "target_curve_id"]
ARMS = tuple(ARM_PRESETS)
METRICS = EVAL.METRICS
SUMMARY_COLUMNS = STRATA + [
    "model_tag", "metric", "n_curves", "n_groups", "n_eligible_curves", "n_eligible_groups",
    "mean", "ci95_low", "ci95_high",
]
PAIRED_COLUMNS = STRATA + [
    "model_tag", "baseline_tag", "metric", "n_eligible_curves", "n_eligible_groups",
    "model_mean", "baseline_mean", "difference", "ci95_low", "ci95_high", "wilcoxon_statistic",
    "wilcoxon_pvalue",
]
FACTORIAL_COLUMNS = STRATA + [
    "model_family", "training_signature", "training_seed", "checkpoint_step", "metric",
    "n_eligible_curves", "n_eligible_groups", *ARMS, "contrast", "estimate", "ci95_low", "ci95_high",
    "wilcoxon_statistic", "wilcoxon_pvalue",
]


def read_predictions(dirs, manifest):
    paths = sorted({path.resolve() for directory in dirs for path in directory.glob("*_predictions.csv")})
    if not paths:
        raise ValueError("No *_predictions.csv files found in --pred-dirs")
    frames = [pd.read_csv(path, keep_default_na=False, dtype={
        "target_curve_id": str, "target_group_id": str,
    }) for path in paths]
    frame = pd.concat(frames, ignore_index=True).fillna("")
    if frame.duplicated(["regime", "split_idx", "model_tag", "curve_variant"]).any():
        raise ValueError("Predictions contain duplicate regime, split, model and variant rows")
    for row in frame.itertuples(index=False):
        if row.regime not in manifest or not 0 <= row.split_idx < len(manifest[row.regime]):
            raise ValueError(f"Prediction references an unknown split: {row.regime}[{row.split_idx}]")
        split = manifest[row.regime][row.split_idx]
        for name in ("target_group_id", "target_curve_id", "k_early"):
            if getattr(row, name) != split[name]:
                raise ValueError(f"Prediction disagrees with the frozen split on {name}")
    for metric in (*METRICS, "b_f2_pred"):
        frame[metric] = pd.to_numeric(frame.get(metric, pd.Series(np.nan, index=frame.index)), errors="coerce")
        frame.loc[~np.isfinite(frame[metric]), metric] = np.nan
    eligible_ema = frame["f2_ema85_eligible"].astype(str).str.lower().eq("true")
    frame.loc[~eligible_ema, "f2_ema85"] = np.nan
    frame.loc[frame["f2_all"].isna(), "f2_ge_50_rate"] = np.nan
    return frame


def eligibility(values):
    return {"n_eligible_curves": len(values), "n_eligible_groups": values.index.get_level_values(0).nunique()}


def estimate(values, args):
    groups = values.index.get_level_values(0)
    mean = values.groupby(level=0, sort=True).mean().mean()
    low, high = group_clustered_bootstrap_ci(values.to_numpy(), groups, args.n_boot, args.seed)
    return float(mean), low, high


def baseline_tag(tag):
    return tag.removesuffix("_all_source") in BASELINES


def summarize(stratum, by_model, args):
    for tag, data in by_model.items():
        totals = {"n_curves": len(data), "n_groups": data.index.get_level_values(0).nunique()}
        for metric in METRICS:
            values = data[metric].dropna()
            mean, low, high = estimate(values, args)
            yield {**stratum, "model_tag": tag, "metric": metric, **totals, **eligibility(values),
                   "mean": mean, "ci95_low": low, "ci95_high": high}


def paired_stats(stratum, by_model, args):
    for tag, data in by_model.items():
        if baseline_tag(tag):
            continue
        for baseline, reference in by_model.items():
            if not baseline_tag(baseline):
                continue
            for metric in METRICS:
                common = pd.concat([data[metric], reference[metric]], axis=1, keys=["model", "base"],
                                   join="inner").dropna()
                difference, low, high = estimate(common["model"] - common["base"], args)
                means = common.groupby(level=0, sort=True).mean()
                statistic, pvalue = paired_wilcoxon_test(means["model"].to_dict(), means["base"].to_dict())
                yield {**stratum, "model_tag": tag, "baseline_tag": baseline, "metric": metric,
                       **eligibility(common), "model_mean": means["model"].mean(),
                       "baseline_mean": means["base"].mean(), "difference": difference,
                       "ci95_low": low, "ci95_high": high, "wilcoxon_statistic": statistic,
                       "wilcoxon_pvalue": pvalue}


def factorial_stats(stratum, by_model, args):
    candidates = defaultdict(dict)
    for tag, data in by_model.items():
        first = data.iloc[0]
        arm = first.get("training_arm", "")
        if arm not in ARMS or str(first.get("is_final_checkpoint", "")).lower() != "true":
            continue
        if any(data[key].nunique() != 1 for key in (
            "training_arm", "checkpoint_step", "training_seed", "is_final_checkpoint",
            "training_config_name", "training_signature",
        )):
            raise ValueError(f"Inconsistent checkpoint metadata for {tag}")
        family = first["training_config_name"]
        key = family, first["training_signature"], first["training_seed"], first["checkpoint_step"]
        if arm in candidates[key]:
            raise ValueError(f"Multiple final checkpoints for {key} and {arm}")
        candidates[key][arm] = data
    for (family, signature, seed, step), arms in candidates.items():
        if set(arms) != set(ARMS):
            continue
        for metric in METRICS:
            common = pd.concat([arms[arm][metric] for arm in ARMS], axis=1, keys=ARMS,
                               join="inner").dropna()
            generic, kinetics, assay, full = (common[arm] for arm in ARMS)
            arm_means = common.groupby(level=0, sort=True).mean().mean().to_dict()
            contrasts = {
                "kinetics_main": ((kinetics - generic) + (full - assay)) / 2,
                "assay_shift_main": ((assay - generic) + (full - kinetics)) / 2,
                "interaction": (full - assay) - (kinetics - generic),
            }
            for contrast, values in contrasts.items():
                mean, low, high = estimate(values, args)
                group_means = values.groupby(level=0, sort=True).mean()
                zeros = {grp: 0.0 for grp in group_means.index}
                statistic, pvalue = paired_wilcoxon_test(group_means.to_dict(), zeros)
                yield {**stratum, "model_family": family, "training_signature": signature,
                       "training_seed": seed, "checkpoint_step": step,
                       "metric": metric, **eligibility(common), **arm_means, "contrast": contrast,
                       "estimate": mean, "ci95_low": low, "ci95_high": high,
                       "wilcoxon_statistic": statistic, "wilcoxon_pvalue": pvalue}


def group_partitions(frame, seed):
    partitions = {}
    for regime, rows in frame.groupby("regime"):
        groups = sorted(rows["target_group_id"].unique(),
                        key=lambda group: sha256_seed("conformal", seed, regime, group))
        partitions[regime] = frozenset(groups[:len(groups) // 2])
    return partitions


def conformal_audit(stratum, by_model, assigned_calibration):
    for tag, data in by_model.items():
        if baseline_tag(tag):
            continue
        eligible = data.dropna(subset=["b_f2_pred", "f2_all"])
        is_cal = eligible.index.get_level_values(0).isin(assigned_calibration)
        cal, test = eligible[is_cal], eligible[~is_cal]
        cal_groups = cal.index.get_level_values(0)
        test_groups = test.index.get_level_values(0)
        result = conformal_f2_lower_bound(cal["b_f2_pred"], cal["f2_all"], cal_groups, test["b_f2_pred"])
        covered = None
        if result["valid"] and not test.empty:
            covered = test["f2_all"].ge(result["lower_bounds"]).groupby(level=0).all()
        yield {
            **stratum, "model_tag": tag, "alpha": 0.10, "valid": result["valid"],
            "n_calibration_groups": int(cal_groups.nunique()), "n_test_groups": int(test_groups.nunique()),
            "n_calibration_curves": len(cal), "n_test_curves": len(test),
            "calibration_groups": sorted(set(cal_groups)), "test_groups": sorted(set(test_groups)),
            "q_hat": result["q_hat"] if result["valid"] else "inf",
            "group_coverage": float(covered.mean()) if covered is not None else None,
            "test_curves": [
                {"group_id": group, "curve_id": curve, "f2_obs": observed, "b_f2_pred": proxy,
                 "lower_bound": float(bound) if result["valid"] else "-inf"}
                for (group, curve), observed, proxy, bound in zip(
                    test.index, test["f2_all"], test["b_f2_pred"], result["lower_bounds"],
                )
            ],
        }


def leakage_audit(manifest, benchmarks_dir):
    output, cache = {}, {}
    for regime, records in manifest.items():
        if records:
            source, target = EVAL.load_regime_datasets(records, benchmarks_dir, cache)
            output[regime] = audit_split_leakage(target, records, source_ds=source if source is not target else None)
    return output


def completeness_audit(frame, manifest):
    expected_keys = {
        (regime, idx, variant)
        for regime, records in manifest.items()
        for idx in range(len(records))
        for variant in ("raw", "pava_mono")
    }
    report = {"expected_rows_per_model": len(expected_keys), "models": {}, "all_complete": True}
    for tag, rows in frame.groupby("model_tag", sort=True):
        present = set(zip(rows["regime"], rows["split_idx"].astype(int), rows["curve_variant"]))
        missing = len(expected_keys - present)
        complete = missing == 0 and len(present) == len(expected_keys)
        report["models"][tag] = {
            "present_rows": len(present),
            "missing_rows": missing,
            "complete": complete,
            "missing_f2_ema85": int(rows["f2_ema85"].isna().sum()),
            "missing_spearman": int(rows["spearman"].isna().sum()),
        }
        if not complete:
            report["all_complete"] = False
    return report


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=EVAL.SPLITS)
    parser.add_argument("--benchmarks-dir", type=Path, default=EVAL.BENCHMARKS)
    parser.add_argument("--pred-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-boot", type=EVAL.TRAIN.positive_int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    manifest = EVAL.read_splits(args.splits)
    frame = read_predictions(args.pred_dirs, manifest)
    completeness = completeness_audit(frame, manifest)
    if args.require_complete and not completeness["all_complete"]:
        incomplete = {k: v for k, v in completeness["models"].items() if not v["complete"]}
        raise ValueError(f"Incomplete predictions under --require-complete: {incomplete}")
    partitions = group_partitions(frame, args.seed)
    summary, paired, factorial, conformal = [], [], [], []
    for key, stratum_rows in frame.groupby(STRATA, sort=True):
        regime, k_early, variant = key
        stratum = {"regime": regime, "k_early": int(k_early), "curve_variant": variant}
        by_model = {tag: data.set_index(CURVE_KEY).sort_index()
                    for tag, data in stratum_rows.groupby("model_tag", sort=True)}
        if any(data.index.has_duplicates for data in by_model.values()):
            raise ValueError(f"Duplicate curve predictions within {stratum}")
        summary.extend(summarize(stratum, by_model, args))
        paired.extend(paired_stats(stratum, by_model, args))
        factorial.extend(factorial_stats(stratum, by_model, args))
        conformal.extend(conformal_audit(stratum, by_model, partitions[stratum["regime"]]))

    leakage = leakage_audit(manifest, args.benchmarks_dir)
    args.out_dir.mkdir(exist_ok=True, parents=True)
    for name, rows, columns in (
        ("summary_by_regime.csv", summary, SUMMARY_COLUMNS),
        ("paired_stats_vs_baselines.csv", paired, PAIRED_COLUMNS),
        ("factorial_ablation_2x2.csv", factorial, FACTORIAL_COLUMNS),
    ):
        pd.DataFrame(rows, columns=columns).to_csv(args.out_dir / name, index=False)
    write_json(args.out_dir / "conformal_f2_audit.json", conformal)
    write_json(args.out_dir / "leakage_audit.json", leakage)
    write_json(args.out_dir / "completeness_audit.json", completeness)
    if any(not result["valid"] for result in leakage.values()):
        raise ValueError("Frozen splits failed the leakage audit")


if __name__ == "__main__":
    main()
