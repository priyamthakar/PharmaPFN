"""Score a ReleasePFN checkpoint on the frozen release-curve benchmark splits."""

from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_pfn import (
    ReleasePFNRegressor, compute_fda_f2, evaluate_curve_predictions, load_release_dataset, sha256_seed,
)

TRAIN = import_module("02_train_release_pfn")
BENCHMARKS = ROOT / "data" / "benchmarks"
SPLITS = BENCHMARKS / "eval_splits.json"
METRICS = (
    "mae", "rmse", "spearman", "f2_all", "f2_ema85", "f2_ge_50_rate", "mono_viol_rate",
    "cov90", "width90", "winkler90", "crps", "nll", "mae_clipped",
)
PREDICTION_COLUMNS = (
    "regime", "split_idx", "target_curve_id", "target_group_id", "k_early", "model_tag",
    "curve_variant", *METRICS, "f2_ema85_eligible", "n_points", "b_f2_pred",
    "n_same_group_siblings", "training_arm", "training_seed", "checkpoint_step", "is_final_checkpoint",
    "training_config_name", "training_signature",
)
POINTWISE_COLUMNS = (
    "regime", "split_idx", "target_curve_id", "target_group_id", "k_early", "model_tag",
    "target_row_id", "time_days", "y_true", "pred_raw", "pred_pava_mono",
    "std", "q05", "q50", "q95", "crps", "nll",
)


def add_benchmark_args(parser):
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--benchmarks-dir", type=Path, default=BENCHMARKS)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--regimes", nargs="+")
    parser.add_argument("--max-splits-per-regime", type=TRAIN.positive_int)


def read_splits(path, regimes=None):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if regimes is None:
        return manifest
    unknown = set(regimes) - manifest.keys()
    if unknown:
        raise ValueError(f"Unknown regimes: {', '.join(sorted(unknown))}")
    return {name: manifest[name] for name in regimes}


def load_regime_datasets(records, benchmarks_dir, cache):
    names = {(split.get("target_dataset", "lai_bannigan"),
              split.get("source_dataset", "lai_bannigan")) for split in records}
    if len(names) != 1:
        raise ValueError("A benchmark regime must specify one source and target dataset pair")
    target_name, source_name = names.pop()
    for name in (source_name, target_name):
        if name not in cache:
            cache[name] = load_release_dataset(benchmarks_dir / f"{name}.npz")
    source, target = cache[source_name], cache[target_name]
    if not np.array_equal(source.feature_names, target.feature_names):
        raise ValueError("Source and target formulation features must have the same names and order")
    return source, target


def iter_splits(args, *, all_source=False):
    cache = {}
    for regime, records in read_splits(args.splits, args.regimes).items():
        if not records:
            continue
        source, target = load_regime_datasets(records, args.benchmarks_dir, cache)
        source_index = {int(row_id): i for i, row_id in enumerate(source.row_id)}
        target_index = {int(row_id): i for i, row_id in enumerate(target.row_id)}
        for split_idx, split in enumerate(records[:args.max_splits_per_regime]):
            if all_source:
                eligible = source.curve_id != split["target_curve_id"]
                if split["regime"] == "lodgo":
                    eligible &= source.group_id != split["target_group_id"]
                src = np.flatnonzero(eligible)
                if len(src) != split["all_src_row_ids_count"]:
                    raise ValueError(f"All-source count differs from the manifest for {regime}[{split_idx}]")
            else:
                src = np.array([source_index[i] for i in split["src_row_ids"]], dtype=np.intp)
            early = np.array([target_index[i] for i in split["target_support_row_ids"]], dtype=np.intp)
            query = np.array([target_index[i] for i in split["target_query_row_ids"]], dtype=np.intp)
            yield regime, split_idx, split, source, target, src, early, query


def model_features(dataset, rows, max_formulation_features):
    x_form = dataset.X_form[rows]
    pad = max_formulation_features - x_form.shape[1]
    if pad < 0:
        raise ValueError("Benchmark has more formulation features than the checkpoint supports")
    padded = np.pad(x_form, ((0, 0), (0, pad)), constant_values=np.nan)
    return np.column_stack((padded, np.log1p(dataset.time_days[rows])))


def prediction_row(regime, split_idx, split, tag, variant, y, pred, times, *, proxy=np.nan,
                   distribution=None, checkpoint_metadata=None):
    scores = evaluate_curve_predictions(y, pred, times, scale="fraction", **(distribution or {}))
    scores["mae_clipped"] = evaluate_curve_predictions(
        np.clip(y, 0, 1), pred, times, scale="fraction",
    )["mae"]
    scores["spearman"] = (float(spearmanr(y, pred).statistic)
                          if len(y) >= 2 and np.ptp(y) > 0 and np.ptp(pred) > 0 else np.nan)
    return {
        "regime": regime, "split_idx": split_idx,
        "target_curve_id": split["target_curve_id"], "target_group_id": split["target_group_id"],
        "k_early": split["k_early"], "model_tag": tag, "curve_variant": variant,
        "n_same_group_siblings": split["n_same_group_siblings"],
        "b_f2_pred": proxy, **scores, **(checkpoint_metadata or {}),
    }


def write_predictions(out_dir, tag, rows):
    if not tag or Path(tag).name != tag or tag in {".", ".."}:
        raise ValueError("model tag must be a filename component")
    out_dir.mkdir(exist_ok=True, parents=True)
    path = out_dir / f"{tag}_predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} curve predictions to {path}")


def write_pointwise_predictions(out_dir, tag, rows):
    if not tag or Path(tag).name != tag or tag in {".", ".."}:
        raise ValueError("model tag must be a filename component")
    out_dir.mkdir(exist_ok=True, parents=True)
    path = out_dir / f"{tag}_pointwise.csv.gz"
    with gzip.open(path, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=POINTWISE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} pointwise predictions to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", choices=TRAIN.DEVICES, default="auto")
    parser.add_argument("--n-mc-samples", type=TRAIN.positive_int, default=32)
    parser.add_argument("--seed-salt", type=int, default=0)
    parser.add_argument("--no-save-pointwise", action="store_true")
    add_benchmark_args(parser)
    args = parser.parse_args()

    t0 = perf_counter()
    device = TRAIN.resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = TRAIN.model_from_config(checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model_state_dict"])
    max_form = checkpoint["config"]["prior"]["max_formulation_features"]
    regressor = ReleasePFNRegressor(
        model, device=device, max_features=max_form + 1, seed_salt=args.seed_salt,
    )
    signature = sha256(json.dumps(
        [checkpoint["config"], checkpoint["training_config"]], sort_keys=True,
    ).encode("utf-8")).hexdigest()
    checkpoint_metadata = {
        "training_config_name": checkpoint["config"].get("name", "release_pfn"),
        "training_signature": signature,
        "training_arm": checkpoint["arm"], "training_seed": checkpoint["seed"],
        "checkpoint_step": checkpoint["step"],
        "is_final_checkpoint": checkpoint["step"] == checkpoint["training_config"]["max_steps"],
    }

    rows = []
    pointwise_rows = []
    save_pointwise = not args.no_save_pointwise
    n_splits = 0
    for regime, split_idx, split, source, target, src, early, query in iter_splits(args):
        n_splits += 1
        x_ctx = np.vstack((model_features(source, src, max_form), model_features(target, early, max_form)))
        y_ctx = np.concatenate((source.release_frac[src], target.release_frac[early]))
        curves = np.concatenate((source.curve_id[src], target.curve_id[early]))
        groups = np.concatenate((source.group_id[src], target.group_id[early]))
        regressor.fit(x_ctx, y_ctx, curves, groups, split["target_curve_id"], split["target_group_id"])
        times = target.time_days[query]
        y = target.release_frac[query]
        result = regressor.predict_full(
            model_features(target, query, max_form), y_qry=y, times_qry=times,
            n_mc_samples=args.n_mc_samples,
            mc_seed=sha256_seed("release-f2", regime, split_idx) % (1 << 63),
        )
        # PAVA changes the point forecast. Both rows retain the raw marginal distribution scores.
        distribution = {key: result[key] for key in ("q05", "q95", "crps", "nll")}
        for variant, pred in (("raw", result["mean"]), ("pava_mono", result["mean_mono"])):
            proxy = float(np.median([
                compute_fda_f2(draw, pred, times, scale="fraction") for draw in result["samples"]
            ]))
            rows.append(prediction_row(
                regime, split_idx, split, args.tag, variant, y, pred, times, proxy=proxy,
                distribution=distribution, checkpoint_metadata=checkpoint_metadata,
            ))
        if save_pointwise:
            row_ids = target.row_id[query]
            for i in range(len(query)):
                pointwise_rows.append({
                    "regime": regime, "split_idx": split_idx,
                    "target_curve_id": split["target_curve_id"],
                    "target_group_id": split["target_group_id"],
                    "k_early": split["k_early"], "model_tag": args.tag,
                    "target_row_id": int(row_ids[i]),
                    "time_days": float(times[i]),
                    "y_true": float(y[i]),
                    "pred_raw": float(result["mean"][i]),
                    "pred_pava_mono": float(result["mean_mono"][i]),
                    "std": float(result["std"][i]),
                    "q05": float(result["q05"][i]),
                    "q50": float(result["q50"][i]),
                    "q95": float(result["q95"][i]),
                    "crps": float(result["crps"][i]),
                    "nll": float(result["nll"][i]),
                })
    write_predictions(args.out_dir, args.tag, rows)
    if save_pointwise:
        write_pointwise_predictions(args.out_dir, args.tag, pointwise_rows)
    elapsed = perf_counter() - t0
    print(f"Evaluated {n_splits} splits for {args.tag} in {elapsed:.2f}s ({elapsed / max(1, n_splits):.4f}s/split)")


if __name__ == "__main__":
    main()
