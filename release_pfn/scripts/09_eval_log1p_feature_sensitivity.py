"""Post-hoc inference-time sensitivity: log1p transform of heavy-tailed physical descriptors.

Evaluates a locked ReleasePFN checkpoint on the exact same frozen splits and contexts
after applying log1p to (Polymer_MW, SA-V, Drug_Mw, Drug_TPSA), writing predictions to a
separate sensitivity directory without altering any primary locked artifact.
"""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_pfn import ReleasePFNRegressor, compute_fda_f2, sha256_seed

TRAIN = import_module("02_train_release_pfn")
EVAL = import_module("03_eval_release_pfn")

LOG1P_FEATURES = ("Polymer_MW", "SA-V", "Drug_Mw", "Drug_TPSA")


def transformed_features(dataset, rows, max_formulation_features):
    x_form = dataset.X_form[rows].copy()
    names = list(dataset.feature_names)
    for col in LOG1P_FEATURES:
        if col in names:
            j = names.index(col)
            valid = np.isfinite(x_form[:, j])
            x_form[valid, j] = np.log1p(np.maximum(x_form[valid, j], 0.0))
    pad = max_formulation_features - x_form.shape[1]
    padded = np.pad(x_form, ((0, 0), (0, pad)), constant_values=np.nan)
    return np.column_stack((padded, np.log1p(dataset.time_days[rows])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", choices=TRAIN.DEVICES, default="auto")
    parser.add_argument("--n-mc-samples", type=TRAIN.positive_int, default=32)
    parser.add_argument("--k-values", nargs="+", type=int)
    EVAL.add_benchmark_args(parser)
    args = parser.parse_args()

    t0 = perf_counter()
    device = TRAIN.resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = TRAIN.model_from_config(checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model_state_dict"])
    max_form = checkpoint["config"]["prior"]["max_formulation_features"]
    regressor = ReleasePFNRegressor(model, device=device, max_features=max_form + 1)

    rows = []
    n_splits = 0
    k_filter = set(args.k_values) if args.k_values else None
    for regime, split_idx, split, source, target, src, early, query in EVAL.iter_splits(args):
        if k_filter is not None and int(split["k_early"]) not in k_filter:
            continue
        n_splits += 1
        x_ctx = np.vstack((
            transformed_features(source, src, max_form),
            transformed_features(target, early, max_form),
        ))
        y_ctx = np.concatenate((source.release_frac[src], target.release_frac[early]))
        curves = np.concatenate((source.curve_id[src], target.curve_id[early]))
        groups = np.concatenate((source.group_id[src], target.group_id[early]))
        regressor.fit(x_ctx, y_ctx, curves, groups, split["target_curve_id"], split["target_group_id"])
        times = target.time_days[query]
        y = target.release_frac[query]
        result = regressor.predict_full(
            transformed_features(target, query, max_form), y_qry=y, times_qry=times,
            n_mc_samples=args.n_mc_samples,
            mc_seed=sha256_seed("release-f2", regime, split_idx) % (1 << 63),
        )
        distribution = {key: result[key] for key in ("q05", "q95", "crps", "nll")}
        for variant, pred in (("raw", result["mean"]), ("pava_mono", result["mean_mono"])):
            proxy = float(np.median([
                compute_fda_f2(draw, pred, times, scale="fraction") for draw in result["samples"]
            ]))
            rows.append(EVAL.prediction_row(
                regime, split_idx, split, args.tag, variant, y, pred, times, proxy=proxy,
                distribution=distribution,
                checkpoint_metadata={
                    "training_config_name": checkpoint["config"].get("name", "release_pfn") + "_log1p",
                    "training_arm": checkpoint["arm"],
                    "training_seed": checkpoint["seed"],
                    "checkpoint_step": checkpoint["step"],
                    "is_final_checkpoint": False,
                },
            ))
    EVAL.write_predictions(args.out_dir, args.tag, rows)
    elapsed = perf_counter() - t0
    print(f"Evaluated {n_splits} splits for {args.tag} in {elapsed:.2f}s ({elapsed / max(1, n_splits):.4f}s/split)")


if __name__ == "__main__":
    main()
