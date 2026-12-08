"""Score equal-weight mixtures of saved PFN predictions on frozen benchmark splits."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.integrate import quad
from scipy.special import erfc

common = importlib.import_module("03_eval_cross_lab_kshot")
from formulation_pfn.bar_distribution import FullSupportBarDistribution


LEVELS = (0.05, 0.5, 0.95)
GEOMETRY = ("borders", "bucket_widths", "bucket_centers")


def _original_cdf(probs, criterion, mean, std):
    borders = mean + std * criterion.borders.numpy().astype(float)[1:-1]
    widths = std * criterion.bucket_widths.numpy().astype(float)
    tail_scales = std * criterion._tail_geometry()[1].numpy().astype(float)
    tail_scales *= np.sqrt(2)
    prefix = np.cumsum(probs, axis=-1)

    def cdf(x, row):
        if x <= borders[0]:
            return probs[row, 0] * erfc((borders[0] - x) / tail_scales[0])
        if x >= borders[-1]:
            return 1 - probs[row, -1] * erfc((x - borders[-1]) / tail_scales[1])
        index = np.searchsorted(borders, x)
        fraction = (x - borders[index - 1]) / widths[index]
        return prefix[row, index - 1] + probs[row, index] * fraction

    return cdf, borders


@torch.inference_mode()
def mixture_predictions(criteria, logits, y_means, y_stds, y_true):
    """Score the mixture density represented by the supplied logits and target scalers."""
    logits = [torch.as_tensor(values, dtype=torch.float32) for values in logits]
    y = torch.as_tensor(y_true, dtype=torch.float32)
    if not logits or not (len(criteria) == len(logits) == len(y_means) == len(y_stds)):
        raise ValueError("Expected one distribution and target scaler per component")
    if not np.isfinite(y_means).all() or not np.isfinite(y_stds).all() or min(y_stds) <= 0:
        raise ValueError("Invalid component target scaler")
    for criterion, values in zip(criteria, logits):
        if values.shape != (len(y), criterion.num_bins) or not torch.isfinite(values).all():
            raise ValueError("Invalid component logits")

    first = criteria[0]
    shared = all(
        mean == y_means[0] and std == y_stds[0]
        and all(torch.equal(getattr(first, key), getattr(criterion, key)) for key in GEOMETRY)
        for criterion, mean, std in zip(criteria, y_means, y_stds)
    )
    if shared:
        mean, std = y_means[0], y_stds[0]
        probs = torch.stack([values.softmax(dim=-1) for values in logits]).mean(dim=0)
        mix = probs.clamp_min(1e-30).log()
        standardized = (y - mean) / std
        q05, q50, q95 = (first.quantiles(mix, LEVELS) * std + mean).numpy().T
        return {
            "mean": (first.mean(mix) * std + mean).numpy(), "std": (first.std(mix) * std).numpy(),
            "q05": q05, "q50": q50, "q95": q95,
            "nll": (first.nll(mix, standardized, reduction="none") + np.log(std)).numpy(),
            "crps": (first.crps(mix, standardized) * std).numpy(),
        }

    means, variances, nlls, bounds, cdfs, knots = [], [], [], [], [], []
    for criterion, values, mean, std in zip(criteria, logits, y_means, y_stds):
        means.append(criterion.mean(values).numpy().astype(float) * std + mean)
        variances.append(criterion.variance(values).numpy().astype(float) * std ** 2)
        nlls.append((criterion.nll(values, (y - mean) / std, reduction="none") + np.log(std)).double())
        bounds.append(criterion.quantiles(values, LEVELS).numpy().astype(float) * std + mean)
        cdf, borders = _original_cdf(values.double().softmax(dim=-1).numpy(), criterion, mean, std)
        cdfs.append(cdf)
        knots.extend(borders)
    mean = np.mean(means, axis=0)
    std = np.sqrt(np.mean(variances + (np.asarray(means) - mean) ** 2, axis=0))
    nll = (np.log(len(logits)) - torch.logsumexp(-torch.stack(nlls), dim=0)).numpy()

    def mix_cdf(x, row):
        return sum(cdf(x, row) for cdf in cdfs) / len(cdfs)

    lower, upper = np.min(bounds, axis=0), np.max(bounds, axis=0)
    quantiles = np.empty_like(lower)
    crps = np.empty(len(y), dtype=float)
    for row, observed in enumerate(np.asarray(y_true, dtype=float)):
        for col, level in enumerate(LEVELS):
            lo, hi = lower[row, col], upper[row, col]
            for _ in range(54):
                mid = lo + (hi - lo) / 2
                if mix_cdf(mid, row) < level:
                    lo = mid
                else:
                    hi = mid
            quantiles[row, col] = lo + (hi - lo) / 2

        # Integrate the squared CDF residual on each interval where its formula is smooth.
        # In particular, this retains the cross terms between component CDFs.
        edges = [-np.inf, *sorted(set(knots) | {observed}), np.inf]
        score = 0.0
        for left, right in zip(edges, edges[1:]):
            indicator = float(left >= observed)
            integral, _ = quad(lambda x: (mix_cdf(x, row) - indicator) ** 2,
                               left, right, epsabs=1e-11, epsrel=1e-10)
            score += integral
        crps[row] = score
    q05, q50, q95 = quantiles.T
    return {"mean": mean, "std": std, "q05": q05, "q50": q50, "q95": q95, "nll": nll, "crps": crps}


def _load_eval(path, sha, stack):
    provenance_path = path / "eval_provenance.json"
    provenance = json.loads(provenance_path.read_bytes())
    if provenance["split_manifest_sha256"] != sha:
        raise ValueError(f"{path}: split manifest SHA-256 differs")
    files = {name: path / name for name in ("logits.npz", "predictions.csv.gz")}
    for name, artifact in files.items():
        if common.sha256_file(artifact) != provenance["artifacts"].get(name):
            raise ValueError(f"{path}: {name} differs from evaluation provenance")
    archive = stack.enter_context(np.load(files["logits.npz"], allow_pickle=False))
    metadata = json.loads(archive["metadata_json"].item())
    if metadata["split_manifest_sha256"] != sha or metadata["folds"] != provenance["folds"]:
        raise ValueError(f"{path}: logits archive disagrees with evaluation provenance")
    predictions = pd.read_csv(files["predictions.csv.gz"], keep_default_na=False,
                              dtype={key: str for key in ("fold", "task_name", "target_study", "query_row_id")})
    if tuple(predictions.columns) != common.PREDICTION_COLUMNS:
        raise ValueError(f"{path}: prediction columns differ from the evaluation schema")
    folds = metadata["folds"]
    prediction_folds = predictions["fold"]
    run_order = prediction_folds[prediction_folds.ne(prediction_folds.shift())].tolist()
    if run_order != [fold["fold"] for fold in folds if fold["status"] == "ok"]:
        raise ValueError(f"{path}: prediction fold order differs from the logits archive")
    criterion = None
    if any(fold["status"] == "ok" for fold in folds):
        criterion = FullSupportBarDistribution(num_bins=len(archive["bucket_widths"]))
        for key in GEOMETRY:
            getattr(criterion, key).copy_(torch.from_numpy(archive[key]))
    groups = {fold: group for fold, group in predictions.groupby("fold", sort=False)}
    return provenance, folds, archive, criterion, groups


def _identity(fold):
    return tuple(fold[key] if key != "eval_regime" else fold.get(key, common.STUDY_DISJOINT)
                 for key in common.FOLD_KEYS)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--benchmark-dir", type=Path, required=True)
    ap.add_argument("--splits-in", type=Path, required=True)
    ap.add_argument("--run-name", default="full_3seed_ensemble")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if len(args.eval_dirs) < 2:
        ap.error("--eval-dirs requires at least two evaluations")
    if args.out_dir.resolve() in {path.resolve() for path in args.eval_dirs}:
        ap.error("--out-dir must differ from the input evaluation directories")

    manifest_bytes = args.splits_in.read_bytes()
    sha = hashlib.sha256(manifest_bytes).hexdigest()
    tasks = common.load_packed_tasks(args.benchmark_dir)
    manifest = common.select_manifest(json.loads(manifest_bytes), tasks, tasks)
    rows, predictions = [], []
    with ExitStack() as stack:
        components = [_load_eval(path, sha, stack) for path in args.eval_dirs]
        order = [_identity(fold) for fold in components[0][1]]
        if any([_identity(fold) for fold in component[1]] != order for component in components[1:]):
            raise ValueError("Input evaluations have different fold ordering")
        ids = {item[0] for item in order}
        splits = [sp for sp in manifest["splits"] if sp["fold"] in ids]
        if [_identity(sp) for sp in splits] != order:
            raise ValueError("Input evaluation fold order differs from the split manifest")

        for index, sp in enumerate(splits):
            task = tasks[sp["task_name"]]
            qry = sp["query_indices"]
            masks = common.query_masks(sp, task)
            row, _ = common.split_record(args.run_name, sp, task, masks=masks)
            row.update(device="cpu", cpu_threads=torch.get_num_threads())
            rows.append(row)
            logits, centers, scales, criteria, unavailable = [], [], [], [], []
            for path, (_, folds, archive, criterion, groups) in zip(args.eval_dirs, components):
                if folds[index]["status"] != "ok":
                    unavailable.append(f"{path}: {folds[index]['status']}")
                    continue
                pred = groups[sp["fold"]]
                if (pred["query_row_id"].tolist() != task.row_ids[qry].tolist()
                        or not np.array_equal(pred["y_true"].to_numpy(dtype=task.y.dtype), task.y[qry])
                        or any(not pred[key].eq(value).all() for key, value in zip(common.FOLD_KEYS, _identity(sp)))):
                    raise ValueError(f"{path}: query rows differ from manifest in fold {sp['fold']}")
                logits.append(archive[f"logits_{index}"].astype(np.float32))
                centers.append(archive[f"y_mean_{index}"].item())
                scales.append(archive[f"y_std_{index}"].item())
                criteria.append(criterion)
            if unavailable:
                row.update(status="error", error_msg="Missing ensemble components: " + " | ".join(unavailable))
                continue
            start = perf_counter()
            pred = mixture_predictions(criteria, logits, centers, scales, task.y[qry])
            row["predict_seconds"] = perf_counter() - start
            if not all(np.isfinite(values).all() for values in pred.values()):
                raise ValueError(f"Nonfinite mixture predictions in fold {sp['fold']}")
            common.finalize_split(row, sp, task, pred, masks=masks)
            predictions.append(common.prediction_frame(row, sp, task, pred, masks))

    common.write_eval_outputs(rows, args.out_dir)
    common.write_predictions(predictions, args.out_dir)
    verification = common.fold_verification(rows, len(splits))
    component_masks = {key: [component[0][key] for component in components]
                       for key in ("mask_target_flag", "mask_study_code")}
    provenance = {
        "run_name": args.run_name, "split_manifest_sha256": sha, "checkpoint_sha256": None,
        "component_checkpoints_sha256": [component[0]["checkpoint_sha256"] for component in components],
        "component_eval_dirs": [str(path.resolve()) for path in args.eval_dirs],
        "script_sha256": common.sha256_file(Path(__file__)), "git_head": common.git_head(),
        "device": "cpu", "device_name": platform.processor() or "cpu", "cpu_threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__),
        **{key: values[0] if len(set(values)) == 1 else None for key, values in component_masks.items()},
        "component_masks": component_masks,
        "folds": [common.fold_metadata(row) for row in rows],
        "artifacts": {"predictions.csv.gz": common.sha256_file(args.out_dir / "predictions.csv.gz")},
        **verification,
    }
    common.write_bytes(args.out_dir / "eval_provenance.json", common.json_bytes(provenance))
    if rows and verification["error"] == len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
