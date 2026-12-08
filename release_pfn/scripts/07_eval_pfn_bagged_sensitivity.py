"""Exploratory bagged-context sensitivity evaluation for a trained ReleasePFN checkpoint.

Packs deterministic, complementary whole-curve contexts (each <= max_src_rows)
from the eligible source pool in the same sha256-seeded group-stratified order
as `datasets.build_eval_splits`, then scores the equal-weight predictive mixture
(exact mixture mean, log-mean-exp NLL, mixture quantiles, MC CRPS & f2 proxy)
and applies bounded PAVA once after averaging.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.special import logsumexp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_pfn import (
    ReleasePFNRegressor, compute_fda_f2, project_monotonic_release, sha256_seed,
)
from release_pfn.datasets import _curve_rows, _digest

TRAIN = import_module("02_train_release_pfn")
EVAL = import_module("03_eval_release_pfn")


def complementary_source_bags(source, target_curve, target_group, regime,
                              max_src_rows=251, max_bags=8, seed=20261202):
    """Partition eligible whole source curves into deterministic <= max_src_rows bags."""
    rows_by_curve, group_by_curve = _curve_rows(source)
    strata = defaultdict(list)
    for curve, group in group_by_curve.items():
        if curve != target_curve and (regime == "lofo" or group != target_group):
            strata[group].append(curve)
    groups = sorted(strata, key=lambda g: _digest(seed, target_curve, g))
    for g, curves in strata.items():
        curves.sort(key=lambda c: _digest(seed, target_curve, g, c))

    ordered_curves = []
    for round_idx in range(max(map(len, strata.values()), default=0)):
        for g in groups:
            if round_idx < len(strata[g]):
                ordered_curves.append(strata[g][round_idx])

    bags = []
    remaining = list(ordered_curves)
    while remaining and len(bags) < max_bags:
        bag_rows = []
        next_remaining = []
        for curve in remaining:
            rows = rows_by_curve[curve]
            if len(bag_rows) + len(rows) <= max_src_rows:
                bag_rows.extend(rows)
            else:
                next_remaining.append(curve)
        if not bag_rows:
            break
        bags.append(np.asarray(bag_rows, dtype=np.intp))
        remaining = next_remaining
    return bags


def score_mixture_from_bags(bag_results, y_true, times, n_mc_samples, mc_seed):
    """Score an equal-weight predictive mixture across bag marginal predictions."""
    n_bags = len(bag_results)
    means = np.stack([r["mean"] for r in bag_results], axis=0)
    mix_mean = means.mean(axis=0).astype(np.float32)
    mix_mono = project_monotonic_release(mix_mean, times, clip_high=1.0).astype(np.float32)

    # Exact mixture NLL: -log( (1/M) * sum_m exp(-nll_m) )
    bag_nlls = np.stack([r["nll"] for r in bag_results], axis=0).astype(np.float64)
    mix_nll = (-logsumexp(-bag_nlls, axis=0) + np.log(n_bags)).astype(np.float32)

    # Mixture variance via law of total variance: E[Var] + Var[E]
    bag_vars = np.stack([r["std"] ** 2 for r in bag_results], axis=0).astype(np.float64)
    mix_std = np.sqrt(np.maximum(bag_vars.mean(axis=0) + means.astype(np.float64).var(axis=0), 1e-12)).astype(np.float32)

    # Pooled MC draws from the equal-weight mixture for quantiles, CRPS, and f2 proxy.
    pooled = np.concatenate([r["samples"] for r in bag_results], axis=0).astype(np.float64)
    q05, q50, q95 = np.quantile(pooled, [0.05, 0.50, 0.95], axis=0).astype(np.float32)

    # Empirical mixture CRPS via exact sorted-sample identity: E|X - y| - 0.5 E|X - X'|
    n_draws = pooled.shape[0]
    term1 = np.abs(pooled - y_true[None, :]).mean(axis=0)
    sorted_draws = np.sort(pooled, axis=0)
    ranks = (2 * np.arange(1, n_draws + 1) - n_draws - 1)[:, None]
    term2 = (ranks * sorted_draws).sum(axis=0) / (n_draws * n_draws)
    mix_crps = np.maximum(term1 - term2, 0.0).astype(np.float32)

    rng = np.random.default_rng(mc_seed)
    idx = rng.integers(0, n_draws, size=n_mc_samples)
    mix_samples = pooled[idx].astype(np.float32)
    return {
        "mean": mix_mean, "mean_mono": mix_mono, "std": mix_std,
        "q05": q05, "q50": q50, "q95": q95,
        "crps": mix_crps, "nll": mix_nll, "samples": mix_samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", choices=TRAIN.DEVICES, default="auto")
    parser.add_argument("--max-bags", type=TRAIN.positive_int, default=8)
    parser.add_argument("--max-src-rows", type=TRAIN.positive_int, default=251)
    parser.add_argument("--n-mc-samples", type=TRAIN.positive_int, default=32)
    parser.add_argument("--bag-mc-samples", type=TRAIN.positive_int, default=64)
    parser.add_argument("--no-save-pointwise", action="store_true")
    EVAL.add_benchmark_args(parser)
    args = parser.parse_args()

    t0 = perf_counter()
    device = TRAIN.resolve_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = TRAIN.model_from_config(checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model_state_dict"])
    max_form = checkpoint["config"]["prior"]["max_formulation_features"]
    regressor = ReleasePFNRegressor(model, device=device, max_features=max_form + 1)
    signature = sha256(json.dumps(
        [checkpoint["config"], checkpoint["training_config"], {"max_bags": args.max_bags}],
        sort_keys=True,
    ).encode("utf-8")).hexdigest()
    checkpoint_metadata = {
        "training_config_name": checkpoint["config"].get("name", "release_pfn") + f"_bag{args.max_bags}",
        "training_signature": signature,
        "training_arm": checkpoint["arm"], "training_seed": checkpoint["seed"],
        "checkpoint_step": checkpoint["step"],
        "is_final_checkpoint": False,
    }

    rows = []
    pointwise_rows = []
    coverage_stats = defaultdict(lambda: {"n_splits": 0, "bags": [], "row_cov": [], "sib_exposed": []})
    bag_cache = {}
    save_pointwise = not args.no_save_pointwise

    for regime, split_idx, split, source, target, _src, early, query in EVAL.iter_splits(args):
        cache_key = (regime, split["target_curve_id"])
        if cache_key not in bag_cache:
            bag_cache[cache_key] = complementary_source_bags(
                source, split["target_curve_id"], split["target_group_id"], split["regime"],
                max_src_rows=args.max_src_rows, max_bags=args.max_bags,
            )
        bags = bag_cache[cache_key]
        times = target.time_days[query]
        y = target.release_frac[query]
        q_feats = EVAL.model_features(target, query, max_form)

        bag_results = []
        unique_rows = set()
        saw_sibling = False
        for b_idx, b_src in enumerate(bags):
            unique_rows.update(b_src.tolist())
            if np.any(source.group_id[b_src] == split["target_group_id"]):
                saw_sibling = True
            x_ctx = np.vstack((
                EVAL.model_features(source, b_src, max_form),
                EVAL.model_features(target, early, max_form),
            ))
            y_ctx = np.concatenate((source.release_frac[b_src], target.release_frac[early]))
            curves = np.concatenate((source.curve_id[b_src], target.curve_id[early]))
            groups = np.concatenate((source.group_id[b_src], target.group_id[early]))
            regressor.fit(x_ctx, y_ctx, curves, groups, split["target_curve_id"], split["target_group_id"])
            res = regressor.predict_full(
                q_feats, y_qry=y, times_qry=times,
                n_mc_samples=args.bag_mc_samples,
                mc_seed=sha256_seed("release-bag", regime, split_idx, b_idx) % (1 << 63),
            )
            bag_results.append(res)

        mix = score_mixture_from_bags(
            bag_results, y, times, args.n_mc_samples,
            mc_seed=sha256_seed("release-f2-bag", regime, split_idx) % (1 << 63),
        )
        distribution = {key: mix[key] for key in ("q05", "q95", "crps", "nll")}
        for variant, pred in (("raw", mix["mean"]), ("pava_mono", mix["mean_mono"])):
            proxy = float(np.median([
                compute_fda_f2(draw, pred, times, scale="fraction") for draw in mix["samples"]
            ]))
            rows.append(EVAL.prediction_row(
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
                    "time_days": float(times[i]), "y_true": float(y[i]),
                    "pred_raw": float(mix["mean"][i]),
                    "pred_pava_mono": float(mix["mean_mono"][i]),
                    "std": float(mix["std"][i]),
                    "q05": float(mix["q05"][i]), "q50": float(mix["q50"][i]), "q95": float(mix["q95"][i]),
                    "crps": float(mix["crps"][i]), "nll": float(mix["nll"][i]),
                })

        st = coverage_stats[regime]
        st["n_splits"] += 1
        st["bags"].append(len(bags))
        st["row_cov"].append(len(unique_rows) / max(1, split["all_src_row_ids_count"]))
        st["sib_exposed"].append(float(saw_sibling))

    EVAL.write_predictions(args.out_dir, args.tag, rows)
    if save_pointwise:
        EVAL.write_pointwise_predictions(args.out_dir, args.tag, pointwise_rows)
    elapsed = perf_counter() - t0
    summary = {
        "tag": args.tag, "max_bags": args.max_bags, "max_src_rows": args.max_src_rows,
        "elapsed_seconds": elapsed,
        "regimes": {
            reg: {
                "n_splits": st["n_splits"],
                "mean_bags": float(np.mean(st["bags"])),
                "mean_unique_source_row_coverage": float(np.mean(st["row_cov"])),
                "sibling_exposed_fraction": float(np.mean(st["sib_exposed"])),
            }
            for reg, st in coverage_stats.items()
        },
    }
    (args.out_dir / f"{args.tag}_bag_coverage.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
