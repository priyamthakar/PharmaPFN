"""Score conventional release-curve baselines on frozen benchmark splits."""

import argparse
from importlib import import_module

EVAL = import_module("03_eval_release_pfn")

from release_pfn import (
    LightGBMBaseline, MeanCurveBaseline, MechanisticCurveFitBaseline, ResidualRidgeBaseline,
    RidgeBaseline, XGBoostBaseline, project_monotonic_release,
)

MODELS = {
    "mean_curve": MeanCurveBaseline, "mechanistic_fit": MechanisticCurveFitBaseline,
    "ridge": RidgeBaseline, "residual_ridge": ResidualRidgeBaseline,
    "lightgbm": LightGBMBaseline, "xgboost": XGBoostBaseline,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    EVAL.add_benchmark_args(parser)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--all-source", action="store_true")
    args = parser.parse_args()

    suffix = "_all_source" if args.all_source else ""
    models = {name + suffix: MODELS[name]() for name in args.models}
    rows = {tag: [] for tag in models}
    for regime, split_idx, split, source, target, src, early, query in EVAL.iter_splits(
        args, all_source=args.all_source,
    ):
        times, y = target.time_days[query], target.release_frac[query]
        for tag, model in models.items():
            pred = model.predict(
                source.X_form[src], source.time_days[src], source.release_frac[src], source.curve_id[src],
                target.X_form[query[0]], target.time_days[early], target.release_frac[early], times,
            )
            pava = project_monotonic_release(pred, times, clip_high=1.0)
            for variant, values in (("raw", pred), ("pava_mono", pava)):
                rows[tag].append(EVAL.prediction_row(regime, split_idx, split, tag, variant, y, values, times))
    for tag, predictions in rows.items():
        EVAL.write_predictions(args.out_dir, tag, predictions)


if __name__ == "__main__":
    main()
