"""Public APIs for release-curve modeling, data preparation, and evaluation."""

from .bar_distribution import BarDistribution, FullSupportBarDistribution, project_monotonic_release
from .baselines import (
    LightGBMBaseline, MeanCurveBaseline, MechanisticCurveFitBaseline, ResidualRidgeBaseline,
    RidgeBaseline, XGBoostBaseline,
)
from .datasets import ReleaseDataset, audit_split_leakage, build_eval_splits, load_release_dataset, save_release_dataset
from .metrics import (
    compute_fda_f2, conformal_f2_lower_bound, evaluate_curve_predictions,
    group_clustered_bootstrap_ci, monotonicity_violation_rate, paired_wilcoxon_test,
)
from .model import ReleasePFNModel, ReleasePFNRegressor, encode_curve_metadata
from .priors import (
    ARM_PRESETS, EpisodeScaffold, ReleasePriorConfig, build_episode_scaffold,
    generate_release_batch, generate_release_episode, sha256_seed, unshifted_latent_release,
)

__all__ = [
    "FullSupportBarDistribution", "BarDistribution", "project_monotonic_release",
    "ReleasePFNModel", "ReleasePFNRegressor", "encode_curve_metadata",
    "ARM_PRESETS", "EpisodeScaffold", "ReleasePriorConfig", "build_episode_scaffold",
    "generate_release_batch", "generate_release_episode", "sha256_seed", "unshifted_latent_release",
    "ReleaseDataset", "audit_split_leakage", "build_eval_splits", "load_release_dataset",
    "save_release_dataset", "compute_fda_f2", "conformal_f2_lower_bound",
    "evaluate_curve_predictions", "group_clustered_bootstrap_ci", "monotonicity_violation_rate",
    "paired_wilcoxon_test", "LightGBMBaseline", "MeanCurveBaseline",
    "MechanisticCurveFitBaseline", "ResidualRidgeBaseline", "RidgeBaseline", "XGBoostBaseline",
]
