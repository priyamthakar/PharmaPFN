"""Regression, interval calibration, and inference over held-out studies."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def _paired_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yt, yp = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred must have the same shape, got {yt.shape} and {yp.shape}")
    return yt.reshape(-1), yp.reshape(-1)


def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return Spearman rho, or NaN for fewer than two rows or a constant input."""
    yt, yp = _paired_arrays(y_true, y_pred)
    if len(yt) < 2 or np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        return float("nan")
    rho = float(spearmanr(yt, yp).statistic)
    if len(yt) == 2 and np.isfinite(rho):
        return float(np.sign(rho))
    return rho


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return R², or NaN for fewer than two rows or target variance below 1e-12."""
    yt, yp = _paired_arrays(y_true, y_pred)
    if len(yt) < 2 or np.var(yt) < 1e-12:
        return float("nan")
    return float(r2_score(yt, yp))


def _interval_bounds(q05, q95, shape=None) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.asarray(q05, dtype=np.float64), np.asarray(q95, dtype=np.float64)
    if lo.shape != hi.shape or (shape is not None and lo.shape != shape):
        raise ValueError("q05 and q95 must have the same shape and match y_true when provided")
    if np.any(lo > hi + 1e-6):
        raise ValueError("q05 must be <= q95 (allowed rounding tolerance: 1e-6)")
    return lo, np.maximum(hi, lo)


def coverage_90(y_true: np.ndarray, q05: np.ndarray, q95: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    lo, hi = _interval_bounds(q05, q95, yt.shape)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def interval_width_90(q05: np.ndarray, q95: np.ndarray) -> float:
    lo, hi = _interval_bounds(q05, q95)
    return float(np.mean(hi - lo))


def _winkler_scores(yt, lo, hi):
    return hi - lo + 20.0 * (np.maximum(lo - yt, 0.0) + np.maximum(yt - hi, 0.0))


def winkler_90(y_true: np.ndarray, q05: np.ndarray, q95: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    lo, hi = _interval_bounds(q05, q95, yt.shape)
    return float(np.mean(_winkler_scores(yt, lo, hi)))


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    q05: Optional[np.ndarray] = None,
    q95: Optional[np.ndarray] = None,
    crps_values: Optional[np.ndarray] = None,
    nll_values: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute point metrics and optional prediction-interval and distribution scores."""
    yt, yp = _paired_arrays(y_true, y_pred)
    out = {
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "r2": r2(yt, yp),
        "spearman_rho": spearman_rho(yt, yp),
        "coverage_90": float("nan"),
        "interval_width_90": float("nan"),
        "winkler_90": float("nan"),
    }
    if (q05 is None) != (q95 is None):
        raise ValueError("q05 and q95 must be provided together")
    if q05 is not None:
        truth = yt.reshape(np.shape(y_true))
        lo, hi = _interval_bounds(q05, q95, truth.shape)
        out["coverage_90"] = float(np.mean((truth >= lo) & (truth <= hi)))
        out["interval_width_90"] = float(np.mean(hi - lo))
        out["winkler_90"] = float(np.mean(_winkler_scores(truth, lo, hi)))
    if crps_values is not None:
        out["crps"] = float(np.mean(crps_values))
    if nll_values is not None:
        out["nll"] = float(np.mean(nll_values))
    return out


# Keep the evaluation scripts' point and calibration entry point.
regression_and_calibration_metrics = compute_regression_metrics


def _study_means(df: pd.DataFrame, metric_col: str, group_col: str, seed_col: str) -> pd.Series:
    finite = df[metric_col].to_numpy(dtype=np.float64, na_value=np.nan)
    valid = df.loc[np.isfinite(finite)]
    if seed_col in valid:
        seed_means = valid.groupby([group_col, seed_col], observed=True, dropna=False)[metric_col].mean()
        return seed_means.groupby(level=0, observed=True).mean()
    return valid.groupby(group_col, observed=True)[metric_col].mean()


def study_clustered_bootstrap_ci(
    df: pd.DataFrame,
    metric_col: str,
    group_col: str = "target_study",
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float, int]:
    """Average seeds within each study, then bootstrap study means for a 95% CI."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    means = _study_means(df, metric_col, group_col, "seed").to_numpy(dtype=np.float64)
    n = len(means)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ci_low, ci_high = np.quantile(means[idx].mean(axis=1), [0.025, 0.975])
    return float(means.mean()), float(ci_low), float(ci_high), n


def paired_wilcoxon_by_study(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric_col: str,
    group_col: str = "target_study",
    seed_col: str = "seed",
) -> dict:
    """Compute a two-sided signed-rank test on the methods' shared study means."""
    a = _study_means(df_a, metric_col, group_col, seed_col)
    b = _study_means(df_b, metric_col, group_col, seed_col)
    paired = pd.concat({"a": a, "b": b}, axis=1, join="inner")
    paired = paired.loc[np.isfinite(paired).all(axis=1)]
    n = len(paired)
    if n == 0:
        return {
            "n_studies": 0,
            **dict.fromkeys(
                ("mean_a", "mean_b", "mean_diff_a_minus_b", "median_diff_a_minus_b", "statistic", "p_value"),
                float("nan"),
            ),
        }
    diffs = (paired["a"] - paired["b"]).to_numpy()
    statistic, p_value = wilcoxon(diffs, alternative="two-sided") if np.any(diffs) else (0.0, 1.0)
    return {
        "n_studies": n,
        "mean_a": float(paired["a"].mean()),
        "mean_b": float(paired["b"].mean()),
        "mean_diff_a_minus_b": float(np.mean(diffs)),
        "median_diff_a_minus_b": float(np.median(diffs)),
        "statistic": float(statistic),
        "p_value": float(p_value),
    }


def compute_al_auc(ks, values) -> dict[str, float]:
    """Integrate the learning curve and divide by its K span for mean_over_k."""
    ks, values = np.asarray(ks, dtype=np.float64), np.asarray(values, dtype=np.float64)
    if ks.ndim != 1 or values.shape != ks.shape or not len(ks):
        raise ValueError("ks and values must be nonempty one-dimensional arrays of the same length")
    if not np.all(np.isfinite(ks)):
        raise ValueError("ks must be finite")
    order = np.argsort(ks, kind="stable")
    ks, values = ks[order], values[order]
    if np.any(np.diff(ks) == 0):
        raise ValueError("ks must be unique")
    auc = float(trapezoid(values, x=ks))
    mean_over_k = auc / float(ks[-1] - ks[0]) if len(ks) > 1 else float(values[0])
    return {"auc": auc, "mean_over_k": mean_over_k}
