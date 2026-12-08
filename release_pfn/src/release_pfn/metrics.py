"""Curve forecast scores and group-level inference."""

from collections.abc import Mapping

import numpy as np
from scipy.stats import wilcoxon


def _time_indices(times, size, *, positive=False):
    if times is None:
        return np.arange(size)
    times = np.asarray(times, dtype=float)
    if times.shape != (size,):
        raise ValueError("times must align with the prediction vectors")
    valid = np.isfinite(times)
    if positive:
        valid &= times > 0
    indices = np.flatnonzero(valid)
    _, first = np.unique(times[indices], return_index=True)
    return indices[first]


def _vectors(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or b.shape != a.shape:
        raise ValueError("expected aligned one-dimensional vectors")
    return a, b


def compute_fda_f2(y_true, y_pred, times=None, *, scale="fraction",
                   ema_85_rule=False, min_points=3):
    """Compute the standard unrounded f2 score in percentage points."""
    if scale not in {"fraction", "percent"}:
        raise ValueError("scale must be 'fraction' or 'percent'")
    if min_points < 1:
        raise ValueError("min_points must be positive")
    true, pred = _vectors(y_true, y_pred)
    idx = _time_indices(times, true.size, positive=True)
    # Compare the threshold in the input dtype so a stored float32 0.85
    # is treated as exactly 85%, preserving the strict crossing rule.
    if ema_85_rule:
        crosses = np.zeros(idx.size, dtype=bool)
        threshold = 0.85 if scale == "fraction" else 85.0
        for values in (y_true, y_pred):
            raw = np.asarray(values)
            cutoff = raw.dtype.type(threshold) if raw.dtype.kind == "f" else threshold
            crosses |= raw[idx] > cutoff
        crossings = np.flatnonzero(crosses)
        if crossings.size:
            idx = idx[:crossings[0] + 1]
        if idx.size < min_points:
            return np.nan
    if not idx.size:
        return np.nan
    factor = 100.0 if scale == "fraction" else 1.0
    mse = np.mean(np.square((true[idx] - pred[idx]) * factor))
    return float(100.0 - 25.0 * np.log10(1.0 + mse))


def monotonicity_violation_rate(y_pred, times=None):
    pred = np.asarray(y_pred, dtype=float)
    if pred.ndim != 1:
        raise ValueError("y_pred must be one-dimensional")
    pred = pred[_time_indices(times, pred.size)]
    if pred.size < 2:
        return 0.0
    return float(np.mean(pred[1:] < pred[:-1] - 1e-6))


def evaluate_curve_predictions(y_true, y_pred, times, *, q05=None, q95=None,
                               crps=None, nll=None, scale="fraction"):
    """Aggregate pointwise scores in the original units and f2 in percent."""
    true, pred = _vectors(y_true, y_pred)
    idx = _time_indices(times, true.size, positive=True)
    residual = true[idx] - pred[idx]
    f2_all = compute_fda_f2(y_true, y_pred, times, scale=scale)
    f2_ema85 = compute_fda_f2(y_true, y_pred, times, scale=scale, ema_85_rule=True)

    def point_mean(values):
        if values is None or not idx.size:
            return np.nan
        values = np.asarray(values, dtype=float)
        if values.ndim == 0:
            return float(values)
        if values.shape != true.shape:
            raise ValueError("pointwise scores must align with y_true")
        return float(np.mean(values[idx]))

    coverage = width = winkler = np.nan
    if (q05 is None) != (q95 is None):
        raise ValueError("provide both q05 and q95")
    if q05 is not None:
        lo, hi = _vectors(q05, q95)
        if lo.shape != true.shape:
            raise ValueError("interval bounds must align with y_true")
        if np.any(hi[idx] < lo[idx]):
            raise ValueError("q95 must be at least q05")
        if idx.size:
            observed, lo, hi = true[idx], lo[idx], hi[idx]
            interval_width = hi - lo
            coverage = float(np.mean((lo <= observed) & (observed <= hi)))
            width = float(np.mean(interval_width))
            penalty = np.maximum(lo - observed, 0) + np.maximum(observed - hi, 0)
            winkler = float(np.mean(interval_width + 20.0 * penalty))

    return {
        "mae": float(np.mean(np.abs(residual))) if idx.size else np.nan,
        "rmse": float(np.sqrt(np.mean(residual ** 2))) if idx.size else np.nan,
        "f2_all": f2_all,
        "f2_ema85": f2_ema85,
        "f2_ema85_eligible": bool(np.isfinite(f2_ema85)),
        "f2_ge_50_rate": float(f2_all >= 50.0),
        "mono_viol_rate": monotonicity_violation_rate(pred[idx]),
        "cov90": coverage,
        "width90": width,
        "winkler90": winkler,
        "crps": point_mean(crps),
        "nll": point_mean(nll),
        "n_points": int(idx.size),
    }


def conformal_f2_lower_bound(cal_b_scores, cal_f2_obs, cal_group_ids,
                             test_b_scores, alpha=0.10):
    """Calibrate with the maximum nonconformity score in each group."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    predicted, observed = _vectors(cal_b_scores, cal_f2_obs)
    groups = np.asarray(cal_group_ids)
    if groups.shape != predicted.shape:
        raise ValueError("cal_group_ids must align with calibration scores")
    scores = predicted - observed
    if not np.all(np.isfinite(scores)):
        raise ValueError("calibration scores must be finite")
    unique, inverse = np.unique(groups, return_inverse=True)
    m = unique.size
    test = np.asarray(test_b_scores, dtype=float)
    if m < int(np.ceil(1.0 / alpha)) - 1:
        return {"q_hat": np.inf, "lower_bounds": np.full_like(test, -np.inf), "valid": False}
    maxima = np.full(m, -np.inf)
    np.maximum.at(maxima, inverse, scores)
    rank = int(np.ceil((1.0 - alpha) * (m + 1)))
    q_hat = float(np.partition(maxima, rank - 1)[rank - 1])
    return {"q_hat": q_hat, "lower_bounds": test - q_hat, "valid": True}


def _group_means(values, group_ids):
    values = np.asarray(values, dtype=float)
    groups = np.asarray(group_ids)
    if values.ndim != 1 or groups.shape != values.shape:
        raise ValueError("values and group_ids must be aligned vectors")
    valid = np.isfinite(values)
    unique, inverse = np.unique(groups[valid], return_inverse=True)
    means = np.bincount(inverse, weights=values[valid]) / np.bincount(inverse)
    return unique, means


def group_clustered_bootstrap_ci(values, group_ids, n_boot=1000, seed=42, alpha=0.05):
    """Return percentile CI endpoints for the equally weighted group mean."""
    if n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("n_boot must be positive and alpha between zero and one")
    _, means = _group_means(values, group_ids)
    if not means.size:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    sampled_means = rng.choice(means, size=(n_boot, means.size)).mean(axis=1)
    return tuple(float(q) for q in np.quantile(sampled_means, [alpha / 2, 1 - alpha / 2]))


def paired_wilcoxon_test(a_by_group: Mapping, b_by_group: Mapping):
    """Compare matched groups after averaging finite, paired curve scores."""
    differences = []
    for group in a_by_group.keys() & b_by_group.keys():
        a, b = np.atleast_1d(a_by_group[group]), np.atleast_1d(b_by_group[group])
        a, b = _vectors(a, b)
        finite = np.isfinite(a) & np.isfinite(b)
        if finite.any():
            differences.append(float(a[finite].mean() - b[finite].mean()))
    if not differences:
        return np.nan, np.nan
    if not np.any(differences):
        return 0.0, 1.0
    result = wilcoxon(differences, alternative="two-sided")
    return float(result.statistic), float(result.pvalue)

