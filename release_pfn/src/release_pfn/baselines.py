"""Conventional baselines on static descriptors and absolute release time."""

import logging

import numpy as np
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def _log_time(t):
    t = np.asarray(t, dtype=float)
    return np.log1p(np.where(np.isfinite(t) & (t >= 0), t, np.nan))


def _source_observations(t, y):
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(t) & (t >= 0) & np.isfinite(y)
    return t, y, valid


def _early_observations(t, y):
    t, y, valid = _source_observations(t, y)
    idx = np.flatnonzero(valid & (t > 0))
    _, first = np.unique(t[idx], return_index=True)
    idx = idx[first]
    return t[idx], y[idx]


class MeanCurveBaseline:
    """Interpolate the mean or median of the populated source time bins."""

    def __init__(self, n_bins=24, statistic="mean", log_unshifted=False):
        if n_bins < 1 or statistic not in {"mean", "median"}:
            raise ValueError("use positive n_bins and statistic='mean' or 'median'")
        self.n_bins = n_bins
        self.statistic = statistic
        self.log_unshifted = log_unshifted

    def predict(self, X_src_form, t_src, y_src, src_curve_ids, X_tgt_form,
                t_tgt_early, y_tgt_early, t_tgt_qry):
        ts, ys, valid = _source_observations(t_src, y_src)
        query = np.nan_to_num(_log_time(t_tgt_qry), nan=0.0)
        if not valid.any():
            return np.zeros_like(query)
        time = _log_time(ts[valid])
        release = ys[valid]
        edges = np.linspace(time.min(), time.max(), self.n_bins + 1)
        bins = np.searchsorted(edges[1:-1], time, side="right")
        aggregate = np.mean if self.statistic == "mean" else np.median
        knots = []
        values = []
        for bin_id in np.unique(bins):
            mask = bins == bin_id
            knots.append(np.mean(time[mask]))
            values.append(aggregate(release[mask]))
        result = np.interp(query, knots, values)
        if self.log_unshifted and np.size(t_tgt_early):
            logger.info("Unshifted source %s curve: %s", self.statistic, result)
        return result


def _weibull(log_params, t):
    tau, beta = np.exp(log_params)
    with np.errstate(divide="ignore"):
        log_power = beta * (np.log(t) - np.log(tau))
    return -np.expm1(-np.exp(np.minimum(log_power, 50.0)))


class MechanisticCurveFitBaseline:
    """Fit a zero-origin Weibull to distinct early target observations."""

    def __init__(self):
        self.mean_curve = MeanCurveBaseline()

    def predict(self, X_src_form, t_src, y_src, src_curve_ids, X_tgt_form,
                t_tgt_early, y_tgt_early, t_tgt_qry):
        early_t, early_y = _early_observations(t_tgt_early, y_tgt_early)
        if early_t.size >= 2:
            src_t, src_y, valid = _source_observations(t_src, y_src)
            use = valid & (src_t > 0)
            pooled_t = src_t[use]
            times = pooled_t if pooled_t.size else early_t
            lower = np.log([max(times.min() / 100, 1e-10), 0.05])
            upper = np.log([max(times.max() * 100, 1e-8), 8.0])
            initial = np.clip(np.log([np.median(times), 1.0]), lower, upper)

            def fit(t, y, start):
                return least_squares(
                    lambda params: _weibull(params, t) - y,
                    start, bounds=(lower, upper),
                )

            try:
                if np.unique(pooled_t).size >= 2:
                    pooled = fit(pooled_t, src_y[use], initial)
                    if pooled.success:
                        initial = pooled.x
                target = fit(early_t, early_y, initial)
                if target.success and np.all(np.isfinite(target.x)):
                    query = np.asarray(t_tgt_qry, dtype=float)
                    query = np.where(np.isfinite(query) & (query >= 0), query, 0.0)
                    return _weibull(target.x, query)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError):
                logger.debug("Weibull fit failed", exc_info=True)
        return self.mean_curve.predict(
            X_src_form, t_src, y_src, src_curve_ids, X_tgt_form,
            t_tgt_early, y_tgt_early, t_tgt_qry,
        )


def _static_time(X, t):
    X = np.asarray(X, dtype=float)
    time = _log_time(t)
    if X.ndim == 1 or X.shape[0] == 1:
        X = np.broadcast_to(X, (time.size, X.shape[-1]))
    return np.column_stack((np.where(np.isfinite(X), X, np.nan), time))


def _target_formulation(X):
    X = np.asarray(X, dtype=float)
    return X[0] if X.ndim == 2 else X


def _ridge_design(train, early, query):
    present = np.isfinite(train)
    counts = present.sum(axis=0)
    sums = np.where(present, train, 0.0).sum(axis=0)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)

    def impute(X):
        return np.where(np.isfinite(X), X, means)

    train = impute(train)
    scaler = StandardScaler().fit(train)
    return tuple((impute(X) - scaler.mean_) / scaler.scale_ for X in (train, early, query))


class RidgeBaseline:
    """Ridge on source and early rows, with a configurable early row weight."""

    def __init__(self, alpha=1.0, early_weight=1.0):
        if alpha <= 0 or early_weight <= 0:
            raise ValueError("alpha and early_weight must be positive")
        self.alpha = alpha
        self.early_weight = early_weight

    def predict(self, X_src_form, t_src, y_src, src_curve_ids, X_tgt_form,
                t_tgt_early, y_tgt_early, t_tgt_qry):
        _, ys, valid = _source_observations(t_src, y_src)
        early_t, early_y = _early_observations(t_tgt_early, y_tgt_early)
        if not np.size(t_tgt_qry):
            return np.empty(0)
        if not valid.any():
            fill = early_y.mean() if early_y.size else 0.0
            return np.full(np.shape(t_tgt_qry), fill)
        X_tgt_form = _target_formulation(X_tgt_form)
        train = _static_time(X_src_form, t_src)[valid]
        early = _static_time(X_tgt_form, early_t)
        query = _static_time(X_tgt_form, t_tgt_qry)
        train, early, query = _ridge_design(train, early, query)
        return self._forecast(train, ys[valid], early, early_y, query)

    def _forecast(self, train, y, early, early_y, query):
        X_fit = np.vstack((train, early))
        y_fit = np.concatenate((y, early_y))
        weights = np.concatenate((np.ones(y.size), np.full(early_y.size, self.early_weight)))
        return Ridge(alpha=self.alpha).fit(X_fit, y_fit, sample_weight=weights).predict(query)


class ResidualRidgeBaseline(RidgeBaseline):
    """Shift source-only Ridge predictions by the shrunk early residual."""

    def _forecast(self, train, y, early, early_y, query):
        model = Ridge(alpha=self.alpha).fit(train, y)
        predicted = model.predict(query)
        k = early_y.size
        if k:
            predicted += (k / (k + 2.0)) * np.mean(early_y - model.predict(early))
        return predicted


def _prefix_features(t, y):
    k = y.size
    if not k:
        return np.array([np.nan, np.nan, np.nan, 0.0])
    t = _log_time(t)
    slope = (y[-1] - y[0]) / (t[-1] - t[0]) if k > 1 else np.nan
    return np.array([t[-1], y[-1], slope, float(k)])


def _append_prefix(X, prefix):
    return np.column_stack((X, np.broadcast_to(prefix, (len(X), prefix.size))))


class _BoostedCurveBaseline:
    def __init__(self, *, n_estimators=100, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def predict(self, X_src_form, t_src, y_src, src_curve_ids, X_tgt_form,
                t_tgt_early, y_tgt_early, t_tgt_qry):
        if not np.size(t_tgt_qry):
            return np.empty(0)
        time, release, valid = _source_observations(t_src, y_src)
        source = _static_time(X_src_form, time)
        curve_ids = np.asarray(src_curve_ids)
        early_t, early_y = _early_observations(t_tgt_early, y_tgt_early)
        k = early_y.size
        blocks, labels = [], []
        for curve in np.unique(curve_ids[valid]):
            rows = np.flatnonzero(valid & (curve_ids == curve) & (time > 0))
            _, first = np.unique(time[rows], return_index=True)
            rows = rows[first]
            if len(rows) < max(3, k + 2):
                continue
            support, future = rows[:k], rows[k:]
            blocks.append(_append_prefix(
                source[future], _prefix_features(time[support], release[support]),
            ))
            labels.append(release[future])
        if not blocks:
            return MeanCurveBaseline().predict(
                X_src_form, t_src, y_src, src_curve_ids, X_tgt_form,
                t_tgt_early, y_tgt_early, t_tgt_qry,
            )
        query = _append_prefix(
            _static_time(_target_formulation(X_tgt_form), t_tgt_qry), _prefix_features(early_t, early_y),
        )
        model = self._estimator()
        model.fit(np.concatenate(blocks), np.concatenate(labels))
        return self._predict_model(model, query)

    def _predict_model(self, model, query):
        return model.predict(query)


class LightGBMBaseline(_BoostedCurveBaseline):
    def _estimator(self):
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=self.n_estimators, random_state=self.random_state,
            min_child_samples=2, verbosity=-1, n_jobs=1,
        )

    def _predict_model(self, model, query):
        return model.booster_.predict(query, num_threads=1)


class XGBoostBaseline(_BoostedCurveBaseline):
    def _estimator(self):
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=self.n_estimators, random_state=self.random_state,
            max_depth=4, tree_method="hist", n_jobs=1,
        )


