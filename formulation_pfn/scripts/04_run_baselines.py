"""Evaluate paired baselines on frozen cross-lab evaluation splits."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPRegressor

eval_common = importlib.import_module("03_eval_cross_lab_kshot")

from formulation_pfn.datasets import get_non_duplicate_query_mask
from formulation_pfn.metrics import compute_regression_metrics, spearman_rho

OPTIONAL_PACKAGES = {
    "XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost",
    "ResidualCatBoost": "catboost",
    "TabICLv2": "tabicl", "MITRAv2": "autogluon.tabular",
}
MODELS = ("DummyMedian", "Ridge", "ResidualRidge", "ExtraTrees", "MLP", "GP", *OPTIONAL_PACKAGES)
FOLD_KEYS = ["task_name", "target_study", "seed", "k", "eval_regime", "fold"]
PREDICTION_COLUMNS = [
    "run_name", *FOLD_KEYS, "query_row_id", "y_true", "y_pred", "std", "q05", "q50", "q95", "crps", "nll",
]
RESULT_COLUMNS = list(dict.fromkeys([
    *eval_common.RESULT_COLUMNS, "n_query_dedup_full_ctx", "n_query_raw_hash_unknown",
    "mae_dedup_full_ctx", "spearman_dedup_full_ctx", "fallback_count", "interval_status",
    "interval_error", "device", "cpu_threads", "source_fit_seconds",
]))
GAUSSIAN_90 = 1.6448536269514722
SHARD_VERSION = 1


def _safe_preprocess(X_tr, X_te, clip=10.0):
    """Median impute and standardize using a variance floor and feature clipping."""
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    train = imp.fit_transform(np.where(np.isfinite(X_tr), X_tr, np.nan))
    query = imp.transform(np.where(np.isfinite(X_te), X_te, np.nan))
    mean = np.mean(train, axis=0, dtype=np.float64)
    std = np.std(train, axis=0, dtype=np.float64)
    scale = np.where(std > 1e-4, std, 1.0)
    return np.clip((train - mean) / scale, -clip, clip), np.clip((query - mean) / scale, -clip, clip)


def _residual_ridge(X_src, y_src, X_sup, y_sup, X_qry, timings):
    start = perf_counter()
    Xs, Xte = _safe_preprocess(X_src, np.vstack([X_sup, X_qry]))
    base = RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(Xs, y_src)
    n = len(X_sup)
    offset, slope, center = 0.0, None, None
    if n:
        support = Xte[:n]
        residual = y_sup - base.predict(support)
        offset = float(residual.mean()) * n / (n + 2.0)
        if n >= 4:
            center = support.mean(axis=0)
            slope = RidgeCV(alphas=np.logspace(0, 4, 9), fit_intercept=False)
            slope.fit(support - center, residual - residual.mean())
    timings["fit_seconds"] = perf_counter() - start
    start = perf_counter()
    query = Xte[n:]
    pred = base.predict(query) + offset
    if slope is not None:
        pred += slope.predict(query - center)
    timings["predict_seconds"] = perf_counter() - start
    return pred


def _tabicl_predict(reg, X):
    levels = [0.05, 0.5, 0.95]
    try:
        parameters = inspect.signature(reg.predict).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "output_type" in parameters and "alphas" in parameters:
        try:
            output = reg.predict(X, output_type=["mean", "quantiles"], alphas=levels)
            pred = _point_predictions(output["mean"], len(X), "TabICLv2")
        except Exception:
            pred = reg.predict(X)
            get_quantiles = lambda: reg.predict(X, output_type="quantiles", alphas=levels)
        else:
            get_quantiles = lambda: output["quantiles"]
    elif "quantiles" in parameters:
        pred = reg.predict(X)
        kwargs = {"quantiles": levels}
        if "output_type" in parameters:
            kwargs["output_type"] = "quantiles"
        get_quantiles = lambda: reg.predict(X, **kwargs)
    else:
        return reg.predict(X), None, "unavailable", ""

    try:
        quantiles = np.asarray(get_quantiles(), dtype=float)
        if (quantiles.shape != (len(X), len(levels)) or not np.isfinite(quantiles).all()
                or (np.diff(quantiles, axis=1) < -1e-6).any()):
            raise ValueError("expected finite ordered q05, q50, q95 for each query")
    except Exception as exc:
        return pred, None, "failed", f"{type(exc).__name__}: {exc}"
    return pred, np.maximum.accumulate(quantiles, axis=1), "ok", ""


def _point_predictions(pred, n_query, model_name):
    pred = np.asarray(pred, dtype=float).reshape(-1)
    if pred.shape != (n_query,) or not np.isfinite(pred).all():
        raise ValueError(f"{model_name} returned invalid point predictions")
    return pred


def _gaussian_scores(y, mean, std):
    z = (y - mean) / std
    pdf = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    crps = std * (z * (2 * ndtr(z) - 1) + 2 * pdf - 1 / np.sqrt(np.pi))
    nll = 0.5 * np.log(2 * np.pi) + np.log(std) + 0.5 * z**2
    return crps, nll


def _mitra_predict(X_train, y_train, X_query, timings):
    from autogluon.tabular import TabularPredictor

    start = perf_counter()
    cols = [f"feature_{i}" for i in range(X_train.shape[1])]
    train = pd.DataFrame(X_train, columns=cols).assign(target=y_train)
    query = pd.DataFrame(X_query, columns=cols)
    with TemporaryDirectory(prefix="formulation-pfn-mitra-") as tmp:
        reg = TabularPredictor(label="target", problem_type="regression", path=str(Path(tmp) / "model"),
                               verbosity=0)
        reg.fit(train_data=train, hyperparameters={"MITRA": {}}, fit_weighted_ensemble=False)
        timings["fit_seconds"] = perf_counter() - start
        start = perf_counter()
        pred = reg.predict(query).to_numpy()
        timings["predict_seconds"] = perf_counter() - start
    return pred


def _make_estimator(name, seed, *, n_jobs=1, tabicl_batch_size=2, device="cpu"):
    if name == "DummyMedian":
        return DummyRegressor(strategy="median")
    if name == "Ridge":
        return RidgeCV(alphas=np.logspace(-1, 4, 12))
    if name == "ExtraTrees":
        return ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=n_jobs, random_state=seed)
    if name == "MLP":
        return MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1.0, max_iter=300,
                            early_stopping=False, random_state=seed)
    if name == "GP":
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                  * Matern(length_scale=1.0, length_scale_bounds=(1e-2, 1e2), nu=1.5)
                  + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 10.0)))
        return GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=1, random_state=seed)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.8,
                            random_state=seed, n_jobs=n_jobs)
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=31,
                             random_state=seed, n_jobs=n_jobs, verbose=-1)
    if name in {"CatBoost", "ResidualCatBoost"}:
        from catboost import CatBoostRegressor
        return CatBoostRegressor(iterations=300, depth=6, learning_rate=0.05, random_seed=seed,
                                 verbose=0, allow_writing_files=False, thread_count=n_jobs)
    if name == "TabICLv2":
        from tabicl import TabICLRegressor
        try:
            settings = inspect.signature(TabICLRegressor.__init__).parameters
        except (TypeError, ValueError):
            settings = {}
        kwargs = dict(device=device, n_estimators=8, batch_size=tabicl_batch_size, random_state=seed)
        return TabICLRegressor(**{
            key: value for key, value in kwargs.items()
            if key in settings and settings[key].kind in {
                inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
            }
        })
    raise ValueError(f"Unknown baseline model: {name}")


def _residual_catboost(X_src, y_src, X_sup, y_sup, X_qry, seed, timings, cache, n_jobs):
    start = perf_counter()
    timings["source_fit_seconds"] = 0.0
    if "model" not in cache:
        reg = _make_estimator("ResidualCatBoost", seed, n_jobs=n_jobs)
        cache["model"] = reg.fit(X_src, y_src)
        timings["source_fit_seconds"] = perf_counter() - start
    reg = cache["model"]
    k = len(y_sup)
    offset = float(np.mean(y_sup - reg.predict(X_sup))) * (k / (k + 2.0)) if k else 0.0
    timings["fit_seconds"] = perf_counter() - start
    start = perf_counter()
    pred = reg.predict(X_qry) + offset
    timings["predict_seconds"] = perf_counter() - start
    return pred


def _fit_predict_baseline(model_name, X_src, y_src, X_sup, y_sup, X_qry, seed, *,
                          timings=None, return_interval=False, return_details=False, y_query=None,
                          n_jobs=1, tabicl_batch_size=2, source_cache=None):
    timings = {} if timings is None else timings
    timings.update(fallback_count=0, interval_status="unavailable", device="cpu")
    if model_name in {"ExtraTrees", "XGBoost", "LightGBM", "CatBoost", "ResidualCatBoost"}:
        timings["cpu_threads"] = n_jobs if n_jobs > 0 else None
    details = dict.fromkeys(("std", "q05", "q50", "q95", "crps", "nll"))
    if model_name == "ResidualRidge":
        pred = _residual_ridge(X_src, y_src, X_sup, y_sup, X_qry, timings)
    elif model_name == "ResidualCatBoost":
        cache = {} if source_cache is None else source_cache
        pred = _residual_catboost(X_src, y_src, X_sup, y_sup, X_qry, seed, timings, cache, n_jobs)
    else:
        start = perf_counter()
        y_ctx = np.concatenate([y_src, y_sup])
        if model_name in {"Ridge", "ExtraTrees", "MLP", "GP"}:
            X_src, transferred = _safe_preprocess(X_src, np.vstack([X_sup, X_qry]))
            X_sup, X_qry = np.split(transferred, [len(X_sup)])
        X_ctx = np.vstack([X_src, X_sup])
        if model_name == "MITRAv2":
            pred = _mitra_predict(X_ctx, y_ctx, X_qry, timings)
        else:
            sync = None
            if model_name == "TabICLv2":
                import torch
                if torch.cuda.is_available():
                    timings["device"] = "cuda"
                    sync = torch.cuda.synchronize
                timings["cpu_threads"] = torch.get_num_threads()
            reg = _make_estimator(model_name, seed, n_jobs=n_jobs, tabicl_batch_size=tabicl_batch_size,
                                  device=timings["device"])
            y_fit = y_ctx
            if model_name == "GP":
                y_fit = y_ctx.astype(np.float64, copy=False)
                y_mean = y_fit.mean()
                y_std = max(float(y_fit.std()), 1e-6)
                y_fit = (y_fit - y_mean) / y_std
            if sync:
                sync()
                start = perf_counter()
            try:
                try:
                    reg.fit(X_ctx, y_fit)
                finally:
                    if sync:
                        sync()
                    timings["fit_seconds"] = perf_counter() - start
                if sync:
                    sync()
                start = perf_counter()
                try:
                    if model_name == "TabICLv2":
                        pred, quantiles, status, error = _tabicl_predict(reg, X_qry)
                        timings.update(interval_status=status, interval_error=error)
                        if quantiles is not None:
                            details.update(zip(("q05", "q50", "q95"), quantiles.T))
                    elif model_name == "GP":
                        pred, std = reg.predict(X_qry, return_std=True)
                        pred, std = pred * y_std + y_mean, std * y_std
                        if std.shape != (len(X_qry),) or not (np.isfinite(std) & (std > 0)).all():
                            raise ValueError("GP returned invalid predictive standard deviations")
                        details.update(std=std, q05=pred - GAUSSIAN_90 * std, q50=pred,
                                       q95=pred + GAUSSIAN_90 * std)
                        if y_query is not None:
                            details["crps"], details["nll"] = _gaussian_scores(y_query, pred, std)
                        timings["interval_status"] = "ok"
                    else:
                        pred = reg.predict(X_qry)
                    if model_name == "MLP":
                        pred = np.asarray(pred, dtype=float)
                        finite = np.isfinite(pred)
                        if not finite.all():
                            timings.update(fallback_count=1, interval_status="fallback",
                                           interval_error="MLP returned non-finite point predictions")
                            pred = np.where(finite, pred, np.median(y_ctx))
                    pred = _point_predictions(pred, len(X_qry), model_name)
                finally:
                    if sync:
                        sync()
                    timings["predict_seconds"] = perf_counter() - start
            except (FloatingPointError, ValueError, RuntimeError) as exc:
                if model_name != "MLP":
                    raise
                timings.update(fallback_count=1, interval_status="fallback",
                               interval_error=f"{type(exc).__name__}: {exc}")
                pred = np.full(len(X_qry), np.median(y_ctx))

    pred = _point_predictions(pred, len(X_qry), model_name)
    if return_details:
        return pred, details
    return (pred, details["q05"], details["q95"]) if return_interval else pred


def _score_fold(row, task, split, src_mask, full_mask, pred, details):
    query = split["query_indices"]
    y = task.y[query]
    row.update(compute_regression_metrics(
        y, pred, q05=details["q05"], q95=details["q95"],
        crps_values=details["crps"], nll_values=details["nll"],
    ))
    for suffix, mask in (("", src_mask), ("_full_ctx", full_mask)):
        if mask.any():
            row[f"mae_dedup{suffix}"] = float(np.mean(np.abs(y[mask] - pred[mask])))
            row[f"spearman_dedup{suffix}"] = spearman_rho(y[mask], pred[mask])
    fields = {key: row[key] for key in ["run_name", *FOLD_KEYS]}
    return pd.DataFrame(dict(fields, query_row_id=task.row_ids[query], y_true=y, y_pred=pred, **details))


def _file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _query_digest(ids):
    payload = json.dumps(sorted(ids), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temp = Path(file.name)
    try:
        write(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _atomic_csv(frame, path):
    compression = "gzip" if path.suffix == ".gz" else None
    _atomic_write(path, lambda temp: frame.to_csv(temp, index=False, compression=compression))


def _atomic_json(data, path):
    _atomic_write(path, lambda temp: temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8"))


def _shard_paths(directory, name):
    return (directory / f"{name}.csv", directory / f"{name}_predictions.csv.gz",
            directory / f"{name}.json")


def _scope(manifest_sha256, splits, tasks):
    folds = {}
    for split in splits:
        task = tasks[split["task_name"]]
        ids = task.row_ids[split["query_indices"]].tolist()
        fold = split["fold"]
        if fold in folds:
            raise ValueError(f"Duplicate manifest fold: {fold}")
        folds[fold] = {
            "key": [split[key] if key != "eval_regime" else split.get(key, eval_common.STUDY_DISJOINT)
                    for key in FOLD_KEYS],
            "n_query": len(ids), "query_ids_sha256": _query_digest(ids),
        }
    return {"manifest_sha256": manifest_sha256, "expected_fold_count": len(folds), "folds": folds}


def _verify_keys(metrics, predictions, name, scope):
    expected = {tuple(item["key"]) for item in scope["folds"].values()}
    actual = set(metrics[FOLD_KEYS].itertuples(index=False, name=None))
    if (len(metrics) != scope["expected_fold_count"] or len(expected) != len(metrics)
            or actual != expected or not metrics["model"].eq(name).all()
            or not metrics["run_name"].eq(name).all()):
        raise ValueError(f"{name}: fold keys or count differ from the manifest selection")
    if not metrics["status"].isin(["ok", "error", "skipped"]).all():
        raise ValueError(f"{name}: invalid split status")
    ok = metrics.loc[metrics["status"].eq("ok")]
    ok_keys = set(ok[FOLD_KEYS].itertuples(index=False, name=None))
    pred_keys = set(predictions[FOLD_KEYS].itertuples(index=False, name=None))
    if (pred_keys != ok_keys or not predictions["run_name"].eq(name).all()
            or predictions.duplicated(["fold", "query_row_id"]).any()
            or not np.isfinite(predictions[["y_true", "y_pred"]].to_numpy(dtype=float)).all()):
        raise ValueError(f"{name}: invalid prediction keys or point values")
    for fold, group in predictions.groupby("fold", sort=False):
        item = scope["folds"][fold]
        if len(group) != item["n_query"] or _query_digest(group["query_row_id"]) != item["query_ids_sha256"]:
            raise ValueError(f"{name}/{fold}: query row IDs differ from the manifest selection")


def _load_shard(directory, name, scope=None, settings=None):
    metrics_path, predictions_path, metadata_path = _shard_paths(directory, name)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    recorded_scope = metadata["scope"]
    if (metadata["version"] != SHARD_VERSION or metadata["model"] != name
            or (scope is not None and recorded_scope != scope)
            or (settings is not None and metadata["settings"] != settings)):
        raise ValueError(f"{name}: shard metadata differs from the requested run")
    for path in (metrics_path, predictions_path):
        if metadata["sha256"][path.name] != _file_digest(path):
            raise ValueError(f"{name}: checksum mismatch for {path.name}")
    id_cols = dict.fromkeys(
        ["model", "run_name", "fold", "task_name", "target_study", "eval_regime", "query_row_id"], str
    )
    metrics = pd.read_csv(metrics_path, dtype=id_cols, keep_default_na=False, na_values=[""])
    predictions = pd.read_csv(predictions_path, dtype=id_cols, keep_default_na=False, na_values=[""])
    missing = set(RESULT_COLUMNS) - set(metrics)
    if missing or list(predictions.columns) != PREDICTION_COLUMNS:
        raise ValueError(f"{name}: unexpected shard schemas (missing split fields: {sorted(missing)})")
    _verify_keys(metrics, predictions, name, recorded_scope)
    return metrics, predictions, metadata


def _write_shard(directory, name, scope, settings, metrics, predictions):
    _verify_keys(metrics, predictions, name, scope)
    metrics_path, predictions_path, metadata_path = _shard_paths(directory, name)
    _atomic_csv(metrics, metrics_path)
    _atomic_csv(predictions, predictions_path)
    metadata = {
        "version": SHARD_VERSION, "model": name, "scope": scope, "settings": settings,
        "sha256": {path.name: _file_digest(path) for path in (metrics_path, predictions_path)},
    }
    _atomic_json(metadata, metadata_path)


def _run_model(name, splits, tasks, settings):
    unavailable = ""
    if name in OPTIONAL_PACKAGES:
        package = OPTIONAL_PACKAGES[name]
        try:
            importlib.import_module(package)
        except Exception as exc:
            unavailable = f"{package} unavailable: {exc}"
            print(f"[SKIP] {name}: {unavailable}", flush=True)

    episodes = defaultdict(list)
    for split in splits:
        key = (split["task_name"], split["target_study"], split["seed"])
        episodes[key].append(split)
    rows, predictions = [], []
    issues = Counter()
    for episode in episodes.values():
        source_cache = {}
        for sp in sorted(episode, key=lambda item: item["k"]):
            task = tasks[sp["task_name"]]
            src, sup, qry = (sp[field] for field in ("src_indices", "support_indices", "query_indices"))
            row, mask = eval_common.split_record(name, sp, task)
            full_mask = get_non_duplicate_query_mask(task, [*src, *sup], qry)
            row.update(
                fallback_count=0, interval_status="unavailable", n_query_dedup_full_ctx=int(full_mask.sum()),
                n_query_raw_hash_unknown=sum(
                    not h or h.startswith("INDETERMINATE:") for h in task.raw_formulation_hashes[qry]
                ),
            )
            if unavailable:
                row.update(status="skipped", error_msg=unavailable)
            else:
                try:
                    pred, details = _fit_predict_baseline(
                        name, task.X[src], task.y[src], task.X[sup], task.y[sup], task.X[qry], sp["seed"],
                        timings=row, return_details=True, y_query=task.y[qry], source_cache=source_cache, **settings,
                    )
                    predictions.append(_score_fold(row, task, sp, mask, full_mask, pred, details))
                except Exception as exc:
                    row.update(status="error", interval_status="unavailable", error_msg=f"{type(exc).__name__}: {exc}")
                message = row.get("error_msg") or row.get("interval_error")
                if message:
                    issues[message] += 1
                    if issues[message] <= 2:
                        label = "Repeated issue" if issues[message] == 2 else "Issue"
                        print(f"[{label}] {name}/{sp['fold']}: {message}", flush=True)
            rows.append(row)

    metrics = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    per_query = (pd.concat(predictions, ignore_index=True).reindex(columns=PREDICTION_COLUMNS)
                 if predictions else pd.DataFrame(columns=PREDICTION_COLUMNS))
    return metrics, per_query


def _completion(metrics):
    rows = []
    for name, group in metrics.groupby("model", sort=False):
        rows.append(dict(model=name, ok=int(group["status"].eq("ok").sum()),
                         error=int(group["status"].eq("error").sum()),
                         skipped=int(group["status"].eq("skipped").sum()),
                         fallback=int(group["fallback_count"].fillna(0).sum()),
                         interval_ok=int(group["interval_status"].eq("ok").sum())))
    return pd.DataFrame(rows)


def _assemble(directory, names, out_dir, scope=None):
    frames, predictions, metadata = [], [], []
    for name in names:
        split_frame, pred_frame, info = _load_shard(directory, name, scope)
        scope = info["scope"]
        frames.append(split_frame)
        if not pred_frame.empty:
            predictions.append(pred_frame)
        metadata.append({key: info[key] for key in ("model", "settings", "sha256")})
    splits = pd.concat(frames, ignore_index=True)
    per_query = (pd.concat(predictions, ignore_index=True)
                 if predictions else pd.DataFrame(columns=PREDICTION_COLUMNS))
    output_keys = ["run_name", "model", "task_name", "k", "eval_regime"]
    metrics = tuple(dict.fromkeys((*eval_common.REGISTERED_METRICS, "nll", "mae_dedup",
                                   "spearman_dedup", "mae_dedup_full_ctx", "spearman_dedup_full_ctx",
                                   "fit_seconds", "predict_seconds", "source_fit_seconds")))
    summary = []
    for values, group in splits.groupby(output_keys):
        ok = group.loc[group["status"].eq("ok")]
        summary.append({
            **dict(zip(output_keys, values)), "n_studies": ok["target_study"].nunique(),
            "n_ok": len(ok), "n_failed": int(group["status"].eq("error").sum()),
            "n_skipped": int(group["status"].eq("skipped").sum()),
            "fallback_count": int(group["fallback_count"].fillna(0).sum()),
            "interval_ok": int(group["interval_status"].eq("ok").sum()),
            "error_msg": " | ".join(sorted(set(group["error_msg"].dropna()) - {""})),
            **eval_common.bootstrap_columns(ok, metrics),
        })
    outputs = {
        "per_split_metrics.csv": splits, "summary_by_task_k.csv": pd.DataFrame(summary),
        "predictions.csv.gz": per_query,
    }
    for filename, frame in outputs.items():
        _atomic_csv(frame, out_dir / filename)
    completion = _completion(splits)
    _atomic_json({
        "version": SHARD_VERSION, "manifest_sha256": scope["manifest_sha256"],
        "expected_fold_count": scope["expected_fold_count"], "models": metadata,
        "completion": completion.to_dict("records"),
        "outputs_sha256": {name: _file_digest(out_dir / name) for name in outputs},
        "residual_catboost_timing": "Source fit is charged once to the first evaluated K of each episode.",
    }, out_dir / "baselines_provenance.json")
    print(completion.to_string(index=False), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path)
    ap.add_argument("--splits-in", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--task-filter", nargs="+")
    ap.add_argument("--max-splits", type=int)
    ap.add_argument("--models", nargs="+", choices=MODELS)
    ap.add_argument("--tabicl-batch-size", type=int, default=2)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="Reuse shards with all expected folds and valid checksums.")
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--shard-dir", type=Path, help="Write model shards only to this directory.")
    modes.add_argument("--merge-shards", type=Path, help="Verify and assemble model shards from this directory.")
    args = ap.parse_args(argv)
    if args.max_splits is not None and args.max_splits < 1:
        ap.error("--max-splits must be positive")
    if args.tabicl_batch_size < 1 or (args.n_jobs != -1 and args.n_jobs < 1):
        ap.error("--tabicl-batch-size must be positive and --n-jobs must be positive or -1")
    if (args.benchmark_dir is None) != (args.splits_in is None):
        ap.error("--benchmark-dir and --splits-in must be supplied together")
    if args.out_dir is None and args.shard_dir is None:
        ap.error("--out-dir is required when assembling results")

    scope = None
    if args.splits_in is not None:
        tasks = eval_common.load_packed_tasks(args.benchmark_dir)
        selected = eval_common.select_tasks(tasks, args.task_filter)
        manifest_bytes = args.splits_in.read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
        splits = eval_common.select_manifest(manifest, tasks, selected)["splits"][:args.max_splits]
        if not splits:
            ap.error("no folds in the manifest selection")
        scope = _scope(hashlib.sha256(manifest_bytes).hexdigest(), splits, selected)

    if args.merge_shards is not None:
        if scope is None and (args.task_filter or args.max_splits is not None):
            ap.error("merge selection filters require --benchmark-dir and --splits-in")
        names = args.models or [
            name for name in MODELS if any(path.exists() for path in _shard_paths(args.merge_shards, name))
        ]
        if not names:
            ap.error(f"no model shards in {args.merge_shards}")
        _assemble(args.merge_shards, dict.fromkeys(names), args.out_dir, scope)
        return

    if scope is None:
        ap.error("--benchmark-dir and --splits-in are required to run baselines")
    directory = args.shard_dir if args.shard_dir is not None else args.out_dir / "shards"
    names = dict.fromkeys(args.models or MODELS)
    settings = {"n_jobs": args.n_jobs, "tabicl_batch_size": args.tabicl_batch_size}
    for name in names:
        if args.resume:
            try:
                metrics, _, _ = _load_shard(directory, name, scope, settings)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"[RUN] {name}: no reusable shard ({exc})", flush=True)
            else:
                print(f"[RESUME] {name}: verified {len(metrics)} completed folds", flush=True)
                if args.shard_dir is not None:
                    print(_completion(metrics).to_string(index=False), flush=True)
                continue
        metrics, predictions = _run_model(name, splits, selected, settings)
        _write_shard(directory, name, scope, settings, metrics, predictions)
        if args.shard_dir is not None:
            print(_completion(metrics).to_string(index=False), flush=True)
    if args.shard_dir is None:
        _assemble(directory, names, args.out_dir, scope)


if __name__ == "__main__":
    main()
