"""Compare acquisition policies on immutable held-out test sets across packed benchmarks."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer

eval_common = importlib.import_module("03_eval_cross_lab_kshot")

from formulation_pfn.datasets import subsample_source_indices, task_fingerprint
from formulation_pfn.metrics import compute_al_auc, compute_regression_metrics, paired_wilcoxon_by_study

POLICIES = ("uncertainty", "random")
STEP_COLUMNS = (
    "task_name", "target_study", "seed", "acquisition", "k", "test_ids_sha256",
    "acquired_row_id", "n_pool_remaining", "n_test", "mae", "rmse", "spearman_rho",
    "coverage_90", "interval_width_90", "winkler_90", "crps", "nll", "learner", "run_name",
)
GAUSSIAN_90 = float(norm.ppf(0.95))


def _ids_digest(ids):
    payload = json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _freeze_episode(task, study, seed, cap):
    salt = eval_common.study_salt(task.name, study, seed)
    src_rng, split_rng, initial_rng, random_rng, tie_rng = (
        np.random.default_rng(part) for part in np.random.SeedSequence(salt).spawn(5)
    )
    source = subsample_source_indices(
        np.flatnonzero(task.study_ids != study), task.study_ids, cap, src_rng,
    )
    target = split_rng.permutation(np.flatnonzero(task.study_ids == study))
    test = tuple(target[:len(target) // 2].tolist())
    pool = tuple(target[len(target) // 2:].tolist())
    initial = int(initial_rng.choice(pool))
    random_order = tuple(random_rng.permutation([i for i in pool if i != initial]).tolist())
    test_ids = task.row_ids[list(test)].tolist()
    src_ids = task.row_ids[source].tolist()
    pool_ids = task.row_ids[list(pool)].tolist()
    assert len(set(src_ids + test_ids + pool_ids)) == len(src_ids) + len(test_ids) + len(pool_ids)
    manifest = {
        "task_name": task.name, "target_study": study, "seed": seed, "study_salt": salt,
        "src_indices": source.tolist(), "test_indices": list(test), "initial_pool_indices": list(pool),
        "initial_index": initial, "random_order_indices": list(random_order),
        "src_ids": src_ids, "test_ids": test_ids, "initial_pool_ids": pool_ids,
        "initial_row_id": str(task.row_ids[initial]),
        "random_order_ids": task.row_ids[list(random_order)].tolist(),
        "test_ids_sha256": _ids_digest(test_ids),
    }
    return manifest, tie_rng


class _TabularLearner:
    def __init__(self, learner, X_source, seed):
        self.learner = learner
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        source = self.imputer.fit_transform(np.where(np.isfinite(X_source), X_source, np.nan))
        self.mean = source.mean(axis=0, dtype=np.float64)
        std = source.std(axis=0, dtype=np.float64)
        self.scale = np.where(std > 1e-4, std, 1.0)

    def _transform(self, X):
        imputed = self.imputer.transform(np.where(np.isfinite(X), X, np.nan))
        return np.clip((imputed - self.mean) / self.scale, -10, 10)

    def fit(self, X, y, **study_metadata):
        train = self._transform(X)
        if self.learner == "gp":
            self.y_mean = y.mean(dtype=np.float64)
            self.y_std = y.std(dtype=np.float64)
            self.y_std = self.y_std if self.y_std > 1e-4 else 1.0
            kernel = ConstantKernel() * Matern(nu=1.5) + WhiteKernel(0.1, (1e-5, 10.0))
            self.model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=1, random_state=self.seed)
            self.model.fit(train, (y - self.y_mean) / self.y_std)
        else:
            self.model = ExtraTreesRegressor(n_estimators=100, random_state=self.seed, n_jobs=1)
            self.model.fit(train, y)

    def _gp_prediction(self, X):
        mean, sd = self.model.predict(self._transform(X), return_std=True)
        return mean * self.y_std + self.y_mean, sd * self.y_std

    def _tree_predictions(self, X):
        query = self._transform(X)
        return np.stack([tree.predict(query) for tree in self.model.estimators_])

    def acquisition_scores(self, X):
        if self.learner == "gp":
            return self._gp_prediction(X)[1]
        return self._tree_predictions(X).std(axis=0)

    def predict_full(self, X, y_test):
        if self.learner == "extratrees":
            trees = self._tree_predictions(X)
            q05, q95 = np.quantile(trees, (0.05, 0.95), axis=0)
            return {"mean": trees.mean(axis=0), "q05": q05, "q95": q95}
        mean, sd = self._gp_prediction(X)
        z = (y_test - mean) / sd
        return {
            "mean": mean, "q05": mean - GAUSSIAN_90 * sd, "q95": mean + GAUSSIAN_90 * sd,
            "crps": sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)),
            "nll": np.log(sd) - norm.logpdf(z),
        }


def _simulate_episode(reg, task, study, frozen, k_max, tie_rng, *, learner="pfn", run_name="pfn"):
    test = np.asarray(frozen["test_indices"], dtype=np.intp)
    test.flags.writeable = False
    y_test = task.y[test]
    X_test = task.X[test]
    acquired_first = frozen["initial_index"]
    first_pred, first_mae = None, None
    rows = []
    for acquisition in POLICIES:
        acquired = [acquired_first]
        pool = [idx for idx in frozen["initial_pool_indices"] if idx != acquired_first]
        for k in range(1, k_max + 1):
            assert len(acquired) == len(set(acquired)) == k
            assert not set(acquired).intersection(test)
            digest = _ids_digest(task.row_ids[test].tolist())
            assert digest == frozen["test_ids_sha256"]
            ctx = frozen["src_indices"] + acquired
            reg.fit(task.X[ctx], task.y[ctx], study_ids=task.study_ids[ctx],
                    target_study_id=study, study_salt=frozen["study_salt"])
            p = reg.predict_full(X_test, y_test=y_test)
            if not all(np.isfinite(v).all() for v in p.values()):
                raise ValueError(f"{task.name}/{study}: nonfinite fixed-test predictions at k={k}")
            metrics = compute_regression_metrics(
                y_test, p["mean"], q05=p["q05"], q95=p["q95"],
                crps_values=p.get("crps"), nll_values=p.get("nll"),
            )
            if k == 1:
                if first_pred is None:
                    first_pred, first_mae = p["mean"].copy(), metrics["mae"]
                else:
                    np.testing.assert_allclose(p["mean"], first_pred, rtol=0, atol=1e-5)
                    np.testing.assert_allclose(metrics["mae"], first_mae, rtol=0, atol=1e-5)
            rows.append({
                "task_name": task.name, "target_study": study, "seed": frozen["seed"],
                "acquisition": acquisition, "k": k, "test_ids_sha256": digest,
                "acquired_row_id": task.row_ids[acquired[-1]], "n_pool_remaining": len(pool),
                "n_test": len(test), **metrics,
                "learner": learner, "run_name": run_name,
            })
            if k < k_max:
                if acquisition == "random":
                    picked = frozen["random_order_indices"][k - 1]
                else:
                    if learner == "pfn":
                        quantiles = reg.predict_quantiles(task.X[pool], qs=(0.05, 0.95))
                        scores = quantiles[:, 1] - quantiles[:, 0]
                    else:
                        scores = reg.acquisition_scores(task.X[pool])
                    if not np.isfinite(scores).all():
                        raise ValueError(f"{task.name}/{study}: nonfinite acquisition scores at k={k}")
                    picked = pool[int(tie_rng.choice(np.flatnonzero(scores == scores.max())))]
                pool.remove(picked)
                acquired.append(picked)
    assert {row["test_ids_sha256"] for row in rows} == {frozen["test_ids_sha256"]}
    return rows


def summarize_auc(steps):
    if "learner" not in steps:
        steps = steps.assign(learner="pfn")
    run_keys = ["learner"] + (["run_name"] if "run_name" in steps else [])
    keys = ["task_name", "target_study", "seed", *run_keys]
    paired = []
    for values, episode in steps.groupby(keys):
        by_policy = {name: grp.sort_values("k") for name, grp in episode.groupby("acquisition")}
        if set(by_policy) != set(POLICIES):
            raise ValueError(f"{values}: both acquisition policies are required")
        if episode["test_ids_sha256"].nunique(dropna=False) != 1 or episode["test_ids_sha256"].isna().any():
            raise ValueError(f"{values}: inconsistent or missing fixed-test hash")
        if episode["n_test"].nunique(dropna=False) != 1 or not episode["n_test"].gt(0).all():
            raise ValueError(f"{values}: inconsistent fixed-test size")
        ks = by_policy[POLICIES[0]]["k"].to_numpy()
        if not np.array_equal(ks, np.arange(1, len(ks) + 1)):
            raise ValueError(f"{values}: each curve must contain consecutive K values from one")
        aucs = {}
        initial = []
        for policy, curve in by_policy.items():
            if not np.array_equal(curve["k"], ks) or not np.isfinite(curve["mae"]).all():
                raise ValueError(f"{values}: incomplete paired MAE curves")
            if curve["acquired_row_id"].isna().any() or not curve["acquired_row_id"].is_unique:
                raise ValueError(f"{values}: each acquisition must have a distinct row ID")
            if not np.all(np.diff(curve["n_pool_remaining"].to_numpy()) == -1):
                raise ValueError(f"{values}: the pool must shrink by one unit per acquisition")
            initial.append((curve["acquired_row_id"].iloc[0], curve["mae"].iloc[0]))
            aucs[f"{policy}_auc"] = compute_al_auc(ks, curve["mae"])["auc"]
        if initial[0][0] != initial[1][0] or abs(initial[0][1] - initial[1][1]) > 1e-5:
            raise ValueError(f"{values}: different K=1 acquisitions or MAEs")
        paired.append({
            **dict(zip(keys, values)), "k_max": int(ks[-1]), **aucs,
            "auc_diff_uncertainty_minus_random": aucs["uncertainty_auc"] - aucs["random_auc"],
        })
    metrics = ("uncertainty_auc", "random_auc", "auc_diff_uncertainty_minus_random")
    pairs = pd.DataFrame(paired, columns=[*keys, "k_max", *metrics])
    fields = list(eval_common.bootstrap_columns(pairs, metrics))
    results = []
    summary_keys = ["task_name", "k_max", *run_keys]
    for values, grp in pairs.groupby(summary_keys):
        test = paired_wilcoxon_by_study(grp.assign(auc=grp["uncertainty_auc"]),
                                        grp.assign(auc=grp["random_auc"]), "auc")
        results.append({
            **dict(zip(summary_keys, values)), "n_studies": test["n_studies"],
            "n_paired_episodes": len(grp), **eval_common.bootstrap_columns(grp, metrics),
            "wilcoxon_statistic": test["statistic"], "wilcoxon_p_value": test["p_value"],
        })
    return pd.DataFrame(results, columns=[
        *summary_keys, "n_studies", "n_paired_episodes", *fields,
        "wilcoxon_statistic", "wilcoxon_p_value",
    ])


def _episode_studies(task, min_rows, k_max):
    counts = pd.Series(task.study_ids).value_counts()
    return sorted(study for study, n in counts.items()
                  if n >= min_rows and (n + 1) // 2 >= k_max and len(task.y) - n >= 20)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--learner", choices=("pfn", "gp", "extratrees"), default="pfn")
    ap.add_argument("--run-name")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--splits-in", type=Path)
    ap.add_argument("--splits-out", type=Path)
    ap.add_argument("--min-study-rows", type=int)
    ap.add_argument("--k-max", type=int)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--max-source-rows", type=int)
    ap.add_argument("--task-filter", nargs="+")
    ap.add_argument("--max-studies", type=int)
    ap.add_argument("--query-chunk-size", type=int, default=256)
    args = ap.parse_args(argv)
    if args.learner == "pfn" and args.checkpoint is None:
        ap.error("--checkpoint is required for the PFN learner")
    run_name = args.run_name or args.learner
    if args.run_name is None and args.learner == "pfn":
        stem = args.checkpoint.stem
        run_name = stem
        if stem in {"best", "latest"} or stem.startswith("step_"):
            run_name = args.checkpoint.parent.name or stem
    settings = {"k_max": 10, "seeds": [42, 43, 44], "max_source_rows": 256, "min_study_rows": 20}
    if args.splits_in:
        manifest_bytes = args.splits_in.read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest.get("schema_version") != "1.0":
            raise ValueError("Unsupported active-learning manifest version")
        if args.task_filter and set(args.task_filter) != set(manifest["task_fingerprints"]):
            raise ValueError("--task-filter differs from the frozen active-learning tasks")
    for key in settings:
        explicit = getattr(args, key)
        if args.splits_in:
            settings[key] = manifest[key]
            if explicit is not None and explicit != settings[key]:
                raise ValueError(f"--{key.replace('_', '-')}={explicit} differs from manifest {key}={settings[key]}")
        elif explicit is not None:
            settings[key] = explicit
    k_max, cap, min_rows, seeds = (settings[key] for key in ("k_max", "max_source_rows", "min_study_rows", "seeds"))
    if min_rows < 20 or cap < 20 or k_max < 1:
        ap.error("min-study-rows and max-source-rows must be at least 20, and k-max must be positive")
    if args.max_studies is not None and args.max_studies < 1:
        ap.error("--max-studies must be positive")
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        ap.error("--seeds must be unique nonnegative integers")

    task_filter = list(manifest["task_fingerprints"]) if args.splits_in else args.task_filter
    tasks = eval_common.select_tasks(eval_common.load_packed_tasks(args.benchmark_dir), task_filter)
    fingerprints = {task.name: task_fingerprint(task) for task in tasks.values()}
    eligible = {name: _episode_studies(task, min_rows, k_max) for name, task in tasks.items()}
    if args.splits_in:
        if manifest["task_fingerprints"] != fingerprints:
            raise ValueError("Active-learning manifest task fingerprints do not match the benchmark")
        episodes = []
        seen = set()
        for frozen in manifest["episodes"]:
            name, study, seed = (frozen[key] for key in ("task_name", "target_study", "seed"))
            key = (name, study, seed)
            if key in seen or study not in eligible.get(name, ()) or seed not in seeds:
                raise ValueError(f"Invalid or repeated active-learning episode {key}")
            expected, tie_rng = _freeze_episode(tasks[name], study, seed, cap)
            if frozen != expected:
                raise ValueError(f"Active-learning episode {key} differs from the frozen selection")
            episodes.append((frozen, tie_rng))
            seen.add(key)
        if args.max_studies is not None:
            requested = {(name, study, seed) for name, studies in eligible.items()
                         for study in studies[:args.max_studies] for seed in seeds}
            if seen != requested:
                raise ValueError("--max-studies differs from the frozen active-learning study selection")
    else:
        episodes = [_freeze_episode(task, study, seed, cap)
                    for name, task in tasks.items() for study in eligible[name][:args.max_studies] for seed in seeds]
        manifest_bytes = eval_common.json_bytes({
            "schema_version": "1.0", **settings, "task_fingerprints": fingerprints,
            "episodes": [frozen for frozen, _ in episodes],
        })
    if args.splits_out:
        eval_common.write_bytes(args.splits_out, manifest_bytes)

    rows = []
    pfn = (
        eval_common.load_regressor(args.checkpoint, query_chunk_size=args.query_chunk_size)
        if episodes and args.learner == "pfn" else None
    )
    for frozen, tie_rng in episodes:
        task = tasks[frozen["task_name"]]
        source = frozen["src_indices"]
        assert len(source) >= 20
        reg = pfn if args.learner == "pfn" else _TabularLearner(args.learner, task.X[source], frozen["seed"])
        rows.extend(_simulate_episode(reg, task, frozen["target_study"], frozen, k_max, tie_rng,
                                      learner=args.learner, run_name=run_name))

    steps = pd.DataFrame(rows, columns=STEP_COLUMNS)
    auc = summarize_auc(steps)
    provenance = {
        "learner": args.learner, "run_name": run_name, **settings,
        "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "checkpoint_sha256": eval_common.sha256_file(args.checkpoint) if args.learner == "pfn" and episodes else None,
        "script_sha256": eval_common.sha256_file(Path(__file__)), "git_head": eval_common.git_head(),
        "n_episodes": len(episodes), "n_steps": len(steps),
    }
    eval_common.write_csv(steps, args.out_dir / "active_learning_per_step.csv")
    eval_common.write_csv(auc, args.out_dir / "active_learning_auc_summary.csv")
    eval_common.write_bytes(args.out_dir / "active_learning_manifest.json", manifest_bytes)
    eval_common.write_bytes(args.out_dir / "al_provenance.json", eval_common.json_bytes(provenance))
    print(f"Wrote {len(steps)} steps from {len(episodes)} paired episodes to {args.out_dir}")


if __name__ == "__main__":
    main()
