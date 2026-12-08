"""Evaluate cross-study K-shot transfer across packed pharmaceutical formulation benchmarks."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__" and "--freeze-only" in sys.argv[1:]:
    # Import the standalone data module without running the package's eager model imports.
    spec = importlib.util.spec_from_file_location("_freeze_datasets", ROOT / "src/formulation_pfn/datasets.py")
    datasets = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = datasets
    spec.loader.exec_module(datasets)
else:
    from formulation_pfn import datasets
    from formulation_pfn.metrics import (
        compute_regression_metrics,
        spearman_rho,
        study_clustered_bootstrap_ci,
    )

audit_manifest_collisions = datasets.audit_manifest_collisions
get_non_duplicate_query_mask = datasets.get_non_duplicate_query_mask
load_packed_tasks = datasets.load_packed_tasks
make_antibody_disjoint_splits = datasets.make_antibody_disjoint_splits
make_cross_lab_kshot_splits = datasets.make_cross_lab_kshot_splits
validate_split_manifest = datasets.validate_split_manifest

VISCOSITY_TASK = "mabvisc_log10_cp_by_source"
STUDY_DISJOINT = "study_disjoint"
ANTIBODY_REGIMES = {"unseen_antibody_zero_shot", "target_antibody_adaptation"}
REGISTERED_METRICS = (
    "spearman_rho", "mae", "rmse", "r2", "coverage_90", "interval_width_90", "winkler_90", "crps",
)
RESULT_COLUMNS = (
    "run_name", "model", "fold", "task_name", "target_study", "k", "seed", "eval_regime",
    "n_src", "n_support", "n_query", "n_query_dedup", "status", "error_msg",
    "fit_seconds", "predict_seconds", "mae", "rmse", "r2", "spearman_rho",
    "coverage_90", "interval_width_90", "winkler_90", "crps", "nll", "mae_dedup",
    "spearman_dedup", "n_query_dedup_full_ctx", "n_query_raw_hash_unknown",
    "mae_dedup_full_ctx", "spearman_dedup_full_ctx", "fallback_count", "interval_status",
    "device", "cpu_threads",
)
SUMMARY_METRICS = (*REGISTERED_METRICS, "nll", "mae_dedup", "spearman_dedup",
                   "mae_dedup_full_ctx", "spearman_dedup_full_ctx")
FOLD_KEYS = ("fold", "task_name", "target_study", "k", "seed", "eval_regime")
PREDICTION_COLUMNS = (
    "run_name", "task_name", "target_study", "seed", "k", "eval_regime", "fold",
    "query_row_id", "y_true", "y_pred", "std", "q05", "q50", "q95", "crps", "nll",
    "is_raw_dup_source", "is_raw_dup_context", "raw_hash_known",
)


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        yield temp_path
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_csv(frame, path, *, compression=None):
    with atomic_path(path) as tmp:
        frame.to_csv(tmp, index=False, compression=compression)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")


def write_bytes(path, payload):
    with atomic_path(path) as tmp:
        tmp.write_bytes(payload)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def select_tasks(tasks, task_filter, *, antibody_disjoint=False):
    if antibody_disjoint:
        if task_filter and set(task_filter) != {VISCOSITY_TASK}:
            raise ValueError(f"Antibody-disjoint evaluation only supports {VISCOSITY_TASK}")
        if VISCOSITY_TASK not in tasks:
            raise ValueError(f"Missing packed task {VISCOSITY_TASK}")
        return {VISCOSITY_TASK: tasks[VISCOSITY_TASK]}
    if not task_filter:
        if not tasks:
            raise ValueError("No packed benchmark tasks found")
        return dict(tasks)
    missing = [name for name in task_filter if name not in tasks]
    if missing:
        raise ValueError(f"Unknown task(s) in --task-filter: {missing}; available: {sorted(tasks)}")
    return {name: tasks[name] for name in dict.fromkeys(task_filter)}


def select_manifest(manifest, tasks, selected_tasks):
    validate_split_manifest(manifest, tasks)
    selected = {
        **manifest,
        "task_fingerprints": {
            name: digest for name, digest in manifest["task_fingerprints"].items()
            if name in selected_tasks
        },
        "splits": [sp for sp in manifest["splits"] if sp["task_name"] in selected_tasks],
    }
    for sp in selected["splits"]:
        task = selected_tasks[sp["task_name"]]
        src, support, query = (
            set(task.row_ids[sp[key]]) for key in ("src_indices", "support_indices", "query_indices")
        )
        if src & support or src & query or support & query:
            raise ValueError(f"{sp['fold']}: row IDs overlap across split boundaries")
        regime = sp.get("eval_regime", STUDY_DISJOINT)
        if regime == STUDY_DISJOINT:
            continue
        expected = "target_antibody_adaptation" if sp["k"] else "unseen_antibody_zero_shot"
        if regime != expected:
            raise ValueError(f"{sp['fold']}: invalid evaluation regime {regime!r}")
        if task.antibody_ids is None:
            raise ValueError(f"{sp['fold']}: antibody-disjoint evaluation requires antibody IDs")
        target = task.antibody_ids[task.study_ids == sp["target_study"]]
        source = task.antibody_ids[sp["src_indices"]]
        if np.isin(source, target[target != ""]).any():
            raise ValueError(f"{sp['fold']}: source shares a known target antibody")
    return selected


def study_salt(task_name, target_study, seed):
    key = json.dumps([task_name, target_study, int(seed)], ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little")


def load_regressor(checkpoint, query_chunk_size=256, *, mask_target_flag=False, mask_study_code=False):
    import torch
    from formulation_pfn.model import FormulationPFNModel, FormulationPFNRegressor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ckpt["config"]
    model = FormulationPFNModel(**{
        field: int(cfg["model"][field])
        for field in ("d_model", "num_layers", "num_heads", "d_ff", "num_bins")
    })
    model.load_state_dict(ckpt["model"])
    return FormulationPFNRegressor(
        model, device=device, max_features=int(cfg["prior"]["max_features"]),
        query_chunk_size=query_chunk_size,
        mask_target_flag=mask_target_flag, mask_study_code=mask_study_code,
    )


def query_masks(sp, task):
    qry = sp["query_indices"]
    src, support = (np.asarray(sp[key], dtype=np.intp) for key in ("src_indices", "support_indices"))
    ctx = np.concatenate((src, support))
    mask = get_non_duplicate_query_mask(task, sp["src_indices"], qry)
    full_ctx = get_non_duplicate_query_mask(task, ctx, qry)
    known = np.asarray([datasets._known_raw_hash(h) for h in task.raw_formulation_hashes[qry]], dtype=bool)
    return mask, full_ctx, known


def split_record(run_name, sp, task, *, masks=None):
    mask, full_ctx, known = query_masks(sp, task) if masks is None else masks
    row = {
        "run_name": run_name, "model": run_name,
        **{key: sp[key] for key in ("fold", "task_name", "target_study", "k", "seed")},
        "eval_regime": sp.get("eval_regime", STUDY_DISJOINT),
        "n_src": len(sp["src_indices"]), "n_support": len(sp["support_indices"]),
        "n_query": len(mask), "n_query_dedup": int(mask.sum()),
        "n_query_dedup_full_ctx": int(full_ctx.sum()), "n_query_raw_hash_unknown": int((~known).sum()),
        "status": "ok", "error_msg": "",
        "fallback_count": 0, "interval_status": "unavailable", "device": "", "cpu_threads": None,
    }
    return row, mask


def score_split(y, pred, mask, **kwargs):
    metrics = compute_regression_metrics(y, pred, **kwargs)
    if mask.any():
        yt, yp = y[mask], pred[mask]
        metrics["mae_dedup"] = float(np.mean(np.abs(yt - yp)))
        metrics["spearman_dedup"] = spearman_rho(yt, yp)
    return metrics


def bootstrap_columns(df, metrics, group_col="target_study"):
    row = {}
    for metric in metrics:
        mean, lo, hi, n = study_clustered_bootstrap_ci(df, metric, group_col=group_col)
        row.update({metric: mean, f"{metric}_ci95_lo": lo, f"{metric}_ci95_hi": hi,
                    f"{metric}_n_studies": n})
    return row


def prediction_frame(row, sp, task, pred, masks):
    qry = sp["query_indices"]
    source, full_ctx, known = masks
    return pd.DataFrame({
        **{key: row[key] for key in ("run_name", *FOLD_KEYS)},
        "query_row_id": task.row_ids[qry], "y_true": task.y[qry], "y_pred": pred["mean"],
        **{key: pred[key] for key in ("std", "q05", "q50", "q95", "crps", "nll")},
        "is_raw_dup_source": ~source, "is_raw_dup_context": ~full_ctx, "raw_hash_known": known,
    }, columns=PREDICTION_COLUMNS)


def finalize_split(row, sp, task, pred, *, masks=None):
    y = task.y[sp["query_indices"]]
    source, full_ctx, _ = query_masks(sp, task) if masks is None else masks
    row.update(score_split(y, pred["mean"], source, q05=pred.get("q05"), q95=pred.get("q95"),
                           crps_values=pred.get("crps"), nll_values=pred.get("nll")))
    if full_ctx.any():
        residual = y[full_ctx] - pred["mean"][full_ctx]
        row.update(mae_dedup_full_ctx=float(np.abs(residual).mean()),
                   spearman_dedup_full_ctx=spearman_rho(y[full_ctx], pred["mean"][full_ctx]))
    row["interval_status"] = "ok" if pred.get("q05") is not None else "unavailable"
    return row


def summarize_by_task_k(df):
    df = df.reindex(columns=RESULT_COLUMNS)
    keys = ["run_name", "model", "task_name", "k", "eval_regime"]
    summaries = []
    for values, group in df.groupby(keys, sort=True):
        ok = group[group["status"] == "ok"]
        summaries.append({
            **dict(zip(keys, values)),
            "n_studies": ok["target_study"].nunique(),
            "n_ok": len(ok), "n_failed": int(group["status"].eq("error").sum()),
            "n_skipped": int(group["status"].eq("skipped").sum()),
            "error_msg": " | ".join(sorted(set(group.loc[group["status"] != "ok", "error_msg"].dropna()) - {""})),
            **bootstrap_columns(ok, SUMMARY_METRICS),
        })
    summary_cols = list(bootstrap_columns(df.iloc[:0], SUMMARY_METRICS))
    columns = keys + ["n_studies", "n_ok", "n_failed", "n_skipped", "error_msg", *summary_cols]
    return pd.DataFrame(summaries, columns=columns)


def write_eval_outputs(rows, out_dir):
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    available = df["status"].eq("ok") & df["coverage_90"].notna()
    df.loc[available, "interval_status"] = "ok"
    summary = summarize_by_task_k(df)
    write_csv(df, out_dir / "per_split_metrics.csv")
    write_csv(summary, out_dir / "summary_by_task_k.csv")
    print(f"Wrote {len(df)} split results and {len(summary)} summaries to {out_dir}")


write_outputs = write_eval_outputs


def write_predictions(frames, out_dir):
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=PREDICTION_COLUMNS)
    write_csv(predictions, out_dir / "predictions.csv.gz", compression="gzip")


def fold_metadata(row):
    return {key: row[key] for key in (*FOLD_KEYS, "status")}


def fold_verification(rows, expected):
    counts = {status: sum(row["status"] == status for row in rows) for status in ("ok", "error", "skipped")}
    finite = {key: sum(bool(np.isfinite(row.get(key, np.nan))) for row in rows) for key in SUMMARY_METRICS}
    print(f"Folds {len(rows)}/{expected} | ok {counts['ok']} | error {counts['error']} | skipped {counts['skipped']}")
    return {"expected_folds": expected, "actual_folds": len(rows), **counts, "finite_metric_counts": finite}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--run-name", default="FormulationPFN")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--splits-out", type=Path)
    ap.add_argument("--splits-in", type=Path)
    ap.add_argument("--ks", type=int, nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--min-study-rows", type=int, default=15)
    ap.add_argument("--max-source-rows", type=int)
    ap.add_argument("--query-chunk-size", type=int, default=256)
    ap.add_argument("--task-filter", nargs="+")
    ap.add_argument("--antibody-disjoint", action="store_true")
    ap.add_argument("--audit-out", type=Path)
    ap.add_argument("--freeze-only", action="store_true")
    ap.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--save-logits", action="store_true")
    ap.add_argument("--mask-study-code", action="store_true")
    ap.add_argument("--mask-target-flag", action="store_true")
    ap.add_argument("--fail-on-error", action="store_true")
    args = ap.parse_args(argv)
    if args.freeze_only and not args.splits_out:
        ap.error("--freeze-only requires --splits-out")
    if not args.freeze_only and (not args.checkpoint or not args.out_dir):
        ap.error("--checkpoint and --out-dir are required for evaluation")
    out_dir = args.out_dir or args.splits_out.parent

    tasks = load_packed_tasks(args.benchmark_dir)
    selected = select_tasks(tasks, args.task_filter, antibody_disjoint=args.antibody_disjoint)
    settings = dict(ks=args.ks or [0, 1, 3, 5, 10], seeds=args.seeds or [42, 43, 44],
                    max_source_rows=256 if args.max_source_rows is None else args.max_source_rows,
                    min_study_rows=args.min_study_rows)
    if args.splits_in:
        input_bytes = args.splits_in.read_bytes()
        manifest = json.loads(input_bytes)
        for key in ("ks", "seeds", "max_source_rows"):
            explicit = getattr(args, key)
            if key == "ks" and explicit is not None:
                explicit = sorted(explicit)
            if explicit is not None and explicit != manifest.get(key):
                raise ValueError(f"--{key.replace('_', '-')}={explicit} differs from manifest {key}={manifest.get(key)}")
    elif args.antibody_disjoint:
        manifest, audit = make_antibody_disjoint_splits(selected[VISCOSITY_TASK], **settings)
        manifest["antibody_disjoint_audit"] = audit
        for sp in manifest["splits"]:
            sp["eval_regime"] = "target_antibody_adaptation" if sp["k"] else "unseen_antibody_zero_shot"
    else:
        manifest = make_cross_lab_kshot_splits(selected, **settings)
        for sp in manifest["splits"]:
            sp["eval_regime"] = STUDY_DISJOINT

    original_manifest = manifest
    manifest = select_manifest(original_manifest, tasks, selected)
    splits = manifest["splits"]
    if args.antibody_disjoint and any(sp.get("eval_regime") not in ANTIBODY_REGIMES for sp in splits):
        ap.error("--antibody-disjoint requires an antibody-disjoint manifest when using --splits-in")

    audit_out = args.audit_out or out_dir / "rq5_audit"
    fold_audit, row_audit, summary = audit_manifest_collisions(manifest, tasks)
    if "antibody_disjoint_audit" in manifest:
        summary["antibody_disjoint"] = manifest["antibody_disjoint_audit"]
    write_csv(fold_audit, audit_out / "rq5_collisions_per_fold.csv")
    write_csv(row_audit, audit_out / "rq5_collisions_rows.csv")
    write_bytes(audit_out / "rq5_collision_summary.json", json_bytes(summary))
    preserve_input = args.splits_in and (not args.splits_out or manifest == original_manifest)
    manifest_bytes = input_bytes if preserve_input else json_bytes(manifest)
    if args.splits_out:
        write_bytes(args.splits_out, manifest_bytes)
    elif not args.splits_in:
        write_bytes(args.out_dir / "split_manifest.json", manifest_bytes)
    if args.freeze_only:
        task_studies = {(sp["task_name"], sp["target_study"]) for sp in splits}
        print(f"Frozen tasks={len(manifest['task_fingerprints'])} task-studies={len(task_studies)} "
              f"unique folds={len({sp['fold'] for sp in splits})} "
              f"seeds={len(manifest['seeds'])} {manifest['seeds']} Ks={len(manifest['ks'])} {manifest['ks']} "
              f"cap={manifest['max_source_rows']}")
        return

    import torch

    masks_config = {"mask_target_flag": args.mask_target_flag, "mask_study_code": args.mask_study_code}
    reg, load_error = None, None
    if splits:
        try:
            reg = load_regressor(args.checkpoint, args.query_chunk_size, **masks_config)
        except Exception as exc:
            load_error = f"{type(exc).__name__}: {exc}"
    device = str(reg.device) if reg is not None else ""
    cuda = reg is not None and reg.device.type == "cuda"
    cpu_threads = torch.get_num_threads()
    rows, predictions, archive = [], [], {}
    if reg is not None and args.save_logits:
        criterion = reg.model.criterion
        for key in ("borders", "bucket_widths", "bucket_centers"):
            archive[key] = getattr(criterion, key).detach().cpu().numpy()
    for index, sp in enumerate(splits):
        task = selected[sp["task_name"]]
        masks = query_masks(sp, task)
        row, _ = split_record(args.run_name, sp, task, masks=masks)
        row.update(device=device, cpu_threads=cpu_threads)
        rows.append(row)
        if load_error is not None:
            row.update(status="error", error_msg=load_error)
            continue
        ctx = sp["src_indices"] + sp["support_indices"]
        qry = sp["query_indices"]
        salt = study_salt(task.name, sp["target_study"], sp["seed"])
        try:
            if cuda:
                torch.cuda.synchronize(reg.device)
            start = perf_counter()
            reg.fit(task.X[ctx], task.y[ctx], study_ids=task.study_ids[ctx],
                    target_study_id=sp["target_study"], study_salt=salt)
            if cuda:
                torch.cuda.synchronize(reg.device)
            row["fit_seconds"] = perf_counter() - start
            if cuda:
                torch.cuda.synchronize(reg.device)
            start = perf_counter()
            pred = reg.predict_full(task.X[qry], y_test=task.y[qry], return_logits=args.save_logits)
            if cuda:
                torch.cuda.synchronize(reg.device)
            row["predict_seconds"] = perf_counter() - start
            if not all(np.isfinite(values).all() for values in pred.values()):
                raise ValueError("PFN returned nonfinite predictions")
            if args.save_logits and np.max(np.abs(pred["logits"]), initial=0) > np.finfo(np.float16).max:
                raise ValueError("PFN logits exceed the float16 archive range")
            frame = prediction_frame(row, sp, task, pred, masks) if args.save_predictions else None
            finalize_split(row, sp, task, pred, masks=masks)
            if frame is not None:
                predictions.append(frame)
            if args.save_logits:
                archive[f"logits_{index}"] = pred["logits"].astype(np.float16)
                archive[f"y_mean_{index}"] = pred["y_mean"]
                archive[f"y_std_{index}"] = pred["y_std"]
        except Exception as exc:
            row.update(status="error", error_msg=f"{type(exc).__name__}: {exc}")

    write_eval_outputs(rows, args.out_dir)
    folds = [fold_metadata(row) for row in rows]
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    artifacts = {}
    if args.save_predictions:
        write_predictions(predictions, args.out_dir)
        artifacts["predictions.csv.gz"] = sha256_file(args.out_dir / "predictions.csv.gz")
    if args.save_logits:
        archive["metadata_json"] = json.dumps({"folds": folds, "split_manifest_sha256": manifest_sha})
        path = args.out_dir / "logits.npz"
        with atomic_path(path) as tmp, tmp.open("wb") as handle:
            np.savez_compressed(handle, **archive)
        artifacts["logits.npz"] = sha256_file(path)
    verification = fold_verification(rows, len(splits))
    provenance = {
        "run_name": args.run_name, "split_manifest_sha256": manifest_sha,
        "checkpoint_sha256": sha256_file(args.checkpoint) if args.checkpoint.is_file() else None,
        "script_sha256": sha256_file(Path(__file__)), "git_head": git_head(), "device": device,
        "device_name": torch.cuda.get_device_name(reg.device) if cuda else (platform.processor() or device or None),
        "cpu_threads": cpu_threads, "torch_version": str(torch.__version__), **masks_config,
        "folds": folds, "artifacts": artifacts, **verification,
    }
    write_bytes(args.out_dir / "eval_provenance.json", json_bytes(provenance))
    if verification["error"] and (args.fail_on_error or verification["error"] == len(splits)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
