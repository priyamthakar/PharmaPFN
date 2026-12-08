"""Phase 2 helper: Generate deterministic pretraining or fixed validation NPZ prior shards on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from formulation_pfn.bar_distribution import FullSupportBarDistribution
from formulation_pfn.priors import (
    ABLATION_MODES, SHARD_SCHEMA_VERSION, EpisodeWithMeta, FormulationPriorConfig, generate_episode,
)


def _worker_chunk(args: tuple[FormulationPriorConfig, int, int, int]) -> list[EpisodeWithMeta]:
    cfg, seed, first, stop = args
    return [generate_episode(cfg=cfg, base_seed=seed, episode_idx=i) for i in range(first, stop)]


def _write_shard(out_path: Path, episodes: list[EpisodeWithMeta]) -> str:
    n_ep = len(episodes)
    max_ctx = max(ep[3] for ep in episodes)
    max_qry = max(len(ep[2]) for ep in episodes)
    cols = episodes[0][0].shape[1]

    X_arr = np.full((n_ep, max_ctx + max_qry, cols), np.nan, dtype=np.float32)
    yc_arr = np.full((n_ep, max_ctx), np.nan, dtype=np.float32)
    yq_arr = np.zeros((n_ep, max_qry), dtype=np.float32)
    splits = np.zeros((n_ep,), dtype=np.int32)
    n_qrys = np.zeros((n_ep,), dtype=np.int32)

    for i, (X, yc, yq, s_idx, _) in enumerate(episodes):
        nq = len(yq)
        X_arr[i, :s_idx, :] = X[:s_idx, :]
        X_arr[i, max_ctx : max_ctx + nq, :] = X[s_idx : s_idx + nq, :]
        yc_arr[i, :s_idx] = yc
        yq_arr[i, :nq] = yq
        splits[i] = s_idx
        n_qrys[i] = nq

    with NamedTemporaryFile(dir=out_path.parent, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tmp_path.open("w+b") as stream:
            np.savez_compressed(stream, X=X_arr, y_ctx=yc_arr, y_qry=yq_arr, split_idxs=splits, n_qry=n_qrys)
            stream.seek(0)
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        os.replace(tmp_path, out_path)
        return digest.hexdigest()
    finally:
        tmp_path.unlink(missing_ok=True)


def _summary(values: np.ndarray) -> dict[str, float]:
    p50, p95 = np.percentile(values, [50, 95])
    return {"mean": float(values.mean()), "p50": float(p50), "p95": float(p95), "max": float(values.max())}


def _write_manifest(path: Path, manifest: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        tmp_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic formulation prior shards.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--ablation", type=str, default="full", choices=ABLATION_MODES)
    ap.add_argument("--num-episodes", type=int, default=2048)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if min(args.num_episodes, args.shard_size) < 1 or min(args.workers, args.seed) < 0:
        ap.error("Episode count and shard size must be positive. Workers and seed must be nonnegative.")
    existing = set(args.out_dir.glob("shard_*.npz"))
    if existing and not args.overwrite:
        raise FileExistsError(f"{args.out_dir} already has shards. Pass --overwrite to replace them.")
    cfg_json = json.loads(args.config.read_text(encoding="utf-8-sig"))
    cfg = FormulationPriorConfig.from_dict(cfg_json["prior"], ablation=args.ablation)
    head_version = FullSupportBarDistribution.HEAD_VERSION
    if cfg_json["model"].get("head_version", head_version) != head_version:
        raise ValueError(f"Expected model.head_version={head_version!r}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.unlink(missing_ok=True)
    missingness = np.empty(args.num_episodes)
    lab_counts = np.empty(args.num_episodes, dtype=np.int32)
    shard_hashes = {}
    n_shards = (args.num_episodes + args.shard_size - 1) // args.shard_size
    index_width = max(4, len(str(n_shards - 1)))
    workers = min(max(1, args.workers), args.shard_size, args.num_episodes)
    executor = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for sh_idx in range(n_shards):
            first = sh_idx * args.shard_size
            stop = min(first + args.shard_size, args.num_episodes)
            chunk_size = (stop - first + workers - 1) // workers
            tasks = [(cfg, args.seed, i, min(i + chunk_size, stop)) for i in range(first, stop, chunk_size)]
            chunks = executor.map(_worker_chunk, tasks) if executor else map(_worker_chunk, tasks)
            episodes = [episode for chunk in chunks for episode in chunk]
            for idx, (_, _, _, _, meta) in enumerate(episodes, first):
                missingness[idx] = meta["realized_missing_frac"]
                lab_counts[idx] = meta["n_labs_total"]
            out_path = args.out_dir / f"shard_{sh_idx:0{index_width}d}.npz"
            shard_hashes[out_path.name] = _write_shard(out_path, episodes)
            existing.discard(out_path)
            print(f"[SHARD {sh_idx + 1}/{n_shards}] Saved {len(episodes)} episodes -> {out_path.name}", flush=True)
    finally:
        if executor:
            executor.shutdown()
    for old_shard in existing:
        old_shard.unlink()
    config_hash = hashlib.sha256(json.dumps(cfg_json, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    _write_manifest(manifest_path, {
        "schema_version": SHARD_SCHEMA_VERSION,
        "ablation": args.ablation,
        "seed": args.seed,
        "num_episodes": args.num_episodes,
        "shard_size": args.shard_size,
        "config_hash": config_hash,
        "config": cfg_json,
        "head_version": head_version,
        "shard_files": list(shard_hashes),
        "shard_sha256": shard_hashes,
        "realized_missingness": _summary(missingness),
        "realized_lab_count": {"min": int(lab_counts.min()), **_summary(lab_counts)},
    })


if __name__ == "__main__":
    main()
