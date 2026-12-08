"""Write fixed synthetic validation episodes for the requested prior arms."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

# Support running the script directly from a fresh source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from release_pfn.priors import ARM_PRESETS, ReleasePriorConfig, generate_release_batch


def _write_shard(path: Path, batch: dict[str, np.ndarray]) -> str:
    with ZipFile(path, mode="w", compression=ZIP_DEFLATED) as archive:
        for name, array in batch.items():
            with archive.open(f"{name}.npy", mode="w", force_zip64=True) as member:
                np.lib.format.write_array(member, array, allow_pickle=False)

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARM_PRESETS), default=list(ARM_PRESETS))
    parser.add_argument("--num-episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.num_episodes < 1:
        parser.error("--num-episodes must be positive")
    if len(args.arms) != len(set(args.arms)):
        parser.error("--arms must not list the same arm twice")

    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    cfg = ReleasePriorConfig(**config["prior"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shards = {}
    for arm in args.arms:
        path = args.out_dir / f"val_{arm}.npz"
        batch = generate_release_batch(cfg, arm, args.seed, start_idx=0, batch_size=args.num_episodes)
        shards[arm] = {"path": path.name, "sha256": _write_shard(path, batch)}

    manifest = {
        "config": args.config.name,
        "seed": args.seed,
        "start_idx": 0,
        "num_episodes": args.num_episodes,
        "shards": shards,
    }
    (args.out_dir / "shard_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
