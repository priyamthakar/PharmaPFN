"""Phase 0: Audit all 4 local formulation corpora (read-only) and pack compact NPZs for training/eval."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from formulation_pfn.datasets import load_all_real_tasks, load_packed_task, save_packed_task, task_fingerprint


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit and pack the 4 real formulation benchmark corpora.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "benchmarks")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = load_all_real_tasks()
    inventory = []

    for task in tasks:
        out_path = args.out_dir / f"{task.name}.npz"
        save_packed_task(task, out_path)
        packed = load_packed_task(out_path)
        if (
            task_fingerprint(task) != task_fingerprint(packed)
            or task.feature_names != packed.feature_names
            or task.target_name != packed.target_name
            or not np.array_equal(task.raw_formulation_hashes, packed.raw_formulation_hashes)
            or not np.array_equal(task.packed_feature_hashes, packed.packed_feature_hashes)
            or not np.array_equal(task.antibody_ids, packed.antibody_ids)
        ):
            raise ValueError(f"Packed benchmark did not round-trip: {out_path}")
        n_studies = len(set(task.study_ids.tolist()))
        miss_frac = float(np.isnan(task.X).mean())
        determinate = ~np.char.startswith(task.raw_formulation_hashes, "INDETERMINATE:")
        info = {
            "task_name": task.name,
            "file": str(out_path.name),
            "n_rows": int(task.X.shape[0]),
            "n_features": int(task.X.shape[1]),
            "n_studies": int(n_studies),
            "has_antibody_ids": packed.antibody_ids is not None,
            "unique_raw_hashes": int(np.unique(task.raw_formulation_hashes[determinate]).size),
            "unique_packed_hashes": int(np.unique(task.packed_feature_hashes).size),
            "indeterminate_raw_rows": int(np.count_nonzero(~determinate)),
            "feature_missing_frac": round(miss_frac, 4),
            "target_min": float(np.min(task.y)),
            "target_median": float(np.median(task.y)),
            "target_max": float(np.max(task.y)),
            "target_std": float(np.std(task.y)),
        }
        inventory.append(info)
        print(
            f"[PACKED] {task.name:30s} | rows={info['n_rows']:5d} | feats={info['n_features']:2d} "
            f"| studies={info['n_studies']:3d} | miss={info['feature_missing_frac']:.2f}"
        )

    inv_path = args.out_dir / "benchmark_inventory.json"
    inv_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(f"\nSaved inventory to {inv_path}")


if __name__ == "__main__":
    main()
