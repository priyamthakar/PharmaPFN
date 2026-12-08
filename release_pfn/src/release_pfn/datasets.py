"""Portable release datasets and frozen curve-level evaluation splits."""

from collections import defaultdict
from dataclasses import dataclass, fields
from hashlib import sha256
import json

import numpy as np


@dataclass
class ReleaseDataset:
    X_form: np.ndarray
    time_days: np.ndarray
    release_frac: np.ndarray
    curve_id: np.ndarray
    group_id: np.ndarray
    source_id: np.ndarray
    row_id: np.ndarray
    feature_names: np.ndarray
    dataset_name: str
    scale: str = "fraction"

    def __post_init__(self):
        self.X_form = np.asarray(self.X_form, dtype=np.float32)
        self.time_days = np.asarray(self.time_days, dtype=np.float32)
        self.release_frac = np.asarray(self.release_frac, dtype=np.float32)
        for name in ("curve_id", "group_id", "source_id", "feature_names"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=str))
        row_id = np.asarray(self.row_id)
        if row_id.size and (row_id.dtype.kind not in "iu" or
                            np.any(row_id < -(2 ** 31)) or np.any(row_id >= 2 ** 31)):
            raise ValueError("row_id must contain int32-compatible integers")
        self.row_id = row_id.astype(np.int32)
        self.dataset_name = str(self.dataset_name)
        if self.scale != "fraction":
            raise ValueError("ReleaseDataset requires scale='fraction'")
        if self.row_id.ndim != 1 or np.unique(self.row_id).size != self.row_id.size:
            raise ValueError("row_id must be a vector of unique identifiers")
        n = self.row_id.size
        for name in ("time_days", "release_frac", "curve_id", "group_id", "source_id"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must align with row_id")
        if self.feature_names.ndim != 1 or self.X_form.shape != (n, self.feature_names.size):
            raise ValueError("X_form must align with row_id and feature_names")


def save_release_dataset(path, ds):
    """Write only numeric and Unicode arrays to the archive."""
    arrays = {field.name: np.asarray(getattr(ds, field.name)) for field in fields(ds)}
    if any(array.dtype.kind not in "Ufi" for array in arrays.values()):
        raise ValueError("dataset must contain only Unicode and numeric arrays")
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **arrays)


def load_release_dataset(path):
    with np.load(path, allow_pickle=False) as archive:
        return ReleaseDataset(**{field.name: archive[field.name] for field in fields(ReleaseDataset)})


def _digest(*parts):
    return sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).digest()


def _curve_rows(ds):
    rows_by_curve = defaultdict(list)
    for row, curve in enumerate(ds.curve_id):
        rows_by_curve[str(curve)].append(row)
    group_by_curve = {}
    for curve, rows in rows_by_curve.items():
        groups = np.unique(ds.group_id[rows])
        if groups.size != 1:
            raise ValueError(f"curve {curve!r} belongs to multiple groups")
        group_by_curve[curve] = str(groups[0])
        rows.sort(key=lambda i: (ds.time_days[i], ds.row_id[i]))
    return rows_by_curve, group_by_curve


def build_eval_splits(ds, *, regime, k_values=(0, 1, 2, 3, 5),
                      max_ctx_len=256, k_max=5, seed=20261202, source_ds=None):
    """Freeze per-curve evaluations, optionally drawing context from another corpus."""
    if regime not in {"lodgo", "lofo"}:
        raise ValueError("regime must be 'lodgo' or 'lofo'")
    k_values = tuple(k_values)
    if not 0 <= k_max <= max_ctx_len or any(
        not isinstance(k, (int, np.integer)) or not 0 <= k <= k_max for k in k_values
    ) or len(set(k_values)) != len(k_values):
        raise ValueError("invalid context budget or k_values")
    max_src_rows = max_ctx_len - k_max

    rows_by_curve, group_by_curve = _curve_rows(ds)
    source = ds if source_ds is None else source_ds
    if source_ds is None:
        source_rows, source_groups = rows_by_curve, group_by_curve
    else:
        source_rows, source_groups = _curve_rows(source)
        if not np.array_equal(ds.feature_names, source.feature_names):
            raise ValueError("source and target feature axes must match")

    splits = []
    for target in sorted(rows_by_curve):
        target_group = group_by_curve[target]
        strata = defaultdict(list)
        for curve, group in source_groups.items():
            if curve != target and (regime == "lofo" or group != target_group):
                strata[group].append(curve)
        groups = sorted(strata, key=lambda group: _digest(seed, target, group))
        for group, curves in strata.items():
            curves.sort(key=lambda curve: _digest(seed, target, group, curve))

        all_src_row_ids_count, src_row_ids = 0, []
        for round_index in range(max(map(len, strata.values()), default=0)):
            for group in groups:
                if round_index >= len(strata[group]):
                    continue
                curve = strata[group][round_index]
                ids = source.row_id[source_rows[curve]].tolist()
                all_src_row_ids_count += len(ids)
                if len(src_row_ids) + len(ids) <= max_src_rows:
                    src_row_ids.extend(ids)

        target_rows = np.asarray(rows_by_curve[target])
        time = ds.time_days[target_rows]
        positive = target_rows[(time > 0) & np.isfinite(time)]
        _, first = np.unique(ds.time_days[positive], return_index=True)
        pos_ids = ds.row_id[positive[first]].tolist()
        for k in k_values:
            if len(pos_ids) < max(3, k + 2):
                continue
            record = {
                "regime": regime,
                "target_curve_id": target,
                "target_group_id": target_group,
                "k_early": int(k),
                "src_row_ids": src_row_ids.copy(),
                "all_src_row_ids_count": all_src_row_ids_count,
                "n_same_group_siblings": len(strata.get(target_group, ())),
                "target_support_row_ids": pos_ids[:k],
                "target_query_row_ids": pos_ids[k:],
            }
            if source_ds is not None:
                record.update(source_dataset=source.dataset_name, target_dataset=ds.dataset_name)
            splits.append(record)
    return splits


def _static_hashes(ds):
    # Canonicalize byte order, signed zero and NaN payloads before hashing.
    vectors = ds.X_form.astype("<f4", copy=True)
    vectors[vectors == 0] = 0.0
    vectors[np.isnan(vectors)] = np.nan
    return [sha256(row.tobytes()).hexdigest() for row in vectors]


def audit_split_leakage(ds, splits, *, source_ds=None):
    """Count split-level overlaps and cross-boundary static vector matches."""
    index = {int(row): i for i, row in enumerate(ds.row_id)}
    target_hashes = _static_hashes(ds)
    source = ds if source_ds is None else source_ds
    source_index = index if source_ds is None else {
        int(row): i for i, row in enumerate(source.row_id)
    }
    source_hashes = target_hashes if source_ds is None else _static_hashes(source)
    curve_overlap_count = group_overlap_count = collision_count = 0
    collision_pairs = set()
    for split in splits:
        src = [source_index[row] for row in split["src_row_ids"]]
        tgt = [index[row] for row in (
            split["target_support_row_ids"] + split["target_query_row_ids"]
        )]
        curve_overlap_count += len(set(source.curve_id[src]) & set(ds.curve_id[tgt]))
        if split["regime"] == "lodgo":
            group_overlap_count += len(set(source.group_id[src]) & set(ds.group_id[tgt]))
        target_vectors = {target_hashes[i] for i in tgt}
        pairs = {(str(source.curve_id[i]), source_hashes[i])
                 for i in src if source_hashes[i] in target_vectors}
        collision_count += len(pairs)
        collision_pairs.update((split["target_curve_id"], curve, digest) for curve, digest in pairs)

    return {
        "n_splits": len(splits),
        "curve_id_overlap_count": curve_overlap_count,
        "lodgo_group_id_overlap_count": group_overlap_count,
        "static_hash_collision_count": collision_count,
        "unique_static_hash_collision_pairs": len(collision_pairs),
        "valid": curve_overlap_count == group_overlap_count == 0,
    }

