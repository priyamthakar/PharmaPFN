"""Check matched synthetic release priors and their validation shards."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from release_pfn.priors import (
    ARM_PRESETS,
    ReleasePriorConfig,
    build_episode_scaffold,
    generate_release_batch,
    generate_release_episode,
    sha256_seed,
    unshifted_latent_release,
)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FIELDS = {
    "x_ctx", "y_ctx", "ctx_valid", "x_qry", "y_qry", "qry_valid", "t_qry",
    "k_early", "family_id", "n_src_rows",
}


def _config(name):
    payload = json.loads((ROOT / "configs" / f"{name}.json").read_text(encoding="utf-8-sig"))
    return ReleasePriorConfig(**payload["prior"])


def _assert_bitwise_equal(left, right):
    assert left.dtype == right.dtype
    assert left.shape == right.shape
    assert left.tobytes() == right.tobytes()


def test_sha256_seed_is_stable_and_distinguishes_parts():
    expected = int.from_bytes(hashlib.sha256(b'[17,4,"time_grids"]').digest(), "big")
    assert sha256_seed(17, 4, "time_grids") == expected
    assert sha256_seed(17, 4, "k_early") != expected
    assert sha256_seed("17", 4, "time_grids") != expected
    assert sha256_seed("a", "bc") != sha256_seed("ab", "c")


def test_all_four_latent_families_are_zero_origin_monotone_and_bounded():
    cfg = _config("smoke")
    times = np.r_[0.0, np.geomspace(1e-8, 1e4, 500)]
    seen_families = set()
    for episode_idx in range(64):
        scaffold = build_episode_scaffold(cfg, 702, episode_idx)
        seen_families.add(scaffold.kinetics_family_id)
        for curve in range(len(scaffold.group_ids)):
            release = unshifted_latent_release(scaffold, "kinetics_only", curve, times)
            assert release[0] == 0.0
            assert np.all((0 <= release) & (release <= 1))
            assert np.all(np.diff(release) >= 0)
    assert seen_families == {1, 2, 3, 4}


def test_four_arms_share_scaffold_and_shift_pairs_share_unshifted_latent_release():
    cfg = _config("smoke")
    for episode_idx in range(20):
        scaffold = build_episode_scaffold(cfg, 217, episode_idx)
        episodes = {
            arm: generate_release_episode(cfg, arm, 217, episode_idx)
            for arm in ARM_PRESETS
        }
        generic = episodes["generic"]
        for episode in episodes.values():
            for key in ("x_ctx", "x_qry", "ctx_valid", "qry_valid", "k_early", "t_qry", "n_src_rows"):
                _assert_bitwise_equal(episode[key], generic[key])
            assert episode["x_ctx"].shape == (cfg.max_ctx_len, cfg.max_formulation_features + 4)
            assert episode["x_qry"].shape == (cfg.pts_target_total_max, cfg.max_formulation_features + 4)

        for off, on in (("generic", "assay_shift_only"), ("kinetics_only", "full")):
            assert episodes[off]["family_id"] == episodes[on]["family_id"]
            for curve, times in enumerate(scaffold.curve_times):
                _assert_bitwise_equal(
                    unshifted_latent_release(scaffold, off, curve, times),
                    unshifted_latent_release(scaffold, on, curve, times),
                )
            assert not np.array_equal(episodes[off]["y_qry"], episodes[on]["y_qry"])

        assert generic["family_id"] == 4
        _assert_bitwise_equal(generic["x_ctx"], scaffold.x_ctx)
        _assert_bitwise_equal(generic["x_qry"], scaffold.x_qry)
        np.testing.assert_array_equal(scaffold.missingness, np.isnan(scaffold.formulation_features))
        with pytest.raises(ValueError):
            scaffold.x_ctx.setflags(write=True)
        with pytest.raises(ValueError):
            scaffold.curve_times[0].setflags(write=True)


def test_dev_source_curves_pack_whole_below_the_256_row_cap():
    cfg = _config("dev_4m")
    assert cfg.max_ctx_len == 256
    assert cfg.k_max == 5
    assert cfg.max_src_rows == 251
    saw_over_budget_candidates = False
    for episode_idx in range(100):
        scaffold = build_episode_scaffold(cfg, 443, episode_idx)
        candidate_rows = sum(map(len, scaffold.curve_times[1:]))
        saw_over_budget_candidates |= candidate_rows > cfg.max_src_rows
        n_src = scaffold.n_src_rows
        assert n_src == sum(len(scaffold.curve_times[curve]) for curve in scaffold.source_curves)
        assert 0 < n_src <= cfg.max_src_rows
        assert scaffold.x_ctx.shape[0] == cfg.max_ctx_len
        expected_valid = np.r_[np.arange(cfg.max_src_rows) < n_src, np.arange(5) < scaffold.k_early]
        np.testing.assert_array_equal(scaffold.ctx_valid, expected_valid)
        assert scaffold.ctx_valid.sum() == n_src + scaffold.k_early <= 256
        offset = 0
        for curve in scaffold.source_curves:
            times = scaffold.curve_times[curve]
            rows = scaffold.x_ctx[offset:offset + len(times)]
            _assert_bitwise_equal(rows[:, -4], np.log1p(times))
            assert np.all(rows[:, -3] == 0)
            assert np.all(rows[:, -2] == (scaffold.group_ids[curve] == scaffold.group_ids[0]))
            assert np.all(rows[:, -1] == rows[0, -1])
            offset += len(times)
        qry = scaffold.x_qry[scaffold.qry_valid]
        target_context = scaffold.x_ctx[cfg.max_src_rows:cfg.max_src_rows + scaffold.k_early]
        _assert_bitwise_equal(qry[:, -4], np.log1p(scaffold.t_qry[scaffold.qry_valid]))
        _assert_bitwise_equal(
            target_context[:, -4], np.log1p(scaffold.curve_times[0][:scaffold.k_early]),
        )
        assert np.all(qry[:, -3:-1] == 1)
        assert np.all(target_context[:, -3:] == qry[0, -3:])
        assert np.all(np.diff(scaffold.curve_times[0]) > 0) and scaffold.curve_times[0][0] > 0
    assert saw_over_budget_candidates


def test_early_count_does_not_change_source_selection_or_sampling():
    cfg = _config("dev_4m")
    no_early = build_episode_scaffold(replace(cfg, k_early_choices=(0,), k_early_probs=(1,)), 23, 9)
    five_early = build_episode_scaffold(replace(cfg, k_early_choices=(5,), k_early_probs=(1,)), 23, 9)
    assert no_early.source_curves == five_early.source_curves
    _assert_bitwise_equal(no_early.x_ctx[:cfg.max_src_rows], five_early.x_ctx[:cfg.max_src_rows])
    _assert_bitwise_equal(no_early.t_qry[no_early.qry_valid][5:], five_early.t_qry[five_early.qry_valid])


def test_batch_preserves_episode_indices_and_dtypes():
    cfg = _config("smoke")
    batch = generate_release_batch(cfg, "full", 11, start_idx=7, batch_size=3)
    assert set(batch) == EXPECTED_FIELDS
    for key in ("x_ctx", "y_ctx", "x_qry", "y_qry", "t_qry"):
        assert batch[key].dtype == np.float32
    for key in ("ctx_valid", "qry_valid"):
        assert batch[key].dtype == np.bool_
    for key in ("k_early", "family_id", "n_src_rows"):
        assert batch[key].dtype == np.int32
    for key in ("y_ctx", "y_qry"):
        assert np.all(np.isfinite(batch[key]) & (batch[key] >= 0) & (batch[key] <= 1.08))
    for offset in range(3):
        expected = generate_release_episode(cfg, "full", 11, 7 + offset)
        for key, value in expected.items():
            _assert_bitwise_equal(batch[key][offset], value)


def test_shard_cli_writes_pickle_free_npz_and_sha256_manifest():
    with TemporaryDirectory(dir=ROOT) as out:
        subprocess.run(
            [
                sys.executable, "-B", str(ROOT / "scripts" / "01_generate_prior_shards.py"),
                "--config", str(ROOT / "configs" / "smoke.json"),
                "--num-episodes", "3", "--seed", "99991", "--out-dir", out,
            ],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        manifest = json.loads((Path(out) / "shard_manifest.json").read_text(encoding="utf-8"))
        assert manifest["num_episodes"] == 3
        assert manifest["seed"] == 99991
        assert set(manifest["shards"]) == set(ARM_PRESETS)
        cfg = _config("smoke")
        for arm, info in manifest["shards"].items():
            assert info["path"] == f"val_{arm}.npz"
            path = Path(out) / info["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
            expected = generate_release_batch(cfg, arm, 99991, start_idx=0, batch_size=3)
            with np.load(path, allow_pickle=False) as saved:
                assert set(saved.files) == EXPECTED_FIELDS
                for key, value in expected.items():
                    _assert_bitwise_equal(saved[key], value)
