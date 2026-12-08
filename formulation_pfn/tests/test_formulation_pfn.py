"""Pre-A100 scientific and engineering gates for FormulationPFN."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import softmax
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from formulation_pfn import (
    FormulationPFNModel,
    FormulationPFNRegressor,
    FormulationPriorConfig,
    FullSupportBarDistribution,
    collate_episodes,
    generate_episode,
)
from formulation_pfn import priors
from formulation_pfn.datasets import (
    BenchmarkTask,
    audit_manifest_collisions,
    load_packed_tasks,
    make_antibody_disjoint_splits,
    make_cross_lab_kshot_splits,
    save_packed_task,
    validate_split_manifest,
)
from formulation_pfn.metrics import (
    compute_al_auc,
    compute_regression_metrics,
    paired_wilcoxon_by_study,
    spearman_rho,
    winkler_90,
)
from formulation_pfn.model import NaNAwareFeatureEncoder


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    yield
    torch.set_num_threads(previous)


def assert_same_bytes(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("arm", priors.ABLATION_MODES)
def test_generated_context_is_query_seed_and_count_invariant(arm):
    cfg = FormulationPriorConfig(ablation=arm, k_target_choices=(3,), k_target_probs=(1.0,))
    key = dict(cfg=cfg, base_seed=1729, episode_idx=5)
    x, yc, yq, split, meta = generate_episode(**key, n_test=11, query_seed=21)
    assert np.isfinite(yc).all() and np.isfinite(yq).all()
    assert meta["k_tgt"] == 3

    for count, seed in ((23, 21), (11, 42), (23, 42)):
        other_x, other_yc, other_yq, other_split, other_meta = generate_episode(
            **key, n_test=count, query_seed=seed,
        )
        assert other_split == split
        assert other_yq.shape == (count,)
        assert other_x.shape == (split + count, cfg.max_features + 2)
        assert_same_bytes(other_x[:split], x[:split])
        assert_same_bytes(other_yc, yc)
        assert_same_bytes(np.isnan(other_x[:split]), np.isnan(x[:split]))
        assert_same_bytes(other_meta["feature_perm"], meta["feature_perm"])
        # This aggregate includes query rows. The other fields describe the paired layout.
        query_dependent = {"realized_missing_frac", "feature_perm"}
        assert {k: v for k, v in other_meta.items() if k not in query_dependent} == {
            k: v for k, v in meta.items() if k not in query_dependent
        }
        if count == len(yq):
            assert not np.array_equal(other_yq, yq)


@pytest.mark.parametrize("base_seed", (42, 987))
def test_factorial_layout_and_shift_pairing(base_seed, monkeypatch):
    default_rng = np.random.default_rng
    draws = {}

    class RecordingGenerator:
        def __init__(self, rng, stream):
            self.rng = rng
            self.stream = stream

        def __getattr__(self, method):
            draw = getattr(self.rng, method)

            def record(*args, **kwargs):
                result = draw(*args, **kwargs)
                draws.setdefault(self.stream, []).append((method, np.array(result, copy=True)))
                return result

            return record

    def record_episode_rng(seed):
        rng = default_rng(seed)
        if isinstance(seed, np.random.SeedSequence) and seed.spawn_key in ((1,), (2,), (3,), (4,)):
            return RecordingGenerator(rng, seed.spawn_key[0])
        return rng

    monkeypatch.setattr(priors.np.random, "default_rng", record_episode_rng)
    families = set()
    for idx in range(16):
        results, traces = {}, {}
        for arm in priors.ABLATION_MODES:
            draws = {}
            results[arm] = generate_episode(
                cfg=FormulationPriorConfig(ablation=arm, n_test=17),
                base_seed=base_seed, episode_idx=idx,
            )
            traces[arm] = draws
        x, yc, yq, split, meta = results["full"]
        families.add(meta["family"])
        for other_x, other_yc, other_yq, other_split, other_meta in results.values():
            assert other_split == split == meta["n_src"] + meta["k_tgt"]
            assert len(other_yq) == len(yq) == 17
            assert np.isfinite(other_yc).all() and np.isfinite(other_yq).all()
            assert_same_bytes(other_x[:, -2:], x[:, -2:])  # Codes identify per-row lab membership.
            assert_same_bytes(np.isnan(other_x), np.isnan(x))
            assert_same_bytes(other_meta["feature_perm"], meta["feature_perm"])
            for field in (
                "n_src", "k_tgt", "n_raw_feats", "n_labs_total", "n_source_labs",
                "target_study_id", "missing_regime", "realized_missing_frac",
            ):
                assert other_meta[field] == meta[field]
        assert np.unique(x[:split, -1][x[:split, -2] == 0]).size == meta["n_source_labs"]
        assert np.count_nonzero(x[:split, -2]) == meta["k_tgt"]
        assert np.all(x[split:, -2] == 1)

        # Compare the actual mechanism draws and measurement/covariate innovations.
        for off, on in (("generic", "batch_only"), ("mixture_only", "full")):
            assert results[off][-1]["family"] == results[on][-1]["family"]
            assert set(traces[off]) == set(traces[on]) == {1, 2, 3, 4}
            for stream, calls in traces[off].items():
                paired = traces[on][stream]
                assert len(calls) == len(paired) > 0
                for (method, value), (other_method, other_value) in zip(calls, paired):
                    assert method == other_method
                    assert_same_bytes(value, other_value)
            assert not np.array_equal(results[off][1], results[on][1])
    assert families == {"simplex_nanoparticle", "mab_rheology", "biphasic_potency", "generic_scm"}


def test_batch_shared_context_buckets():
    cfg = FormulationPriorConfig()
    batches = priors.BatchSharedOnlinePriorIterable(cfg, batch_size=3, steps_limit=16)
    sizes = set()
    for batch in batches:
        sizes.add(batch["split_idx"])
        assert batch["ctx_valid"] is None
        assert batch["qry_valid"] is None
        assert batch["X"].shape == (3, batch["split_idx"] + cfg.n_test, cfg.max_features + 2)
    assert sizes == {128, 192, 256, 320}


def small_model():
    return FormulationPFNModel(d_model=16, num_layers=2, num_heads=4, d_ff=32, num_bins=12, dropout=0.0)


@pytest.mark.parametrize("junk", (1e4, -1e4))
def test_mixed_padding_preserves_logits_loss_and_parameter_gradients(junk):
    rng = np.random.default_rng(7)

    def episode(n_ctx, n_qry):
        x = rng.normal(size=(n_ctx + n_qry, 8)).astype(np.float32)
        x[0, 1] = np.nan
        y = rng.normal(size=n_ctx + n_qry).astype(np.float32)
        return x, y[:n_ctx], y[n_ctx:], n_ctx

    short, long = episode(4, 3), episode(7, 5)
    alone = collate_episodes([short])
    mixed = collate_episodes([long, short])
    split = mixed["split_idx"]
    ctx_valid, qry_valid = mixed["ctx_valid"], mixed["qry_valid"]
    assert ctx_valid.sum(dim=1).tolist() == [7, 4]
    assert qry_valid.sum(dim=1).tolist() == [5, 3]
    mixed["X"][:, :split][~ctx_valid] = junk
    mixed["X"][:, split:][~qry_valid] = -junk
    mixed["y_ctx"][~ctx_valid] = -junk
    mixed["y_qry"][~qry_valid] = junk

    torch.manual_seed(1)
    model = small_model().eval()
    single_logits = model(alone["X"], alone["y_ctx"], alone["split_idx"])
    batch_logits = model(mixed["X"], mixed["y_ctx"], split, ctx_valid)
    torch.testing.assert_close(batch_logits[1, qry_valid[1]], single_logits[0], atol=2e-6, rtol=1e-5)
    single_loss = model.criterion.nll(single_logits, alone["y_qry"])
    mixed_loss = model.criterion.nll(batch_logits[1:], mixed["y_qry"][1:], qry_valid[1:])
    torch.testing.assert_close(mixed_loss, single_loss, atol=2e-6, rtol=1e-5)

    params = tuple(model.parameters())
    grads_alone = torch.autograd.grad(single_loss, params)
    grads_mixed = torch.autograd.grad(mixed_loss, params)
    for single, batched in zip(grads_alone, grads_mixed):
        assert torch.isfinite(batched).all()
        torch.testing.assert_close(batched, single, atol=3e-6, rtol=1e-4)

    perturbed = mixed["X"].clone()
    perturbed[1, split + 1:] = -999
    with torch.no_grad():
        new_logits = model(perturbed, mixed["y_ctx"], split, ctx_valid)
    torch.testing.assert_close(new_logits[1, 0], batch_logits[1, 0], atol=2e-6, rtol=1e-5)


def test_full_support_nll_and_quantile_round_trip():
    crit = FullSupportBarDistribution(num_bins=12)
    logits = torch.zeros(8, 12, requires_grad=True)
    y = torch.tensor([-20.0, -12.0, -7.0, -6.0, 6.0, 8.0, 14.0, 22.0])
    nll = crit.nll(logits, y, reduction="none")
    assert torch.isfinite(nll).all()
    assert torch.all(nll[:3].diff() < 0)
    assert torch.all(nll[-3:].diff() > 0)
    outside = y.abs() > 6
    assert torch.unique(nll[outside]).numel() == int(outside.sum())
    assert nll[2] > nll[3] and nll[5] > nll[4]
    nll.mean().backward()
    assert torch.isfinite(logits.grad).all()

    y[0] = torch.nan
    for score, kwargs in ((crit.nll, {"reduction": "none"}), (crit.crps, {})):
        with pytest.raises(ValueError, match="Valid targets must be finite"):
            score(logits, y, **kwargs)
        mask = torch.isfinite(y)
        values = score(logits, y, mask, **kwargs)
        assert values[0] == 0
        assert torch.isfinite(values).all()

    asymmetric = torch.linspace(-2.0, 2.0, 12)
    levels = torch.tensor([0.0001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.9999])
    quantiles = crit.quantiles(asymmetric, levels)
    assert torch.all(quantiles.diff() > 0)
    torch.testing.assert_close(crit.cdf(asymmetric, quantiles), levels, atol=1e-4, rtol=0)
    assert torch.isneginf(crit.quantile(asymmetric, 0))
    assert torch.isposinf(crit.quantile(asymmetric, 1))


def cdf_quadrature(borders, logits, target):
    """Integrate the squared residual of an independent float64 mixture CDF."""
    masses = softmax(np.asarray(logits, dtype=np.float64))
    widths = np.diff(borders)
    tail_scale = widths[[0, -1]] / 0.6744897501960817
    root_two = math.sqrt(2.0)

    def cdf(z):
        left = min(1.0, math.erfc((borders[1] - z) / (root_two * tail_scale[0])))
        right = math.erf(max(0.0, z - borders[-2]) / (root_two * tail_scale[1]))
        interior = np.clip((z - borders[1:-2]) / widths[1:-1], 0.0, 1.0)
        return masses[0] * left + masses[1:-1] @ interior + masses[-1] * right

    boundaries = sorted({-np.inf, *borders[1:-1], target, np.inf})
    return sum(
        quad(lambda z: (cdf(z) - float(z >= target)) ** 2, lo, hi, epsabs=1e-11)[0]
        for lo, hi in zip(boundaries, boundaries[1:])
    )


@pytest.mark.parametrize(
    "case",
    ("left_component", "uniform_component", "right_component", "asymmetric",
     "concentrated", "left_join", "right_join", "left_tail", "right_tail"),
)
def test_crps_against_float64_cdf_quadrature_and_affine_transform(case):
    crit = FullSupportBarDistribution(num_bins=12)
    borders = crit.borders.numpy().astype(np.float64)
    logits = np.array([1, -2, 0, 2, -1, 0, 1, -1, 0, 1, -3, -0.5], dtype=np.float64)
    if case.endswith("_component"):
        index = {"left_component": 0, "uniform_component": 5, "right_component": 11}[case]
        logits[:] = -np.inf
        logits[index] = 0
    if case == "concentrated":
        logits *= 12
    target = float({
        "left_component": -7.0, "uniform_component": (borders[5] + borders[6]) / 2,
        "right_component": 9.0, "asymmetric": 0.37, "concentrated": -0.4,
        "left_join": borders[1], "right_join": borders[-2], "left_tail": -17.0,
        "right_tail": 19.0,
    }[case])
    reference = cdf_quadrature(borders, logits, target)
    t_logits = torch.from_numpy(logits)
    score = crit.crps(t_logits, torch.tensor(target))
    assert score.item() == pytest.approx(reference, abs=1e-4)

    # Transform the existing borders as well as the density geometry.
    scale, shift = 2.75, -3.0
    transformed = deepcopy(crit)
    transformed.borders.mul_(scale).add_(shift)
    transformed.bucket_widths.mul_(scale)
    transformed.bucket_centers.mul_(scale).add_(shift)
    transformed_score = transformed.crps(t_logits, torch.tensor(scale * target + shift))
    assert transformed_score.item() == pytest.approx(scale * reference, abs=1e-4)


def test_feature_encoder_all_missing_context_and_native_scale_metadata_at_k_zero():
    encoder = NaNAwareFeatureEncoder(d_model=2)
    with torch.no_grad():
        encoder.proj.weight.copy_(torch.eye(2))
        encoder.proj.bias.zero_()
    # Both labeled rows are source rows. The raw column is entirely missing there.
    x = torch.tensor([[[torch.nan, 0.0, 0.25], [torch.nan, 0.0, 0.75], [2.5, 1.0, 0.5]]])
    out = encoder(x, split_idx=2)
    torch.testing.assert_close(out[0, :, 0], torch.tensor([[0., 1.], [0., 1.], [2.5, 0.]]))
    torch.testing.assert_close(out[..., 1:, 0], x[..., 1:], atol=0, rtol=0)
    assert not out[..., 1:, 1].any()


@pytest.mark.parametrize(
    ("shape", "split", "error"),
    (((2, 2), 3, "y_ctx"), ((1, 3), 3, "y_ctx"), ((6,), 3, "y_ctx"),
     ((2, 0), 0, "split_idx"), ((2, 1), -1, "split_idx"),
     ((2, 5), 5, "split_idx"), ((2, 6), 6, "split_idx")),
)
def test_model_rejects_malformed_split(shape, split, error):
    with pytest.raises(ValueError, match=error):
        small_model()(torch.zeros(2, 5, 8), torch.zeros(shape), split)


@pytest.fixture(scope="module")
def packed_tasks():
    return load_packed_tasks(ROOT / "data" / "benchmarks")


def test_all_nine_benchmarks_round_trip_as_unicode_without_pickle(packed_tasks, tmp_path):
    benchmark_dir = ROOT / "data" / "benchmarks"
    paths = sorted(benchmark_dir.glob("*.npz"))
    assert len(paths) == len(packed_tasks) == 9
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            name = archive["task_name"].item() if "task_name" in archive else path.stem
            task = packed_tasks[name]
            fields = ["row_ids", "study_ids", "raw_formulation_hashes", "packed_feature_hashes"]
            if name == "mabvisc_log10_cp_by_source":
                fields.append("antibody_ids")
                assert task.antibody_ids is not None and np.any(task.antibody_ids != "")
            for field in fields:
                assert archive[field].dtype.kind == getattr(task, field).dtype.kind == "U"
                np.testing.assert_array_equal(getattr(task, field), archive[field])
        save_packed_task(task, tmp_path / path.name)

    reloaded = load_packed_tasks(tmp_path)
    assert reloaded.keys() == packed_tasks.keys()
    for name, task in packed_tasks.items():
        copy = reloaded[name]
        for field in ("X", "y", "row_ids", "study_ids", "raw_formulation_hashes",
                      "packed_feature_hashes", "antibody_ids"):
            np.testing.assert_array_equal(getattr(copy, field), getattr(task, field))
        assert copy.feature_names == task.feature_names
        assert copy.target_name == task.target_name


@pytest.fixture
def split_task():
    n = 12
    return BenchmarkTask(
        name="mabvisc_log10_cp_by_source", X=np.arange(n, dtype=np.float32)[:, None],
        y=np.arange(n, dtype=np.float32), study_ids=np.repeat(["lab-a", "lab-b", "lab-c"], 4),
        feature_names=["x"], target_name="y", row_ids=np.array([f"row-{i}" for i in range(n)]),
        raw_formulation_hashes=np.array(["common"] * n),
        packed_feature_hashes=np.array([f"packed-{i % 2}" for i in range(n)]),
        antibody_ids=np.array(["shared", "a", "", "a", "shared", "b", "", "b", "c", "c", "c", "c"]),
    )


@pytest.fixture
def split_manifest(split_task):
    manifest = make_cross_lab_kshot_splits(split_task, ks=(0, 1, 2), min_study_rows=4, seeds=(42,))
    assert len(manifest["splits"]) == 9
    return manifest


def test_validator_accepts_fresh_manifests(split_task, split_manifest, packed_tasks):
    validate_split_manifest(split_manifest, split_task, expected_tasks=split_task.name)
    real = make_cross_lab_kshot_splits(packed_tasks, seeds=(42,))
    assert real["max_source_rows"] == 256
    assert real["splits"]
    validate_split_manifest(real, packed_tasks, expected_tasks=packed_tasks)
    folds, _, _ = audit_manifest_collisions(real, packed_tasks)
    assert (folds["row_id_intersection_count"] == 0).all()


@pytest.mark.parametrize(
    ("corruption", "error"),
    (("query_in_source", "src_indices and query_indices overlap"),
     ("query_in_support", "support_indices and query_indices overlap"),
     ("target_in_source", "src_indices index .* must be outside target_study"),
     ("fingerprint", "Task fingerprint mismatch")),
)
def test_validator_rejects_leakage_and_stale_task(split_task, split_manifest, corruption, error):
    split = next(fold for fold in split_manifest["splits"] if fold["k"] == 1)
    if corruption == "query_in_source":
        split["src_indices"][0] = split["query_indices"][0]
    elif corruption == "query_in_support":
        split["support_indices"][0] = split["query_indices"][0]
    elif corruption == "target_in_source":
        # Held out of this fold's support and query, but still from the target study.
        excluded = set(split["support_indices"] + split["query_indices"])
        split["src_indices"][0] = next(
            i for i, study in enumerate(split_task.study_ids)
            if study == split["target_study"] and i not in excluded
        )
    else:
        split_task = replace(split_task, y=split_task.y + 1)
    with pytest.raises(ValueError, match=error):
        validate_split_manifest(split_manifest, split_task)


def test_regressor_device_local_predictions_and_validation():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = small_model()
    x_train = rng.normal(size=(12, 4)).astype(np.float32)
    x_train[0, 2] = np.nan
    y_train = rng.normal(10, 3, size=len(x_train)).astype(np.float32)
    x_test = rng.normal(size=(5, 4)).astype(np.float32)
    y_test = rng.normal(15, 2, size=len(x_test)).astype(np.float32)
    studies = ["a"] * 8 + ["b"] * 4
    reg = FormulationPFNRegressor(model, max_features=6, query_chunk_size=2)
    with pytest.raises(ValueError, match="max_features"):
        reg.fit(np.zeros((len(y_train), 7)), y_train)
    for invalid_y in (np.empty(0), np.full(len(x_train), np.nan)):
        with pytest.raises(ValueError, match="at least one finite target"):
            reg.fit(x_train[:len(invalid_y)], invalid_y)

    def exercise(device_model, regressor, device):
        regressor.fit(x_train, y_train, study_ids=studies, target_study_id="b")
        chunk_sizes = []

        def check_forward(module, inputs, logits):
            assert all(tensor.device.type == device for tensor in inputs[:2])
            assert logits.device.type == module.criterion.borders.device.type == device
            chunk_sizes.append(logits.shape[1])

        with device_model.register_forward_hook(check_forward):
            full = regressor.predict_full(x_test, y_test)
            mean = regressor.predict(x_test)
            qs = regressor.predict_quantiles(x_test)
            uncertainty = regressor.predict_with_uncertainty(x_test)
        assert chunk_sizes == [2, 2, 1] * 4
        assert set(full) == {"mean", "std", "q05", "q50", "q95", "crps", "nll"}
        assert all(values.shape == y_test.shape and np.isfinite(values).all() for values in full.values())
        assert np.all(full["std"] > 0) and np.all(full["crps"] >= 0)
        assert np.all(np.diff(qs, axis=1) >= 0)
        np.testing.assert_allclose(mean, full["mean"])
        np.testing.assert_allclose(qs, np.column_stack([full["q05"], full["q50"], full["q95"]]))
        for values, key in zip(uncertainty, ("mean", "std", "q05", "q95")):
            np.testing.assert_allclose(values, full[key])
        return full

    cpu = exercise(model, reg, "cpu")
    with pytest.raises(ValueError, match="max_features"):
        reg.predict(np.zeros((len(x_test), 7)))
    if torch.cuda.is_available():
        gpu_model = deepcopy(model)
        gpu_reg = FormulationPFNRegressor(gpu_model, device="cuda", max_features=6, query_chunk_size=2)
        cuda = exercise(gpu_model, gpu_reg, "cuda")
        for key, values in cpu.items():
            np.testing.assert_allclose(cuda[key], values, atol=2e-4, rtol=2e-4, err_msg=key)


def test_micro_training_with_mixed_length_online_episodes():
    torch.manual_seed(12)
    model = small_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    initial = model.head[-1].weight.detach().clone()
    cfg = FormulationPriorConfig(max_features=8, n_src_min=8, n_src_max=12)
    for step in range(3):
        batch = collate_episodes([
            generate_episode(cfg=cfg, base_seed=7, episode_idx=step * 2 + i, n_test=4 + i)
            for i in range(2)
        ])
        logits = model(batch["X"], batch["y_ctx"], batch["split_idx"], batch["ctx_valid"])
        loss = model.criterion.nll_loss(logits, batch["y_qry"], batch["qry_valid"])
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert not torch.equal(model.head[-1].weight, initial)


def test_three_missingness_regimes_cover_dense_moderate_and_liposome_like_sparse_rows():
    cfg = FormulationPriorConfig()
    realized = {"dense": [], "moderate": [], "sparse": []}
    for idx in range(150):
        x, _, _, _, meta = generate_episode(cfg=cfg, base_seed=291, episode_idx=idx)
        n_active = meta["n_raw_feats"]
        fraction = float(np.isnan(x[:, :n_active]).mean())
        assert fraction == meta["realized_missing_frac"]
        assert np.isnan(x[:, n_active:cfg.max_features]).all()
        realized[meta["missing_regime"]].append(fraction)
    assert all(realized.values())
    assert np.median(realized["dense"]) < 0.15
    assert 0.15 <= np.median(realized["moderate"]) <= 0.50
    assert np.median(realized["sparse"]) > 0.50
    assert any(0.65 <= fraction <= 0.75 for fraction in realized["sparse"])


def test_regression_metrics_cover_two_rows_and_reject_reversed_intervals():
    y = np.array([0.0, 1.0])
    assert spearman_rho(y, y) == 1
    assert spearman_rho(y, y[::-1]) == -1
    assert np.isnan(spearman_rho(y, np.ones(2)))
    with pytest.raises(ValueError, match="q05 must be <= q95"):
        winkler_90(y, y + 1, y - 1)
    metrics = compute_regression_metrics(y, y, y - 1, y + 1, np.full(2, 0.5), np.ones(2))
    assert metrics == {
        "mae": 0.0, "rmse": 0.0, "r2": 1.0, "spearman_rho": 1.0, "coverage_90": 1.0,
        "interval_width_90": 2.0, "winkler_90": 2.0, "crps": 0.5, "nll": 1.0,
    }


def test_paired_wilcoxon_averages_seeds_and_uses_shared_studies():
    a = pd.DataFrame({
        "target_study": ["a", "a", "a", "b", "a-only"],
        "seed": [1, 1, 2, 1, 1],
        "mae": [0, 2, 5, 2, 999],
    })
    b = pd.DataFrame({"target_study": ["a", "b", "b-only"], "seed": [1, 1, 1], "mae": [2, 0, 888]})
    result = paired_wilcoxon_by_study(a, b, "mae")
    assert result == {
        "n_studies": 2, "mean_a": 2.5, "mean_b": 1.0, "mean_diff_a_minus_b": 1.5,
        "median_diff_a_minus_b": 1.5, "statistic": 0.0, "p_value": 0.5,
    }


def test_active_learning_auc_uses_uneven_k_spacing():
    assert compute_al_auc([5, 0, 1], [1, 5, 3]) == {"auc": 12.0, "mean_over_k": 2.4}
    assert compute_al_auc([3], [1.5]) == {"auc": 0.0, "mean_over_k": 1.5}
    with pytest.raises(ValueError, match="ks must be unique"):
        compute_al_auc([1, 1], [0.3, 0.4])


def test_rq5_collision_audit_distinguishes_hash_matches_from_row_id_overlap(split_task, split_manifest):
    folds, rows, summary = audit_manifest_collisions(split_manifest, split_task)
    assert set(folds["boundary"]) == {"source-support", "source-test", "support-test"}
    assert summary["n_folds"] == len(split_manifest["splits"])
    assert len(folds) == 3 * summary["n_folds"]
    assert (folds["row_id_intersection_count"] == 0).all()
    assert all(value["row_id_intersection_count"] == 0 for value in summary["by_boundary"].values())
    assert summary["affected_raw_query_rows"] == summary["n_query"]
    assert 0 < summary["affected_packed_query_rows"] <= summary["affected_raw_query_rows"]
    assert folds["raw_colliding_pairs"].sum() > folds["packed_colliding_pairs"].sum() > 0
    assert rows["is_query"].any()


@pytest.mark.parametrize("exclude_unknown", (False, True))
def test_antibody_disjoint_splits_remove_shared_antibodies(split_task, exclude_unknown):
    manifest, audit = make_antibody_disjoint_splits(
        split_task, ks=(0, 2), min_study_rows=4, seeds=(42,), exclude_unknown_source=exclude_unknown,
    )
    validate_split_manifest(manifest, split_task, expected_tasks=split_task.name)
    assert len(manifest["splits"]) == audit["n_retained_folds"] == 6
    assert audit["n_excluded_folds"] == 0
    assert audit["exclude_unknown_source"] == exclude_unknown
    blank_source_present = False
    for fold in manifest["splits"]:
        source = set(split_task.antibody_ids[fold["src_indices"]])
        target = set(split_task.antibody_ids[split_task.study_ids == fold["target_study"]])
        assert source.isdisjoint(target - {""})
        blank_source_present |= "" in source
    assert blank_source_present == (not exclude_unknown)
    assert any(row["n_source_after_antibody_filter"] < row["n_source_study_disjoint"]
               for row in audit["retained_source_counts"])


@pytest.mark.parametrize(
    ("filename", "scale"),
    (("smoke.json", 0.85), ("dev_4m.json", 4.11), ("full_14m_10h.json", 13.01)),
)
def test_config_parameter_scales(filename, scale):
    cfg = json.loads((ROOT / "configs" / filename).read_text(encoding="utf-8"))["model"]
    head_version = cfg.pop("head_version")
    model = FormulationPFNModel(**cfg)
    assert model.criterion.HEAD_VERSION == head_version == "full_support_half_normal_v2"
    assert round(model.count_parameters() / 1_000_000, 2) == scale
