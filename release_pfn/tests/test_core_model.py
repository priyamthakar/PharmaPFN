"""CPU checks for the ReleasePFN distribution, backbone, and inference APIs."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.integrate import quad
from scipy.special import erfc, softmax

from release_pfn import (
    BarDistribution,
    FullSupportBarDistribution,
    ReleasePFNModel,
    ReleasePFNRegressor,
    encode_curve_metadata,
    project_monotonic_release,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_crps_and_cdf_quantile_accuracy(record_property):
    head = FullSupportBarDistribution(num_bins=16)
    assert BarDistribution is FullSupportBarDistribution
    assert head.HEAD_VERSION == "full_support_half_normal_v2"
    rng = np.random.default_rng(42)
    raw_logits = rng.normal(size=(10, head.num_bins))
    raw_logits[:5, 0] += 2
    raw_logits[5:, -1] += 2
    logits = torch.from_numpy(raw_logits)
    borders = head.borders.numpy().astype(np.float64)
    widths = np.diff(borders)
    joins = borders[1:-1]
    scales = widths[[0, -1]] / 0.6744897501960817
    targets = np.array([-24, -8, -3.5, joins[0], -0.7, 0, 1.25, joins[-1], 8, 24])
    reference = []
    for p, target in zip(softmax(raw_logits, axis=-1), targets):
        cumulative = np.cumsum(p)

        def cdf(u):
            if u <= joins[0]:
                return p[0] * erfc((joins[0] - u) / (scales[0] * np.sqrt(2)))
            if u >= joins[-1]:
                return 1 - p[-1] * erfc((u - joins[-1]) / (scales[1] * np.sqrt(2)))
            idx = np.searchsorted(joins, u)
            return cumulative[idx - 1] + p[idx] * (u - borders[idx]) / widths[idx]

        breaks = [-np.inf, *np.unique(np.r_[joins, target]), np.inf]
        value = sum(
            quad(lambda u: (cdf(u) - (u >= target)) ** 2, lo, hi, epsabs=1e-12)[0]
            for lo, hi in zip(breaks[:-1], breaks[1:])
        )
        reference.append(value)

    scores = head.crps(logits, torch.from_numpy(targets))
    assert scores.dtype == torch.float64
    crps_error = (scores - scores.new_tensor(reference)).abs().max().item()
    levels = logits.new_tensor([1e-10, 1e-5, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.99999, 1 - 1e-10])
    quantiles = head.quantiles(logits, levels)
    round_trip = head.cdf(logits.unsqueeze(1), quantiles)
    cdf_error = (round_trip - levels).abs().max().item()
    record_property("max_crps_error", crps_error)
    record_property("max_cdf_error", cdf_error)
    print(f"max CRPS error={crps_error:.17g}, max CDF error={cdf_error:.17g}")
    assert crps_error < 1e-5
    assert cdf_error < 1e-5


def test_inverse_cdf_sampling():
    head = FullSupportBarDistribution(num_bins=16)
    logits = torch.zeros(2, 3, 16, dtype=torch.float64)
    generator = torch.Generator().manual_seed(42)
    draws = head.sample(logits, 4096, generator)
    assert draws.shape == (4096, 2, 3)
    assert torch.isfinite(draws).all()
    assert torch.equal(draws, head.sample(logits, 4096, generator.manual_seed(42)))
    assert head.sample(logits, 0).shape == (0, 2, 3)
    u = head.cdf(logits, draws)
    torch.testing.assert_close(u.mean(dim=0), torch.full_like(u[0], 0.5), rtol=0, atol=0.02)
    assert not torch.equal(draws[:, 0, 0], draws[:, 0, 1])


def _small_model():
    with torch.random.fork_rng():
        torch.manual_seed(101)
        return ReleasePFNModel(d_model=32, num_layers=2, num_heads=4, d_ff=64, num_bins=16)


def test_bitwise_query_and_context_invariance():
    model = _small_model().eval()
    gen = torch.Generator().manual_seed(12)
    context = torch.randn(1, 5, 7, generator=gen)
    query = torch.randn(1, 37, 7, generator=gen)
    y = torch.randn(1, 5, generator=gen)
    order = torch.randperm(query.shape[1], generator=gen)
    context_states = []

    def capture(_module, _inputs, output):
        context_states.append(output[:, :context.shape[1]].clone())

    def assert_same_context(reference, actual):
        assert len(reference) >= len(model.blocks) and len(actual) >= len(model.blocks)
        for i, state in enumerate(actual):
            assert torch.equal(reference[i % len(model.blocks)], state)

    hooks = [block.register_forward_hook(capture) for block in model.blocks]
    try:
        @torch.inference_mode()
        def predict(q):
            context_states.clear()
            logits = model(torch.cat((context, q), dim=1), y, context.shape[1])
            return logits, tuple(context_states)

        baseline, before = predict(query)
        permuted, after = predict(query[:, order])
        assert torch.equal(permuted, baseline[:, order])
        assert_same_context(before, after)

        other = torch.randn(query.shape, generator=torch.Generator().manual_seed(72))
        changed, after = predict(torch.cat((query[:, :1], other), dim=1))
        assert torch.equal(changed[:, :1], baseline[:, :1])
        assert_same_context(before, after)

        singleton, after = predict(query[:, :1])
        assert torch.equal(singleton, baseline[:, :1])
        assert_same_context(before, after)
    finally:
        for hook in hooks:
            hook.remove()


def test_mixed_context_padding_invariance():
    model = _small_model().eval()
    generator = torch.Generator().manual_seed(52)
    x = torch.randn(2, 10, 7, generator=generator)
    y = torch.randn(2, 6, generator=generator)
    valid = torch.tensor([[True, True, True, True, True, True], [False, True, False, True, True, False]])
    x[0, 1, 2] = torch.nan
    y[1, 3] = torch.nan
    changed_x = x.clone()
    changed_y = y.clone()
    changed_x[:, :6][~valid] = torch.inf
    changed_y[~valid] = -1e30
    with torch.inference_mode():
        padded = model(x, y, 6, valid)
        assert torch.equal(padded, model(changed_x, changed_y, 6, valid))
        for i, mask in enumerate(valid):
            compact_x = torch.cat((x[i, :6][mask], x[i, 6:])).unsqueeze(0)
            compact_y = y[i, mask].unsqueeze(0)
            compact = model(compact_x, compact_y, int(mask.sum()))
            torch.testing.assert_close(padded[i:i + 1], compact, atol=1e-6, rtol=1e-6)


def test_curve_metadata_is_row_order_independent():
    curves = ["A", "B", "A", "C"]
    groups = ["x", "x", "x", "y"]
    ctx, qry = encode_curve_metadata(curves, groups, "A", "x", 2, seed_salt=9)
    order = [3, 0, 2, 1]
    reordered, same_qry = encode_curve_metadata(
        [curves[i] for i in order], [groups[i] for i in order], "A", "x", 2, seed_salt=9,
    )
    assert ctx.shape == (4, 3) and qry.shape == (2, 3)
    assert ctx.dtype == qry.dtype == np.float32
    np.testing.assert_array_equal(ctx[:, :2], [[1, 1], [0, 1], [1, 1], [0, 0]])
    np.testing.assert_array_equal(reordered, ctx[order])
    np.testing.assert_array_equal(qry, same_qry)
    np.testing.assert_array_equal(qry[0], ctx[0])


def test_pava_projection():
    raw = np.array([1.0, 0.0, 0.0, 0.8, 0.6, 1.2])
    expected = np.array([1 / 3, 1 / 3, 1 / 3, 0.7, 0.7, 1.2])
    result = project_monotonic_release(raw)
    np.testing.assert_allclose(result, expected, atol=1e-15, rtol=0)
    assert np.all(np.diff(result) >= 0)
    # For the least-squares optimum, residuals sum to zero in each pooled block.
    np.testing.assert_allclose(np.cumsum(raw - result)[[2, 4, 5]], 0, atol=1e-15)
    order = [2, 5, 0, 1, 4, 3]
    np.testing.assert_allclose(project_monotonic_release(raw[order], times=order), expected[order])
    monotone = np.array([0.0, 0.2, 0.2, 0.7, 1.0])
    np.testing.assert_array_equal(project_monotonic_release(monotone), monotone)
    np.testing.assert_allclose(project_monotonic_release(raw, clip_low=0.4, clip_high=1), np.clip(expected, 0.4, 1))


def _configured_model(name):
    config = json.loads((ROOT / "configs" / f"{name}.json").read_text())["model"]
    assert config.pop("head_version") == FullSupportBarDistribution.HEAD_VERSION
    return ReleasePFNModel(**config)


@pytest.mark.parametrize(
    ("name", "count"), [("smoke", 845632), ("dev_4m", 4974436), ("full_13m_10h", 13008996)],
)
def test_parameter_counts(name, count):
    assert _configured_model(name).count_parameters() == count


def test_smoke_backward_and_regressor():
    model = _configured_model("smoke")
    rng = np.random.default_rng(23)
    features = rng.normal(size=(8, 5)).astype(np.float32)
    features[2, 1] = np.nan
    targets = rng.uniform(0, 1, size=8).astype(np.float32)
    curves = ["src", "src", "src", "target"]
    groups = ["a", "a", "a", "b"]
    ctx, qry = encode_curve_metadata(curves, groups, "target", "b", 4)
    x = torch.from_numpy(np.hstack((features, np.vstack((ctx, qry)))))[None]
    y = torch.from_numpy(targets)[None]
    logits = model(x, y[:, :4], 4)
    assert logits.shape == (1, 4, 64) and torch.isfinite(logits).all()
    loss = model.criterion.nll(logits, y[:, 4:]) + model.criterion.crps(logits, y[:, 4:]).mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    regressor = ReleasePFNRegressor(model, query_chunk_size=2)
    regressor.fit(features[:4], targets[:4], curves, groups, "target", "b")
    times = np.array([3.0, 1.0, 7.0, 2.0])
    result = regressor.predict_full(features[4:], targets[4:], times, n_mc_samples=5, mc_seed=123)
    assert set(result) == {"mean", "std", "q05", "q50", "q95", "mean_mono", "q50_mono", "crps", "nll", "samples"}
    for key, values in result.items():
        assert values.shape == ((5, 4) if key == "samples" else (4,))
        assert np.isfinite(values).all()
    for key in ("mean_mono", "q50_mono"):
        assert np.all(np.diff(result[key][np.argsort(times)]) >= 0)
    assert (result["q05"] <= result["q50"]).all() and (result["q50"] <= result["q95"]).all()
    regressor.query_chunk_size = 3
    repeated = regressor.predict_full(features[4:], n_mc_samples=5, mc_seed=123)
    np.testing.assert_array_equal(result["samples"], repeated["samples"])
