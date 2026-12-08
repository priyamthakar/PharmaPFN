"""Paired synthetic episodes for cumulative drug-release forecasting."""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass, field
from operator import index

import numpy as np
from scipy.special import expit

from .model import encode_curve_metadata


ARM_PRESETS = {
    "generic": {"enable_kinetics": False, "enable_assay_shift": False},
    "kinetics_only": {"enable_kinetics": True, "enable_assay_shift": False},
    "assay_shift_only": {"enable_kinetics": False, "enable_assay_shift": True},
    "full": {"enable_kinetics": True, "enable_assay_shift": True},
}

_K_EARLY = (0, 1, 2, 3, 5)
_SPLINE_DAYS = (0.0, 0.25, 1.0, 3.0, 8.0, 20.0, 50.0, 120.0)
_SPLINE_KNOTS = np.log1p(_SPLINE_DAYS)
_SPLINE_KNOTS.setflags(write=False)


@dataclass(frozen=True)
class ReleasePriorConfig:
    max_formulation_features: int = 24
    min_formulation_features: int = 6
    n_src_curves_min: int = 6
    n_src_curves_max: int = 12
    pts_per_src_min: int = 5
    pts_per_src_max: int = 10
    pts_target_total_min: int = 8
    pts_target_total_max: int = 14
    k_early_choices: tuple[int, ...] = _K_EARLY
    k_early_probs: tuple[float, ...] = (0.22, 0.20, 0.22, 0.20, 0.16)
    max_ctx_len: int = 160
    k_max: int = field(default=5, init=False)
    max_src_rows: int = field(init=False)

    def __post_init__(self) -> None:
        for lower, upper in (
            ("min_formulation_features", "max_formulation_features"),
            ("n_src_curves_min", "n_src_curves_max"),
            ("pts_per_src_min", "pts_per_src_max"),
            ("pts_target_total_min", "pts_target_total_max"),
        ):
            if not 1 <= index(getattr(self, lower)) <= index(getattr(self, upper)):
                raise ValueError(f"Expected 1 <= {lower} <= {upper}")

        choices = tuple(index(choice) for choice in self.k_early_choices)
        probs = tuple(float(prob) for prob in self.k_early_probs)
        if not choices or len(set(choices)) != len(choices) or not set(choices) <= set(_K_EARLY):
            raise ValueError(f"k_early_choices must be a nonempty subset of {_K_EARLY}")
        if len(probs) != len(choices) or min(probs) < 0 or not np.isclose(sum(probs), 1):
            raise ValueError("k_early_probs must match the choices and sum to one")
        if self.pts_target_total_min < max(max(choices) + 2, 3):
            raise ValueError("Target grids must support every configured K and its future points")
        if index(self.max_ctx_len) - self.k_max < self.pts_per_src_min:
            raise ValueError("Context must fit one source curve and five reserved target rows")

        object.__setattr__(self, "k_early_choices", choices)
        object.__setattr__(self, "k_early_probs", tuple(prob / sum(probs) for prob in probs))
        object.__setattr__(self, "max_src_rows", self.max_ctx_len - self.k_max)


def sha256_seed(*parts: str | int) -> int:
    """Hash an ordered sequence of integer and string seed components."""
    normalized = [part if isinstance(part, str) else index(part) for part in parts]
    encoded = json.dumps(normalized, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return int.from_bytes(hashlib.sha256(encoded).digest(), "big")


def _immutable(array: np.ndarray) -> np.ndarray:
    # A bytes-backed view also prevents callers from re-enabling writes.
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, eq=False)
class EpisodeScaffold:
    """Immutable structural and random inputs shared by all four prior arms."""

    formulation_features: np.ndarray
    active_features: tuple[int, ...]
    missingness: np.ndarray
    chemistry: np.ndarray
    group_ids: np.ndarray
    curve_times: tuple[np.ndarray, ...]
    source_curves: tuple[int, ...]
    k_early: int
    kinetics_family_id: int
    kinetics_params: np.ndarray
    generic_levels: np.ndarray
    time_scales: np.ndarray
    burst_scales: np.ndarray
    recovery: np.ndarray
    noise_innovations: tuple[np.ndarray, ...]
    x_ctx: np.ndarray
    ctx_valid: np.ndarray
    x_qry: np.ndarray
    qry_valid: np.ndarray
    t_qry: np.ndarray
    ctx_curves: np.ndarray
    ctx_times: np.ndarray
    ctx_noise: np.ndarray
    n_src_rows: int


def _group_assignments(rng: np.random.Generator, n_src: int) -> np.ndarray:
    # Curve zero is the target. Its group can also appear among the sources.
    n_groups = min(n_src + 1, int(rng.integers(2, 7)))
    group_ids = rng.integers(n_groups, size=n_src + 1)
    group_ids[rng.permutation(n_src + 1)[:n_groups]] = np.arange(n_groups)
    return group_ids


def _formulations(
    cfg: ReleasePriorConfig, group_ids: np.ndarray, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    width = max(6, cfg.max_formulation_features)
    group_signal = rng.normal(size=(int(group_ids.max()) + 1, width))
    signal = 0.65 * group_signal[group_ids] + 0.76 * rng.normal(size=(len(group_ids), width))
    log_mw = 10.3 + 0.9 * signal[:, 0]
    la_ga_ratio = np.where(signal[:, 1] < -1.4, 0.0, np.exp(0.5 + signal[:, 1]))
    lactide_fraction = la_ga_ratio / (1.0 + la_ga_ratio)
    log_sa_v = -2.0 + 0.8 * signal[:, 2]
    initial_dm = 0.03 + 0.27 * expit(signal[:, 3])
    dlc = initial_dm / (1.0 + initial_dm) * (0.35 + 0.60 * expit(signal[:, 4]))

    descriptors = signal.copy()
    descriptors[:, :6] = np.column_stack(
        (log_mw, la_ga_ratio, log_sa_v, initial_dm, dlc, signal[:, 5]),
    )
    chemistry = np.column_stack((
        (log_mw - 10.3) / 0.9,
        4.0 * (lactide_fraction - 0.6),
        (log_sa_v + 2.0) / 0.8,
        (initial_dm - 0.15) / 0.07,
        (dlc - 0.09) / 0.04,
        signal[:, 5],
    ))
    return descriptors, chemistry


def _time_grid(rng: np.random.Generator, n: int, include_origin: bool) -> np.ndarray:
    n_positive = n - int(include_origin)
    # Vary the endpoint and jitter within disjoint log-time strata.
    horizon = rng.uniform(np.log(5.0), np.log(_SPLINE_DAYS[-1]))
    strata = (np.arange(n_positive) + rng.uniform(0.1, 0.9, n_positive)) / max(n_positive, 1)
    times = np.exp(np.log(0.025) + (horizon - np.log(0.025)) * strata).astype(np.float32)
    if include_origin:
        times = np.concatenate((np.zeros(1, dtype=np.float32), times))
    return times


def _pack_source_curves(
    rng: np.random.Generator, group_ids: np.ndarray, times: tuple[np.ndarray, ...], budget: int,
) -> tuple[int, ...]:
    groups: dict[int, deque[int]] = {}
    for curve in rng.permutation(len(group_ids) - 1) + 1:
        groups.setdefault(int(group_ids[curve]), deque()).append(int(curve))
    queue = deque(groups.values())
    packed = []
    while queue and budget:
        members = queue.popleft()
        curve = members.popleft()
        if len(times[curve]) <= budget:
            packed.append(curve)
            budget -= len(times[curve])
        if members:
            queue.append(members)
    return tuple(packed)


def _generic_levels(rng: np.random.Generator, chemistry: np.ndarray) -> np.ndarray:
    n_intervals = len(_SPLINE_DAYS) - 1
    baseline = rng.normal(0.0, 0.8, n_intervals)
    covariate_weights = rng.normal(0.0, 0.35, (chemistry.shape[1], n_intervals))
    logits = baseline + chemistry @ covariate_weights
    logits += rng.normal(0.0, 0.25, logits.shape)
    increments = np.exp(logits - logits.max(axis=1, keepdims=True))
    cumulative = np.cumsum(increments, axis=1)
    return np.column_stack((np.zeros(len(chemistry)), cumulative / cumulative[:, -1:]))


def build_episode_scaffold(
    cfg: ReleasePriorConfig, base_seed: int, episode_idx: int,
) -> EpisodeScaffold:
    """Build one arm-independent episode with a separate RNG for each source of variation."""
    def stream(name: str) -> np.random.Generator:
        return np.random.default_rng(sha256_seed(base_seed, episode_idx, name))

    group_rng = stream("groups_and_curves")
    n_src = int(group_rng.integers(cfg.n_src_curves_min, cfg.n_src_curves_max + 1))
    group_ids = _group_assignments(group_rng, n_src)

    covariate_rng = stream("covariates")
    descriptors, chemistry = _formulations(cfg, group_ids, covariate_rng)
    n_active = covariate_rng.integers(cfg.min_formulation_features, cfg.max_formulation_features + 1)
    active_features = tuple(covariate_rng.permutation(cfg.max_formulation_features)[:n_active])
    features = np.full((n_src + 1, cfg.max_formulation_features), np.nan, dtype=np.float32)
    features[:, active_features] = descriptors[:, :n_active]
    missing_rng = stream("missingness")
    missing_fraction = missing_rng.uniform(0.0, 0.25, size=(n_src + 1, 1))
    features[missing_rng.random(features.shape) < missing_fraction] = np.nan

    grid_rng = stream("time_grids")
    n_target = grid_rng.integers(cfg.pts_target_total_min, cfg.pts_target_total_max + 1)
    src_max = min(cfg.pts_per_src_max, cfg.max_src_rows)
    source_sizes = grid_rng.integers(cfg.pts_per_src_min, src_max + 1, n_src)
    source_origins = (source_sizes > 1) & (grid_rng.random(n_src) < 0.35)
    times = (_time_grid(grid_rng, n_target, False),) + tuple(
        _time_grid(grid_rng, size, bool(origin)) for size, origin in zip(source_sizes, source_origins)
    )
    packed = _pack_source_curves(group_rng, group_ids, times, cfg.max_src_rows)
    k_early = int(stream("k_early").choice(cfg.k_early_choices, p=cfg.k_early_probs))

    kinetics_rng = stream("kinetics_params")
    family = int(kinetics_rng.choice((1, 2, 3, 4), p=(0.30, 0.30, 0.20, 0.20)))
    kinetics_params = kinetics_rng.normal(size=(n_src + 1, 6))
    generic_levels = _generic_levels(stream("generic_params"), chemistry)

    shift_rng = stream("shift_params")
    n_groups = int(group_ids.max()) + 1
    time_scales = np.exp(shift_rng.uniform(-0.65, 0.65, n_groups))
    burst_scales = np.exp(shift_rng.uniform(-0.55, 0.55, n_groups))
    recovery = shift_rng.uniform(0.80, 1.07, n_groups)
    noise_rng = stream("noise_innovations")
    innovations = tuple(noise_rng.standard_normal(len(grid)) for grid in times)

    n_src_rows = sum(len(times[curve]) for curve in packed)
    ctx_curves = np.concatenate((
        np.repeat(packed, [len(times[curve]) for curve in packed]),
        np.zeros(k_early, dtype=np.intp),
    ))
    ctx_times = np.concatenate([times[curve] for curve in packed] + [times[0][:k_early]])
    ctx_noise = np.concatenate([innovations[curve] for curve in packed] + [innovations[0][:k_early]])
    query_times = times[0][k_early:]
    ctx_meta, qry_meta = encode_curve_metadata(
        ctx_curves, group_ids[ctx_curves], 0, group_ids[0], len(query_times),
        seed_salt=sha256_seed(base_seed, episode_idx, "groups_and_curves", "curve_codes"),
    )
    ctx_valid = np.zeros(cfg.max_ctx_len, dtype=bool)
    ctx_valid[:n_src_rows] = True
    ctx_valid[cfg.max_src_rows:cfg.max_src_rows + k_early] = True
    qry_valid = np.arange(cfg.pts_target_total_max) < len(query_times)
    width = cfg.max_formulation_features + 4
    x_ctx = np.zeros((cfg.max_ctx_len, width), dtype=np.float32)
    x_qry = np.zeros((cfg.pts_target_total_max, width), dtype=np.float32)
    x_ctx[ctx_valid] = np.column_stack((features[ctx_curves], np.log1p(ctx_times), ctx_meta))
    x_qry[qry_valid] = np.column_stack((
        np.broadcast_to(features[0], (len(query_times), features.shape[1])),
        np.log1p(query_times),
        qry_meta,
    ))
    t_qry = np.zeros(cfg.pts_target_total_max, dtype=np.float32)
    t_qry[qry_valid] = query_times

    return EpisodeScaffold(
        formulation_features=_immutable(features),
        active_features=active_features,
        missingness=_immutable(np.isnan(features)),
        chemistry=_immutable(chemistry),
        group_ids=_immutable(group_ids),
        curve_times=tuple(_immutable(grid) for grid in times),
        source_curves=packed,
        k_early=k_early,
        kinetics_family_id=family,
        kinetics_params=_immutable(kinetics_params),
        generic_levels=_immutable(generic_levels),
        time_scales=_immutable(time_scales),
        burst_scales=_immutable(burst_scales),
        recovery=_immutable(recovery),
        noise_innovations=tuple(_immutable(noise) for noise in innovations),
        x_ctx=_immutable(x_ctx),
        ctx_valid=_immutable(ctx_valid),
        x_qry=_immutable(x_qry),
        qry_valid=_immutable(qry_valid),
        t_qry=_immutable(t_qry),
        ctx_curves=_immutable(ctx_curves),
        ctx_times=_immutable(ctx_times),
        ctx_noise=_immutable(ctx_noise),
        n_src_rows=n_src_rows,
    )


def _family_id(scaffold: EpisodeScaffold, arm: str) -> int:
    return scaffold.kinetics_family_id if ARM_PRESETS[arm]["enable_kinetics"] else 4


def _latent_release(
    scaffold: EpisodeScaffold,
    family: int,
    curves: np.ndarray,
    time: np.ndarray,
    burst_rate_scale: float | np.ndarray = 1.0,
) -> np.ndarray:
    time = np.asarray(time, dtype=np.float64)
    if family == 4:
        log_time = np.clip(np.log1p(time), 0.0, _SPLINE_KNOTS[-1])
        left = np.clip(np.searchsorted(_SPLINE_KNOTS, log_time) - 1, 0, len(_SPLINE_KNOTS) - 2)
        fraction = (log_time - _SPLINE_KNOTS[left]) / (_SPLINE_KNOTS[left + 1] - _SPLINE_KNOTS[left])
        low = scaffold.generic_levels[curves, left]
        high = scaffold.generic_levels[curves, left + 1]
        release = low + fraction * (high - low)
    else:
        mw, lactide, area, initial_dm, dlc, material = scaffold.chemistry[curves].T
        p0, p1, p2, p3, p4, p5 = scaffold.kinetics_params[curves].T
        if family == 3:
            tau = np.exp(1.8 + 0.44 * mw + 0.45 * lactide - 0.37 * area + 0.45 * p0)
            beta = 0.45 + 1.75 * expit(p1 + 0.3 * material - 0.25 * dlc)
            release = -np.expm1(-np.power(time / tau, beta))
        else:
            burst = 0.06 + 0.34 * expit(p0 + 0.4 * area + 0.45 * dlc - 0.25 * initial_dm)
            tau_b = 0.08 + 0.42 * expit(p1 - 0.35 * area)
            burst_release = -np.expm1(-time * burst_rate_scale / tau_b)
            rate = np.exp(-1.9 - 0.28 * mw - 0.32 * lactide + 0.36 * area + 0.4 * p2)
            if family == 1:
                exponent = 0.28 + 0.61 * expit(p3 + 0.28 * material)
                diffusion = -np.expm1(-rate * np.power(time, exponent))
                release = burst * burst_release + (1.0 - burst) * diffusion
            else:
                diffusion_weight = (1.0 - burst) * (0.18 + 0.42 * expit(p3 - 0.22 * dlc))
                diffusion = -np.expm1(-rate * np.sqrt(time))
                lag = np.exp(1.55 + 0.48 * mw + 0.53 * lactide - 0.42 * area + 0.22 * dlc + 0.4 * p4)
                slope = np.exp(-0.45 - 0.25 * mw - 0.2 * lactide + 0.19 * area - 0.12 * dlc + 0.35 * p5)
                # Algebraic form of (sigmoid(t) - sigmoid(0)) / (1 - sigmoid(0)).
                erosion = expit(slope * (time - lag)) * -np.expm1(-slope * time)
                release = (
                    burst * burst_release + diffusion_weight * diffusion
                    + (1.0 - burst - diffusion_weight) * erosion
                )
    return np.clip(release, 0.0, 1.0)


def unshifted_latent_release(
    scaffold: EpisodeScaffold, arm: str, curve_idx: int, time_days: np.ndarray,
) -> np.ndarray:
    """Evaluate the latent fraction before any group shift, recovery, or noise."""
    curve = index(curve_idx)
    if not 0 <= curve < len(scaffold.group_ids):
        raise IndexError("curve_idx is outside the episode")
    time = np.asarray(time_days, dtype=np.float64)
    if not np.all(np.isfinite(time) & (time >= 0)):
        raise ValueError("time_days must be finite and nonnegative")
    return _latent_release(scaffold, _family_id(scaffold, arm), np.asarray(curve), time)


def _observe(
    scaffold: EpisodeScaffold,
    family: int,
    shift: bool,
    curves: np.ndarray,
    times: np.ndarray,
    innovations: np.ndarray,
) -> np.ndarray:
    if shift:
        groups = scaffold.group_ids[curves]
        latent = _latent_release(
            scaffold, family, curves, times * scaffold.time_scales[groups],
            scaffold.burst_scales[groups],
        )
        mean = scaffold.recovery[groups] * latent
        noise_scale = 0.008 + 0.022 * latent
    else:
        mean = _latent_release(scaffold, family, curves, times)
        noise_scale = 0.016
    observed = np.clip(mean + noise_scale * innovations, 0.0, 1.08)
    return np.where(times == 0, 0.0, observed).astype(np.float32)


def generate_release_episode(
    cfg: ReleasePriorConfig, arm: str, base_seed: int, episode_idx: int,
) -> dict[str, np.ndarray]:
    """Generate fixed-size model inputs, targets, masks, and scalar episode metadata."""
    shift = ARM_PRESETS[arm]["enable_assay_shift"]
    scaffold = build_episode_scaffold(cfg, base_seed, episode_idx)
    family = _family_id(scaffold, arm)
    y_ctx = np.zeros(cfg.max_ctx_len, dtype=np.float32)
    y_ctx[scaffold.ctx_valid] = _observe(
        scaffold, family, shift, scaffold.ctx_curves, scaffold.ctx_times, scaffold.ctx_noise,
    )
    y_qry = np.zeros(cfg.pts_target_total_max, dtype=np.float32)
    target_times = scaffold.curve_times[0][scaffold.k_early:]
    y_qry[scaffold.qry_valid] = _observe(
        scaffold, family, shift, np.zeros(len(target_times), dtype=np.intp),
        target_times, scaffold.noise_innovations[0][scaffold.k_early:],
    )
    return {
        "x_ctx": scaffold.x_ctx.copy(),
        "y_ctx": y_ctx,
        "ctx_valid": scaffold.ctx_valid.copy(),
        "x_qry": scaffold.x_qry.copy(),
        "y_qry": y_qry,
        "qry_valid": scaffold.qry_valid.copy(),
        "t_qry": scaffold.t_qry.copy(),
        "k_early": np.asarray(scaffold.k_early, dtype=np.int32),
        "family_id": np.asarray(family, dtype=np.int32),
        "n_src_rows": np.asarray(scaffold.n_src_rows, dtype=np.int32),
    }


def generate_release_batch(
    cfg: ReleasePriorConfig, arm: str, base_seed: int, start_idx: int, batch_size: int,
) -> dict[str, np.ndarray]:
    """Stack consecutive independently indexed episodes along the batch axis."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    episodes = [
        generate_release_episode(cfg, arm, base_seed, episode_idx)
        for episode_idx in range(start_idx, start_idx + batch_size)
    ]
    return {key: np.stack([episode[key] for episode in episodes]) for key in episodes[0]}
