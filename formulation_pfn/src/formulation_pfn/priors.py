"""Paired synthetic priors and episode datasets for FormulationPFN."""
from __future__ import annotations

import json
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaincinv
from torch.utils.data import Dataset, IterableDataset, get_worker_info

from .model import encode_study_metadata

ABLATION_MODES = ("full", "generic", "mixture_only", "batch_only")
_DEFAULT_CTX_BUCKETS = (128, 192, 256, 320)
_DEFAULT_CTX_PROBS = (0.25, 0.25, 0.30, 0.20)
SHARD_SCHEMA_VERSION = 1

RowData = tuple[np.ndarray, np.ndarray]
RowSampler = Callable[[np.random.Generator, np.ndarray, np.ndarray], RowData]
Episode = tuple[np.ndarray, np.ndarray, np.ndarray, int]
EpisodeWithMeta = tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, object]]


def _normalize_probs(probs: Sequence[float], count: int) -> np.ndarray:
    weights = np.asarray(probs, dtype=np.float64)
    if weights.shape != (count,) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Sampling choices require matching finite nonnegative weights with a positive sum")
    return weights / weights.sum()


@dataclass
class FormulationPriorConfig:
    ablation: str = "full"
    max_features: int = 32
    min_features: int = 6
    n_src_min: int | None = None
    n_src_max: int | None = None
    n_test: int = 64
    k_target_choices: tuple[int, ...] = (0, 1, 2, 3, 5, 10, 20)
    k_target_probs: tuple[float, ...] = (0.20, 0.12, 0.12, 0.18, 0.16, 0.14, 0.08)
    use_mixture_physics: bool | None = None
    use_batch_shift: bool | None = None
    ctx_size_buckets: tuple[int, ...] | None = None
    ctx_size_probs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.ablation not in ABLATION_MODES:
            raise ValueError(f"Unknown ablation={self.ablation!r}; expected one of {ABLATION_MODES}")
        if self.use_mixture_physics is None:
            self.use_mixture_physics = self.ablation in ("full", "mixture_only")
        if self.use_batch_shift is None:
            self.use_batch_shift = self.ablation in ("full", "batch_only")
        if not 1 <= self.min_features <= self.max_features or self.n_test < 1:
            raise ValueError("Require 1 <= min_features <= max_features and n_test >= 1")
        if self.ctx_size_buckets is None and self.n_src_min is None and self.n_src_max is None:
            self.ctx_size_buckets = _DEFAULT_CTX_BUCKETS
        if self.ctx_size_buckets is not None:
            self.ctx_size_buckets = tuple(self.ctx_size_buckets)
            if self.ctx_size_probs is None:
                self.ctx_size_probs = (
                    _DEFAULT_CTX_PROBS if self.ctx_size_buckets == _DEFAULT_CTX_BUCKETS
                    else (1.0,) * len(self.ctx_size_buckets)
                )
            self.ctx_size_probs = tuple(_normalize_probs(self.ctx_size_probs, len(self.ctx_size_buckets)))
            if min(self.ctx_size_buckets) < 2:
                raise ValueError("Context size buckets must leave room for at least two source rows")
        else:
            if self.ctx_size_probs is not None:
                raise ValueError("ctx_size_probs requires ctx_size_buckets")
            self.n_src_min = 80 if self.n_src_min is None else self.n_src_min
            self.n_src_max = 320 if self.n_src_max is None else self.n_src_max
            if not 2 <= self.n_src_min <= self.n_src_max:
                raise ValueError("Require 2 <= n_src_min <= n_src_max")
        self.k_target_choices = tuple(self.k_target_choices)
        self.k_target_probs = tuple(_normalize_probs(self.k_target_probs, len(self.k_target_choices)))
        if min(self.k_target_choices) < 0:
            raise ValueError("Target support sizes must be nonnegative")
        if self.ctx_size_buckets is not None and not any(
            k <= min(self.ctx_size_buckets) - 2 and p > 0
            for k, p in zip(self.k_target_choices, self.k_target_probs)
        ):
            raise ValueError("Every context bucket needs a feasible target support size")

    @classmethod
    def from_dict(cls, d: dict[str, object], ablation: str = "full") -> FormulationPriorConfig:
        keys = cls.__dataclass_fields__.keys() - {"ablation"}
        return cls(ablation=ablation, **{key: d[key] for key in keys & d.keys()})


PriorConfig = FormulationPriorConfig


def _apply_act(x: np.ndarray, kind: int) -> np.ndarray:
    if kind == 0:
        return np.tanh(x)
    if kind == 1:
        return np.maximum(0.0, x) - 0.1 * np.maximum(0.0, -x)
    if kind == 2:
        return np.sin(x)
    return x / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))


def _generic_scm(task_rng: np.random.Generator, n_feats: int) -> RowSampler:
    """Draw a shared nonlinear SCM and return its row sampler."""
    latent_dim = int(task_rng.integers(3, max(4, min(10, n_feats))))
    W_in = task_rng.normal(0.0, 1.0 / np.sqrt(latent_dim), size=(latent_dim, n_feats))
    n_hidden = int(task_rng.integers(16, 48))
    cur_dim = latent_dim
    layers = []
    for _ in range(int(task_rng.integers(2, 4))):
        W = task_rng.normal(0.0, 1.2 / np.sqrt(cur_dim), size=(cur_dim, n_hidden))
        b = task_rng.normal(0.0, 0.3, size=n_hidden)
        layers.append((W, b, int(task_rng.integers(0, 4))))
        cur_dim = n_hidden
    w_out = task_rng.normal(0.0, 1.0 / np.sqrt(cur_dim), size=cur_dim)

    def sample(rng: np.random.Generator, shift: np.ndarray, scale: np.ndarray) -> RowData:
        n_rows = len(shift)
        z = rng.standard_normal((n_rows, latent_dim))
        z = z * scale[:, :latent_dim] + shift[:, :latent_dim]
        X = z @ W_in + rng.normal(0.0, 0.25, size=(n_rows, n_feats))
        h = z
        for W, b, act in layers:
            h = _apply_act(h @ W + b, act)
        return X.astype(np.float32), h @ w_out

    return sample


def _simplex_nanoparticle(task_rng: np.random.Generator, n_feats: int) -> RowSampler:
    """Share simplex task parameters and use fixed scales for derived features."""
    alpha_base = task_rng.uniform(0.6, 3.0, size=(1, 4))
    feature_scales = (0.2, 0.2, 0.2, 0.2, 1.8, 2.2, 0.6, 2.5, 35.0, 180.0, 0.1)
    n_base = min(len(feature_scales), n_feats)
    interaction_cols = task_rng.integers(n_base, size=(n_feats - n_base, 2))
    g1, g2 = task_rng.uniform(0.25, 0.85), task_rng.uniform(0.05, 0.35)
    peg_thresh = task_rng.uniform(0.01, 0.06)
    c_logp_opt = task_rng.uniform(3.0, 8.0)
    mode = int(task_rng.integers(0, 3))
    pka = task_rng.uniform(5.8, 7.2)

    def sample(rng: np.random.Generator, row_shift: np.ndarray, row_scale: np.ndarray) -> RowData:
        n_rows = len(row_shift)
        alpha_rows = np.clip(alpha_base * np.exp(0.35 * row_shift[:, :4]), 0.3, 6.0)
        # An inverse-CDF draw shares the same uniforms under either lab shift.
        g = gammaincinv(alpha_rows, rng.random(alpha_rows.shape))
        w = g / np.maximum(g.sum(axis=1, keepdims=True), 1e-8)

        frr = np.exp(rng.normal(1.2, 0.45, size=n_rows) * row_scale[:, 4] + 0.35 * row_shift[:, 4])
        tfr = np.exp(rng.normal(1.6, 0.40, size=n_rows) * row_scale[:, 5] + 0.30 * row_shift[:, 5])
        ph = np.clip(rng.normal(7.0, 0.6, size=n_rows) + 0.35 * row_shift[:, 6], 4.0, 9.5)
        clogp = rng.normal(5.0, 2.5, size=n_rows) + 0.4 * row_shift[:, 7]
        tpsa = np.abs(rng.normal(85.0, 35.0, size=n_rows) + 12.0 * row_shift[:, 8])
        mw = np.clip(rng.normal(680.0, 180.0, size=n_rows), 180.0, 2000.0)
        dl_ratio = np.exp(rng.normal(-1.8, 0.5, size=n_rows) + 0.2 * row_shift[:, 9])

        base_feats = [w[:, 0], w[:, 1], w[:, 2], w[:, 3], frr, tfr, ph, clogp, tpsa, mw, dl_ratio]
        X = np.zeros((n_rows, n_feats), dtype=np.float32)
        m_base = min(len(base_feats), n_feats)
        for j in range(m_base):
            X[:, j] = base_feats[j]
        for j, (i1, i2) in enumerate(interaction_cols, start=m_base):
            X[:, j] = 0.6 * X[:, i1] * X[:, i2] / (feature_scales[i1] + 1.0) + rng.normal(0.0, 0.5, size=n_rows)

        packing_stress = np.maximum(0.0, peg_thresh - w[:, 3]) * 18.0 + np.maximum(0.0, w[:, 0] - 0.68) * 6.0
        y_size = (
            40.0
            + 110.0 * (frr ** (-g1))
            + 25.0 * (tfr ** (-g2))
            + 35.0 * np.exp(np.clip(packing_stress, 0.0, 3.5))
            + 12.0 * ((clogp - c_logp_opt) / 3.0) ** 2
            + 15.0 * np.tanh((ph - 6.8) * (w[:, 0] - 0.35))
            + 20.0 * dl_ratio
        )
        if mode == 0:
            y = np.log1p(np.maximum(y_size, 5.0))
        elif mode == 1:
            ee_logit = 1.5 * np.tanh((clogp - 2.0) / 3.0) + 1.8 * (w[:, 1] - w[:, 0]) - 0.8 * dl_ratio - 0.3 * np.abs(ph - 6.5)
            y = 100.0 / (1.0 + np.exp(-np.clip(ee_logit, -8.0, 8.0)))
        else:
            frac_pos = 1.0 / (1.0 + 10.0 ** (ph - pka))
            y = 45.0 * w[:, 0] * frac_pos - 30.0 * w[:, 1] + 8.0 * np.tanh(clogp / 5.0)
        return X, y

    return sample


def _mab_rheology(task_rng: np.random.Generator, n_feats: int) -> RowSampler:
    """Share the rheology task across row groups."""
    k_crowd = task_rng.uniform(0.0012, 0.0028)

    def sample(rng: np.random.Generator, row_shift: np.ndarray, row_scale: np.ndarray) -> RowData:
        n_rows = len(row_shift)
        conc = np.clip(rng.uniform(30.0, 220.0, size=n_rows) + 18.0 * row_shift[:, 0], 10.0, 260.0)
        temp = np.clip(rng.normal(25.0, 4.0, size=n_rows) + 2.0 * row_shift[:, 1], 4.0, 45.0)
        ph = np.clip(rng.normal(6.0, 0.6, size=n_rows) + 0.3 * row_shift[:, 2], 4.5, 8.0)
        ionic = np.clip(np.exp(rng.normal(3.3, 0.8, size=n_rows) + 0.4 * row_shift[:, 3]), 0.0, 350.0)
        arg_conc = np.clip(rng.exponential(45.0, size=n_rows) * (rng.random(n_rows) < 0.6), 0.0, 250.0)
        suc_conc = np.clip(rng.normal(150.0, 80.0, size=n_rows) * (rng.random(n_rows) < 0.7), 0.0, 400.0)
        net_chg = rng.normal(12.0, 6.0, size=n_rows) + 2.0 * row_shift[:, 4]
        hydro_patch = np.clip(rng.normal(0.45, 0.15, size=n_rows), 0.05, 0.95)
        fv_asym = rng.normal(0.0, 1.0, size=n_rows)

        base = [conc, temp, ph, ionic, arg_conc, suc_conc, net_chg, hydro_patch, fv_asym]
        X = np.zeros((n_rows, n_feats), dtype=np.float32)
        m_base = min(len(base), n_feats)
        for j in range(m_base):
            X[:, j] = base[j]
        for j in range(m_base, n_feats):
            X[:, j] = rng.normal(0.0, 1.0, size=n_rows)

        eta0 = 0.0045 * np.exp(0.022 * (25.0 - temp))
        ppi = (
            0.0042
            * (0.7 + 1.4 * hydro_patch)
            * (1.0 + 0.35 * np.abs(fv_asym))
            * np.exp(-0.0025 * arg_conc - 0.0012 * np.sqrt(ionic + 1.0))
            * (1.0 + 0.04 * (np.abs(net_chg) < 6.0))
        )
        denom = np.clip(1.0 - k_crowd * conc, 0.15, 1.0)
        log10_visc = np.log10(np.maximum(eta0 * 250.0, 0.8)) + (ppi * conc / denom) * 0.43429 + 0.0005 * suc_conc
        return X, log10_visc

    return sample


def _biphasic_potency(task_rng: np.random.Generator, n_feats: int) -> RowSampler:
    """Share the biphasic response surface across row groups."""
    pka_opt = task_rng.uniform(6.1, 6.7)
    sigma_pka = task_rng.uniform(0.4, 0.8)
    gamma = task_rng.uniform(0.8, 2.0)
    tox_scale = task_rng.uniform(5.0, 20.0)
    np_opt = task_rng.uniform(4.0, 10.0)

    def sample(rng: np.random.Generator, row_shift: np.ndarray, row_scale: np.ndarray) -> RowData:
        n_rows = len(row_shift)
        pka = np.clip(rng.normal(6.5, 0.65, size=n_rows) + 0.25 * row_shift[:, 0], 4.8, 8.6)
        np_ratio = np.clip(np.exp(rng.normal(1.8, 0.45, size=n_rows) + 0.25 * row_shift[:, 1]), 1.0, 30.0)
        dose = np.clip(np.exp(rng.normal(-1.0, 1.1, size=n_rows) + 0.3 * row_shift[:, 2]), 0.005, 50.0)
        ester_cnt = rng.integers(0, 5, size=n_rows).astype(np.float32)
        fsp3 = np.clip(rng.beta(5.0, 1.5, size=n_rows), 0.2, 1.0)
        il_mol = np.clip(rng.normal(48.0, 8.0, size=n_rows), 20.0, 75.0)
        peg_mol = np.clip(rng.normal(1.8, 0.9, size=n_rows), 0.1, 10.0)
        logp = rng.normal(9.5, 2.5, size=n_rows)

        base = [pka, np_ratio, np.log10(dose), ester_cnt, fsp3, il_mol, peg_mol, logp]
        X = np.zeros((n_rows, n_feats), dtype=np.float32)
        m_base = min(len(base), n_feats)
        for j in range(m_base):
            X[:, j] = base[j]
        for j in range(m_base, n_feats):
            X[:, j] = rng.normal(0.0, 1.0, size=n_rows)

        ec50 = np.exp(-0.4 * ester_cnt + 0.15 * np.abs(logp - 10.0))
        hill = (dose ** gamma) / (ec50 ** gamma + dose ** gamma)
        tox_penalty = 1.0 / (1.0 + (dose / tox_scale) ** 2)
        y = (
            4.0 * np.exp(-((pka - pka_opt) ** 2) / (2.0 * sigma_pka ** 2))
            + 2.5 * np.exp(-((np.log(np_ratio) - np.log(np_opt)) ** 2) / 0.8)
            + 3.0 * hill * tox_penalty
            + 0.4 * np.tanh((il_mol - 40.0) / 10.0)
            - 0.35 * np.maximum(0.0, peg_mol - 3.0)
        )
        return X, y

    return sample


_FAMILIES = (
    ("simplex_nanoparticle", _simplex_nanoparticle),
    ("mab_rheology", _mab_rheology),
    ("biphasic_potency", _biphasic_potency),
    ("generic_scm", _generic_scm),
)
_FAMILY_PROBS = (0.28, 0.22, 0.22, 0.28)
_MISSING_REGIMES = ("dense", "moderate", "sparse")
_MISSING_EDGES = (0.0, 0.10, 0.50, 0.80)


def _context_sizes(
    cfg: FormulationPriorConfig, rng: np.random.Generator, ctx_size: int | None,
) -> tuple[int, int]:
    choices = np.asarray(cfg.k_target_choices)
    weights = np.asarray(cfg.k_target_probs)
    if ctx_size is None and cfg.ctx_size_buckets is None:
        n_src = int(rng.integers(cfg.n_src_min, cfg.n_src_max + 1))
        return n_src, int(rng.choice(choices, p=weights))
    if ctx_size is None:
        ctx_size = int(rng.choice(cfg.ctx_size_buckets, p=cfg.ctx_size_probs))
    source_sizes = ctx_size - choices
    if cfg.ctx_size_buckets is None:
        feasible = (source_sizes >= cfg.n_src_min) & (source_sizes <= cfg.n_src_max)
    else:
        feasible = source_sizes >= 2
    weights = _normalize_probs(np.where(feasible, weights, 0.0), len(choices))
    k_target = int(rng.choice(choices, p=weights))
    return ctx_size - k_target, k_target


def _source_labs(rng: np.random.Generator, n_src: int) -> tuple[np.ndarray, int]:
    lows = (2, 9, 33)
    highs = (8, 32, 128)
    probabilities = np.array((0.40, 0.35, 0.25))
    probabilities = np.where(n_src >= np.asarray(lows), probabilities, 0.0)
    band = int(rng.choice(3, p=probabilities / probabilities.sum()))
    n_labs = int(rng.integers(lows[band], min(highs[band], n_src) + 1))
    counts = 1 + rng.multinomial(n_src - n_labs, rng.dirichlet(np.ones(n_labs)))
    return rng.permutation(np.repeat(np.arange(n_labs), counts)), n_labs


def _target_location_scale(y: np.ndarray) -> tuple[float, float]:
    mean, std = float(y.mean()), float(y.std())
    return mean, std if std >= 1e-6 else 1.0


def generate_episode(
    rng: np.random.Generator | int | None = None,
    cfg: FormulationPriorConfig | None = None,
    *,
    base_seed: int | None = None,
    episode_idx: int = 0,
    n_test: int | None = None,
    query_seed: int | None = None,
    ctx_size: int | None = None,
) -> EpisodeWithMeta:
    """Generate a paired episode from a seed and index, or draw a seed from a legacy RNG."""
    if cfg is None:
        raise TypeError("cfg is required")
    if rng is not None and base_seed is not None:
        raise ValueError("Specify either rng or base_seed")
    if base_seed is None:
        if isinstance(rng, np.random.Generator):
            base_seed = int(rng.integers(0, 2**63, dtype=np.uint64))
        elif rng is not None:
            base_seed = int(rng)
        else:
            raise ValueError("A base_seed or rng is required")
    streams = np.random.SeedSequence([base_seed, episode_idx]).spawn(9)
    layout, mechanism, src_rng, sup_rng, qry_rng, lab_rng, _, codes_rng, feat_rng = (
        np.random.default_rng(stream) for stream in streams
    )
    if query_seed is not None:
        qry_rng = np.random.default_rng(np.random.SeedSequence(
            [base_seed, episode_idx, query_seed], spawn_key=streams[4].spawn_key,
        ))
    miss_layout, miss_src, miss_sup, miss_qry = (
        np.random.default_rng(stream) for stream in streams[6].spawn(4)
    )

    n_raw = int(layout.integers(cfg.min_features, cfg.max_features + 1))
    n_src, k_target = _context_sizes(cfg, layout, ctx_size)
    n_ctx = n_src + k_target
    n_qry = cfg.n_test if n_test is None else int(n_test)
    if n_qry < 1:
        raise ValueError("n_test must be positive")
    src_ids, target_id = _source_labs(layout, n_src)
    sup_ids = np.full(k_target, target_id, dtype=np.int64)
    qry_ids = np.full(n_qry, target_id, dtype=np.int64)
    ctx_ids = np.concatenate((src_ids, sup_ids))
    ctx_perm = layout.permutation(n_ctx)
    n_labs = target_id + 1

    family_idx = int(mechanism.choice(len(_FAMILIES), p=_FAMILY_PROBS))
    family, make_sampler = _FAMILIES[family_idx if cfg.use_mixture_physics else -1]
    sample_rows = make_sampler(mechanism, n_raw)
    cov_shift = lab_rng.normal(0.0, 0.55, size=(n_labs, 12))
    cov_scale = np.exp(lab_rng.normal(0.0, 0.20, size=(n_labs, 12)))
    alpha = lab_rng.normal(0.0, 0.55, size=n_labs)
    beta = np.exp(lab_rng.normal(0.0, 0.28, size=n_labs))
    noise_scale = float(lab_rng.uniform(0.08, 0.35))
    if not cfg.use_batch_shift:
        cov_shift.fill(0.0)
        cov_scale.fill(1.0)
        alpha.fill(0.0)
        beta.fill(1.0)

    groups = []
    for row_rng, ids in ((src_rng, src_ids), (sup_rng, sup_ids), (qry_rng, qry_ids)):
        # Draw measurement innovations before the family-specific covariates.
        noise = row_rng.normal(0.0, noise_scale, size=len(ids))
        X, y_clean = sample_rows(row_rng, cov_shift[ids], cov_scale[ids])
        groups.append((X, y_clean, noise))
    latent_mean, latent_std = _target_location_scale(groups[0][1])
    observed = [
        beta[ids] * ((clean - latent_mean) / latent_std) + alpha[ids] + noise
        for (_, clean, noise), ids in zip(groups, (src_ids, sup_ids, qry_ids))
    ]
    y_ctx = np.concatenate(observed[:2])[ctx_perm]
    y_qry = observed[2]
    ctx_mean, ctx_std = _target_location_scale(y_ctx)
    y_ctx = ((y_ctx - ctx_mean) / ctx_std).astype(np.float32)
    y_qry = ((y_qry - ctx_mean) / ctx_std).astype(np.float32)

    regime = int(miss_layout.integers(len(_MISSING_REGIMES)))
    rate = miss_layout.uniform(_MISSING_EDGES[regime], _MISSING_EDGES[regime + 1])
    block_rate = 0.7 * rate
    cell_rate = (rate - block_rate) / (1 - block_rate)
    block_drop = miss_layout.random((n_labs, n_raw)) < block_rate
    col_perm = feat_rng.permutation(n_raw)
    missing_count = 0
    features = []
    for (raw, _, _), ids, miss_rng in zip(
        groups, (src_ids, sup_ids, qry_ids), (miss_src, miss_sup, miss_qry),
    ):
        drop = block_drop[ids] | (miss_rng.random(raw.shape) < cell_rate)
        missing_count += int(drop.sum())
        raw[drop] = np.nan
        features.append(raw[:, col_perm])

    ctx_meta, qry_meta, _ = encode_study_metadata(
        ctx_ids[ctx_perm], target_id, n_qry, seed_salt=int(codes_rng.integers(2**32)),
    )
    X = np.full((n_ctx + n_qry, cfg.max_features + 2), np.nan, dtype=np.float32)
    X[:n_ctx, :n_raw] = np.concatenate(features[:2])[ctx_perm]
    X[n_ctx:, :n_raw] = features[2]
    X[:n_ctx, -2:] = ctx_meta
    X[n_ctx:, -2:] = qry_meta
    meta = {
        "family": family,
        "n_raw_feats": n_raw,
        "n_src": n_src,
        "k_tgt": k_target,
        "n_labs_total": n_labs,
        "n_source_labs": target_id,
        "target_study_id": target_id,
        "feature_perm": col_perm,
        "realized_missing_frac": missing_count / ((n_ctx + n_qry) * n_raw),
        "missing_regime": _MISSING_REGIMES[regime],
    }
    return X, y_ctx, y_qry, n_ctx, meta


def collate_episodes(
    batch: Sequence[Episode | EpisodeWithMeta],
) -> dict[str, torch.Tensor | int | None]:
    """Pad mixed episodes and supply validity masks for the model and loss."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    ctx_sizes = [ep[3] for ep in batch]
    qry_sizes = [len(ep[2]) for ep in batch]
    max_ctx, max_qry = max(ctx_sizes), max(qry_sizes)
    cols = batch[0][0].shape[1]
    X = np.zeros((len(batch), max_ctx + max_qry, cols), dtype=np.float32)
    y_ctx = np.zeros((len(batch), max_ctx), dtype=np.float32)
    y_qry = np.zeros((len(batch), max_qry), dtype=np.float32)

    for i, (x, yc, yq, split_idx, *_) in enumerate(batch):
        nq = len(yq)
        X[i, :split_idx] = x[:split_idx]
        X[i, max_ctx:max_ctx + nq] = x[split_idx:]
        y_ctx[i, :split_idx] = yc
        y_qry[i, :nq] = yq

    return {
        "X": torch.from_numpy(X),
        "y_ctx": torch.from_numpy(y_ctx),
        "y_qry": torch.from_numpy(y_qry),
        "split_idx": max_ctx,
        "ctx_valid": None if min(ctx_sizes) == max_ctx else torch.from_numpy(
            np.arange(max_ctx) < np.asarray(ctx_sizes)[:, None],
        ),
        "qry_valid": None if min(qry_sizes) == max_qry else torch.from_numpy(
            np.arange(max_qry) < np.asarray(qry_sizes)[:, None],
        ),
    }


def collate_episode_batch(
    episodes: Sequence[Episode | EpisodeWithMeta],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Collate for legacy callers whose four-tuple cannot carry padding masks."""
    if not episodes:
        raise ValueError("Cannot collate an empty batch")
    split_idx = min(ep[3] for ep in episodes)
    n_qry = min(len(ep[2]) for ep in episodes)
    trimmed = [
        (X, yc, yq, s) if s == split_idx and len(yq) == n_qry else
        (np.concatenate((X[:split_idx], X[s:s + n_qry])), yc[:split_idx], yq[:n_qry], split_idx)
        for X, yc, yq, s, *_ in episodes
    ]
    batch = collate_episodes(trimmed)
    return batch["X"], batch["y_ctx"], batch["y_qry"], split_idx


class OnlinePriorIterableDataset(IterableDataset):
    """Legacy per-episode stream with worker-independent episode keys."""

    def __init__(self, cfg: FormulationPriorConfig, base_seed: int = 42, steps_limit: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.base_seed = int(base_seed)
        self.steps_limit = steps_limit

    def __iter__(self) -> Iterator[Episode]:
        worker = get_worker_info()
        idx, stride = (worker.id, worker.num_workers) if worker else (0, 1)
        while self.steps_limit is None or idx < self.steps_limit:
            yield generate_episode(cfg=self.cfg, base_seed=self.base_seed, episode_idx=idx)[:4]
            idx += stride


class BatchSharedOnlinePriorIterable(IterableDataset):
    """Yield pre-collated batches for use with DataLoader(batch_size=None)."""

    def __init__(
        self, cfg: FormulationPriorConfig, batch_size: int,
        base_seed: int = 42, steps_limit: int | None = None, *, start_batch_idx: int = 0,
    ):
        super().__init__()
        if batch_size < 1 or start_batch_idx < 0:
            raise ValueError("batch_size must be positive and start_batch_idx must be nonnegative")
        self.cfg = cfg
        self.batch_size = int(batch_size)
        self.base_seed = int(base_seed)
        self.steps_limit = steps_limit
        self.start_batch_idx = start_batch_idx

    def __iter__(self) -> Iterator[dict[str, torch.Tensor | int | None]]:
        worker = get_worker_info()
        idx, stride = (worker.id, worker.num_workers) if worker else (0, 1)
        while self.steps_limit is None or idx < self.steps_limit:
            batch_idx = self.start_batch_idx + idx
            rng = np.random.default_rng(np.random.SeedSequence(
                [self.base_seed, batch_idx], spawn_key=(9,),
            ))
            n_src, k_target = _context_sizes(self.cfg, rng, None)
            episodes = [
                generate_episode(
                    cfg=self.cfg, base_seed=self.base_seed,
                    episode_idx=batch_idx * self.batch_size + i, ctx_size=n_src + k_target,
                )
                for i in range(self.batch_size)
            ]
            yield collate_episodes(episodes)
            idx += stride


OnlinePriorDataset = BatchSharedOnlinePriorIterable


class ShardPriorDataset(Dataset):
    """Index NPZ shards by their lengths and retain only the most recent shard."""

    def __init__(
        self, shard_dir: str | Path, *, expected_ablation: str | None = None,
        expected_seed: int | None = None, expected_schema_version: int = SHARD_SCHEMA_VERSION,
    ):
        shard_dir = Path(shard_dir)
        self.files = sorted(shard_dir.glob("shard_*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No shard_*.npz files found in {shard_dir}")
        self.manifest = self._read_manifest(
            shard_dir / "manifest.json", expected_ablation, expected_seed, expected_schema_version,
        )
        self._ends: list[int] = []
        total = 0
        for path in self.files:
            with np.load(path, allow_pickle=False) as shard:
                splits = shard["split_idxs"]
                n_qry = shard["n_qry"]
                if splits.ndim != 1 or splits.shape != n_qry.shape:
                    raise ValueError(f"Invalid episode lengths in {path}")
                total += len(splits)
                self._ends.append(total)
        self._cached: tuple[int, tuple[np.ndarray, ...]] | None = None

    @staticmethod
    def _read_manifest(
        path: Path, ablation: str | None, seed: int | None, schema_version: int,
    ) -> dict[str, object] | None:
        if not path.exists():
            if ablation is not None or seed is not None:
                raise ValueError("manifest.json is required to verify shard provenance")
            return None
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, dict):
            raise ValueError("Shard manifest must be a JSON object")
        if manifest.get("ablation") not in ABLATION_MODES:
            raise ValueError("Invalid shard manifest ablation")
        manifest_seed = manifest.get("seed")
        if type(manifest_seed) is not int or manifest_seed < 0:
            raise ValueError("Invalid shard manifest seed")
        version = manifest.get("schema_version")
        if type(version) is not int or version != schema_version:
            raise ValueError(f"Unsupported shard manifest schema_version: {version!r}")
        if ablation is not None and manifest["ablation"] != ablation:
            raise ValueError("Shard manifest ablation does not match the expected ablation")
        if seed is not None and manifest_seed != seed:
            raise ValueError("Shard manifest seed does not match the expected seed")
        return manifest

    def __len__(self) -> int:
        return self._ends[-1]

    def __getstate__(self) -> dict:
        return dict(vars(self), _cached=None)

    def __getitem__(self, idx: int) -> Episode:
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        shard_idx = bisect_right(self._ends, idx)
        local_idx = idx - (self._ends[shard_idx - 1] if shard_idx else 0)
        cached = self._cached
        if cached is None or cached[0] != shard_idx:
            with np.load(self.files[shard_idx], allow_pickle=False) as shard:
                arrays = tuple(shard[k] for k in ("X", "y_ctx", "y_qry", "split_idxs", "n_qry"))
            cached = self._cached = (shard_idx, arrays)
        X, yc, yq, splits, qry_sizes = cached[1]
        s, nq = int(splits[local_idx]), int(qry_sizes[local_idx])
        qry_start = yc.shape[1]
        features = np.concatenate((X[local_idx, :s], X[local_idx, qry_start:qry_start + nq]))
        return features, yc[local_idx, :s].copy(), yq[local_idx, :nq].copy(), s


PriorShardDataset = ShardPriorDataset
