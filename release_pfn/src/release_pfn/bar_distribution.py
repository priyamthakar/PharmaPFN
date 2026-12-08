"""Continuous bar distribution with uniform interiors and half-normal tails."""
from __future__ import annotations

import math
from collections.abc import Sequence
from operator import index

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import norm
from torch import nn


class FullSupportBarDistribution(nn.Module):
    """A categorical mixture of ordered, disjoint continuous components."""

    HEAD_VERSION = "full_support_half_normal_v2"
    _Z_075 = 0.6744897501960817
    _H = math.sqrt(2 / math.pi)
    _SQRT_2 = math.sqrt(2)

    def __init__(
        self, num_bins: int = 100, border_min: float = -6.0,
        border_max: float = 6.0, sigma_scale: float = 1.5,
    ):
        super().__init__()
        if num_bins < 8:
            raise ValueError("num_bins must be >= 8")
        self.num_bins = int(num_bins)
        if not math.isfinite(sigma_scale) or sigma_scale <= 0:
            raise ValueError("sigma_scale must be finite and positive")
        # Use equally spaced normal probabilities between the reference endpoints.
        q_min, q_max = norm.cdf([border_min, border_max], scale=sigma_scale)
        interior = norm.ppf(np.linspace(q_min, q_max, num_bins + 1)[1:-1], scale=sigma_scale)
        borders = torch.as_tensor(np.r_[border_min, interior, border_max], dtype=torch.float32)
        widths = borders.diff()
        if not torch.isfinite(borders).all() or not (widths > 0).all():
            raise ValueError("Reference borders must be finite and strictly increasing")
        self.register_buffer("borders", borders)
        self.register_buffer("bucket_widths", widths)
        self.register_buffer("bucket_centers", (borders[1:] + borders[:-1]) * 0.5)

    @staticmethod
    def _working_dtype(tensor: torch.Tensor) -> torch.dtype:
        return torch.float64 if tensor.dtype == torch.float64 else torch.float32

    def _geometry(self, like: torch.Tensor) -> tuple[torch.Tensor, ...]:
        borders = self.borders.to(dtype=like.dtype)
        widths = borders.diff()
        joins = borders[[1, -2]]
        scales = widths[[0, -1]] / self._Z_075
        return borders, widths, joins, scales

    def _component_means(
        self, borders: torch.Tensor, joins: torch.Tensor, scales: torch.Tensor,
    ) -> torch.Tensor:
        centers = (borders[1:] + borders[:-1]) * 0.5
        return torch.cat((joins[:1] - scales[:1] * self._H,
                          centers[1:-1], joins[1:] + scales[1:] * self._H))

    def _bucket_idx(self, y: torch.Tensor, borders: torch.Tensor) -> torch.Tensor:
        inner = borders[1:-1].contiguous()
        idx = torch.searchsorted(inner, y.contiguous(), right=False)
        return torch.where(y == inner[-1], self.num_bins - 1, idx)

    def map_to_bucket_idx(self, y: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            y = y.to(dtype=self._working_dtype(y))
            if not torch.isfinite(y).all():
                raise ValueError("Targets must be finite")
            return self._bucket_idx(y, self.borders.to(dtype=y.dtype))

    def _checked_targets(
        self, logits: torch.Tensor, y: torch.Tensor, valid_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if y.shape != logits.shape[:-1]:
            raise ValueError("Target shape must match the leading logits dimensions")
        dtype = self._working_dtype(logits)
        y = y.to(dtype=dtype)
        if valid_mask is not None:
            if valid_mask.shape != y.shape or valid_mask.dtype != torch.bool:
                raise ValueError("valid_mask must be a bool tensor matching y.shape")
            y = torch.where(valid_mask, y, 0.0)
            logits = torch.where(valid_mask.unsqueeze(-1), logits, 0.0)
        if not torch.isfinite(y).all():
            raise ValueError("Valid targets must be finite")
        return logits.to(dtype=dtype), y

    def nll(
        self, logits: torch.Tensor, y: torch.Tensor,
        valid_mask: torch.Tensor | None = None, reduction: str = "mean",
    ) -> torch.Tensor:
        """Return mean NLL or per-target NLL with zero at masked positions."""
        if reduction not in ("mean", "none"):
            raise ValueError("reduction must be 'mean' or 'none'")
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits, y = self._checked_targets(logits, y, valid_mask)
            borders, widths, joins, scales = self._geometry(logits)
            idx = self._bucket_idx(y, borders)
            log_mass = F.log_softmax(logits, dim=-1).gather(-1, idx.unsqueeze(-1)).squeeze(-1)
            left = idx == 0
            right = idx == self.num_bins - 1
            scale = torch.where(left, scales[0], scales[1])
            distance = torch.where(left, joins[0] - y, torch.where(right, y - joins[1], 0.0))
            log_volume = torch.where(
                left | right,
                (scale / self._H).log() + 0.5 * (distance / scale).square(),
                widths[idx].log(),
            )
            loss = log_volume - log_mass
            if valid_mask is not None:
                loss = torch.where(valid_mask, loss, 0.0)
                return loss if reduction == "none" else loss.sum() / valid_mask.sum().clamp(min=1)
            return loss if reduction == "none" else loss.sum() / max(loss.numel(), 1)

    def forward(
        self, logits: torch.Tensor, y: torch.Tensor,
        valid_mask: torch.Tensor | None = None, reduction: str = "mean",
    ) -> torch.Tensor:
        return self.nll(logits, y, valid_mask, reduction)

    nll_loss = nll

    def mean(self, logits: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.to(dtype=self._working_dtype(logits)), dim=-1)
            borders, _, joins, scales = self._geometry(probs)
            means = self._component_means(borders, joins, scales)
            return (probs * means).sum(dim=-1)

    def variance(self, logits: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.to(dtype=self._working_dtype(logits)), dim=-1)
            borders, widths, joins, scales = self._geometry(probs)
            means = self._component_means(borders, joins, scales)
            mu = (probs * means).sum(dim=-1, keepdim=True)
            tail_var = scales.square() * (1 - 2 / math.pi)
            within = torch.cat((tail_var[:1], widths[1:-1].square() / 12, tail_var[1:]))
            return (probs * (within + (means - mu).square())).sum(dim=-1).clamp(min=1e-12)

    def std(self, logits: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            return self.variance(logits).sqrt()

    @staticmethod
    def _prefix_sum(values: torch.Tensor) -> torch.Tensor:
        return F.pad(values[..., :-1].cumsum(dim=-1), (1, 0))

    def cdf(self, logits: torch.Tensor, y: torch.Tensor | float) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.to(dtype=self._working_dtype(logits)), dim=-1)
            y = torch.as_tensor(y, dtype=probs.dtype, device=logits.device)
            probs, y = torch.broadcast_tensors(probs, y.unsqueeze(-1))
            y = y[..., 0]
            borders, widths, joins, scales = self._geometry(probs)
            idx = self._bucket_idx(y, borders).unsqueeze(-1)
            idx_flat = idx.squeeze(-1)
            left = probs[..., 0] * torch.erfc((joins[0] - y).clamp_min(0) / (scales[0] * self._SQRT_2))
            right = 1 - probs[..., -1] * torch.erfc((y - joins[1]).clamp_min(0) / (scales[1] * self._SQRT_2))
            frac = ((y - borders[idx_flat]) / widths[idx_flat]).clamp(0, 1)
            mass = probs.gather(-1, idx).squeeze(-1)
            below = self._prefix_sum(probs).gather(-1, idx).squeeze(-1)
            return torch.where(y <= joins[0], left, torch.where(y >= joins[1], right, below + mass * frac))

    def quantile(self, logits: torch.Tensor, q: float) -> torch.Tensor:
        return self.quantiles(logits, (q,)).squeeze(-1)

    def quantiles(self, logits: torch.Tensor, qs: Sequence[float] | torch.Tensor) -> torch.Tensor:
        """Invert the CDF, stacking the requested quantiles on the last axis."""
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.to(dtype=self._working_dtype(logits)), dim=-1)
            levels = torch.as_tensor(qs, device=logits.device, dtype=probs.dtype)
            if levels.ndim != 1 or not ((levels >= 0) & (levels <= 1)).all():
                raise ValueError("Quantile levels must be a sequence in [0, 1]")
            q = levels.expand(*probs.shape[:-1], -1)
            return self._inverse_cdf(probs, q)

    def _inverse_cdf(self, probs: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        cumulative = torch.cat(
            (probs[..., :-1].cumsum(dim=-1).clamp_max(1), torch.ones_like(probs[..., -1:])),
            dim=-1,
        )
        idx = torch.searchsorted(cumulative, q.contiguous()).clamp_max(self.num_bins - 1)
        below = F.pad(cumulative[..., :-1], (1, 0)).gather(-1, idx)
        tiny = torch.finfo(probs.dtype).tiny
        mass = probs.gather(-1, idx).clamp_min(tiny)
        u = ((q - below) / mass).clamp(0, 1)
        borders, widths, joins, scales = self._geometry(probs)
        # Lower-normal probabilities avoid cancellation in the half-normal tails.
        left = joins[0] + scales[0] * torch.special.ndtri((u * 0.5).clamp_min(tiny))
        r = ((1 - q) / mass).clamp(max=1)
        right = joins[1] - scales[1] * torch.special.ndtri((r * 0.5).clamp_min(tiny))
        interior = borders[idx] + widths[idx] * u
        at_boundary = q == cumulative.gather(-1, idx)
        interior = torch.where(at_boundary, borders[idx + 1], interior)
        left = torch.where(at_boundary, joins[0], left)
        result = torch.where(idx == 0, left, torch.where(idx == self.num_bins - 1, right, interior))
        return torch.where(q == 0, -torch.inf, torch.where(q == 1, torch.inf, result))

    def sample(
        self, logits: torch.Tensor, n_samples: int, generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw independent samples with shape (n_samples, *logits.shape[:-1])."""
        n_samples = index(n_samples)
        if n_samples < 0:
            raise ValueError("n_samples must be nonnegative")
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.to(dtype=self._working_dtype(logits)), dim=-1)
            u = 1 - torch.rand(
                (n_samples, *probs.shape[:-1]), device=probs.device, dtype=probs.dtype,
                generator=generator,
            )
            u = u.clamp_max(torch.nextafter(u.new_ones(()), u.new_zeros(())))
            return self._inverse_cdf(probs, u.movedim(0, -1)).movedim(-1, 0)

    def crps(
        self, logits: torch.Tensor, y: torch.Tensor, valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return exact per-target CRPS in linear time, with zero at masked positions."""
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits, y = self._checked_targets(logits, y, valid_mask)
            probs = F.softmax(logits, dim=-1)
            borders, widths, joins, scales = self._geometry(probs)
            means = self._component_means(borders, joins, scales)
            y = y.unsqueeze(-1)
            widths = widths[1:-1]
            left_dist = y - borders[1:-2]
            right_dist = borders[2:-1] - y
            inside = (left_dist >= 0) & (right_dist >= 0)
            uniform_abs = torch.where(
                inside,
                (left_dist.clamp_min(0).minimum(widths).square()
                 + right_dist.clamp_min(0).minimum(widths).square()) / (2 * widths),
                (y - means[1:-1]).abs(),
            )
            t = torch.cat((joins[0] - y, y - joins[1]), dim=-1)
            v = t.clamp_min(0) / scales
            tail_abs = torch.where(
                t <= 0, scales * self._H - t,
                t * (2 * torch.erf(v / self._SQRT_2) - 1)
                + scales * self._H * (1 + 2 * torch.expm1(-0.5 * v.square())),
            )
            abs_dist = torch.cat((tail_abs[..., :1], uniform_abs, tail_abs[..., 1:]), dim=-1)
            tail_pair = 2 * scales * self._H * (self._SQRT_2 - 1)
            within_pair = torch.cat((tail_pair[:1], widths / 3, tail_pair[1:]))
            cross_pair = means * self._prefix_sum(probs) - self._prefix_sum(probs * means)
            score = (probs * (abs_dist - 0.5 * probs * within_pair - cross_pair)).sum(dim=-1)
            return score if valid_mask is None else torch.where(valid_mask, score, 0.0)


BarDistribution = FullSupportBarDistribution


def project_monotonic_release(
    y: np.ndarray,
    times: np.ndarray | None = None,
    clip_low: float | None = 0.0,
    clip_high: float | None = None,
) -> np.ndarray:
    """Return the unweighted isotonic least-squares fit in the original row order."""
    values = np.asarray(y, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("y must be a one-dimensional array of finite values")
    if clip_low is not None and clip_high is not None and clip_low > clip_high:
        raise ValueError("clip_low must be less than or equal to clip_high")
    order = None
    if times is not None:
        times = np.asarray(times, dtype=np.float64)
        if times.shape != values.shape or not np.isfinite(times).all():
            raise ValueError("times must match y and contain only finite values")
        order = np.argsort(times, kind="stable")
        values = values[order]

    # Adjacent blocks are pooled until their means are non-decreasing.
    means: list[float] = []
    counts: list[int] = []
    for value in values:
        means.append(float(value))
        counts.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            right_mean = means.pop()
            right_count = counts.pop()
            total = counts[-1] + right_count
            means[-1] = means[-1] * (counts[-1] / total) + right_mean * (right_count / total)
            counts[-1] = total

    fitted = np.repeat(np.asarray(means), np.asarray(counts, dtype=np.intp))
    if clip_low is not None or clip_high is not None:
        fitted = np.clip(fitted, clip_low, clip_high)
    if order is not None:
        restored = np.empty_like(fitted)
        restored[order] = fitted
        return restored
    return fitted
