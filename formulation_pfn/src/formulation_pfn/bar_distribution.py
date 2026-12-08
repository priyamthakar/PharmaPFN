"""Continuous bar distribution with uniform interiors and half-normal tails."""
from __future__ import annotations

import math
from collections.abc import Sequence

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
    _EPS = 1e-7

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
        self.register_buffer("_cumsum_triu", torch.triu(torch.ones(num_bins, num_bins, dtype=torch.float32)), persistent=False)
        self.register_buffer("_prefix_triu", torch.triu(torch.ones(num_bins, num_bins, dtype=torch.float32), diagonal=1), persistent=False)

    def _tail_geometry(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Compute from the existing buffers so older state dicts load strictly.
        return self.borders.float()[[1, -2]], self.bucket_widths.float()[[0, -1]] / self._Z_075

    def _component_means(self, joins: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        return torch.cat((joins[:1] - scales[:1] * self._H,
                          self.bucket_centers.float()[1:-1],
                          joins[1:] + scales[1:] * self._H))

    def _bucket_idx(self, y: torch.Tensor) -> torch.Tensor:
        inner = self.borders.float()[1:-1]
        idx = torch.searchsorted(inner, y.contiguous(), right=False)
        return torch.where(y == inner[-1], self.num_bins - 1, idx)

    def map_to_bucket_idx(self, y: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=y.device.type, enabled=False):
            y = y.float()
            if not torch.isfinite(y).all():
                raise ValueError("Targets must be finite")
            return self._bucket_idx(y)

    @staticmethod
    def _checked_targets(
        logits: torch.Tensor, y: torch.Tensor, valid_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if y.shape != logits.shape[:-1]:
            raise ValueError("Target shape must match the leading logits dimensions")
        y = y.float()
        if valid_mask is not None:
            if valid_mask.shape != y.shape or valid_mask.dtype != torch.bool:
                raise ValueError("valid_mask must be a bool tensor matching y.shape")
            y = torch.where(valid_mask, y, 0.0)
            logits = torch.where(valid_mask.unsqueeze(-1), logits, 0.0)
        if not torch.isfinite(y).all():
            raise ValueError("Valid targets must be finite")
        return logits.float(), y

    def nll(
        self, logits: torch.Tensor, y: torch.Tensor,
        valid_mask: torch.Tensor | None = None, reduction: str = "mean",
    ) -> torch.Tensor:
        """Return mean NLL or per-target NLL with zero at masked positions."""
        if reduction not in ("mean", "none"):
            raise ValueError("reduction must be 'mean' or 'none'")
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits, y = self._checked_targets(logits, y, valid_mask)
            idx = self._bucket_idx(y)
            log_mass = F.log_softmax(logits, dim=-1).gather(-1, idx.unsqueeze(-1)).squeeze(-1)
            joins, scales = self._tail_geometry()
            left = idx == 0
            right = idx == self.num_bins - 1
            scale = torch.where(left, scales[0], scales[1])
            distance = torch.where(left, joins[0] - y, torch.where(right, y - joins[1], 0.0))
            log_volume = torch.where(
                left | right,
                (scale / self._H).log() + 0.5 * (distance / scale).square(),
                self.bucket_widths.float()[idx].log(),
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
            means = self._component_means(*self._tail_geometry())
            return (F.softmax(logits.float(), dim=-1) * means).sum(dim=-1)

    def variance(self, logits: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.float(), dim=-1)
            joins, scales = self._tail_geometry()
            means = self._component_means(joins, scales)
            mu = (probs * means).sum(dim=-1, keepdim=True)
            tail_var = scales.square() * (1 - 2 / math.pi)
            within = torch.cat((tail_var[:1], self.bucket_widths.float()[1:-1].square() / 12, tail_var[1:]))
            return (probs * (within + (means - mu).square())).sum(dim=-1).clamp(min=1e-12)

    def std(self, logits: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            return self.variance(logits).sqrt()

    def _prefix_sum(self, values: torch.Tensor) -> torch.Tensor:
        return values @ self._prefix_triu.to(device=values.device, dtype=values.dtype)

    def cdf(self, logits: torch.Tensor, y: torch.Tensor | float) -> torch.Tensor:
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            probs = F.softmax(logits.float(), dim=-1)
            y = torch.as_tensor(y, dtype=torch.float32, device=logits.device)
            probs, y = torch.broadcast_tensors(probs, y.unsqueeze(-1))
            y = y[..., 0]
            idx = self._bucket_idx(y).unsqueeze(-1)
            idx_flat = idx.squeeze(-1)
            joins, scales = self._tail_geometry()
            left = probs[..., 0] * torch.erfc((joins[0] - y).clamp_min(0) / (scales[0] * self._SQRT_2))
            right = 1 - probs[..., -1] * torch.erfc((y - joins[1]).clamp_min(0) / (scales[1] * self._SQRT_2))
            frac = ((y - self.borders.float()[idx_flat]) / self.bucket_widths.float()[idx_flat]).clamp(0, 1)
            mass = probs.gather(-1, idx).squeeze(-1)
            below = self._prefix_sum(probs).gather(-1, idx).squeeze(-1)
            return torch.where(y <= joins[0], left, torch.where(y >= joins[1], right, below + mass * frac))

    def quantile(self, logits: torch.Tensor, q: float) -> torch.Tensor:
        return self.quantiles(logits, (q,)).squeeze(-1)

    def quantiles(self, logits: torch.Tensor, qs: Sequence[float] | torch.Tensor) -> torch.Tensor:
        """Invert the CDF, stacking the requested quantiles on the last axis."""
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            levels = torch.as_tensor(qs, device=logits.device, dtype=torch.float32)
            if levels.ndim != 1 or not ((levels >= 0) & (levels <= 1)).all():
                raise ValueError("Quantile levels must be a sequence in [0, 1]")
            probs = F.softmax(logits.float(), dim=-1)
            ones = torch.ones(*probs.shape[:-1], 1, device=probs.device, dtype=probs.dtype)
            inclusive = (probs @ self._cumsum_triu.to(device=probs.device, dtype=probs.dtype)).clamp_max(1.0)
            cumulative = torch.cat((inclusive[..., :-1], ones), dim=-1)
            q = levels.reshape((1,) * (probs.ndim - 1) + (-1,)).repeat(*probs.shape[:-1], 1)
            idx = torch.searchsorted(cumulative, q).clamp_max(self.num_bins - 1)
            below = F.pad(cumulative[..., :-1], (1, 0)).gather(-1, idx)
            mass = probs.gather(-1, idx).clamp_min(torch.finfo(torch.float32).tiny)
            u = ((q - below) / mass).clamp(0, 1)
            joins, scales = self._tail_geometry()
            left_arg = (u - 1).clamp(-1 + self._EPS, -self._EPS)
            left = joins[0] + scales[0] * self._SQRT_2 * torch.erfinv(left_arg)
            left = torch.where(u == 1, joins[0], left)
            r = ((1 - q) / mass).clamp(self._EPS, 1 - self._EPS)
            right = joins[1] - scales[1] * self._SQRT_2 * torch.erfinv(r - 1)
            right = torch.where(q == below, joins[1], right)
            interior = self.borders.float()[idx] + self.bucket_widths.float()[idx] * u
            # Preserve exact upper joins when q equals a cumulative boundary.
            interior = torch.where(q == cumulative.gather(-1, idx), self.borders.float()[idx + 1], interior)
            result = torch.where(idx == 0, left, torch.where(idx == self.num_bins - 1, right, interior))
            return torch.where(q == 0, -torch.inf, torch.where(q == 1, torch.inf, result))

    def crps(
        self, logits: torch.Tensor, y: torch.Tensor, valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return exact per-target CRPS in linear time, with zero at masked positions."""
        with torch.amp.autocast(device_type=logits.device.type, enabled=False):
            logits, y = self._checked_targets(logits, y, valid_mask)
            probs = F.softmax(logits, dim=-1)
            joins, scales = self._tail_geometry()
            means = self._component_means(joins, scales)
            y = y.unsqueeze(-1)
            widths = self.bucket_widths.float()[1:-1]
            left_dist = y - self.borders.float()[1:-2]
            right_dist = self.borders.float()[2:-1] - y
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
