"""Alternating-attention PFN and its release-curve inference wrapper."""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from operator import index
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .bar_distribution import BarDistribution, project_monotonic_release


def _metadata_id(value: object) -> str:
    identifier = str(value).strip()
    if identifier.lower() in ("", "none", "nan", "inf", "-inf"):
        raise ValueError("Curve and group IDs must be nonempty and finite")
    return identifier


def encode_curve_metadata(
    curve_ids_ctx: Sequence[object],
    group_ids_ctx: Sequence[object],
    target_curve_id: object,
    target_group_id: object,
    n_qry: int,
    seed_salt: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return context and query columns for formulation match, group match, and curve code."""
    curves = [_metadata_id(value) for value in curve_ids_ctx]
    groups = [_metadata_id(value) for value in group_ids_ctx]
    target_curve = _metadata_id(target_curve_id)
    target_group = _metadata_id(target_group_id)
    if len(curves) != len(groups):
        raise ValueError("Curve and group IDs must have the same length")
    if n_qry < 0:
        raise ValueError("n_qry must be nonnegative")
    salt = index(seed_salt)

    codes = {}
    for curve in set(curves) | {target_curve}:
        digest = hashlib.sha256(f"{salt}:{curve}".encode()).digest()
        seed = int.from_bytes(digest, "big")
        codes[curve] = np.random.default_rng(seed).random(dtype=np.float32)

    ctx = np.empty((len(curves), 3), dtype=np.float32)
    ctx[:, 0] = [curve == target_curve for curve in curves]
    ctx[:, 1] = [group == target_group for group in groups]
    ctx[:, 2] = [codes[curve] for curve in curves]
    qry = np.empty((n_qry, 3), dtype=np.float32)
    qry[:] = (1.0, 1.0, codes[target_curve])
    return ctx, qry


def _context_moments(clean: torch.Tensor, observed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute moments over observed entries of a zero-filled context."""
    count = observed.sum(dim=1, keepdim=True)
    divisor = count.clamp_min(1)
    mean = clean.sum(dim=1, keepdim=True) / divisor
    centered = torch.where(observed, clean - mean, 0.0)
    var = centered.square().sum(dim=1, keepdim=True) / divisor
    std = torch.where((count > 1) & (var >= 1e-12), var, 1.0).sqrt()
    return mean, std


class NaNAwareFeatureEncoder(nn.Module):
    """Standardize raw features on valid context and preserve metadata scale."""

    def __init__(self, d_model: int, n_meta_cols: int = 3):
        super().__init__()
        self.n_meta_cols = n_meta_cols
        self.proj = nn.Linear(2, d_model)

    def forward(
        self, x: torch.Tensor, split_idx: int, ctx_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n_raw = x.shape[-1] - self.n_meta_cols
        if not 0 <= n_raw <= x.shape[-1]:
            raise ValueError("n_meta_cols must be between zero and the number of feature columns")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            finite = torch.isfinite(x)
            if ctx_valid is not None:
                row_valid = F.pad(ctx_valid, (0, x.shape[1] - split_idx), value=True).unsqueeze(-1)
                finite_on_real_rows = finite & row_valid
                missing = ~finite & row_valid
            else:
                finite_on_real_rows = finite
                missing = ~finite
            clean = torch.where(finite_on_real_rows, x, 0.0)
            raw = clean[..., :n_raw]
            observed = finite_on_real_rows[..., :n_raw]
            mean, std = _context_moments(raw[:, :split_idx], observed[:, :split_idx])
            z = torch.where(observed, ((raw - mean) / std).clamp(-100, 100), 0.0)
            values = torch.cat((z, clean[..., n_raw:]), dim=-1)
            pair = torch.stack((values, missing.float()), dim=-1)
        return self.proj(pair.to(dtype=self.proj.weight.dtype))


class TargetEncoder(nn.Module):
    """Embed standardized observed context labels and an observation indicator."""

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(2, d_model)

    def forward(
        self, y_ctx: torch.Tensor, num_rows: int, ctx_valid: Optional[torch.Tensor] = None,
        *, split_idx: Optional[int] = None, batch_size: Optional[int] = None,
    ) -> torch.Tensor:
        if y_ctx.ndim != 2:
            raise ValueError("y_ctx must be a rank-2 tensor")
        batch_size = y_ctx.shape[0] if batch_size is None else batch_size
        split_idx = y_ctx.shape[1] if split_idx is None else split_idx
        if not 1 <= split_idx < num_rows:
            raise ValueError("split_idx must satisfy 1 <= split_idx < the number of rows")
        if y_ctx.shape != (batch_size, split_idx):
            raise ValueError("y_ctx must have shape (batch_size, split_idx)")
        if ctx_valid is not None and (ctx_valid.shape != y_ctx.shape or ctx_valid.dtype != torch.bool):
            raise ValueError("ctx_valid must be a bool tensor with shape (batch_size, split_idx)")
        with torch.amp.autocast(device_type=y_ctx.device.type, enabled=False):
            y_ctx = y_ctx.float()
            observed = torch.isfinite(y_ctx)
            if ctx_valid is not None:
                observed = observed & ctx_valid
            y_clean = torch.where(observed, y_ctx, 0.0)
            mean, std = _context_moments(y_clean, observed)
            z = torch.where(observed, (y_clean - mean) / std, 0.0)
            pair = torch.stack((z, observed.float()), dim=-1)
            pair = F.pad(pair, (0, 0, 0, num_rows - split_idx)).unsqueeze(2)
        return self.proj(pair.to(dtype=self.proj.weight.dtype))


class _MultiHeadSDPA(nn.Module):
    """Pre-LN friendly multi-head self/cross attention backed by F.scaled_dot_product_attention."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self, q_in: torch.Tensor, kv_in: torch.Tensor, attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs, nq, _ = q_in.shape
        nk = kv_in.shape[1]
        q = self.q_proj(q_in).view(bs, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bs, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bs, nk, self.num_heads, self.head_dim).transpose(1, 2)
        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bs, nq, self.d_model)
        return self.out_proj(out)


class AlternatingAttentionBlock(nn.Module):
    """Pre-LN between-feature self-attention + split between-row attention + GELU MLP."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm_feat = nn.LayerNorm(d_model)
        self.attn_feat = _MultiHeadSDPA(d_model, num_heads, dropout=dropout)

        self.norm_row = nn.LayerNorm(d_model)
        self.attn_row = _MultiHeadSDPA(d_model, num_heads, dropout=dropout)

        self.norm_mlp = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self, h: torch.Tensor, split_idx: int, ctx_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # h: (B, R, C+1, D)
        bs, r, c, d = h.shape

        # 1. Attention across columns within each row
        hf = self.norm_feat(h).reshape(bs * r, c, d)
        h = h + self.attn_feat(hf, hf).reshape(bs, r, c, d)

        # 2. Split attention across rows within each column (zero query-to-query leakage)
        hr = self.norm_row(h).transpose(1, 2).reshape(bs * c, r, d)
        hr_ctx = hr[:, :split_idx, :]
        attn_mask = None
        if ctx_valid is not None:
            # Flattening follows hr's batch-major, column-minor order.
            attn_mask = ctx_valid[:, None, :].expand(bs, c, split_idx).reshape(bs * c, 1, 1, split_idx)
        out_row = self.attn_row(hr, hr_ctx, attn_mask).reshape(bs, c, r, d).transpose(1, 2)
        h = h + out_row

        # 3. Positionwise MLP
        h = h + self.mlp(self.norm_mlp(h))
        return h


class ReleasePFNModel(nn.Module):
    """Alternating-attention PFN for cumulative release prediction."""

    _EVAL_QUERY_WIDTH = 32

    def __init__(
        self,
        d_model: int = 192,
        num_layers: int = 8,
        num_heads: int = 6,
        d_ff: int = 768,
        num_bins: int = 100,
        dropout: float = 0.0,
        n_meta_cols: int = 3,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.num_bins = num_bins
        self.n_meta_cols = n_meta_cols

        self.feature_encoder = NaNAwareFeatureEncoder(d_model, n_meta_cols)
        self.target_encoder = TargetEncoder(d_model)
        self.blocks = nn.ModuleList(
            [AlternatingAttentionBlock(d_model, num_heads, d_ff, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, num_bins),
        )
        self.criterion = BarDistribution(num_bins=num_bins)

    def forward(
        self, x: torch.Tensor, y_ctx: torch.Tensor, split_idx: int,
        ctx_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return distribution logits for rows x[:, split_idx:]."""
        if x.ndim != 3:
            raise ValueError("x must have shape (batch_size, num_rows, num_columns)")
        batch_size, num_rows, _ = x.shape
        if not 1 <= split_idx < num_rows:
            raise ValueError("split_idx must satisfy 1 <= split_idx < the number of rows")
        if ctx_valid is not None:
            if ctx_valid.shape != (batch_size, split_idx) or ctx_valid.dtype != torch.bool:
                raise ValueError("ctx_valid must be a bool tensor with shape (batch_size, split_idx)")
            torch._assert(ctx_valid.any(dim=1).all(), "Each episode must have at least one valid context row")
        if self.training:
            return self._forward_block(x, y_ctx, split_idx, ctx_valid)

        # Fixed query widths keep attention and GEMM kernel shapes constant in eval.
        # Padding cannot affect real tokens because queries are never keys or values.
        context, queries = x[:, :split_idx], x[:, split_idx:]
        logits = []
        for chunk in queries.split(self._EVAL_QUERY_WIDTH, dim=1):
            width = chunk.shape[1]
            padded = F.pad(chunk, (0, 0, 0, self._EVAL_QUERY_WIDTH - width))
            block = torch.cat((context, padded), dim=1)
            logits.append(self._forward_block(block, y_ctx, split_idx, ctx_valid)[:, :width])
        return torch.cat(logits, dim=1)

    def _forward_block(
        self, x: torch.Tensor, y_ctx: torch.Tensor, split_idx: int,
        ctx_valid: Optional[torch.Tensor],
    ) -> torch.Tensor:
        batch_size, num_rows, _ = x.shape
        hy = self.target_encoder(y_ctx, num_rows, ctx_valid, split_idx=split_idx, batch_size=batch_size)
        hx = self.feature_encoder(x, split_idx, ctx_valid)
        h = torch.cat([hx, hy], dim=2)
        for blk in self.blocks:
            h = blk(h, split_idx, ctx_valid)
        q_target_emb = self.final_norm(h[:, split_idx:, -1, :])
        return self.head(q_target_emb)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ReleasePFNRegressor:
    """Fit an inference context and predict trajectories in the original target units."""

    def __init__(
        self, model: ReleasePFNModel, device: str | torch.device = "cpu",
        max_features: int = 26, allow_truncate: bool = False, seed_salt: int = 0,
        query_chunk_size: int = 256,
    ):
        self.device = torch.device(device)
        self.max_features = index(max_features)
        self.query_chunk_size = index(query_chunk_size)
        if self.max_features < 1 or self.query_chunk_size < 1:
            raise ValueError("max_features and query_chunk_size must be positive")
        if model.n_meta_cols != 3:
            raise ValueError("ReleasePFNRegressor requires a model with three metadata columns")
        self.model = model.to(self.device).eval()
        self.allow_truncate = allow_truncate
        self.seed_salt = seed_salt

    def _features(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be a rank-2 array")
        if X.shape[1] > self.max_features and not self.allow_truncate:
            raise ValueError(f"X has {X.shape[1]} features, exceeding max_features={self.max_features}")
        return X[:, :self.max_features]

    def _pad_features(self, X: np.ndarray) -> np.ndarray:
        return np.pad(X, ((0, 0), (0, self.max_features - X.shape[1])), constant_values=np.nan)

    def fit(
        self, X_ctx: np.ndarray, y_ctx: np.ndarray, curve_ids: Sequence[object],
        group_ids: Sequence[object], target_curve_id: object, target_group_id: object,
    ) -> ReleasePFNRegressor:
        X = self._features(X_ctx)
        y = np.asarray(y_ctx, dtype=np.float32).reshape(-1)
        if len(X) != len(y) or len(X) != len(curve_ids) or len(X) != len(group_ids):
            raise ValueError("X_ctx, y_ctx, curve_ids, and group_ids must have matching lengths")
        observed = np.isfinite(y)
        if not observed.any():
            raise ValueError("y_ctx must contain at least one finite target")
        ctx_meta, qry_meta = encode_curve_metadata(
            curve_ids, group_ids, target_curve_id, target_group_id, 1, self.seed_salt,
        )
        y_mean = float(y[observed].mean(dtype=np.float64))
        y_std = float(y[observed].std(dtype=np.float64))
        y_std = y_std if y_std >= 1e-6 else 1.0

        self._n_features = X.shape[1]
        self._x_context = np.hstack((self._pad_features(X), ctx_meta))
        self._y_context = ((y.astype(np.float64) - y_mean) / y_std).astype(np.float32)
        self._query_metadata = qry_meta
        self.y_mean_ = y_mean
        self.y_std_ = y_std
        return self

    @torch.inference_mode()
    def predict_full(
        self, X_qry: np.ndarray, y_qry: np.ndarray | None = None,
        times_qry: np.ndarray | None = None, n_mc_samples: int = 0, mc_seed: int = 0,
    ) -> dict[str, np.ndarray]:
        """Predict marginal statistics and optionally draw independent timepoint samples."""
        if not hasattr(self, "_x_context"):
            raise ValueError("Call fit before predicting")
        X = self._features(X_qry)
        if X.shape[1] != self._n_features:
            raise ValueError("Query and context must have the same number of usable features")
        n_mc_samples = index(n_mc_samples)
        if n_mc_samples < 0:
            raise ValueError("n_mc_samples must be nonnegative")
        if y_qry is not None:
            y_qry = np.asarray(y_qry, dtype=np.float64)
            if y_qry.shape != (len(X),) or not np.isfinite(y_qry).all():
                raise ValueError("y_qry must contain one finite target per query row")

        x_context = torch.from_numpy(self._x_context).to(self.device)
        y_context = torch.from_numpy(self._y_context[None]).to(self.device)
        x_query = self._pad_features(X)
        criterion = self.model.criterion
        mean, scale = self.y_mean_, self.y_std_
        fields = ["mean", "std", "q05", "q50", "q95"]
        if y_qry is not None:
            fields += ["crps", "nll"]
        result = {key: np.empty(len(X), dtype=np.float32) for key in fields}
        sample_logits = []
        self.model.eval()
        for start in range(0, len(X), self.query_chunk_size):
            chunk = slice(start, start + self.query_chunk_size)
            raw = x_query[chunk]
            metadata = np.broadcast_to(self._query_metadata, (len(raw), 3))
            query = torch.from_numpy(np.hstack((raw, metadata))).to(self.device)
            x = torch.cat((x_context, query), dim=0).unsqueeze(0)
            logits = self.model(x, y_context, len(x_context)).squeeze(0)
            result["mean"][chunk] = (criterion.mean(logits) * scale + mean).cpu().numpy()
            result["std"][chunk] = (criterion.std(logits) * scale).cpu().numpy()
            quantiles = criterion.quantiles(logits, (0.05, 0.50, 0.95)) * scale + mean
            result["q05"][chunk], result["q50"][chunk], result["q95"][chunk] = quantiles.cpu().numpy().T
            if y_qry is not None:
                y = torch.as_tensor((y_qry[chunk] - mean) / scale, dtype=torch.float32, device=self.device)
                result["crps"][chunk] = (criterion.crps(logits, y) * scale).cpu().numpy()
                nll = criterion.nll(logits, y, reduction="none") + np.log(scale)
                result["nll"][chunk] = nll.cpu().numpy()
            if n_mc_samples:
                sample_logits.append(logits)

        result["mean_mono"] = project_monotonic_release(result["mean"], times_qry, clip_high=1.0)
        result["q50_mono"] = project_monotonic_release(result["q50"], times_qry, clip_high=1.0)
        if n_mc_samples:
            if sample_logits:
                generator = torch.Generator(device=self.device).manual_seed(mc_seed)
                samples = criterion.sample(torch.cat(sample_logits), n_mc_samples, generator)
                result["samples"] = (samples * scale + mean).cpu().numpy()
            else:
                result["samples"] = np.empty((n_mc_samples, 0), dtype=np.float32)
        return result
