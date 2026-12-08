"""Alternating-attention PFN and its inference wrapper."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .bar_distribution import BarDistribution

if torch.cuda.is_available() and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    # Avoid unstable cuDNN SDPA backend on rectangular/variable shapes; use FlashAttention-2 / MemEfficient SDP.
    torch.backends.cuda.enable_cudnn_sdp(False)


def _study_id(value: object) -> str:
    if value is None:
        raise ValueError("Study IDs must be nonempty and finite")
    sid = str(value).strip()
    if sid.lower() in ("", "nan", "none"):
        raise ValueError("Study IDs must be nonempty and finite")
    return sid


def encode_study_metadata(
    study_ids_ctx: Sequence[object],
    target_study_id: object,
    n_qry: int,
    seed_salt: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Assign reproducible study codes independently of row order and labels."""
    ctx_ids = [_study_id(value) for value in study_ids_ctx]
    target = _study_id(target_study_id)
    studies = sorted(set(ctx_ids) | {target})
    codes = np.linspace(0.0, 1.0, len(studies)) if len(studies) > 1 else np.array([0.5])
    mapping = dict(zip(studies, map(float, np.random.default_rng(seed_salt).permutation(codes))))
    ctx = np.empty((len(ctx_ids), 2), dtype=np.float32)
    ctx[:, 0] = [sid == target for sid in ctx_ids]
    ctx[:, 1] = [mapping[sid] for sid in ctx_ids]
    qry = np.empty((n_qry, 2), dtype=np.float32)
    qry[:] = (1.0, mapping[target])
    return ctx, qry, mapping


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

    def __init__(self, d_model: int, n_meta_cols: int = 2):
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
        if attn_mask is not None and attn_mask.is_floating_point() and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(dtype=q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bs, nq, self.d_model)
        return self.out_proj(out)


def _build_row_attn_mask(
    ctx_valid: torch.Tensor, num_cols: int, dtype: torch.dtype,
) -> torch.Tensor:
    if not torch.compiler.is_compiling() and not bool(ctx_valid.any(dim=1).all().item()):
        raise ValueError("Each episode must have at least one valid context row")
    bs, split_idx = ctx_valid.shape
    # Build contiguous additive float mask without bool repeat/expand copies (gVisor CUDA-safe).
    bias = torch.where(ctx_valid, 0.0, float("-inf")).to(dtype=dtype)
    return (
        torch.zeros(bs, num_cols, 1, split_idx, device=ctx_valid.device, dtype=dtype)
        + bias[:, None, None, :]
    ).view(bs * num_cols, 1, 1, split_idx)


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
        row_attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # h: (B, R, C+1, D)
        bs, r, c, d = h.shape

        # 1. Attention across columns within each row
        hf = self.norm_feat(h).reshape(bs * r, c, d)
        h = h + self.attn_feat(hf, hf).reshape(bs, r, c, d)

        # 2. Split attention across rows within each column (zero query-to-query leakage)
        hr = self.norm_row(h).transpose(1, 2).reshape(bs * c, r, d)
        hr_ctx = hr[:, :split_idx, :]
        attn_mask = row_attn_mask
        if attn_mask is None and ctx_valid is not None:
            attn_mask = _build_row_attn_mask(ctx_valid, c, hr.dtype)
        out_row = self.attn_row(hr, hr_ctx, attn_mask).reshape(bs, c, r, d).transpose(1, 2)
        h = h + out_row

        # 3. Positionwise MLP
        h = h + self.mlp(self.norm_mlp(h))
        return h


class FormulationPFNModel(nn.Module):
    """Hierarchical alternating-attention PFN for formulation regression."""

    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 12,
        num_heads: int = 8,
        d_ff: int = 1024,
        num_bins: int = 100,
        dropout: float = 0.0,
        n_meta_cols: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.num_bins = num_bins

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
        hy = self.target_encoder(y_ctx, num_rows, ctx_valid, split_idx=split_idx, batch_size=batch_size)
        hx = self.feature_encoder(x, split_idx, ctx_valid)
        h = torch.cat([hx, hy], dim=2)
        row_attn_mask = _build_row_attn_mask(ctx_valid, h.shape[2], h.dtype) if ctx_valid is not None else None
        for blk in self.blocks:
            h = blk(h, split_idx, ctx_valid=None, row_attn_mask=row_attn_mask)
        q_target_emb = self.final_norm(h[:, split_idx:, -1, :])
        return self.head(q_target_emb)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _default_study_ids(
    n_ctx: int, study_ids: Optional[Sequence[object]], target_study_id: Optional[object],
) -> tuple[list[str], str]:
    ctx_ids = [_study_id(value) for value in study_ids] if study_ids is not None else ["__SOURCE__"] * n_ctx
    if len(ctx_ids) != n_ctx:
        raise ValueError("study_ids must contain one ID per training row")
    if target_study_id is not None:
        return ctx_ids, _study_id(target_study_id)
    target = "__TARGET__"
    represented = set(ctx_ids)
    while target in represented:
        target += "_"
    return ctx_ids, target


def append_study_columns(
    X_train: np.ndarray,
    X_test: np.ndarray,
    train_study_ids: Optional[Sequence[object]] = None,
    target_study_id: Optional[object] = None,
    study_salt: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Append the shared two-column study encoding to context and query arrays."""
    ctx_ids, target = _default_study_ids(len(X_train), train_study_ids, target_study_id)
    ctx, qry, _ = encode_study_metadata(ctx_ids, target, len(X_test), study_salt)
    return np.hstack((X_train, ctx)), np.hstack((X_test, qry))


class FormulationPFNRegressor:
    """Scikit-learn style wrapper for zero-shot and K-shot cross-lab inference."""

    def __init__(
        self, model: FormulationPFNModel, device: str | torch.device = "cpu",
        max_features: int = 32, *, allow_truncate: bool = False,
        study_salt: int = 0, query_chunk_size: int = 256,
        mask_target_flag: bool = False, mask_study_code: bool = False,
    ):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.max_features = int(max_features)
        self.allow_truncate = allow_truncate
        self.study_salt = study_salt
        self.mask_target_flag = mask_target_flag
        self.mask_study_code = mask_study_code
        self.query_chunk_size = int(query_chunk_size)
        if self.query_chunk_size < 1:
            raise ValueError("query_chunk_size must be positive")

    def _features(self, X: np.ndarray, allow_truncate: bool) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be a rank-2 array")
        if X.shape[1] > self.max_features and not allow_truncate:
            raise ValueError(f"X has {X.shape[1]} features, exceeding max_features={self.max_features}")
        return X

    def _pad_features(self, X: np.ndarray) -> np.ndarray:
        X = X[:, :self.max_features]
        return np.pad(X, ((0, 0), (0, self.max_features - X.shape[1])), constant_values=np.nan)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        study_ids: Optional[Sequence[object]] = None,
        target_study_id: Optional[object] = None,
        *,
        study_salt: Optional[int] = None,
        query_chunk_size: Optional[int] = None,
        allow_truncate: Optional[bool] = None,
        mask_target_flag: bool = False,
        mask_study_code: bool = False,
    ) -> FormulationPFNRegressor:
        allow_truncate = self.allow_truncate if allow_truncate is None else allow_truncate
        chunk_size = self.query_chunk_size if query_chunk_size is None else int(query_chunk_size)
        if chunk_size < 1:
            raise ValueError("query_chunk_size must be positive")
        X = self._features(X_train, allow_truncate)
        y = np.asarray(y_train, dtype=np.float32).reshape(-1)
        observed = np.isfinite(y)
        if not observed.any():
            raise ValueError("y_train must contain at least one finite target")
        if len(X) != len(y):
            raise ValueError("X_train and y_train must have the same number of rows")
        ctx_ids, target = _default_study_ids(len(X), study_ids, target_study_id)
        salt = self.study_salt if study_salt is None else study_salt
        ctx_meta, qry_meta, mapping = encode_study_metadata(ctx_ids, target, 1, salt)
        self._mask_target_flag_ = self.mask_target_flag or mask_target_flag
        self._mask_study_code_ = self.mask_study_code or mask_study_code
        if self._mask_target_flag_:
            ctx_meta[:, 0] = qry_meta[:, 0] = 0.0
        if self._mask_study_code_:
            ctx_meta[:, 1] = qry_meta[:, 1] = 0.5
        y_mean = float(y[observed].mean(dtype=np.float64))
        y_std = float(y[observed].std(dtype=np.float64))

        self.X_train_ = X
        self.y_train_ = y
        self.y_mean_ = y_mean
        self.y_std_ = y_std if y_std >= 1e-6 else 1.0
        self.study_ids_ = np.asarray(ctx_ids)
        self.target_study_id_ = target
        self.study_mapping_ = mapping
        self._reserved_target_ = target_study_id is None
        self._allow_truncate_ = allow_truncate
        self._query_chunk_size_ = chunk_size
        self._ctx_meta_ = ctx_meta
        self._qry_meta_ = qry_meta[0]
        self._X_ctx_ = self._pad_features(X)
        return self

    def _predict_chunk_stats(
        self, X_test: np.ndarray, target_study_id: Optional[object] = None,
        *, qs: Sequence[float] = (), moments: bool = False, y_test: Optional[np.ndarray] = None,
        return_logits: bool = False,
    ) -> dict[str, np.ndarray]:
        X_test = self._features(X_test, self._allow_truncate_)
        if min(X_test.shape[1], self.max_features) != min(self.X_train_.shape[1], self.max_features):
            raise ValueError("X_test and X_train must have the same number of usable features")
        X_test = self._pad_features(X_test)
        if y_test is not None:
            y_test = np.asarray(y_test, dtype=np.float32)
            if y_test.shape != (len(X_test),) or not np.isfinite(y_test).all():
                raise ValueError("y_test must contain one finite target per query row")

        ctx_meta, qry_meta = self._ctx_meta_, self._qry_meta_
        if target_study_id is not None:
            target = _study_id(target_study_id)
            if target not in self.study_mapping_ and not self._reserved_target_:
                raise ValueError("Fit with this target_study_id to assign it a study code")
            ctx_meta = ctx_meta.copy()
            ctx_meta[:, 0] = self.study_ids_ == target
            qry_meta = np.array(
                [1.0, self.study_mapping_.get(target, float(qry_meta[1]))], dtype=np.float32,
            )
            if self._mask_target_flag_:
                ctx_meta[:, 0] = qry_meta[0] = 0.0
            if self._mask_study_code_:
                qry_meta[1] = 0.5

        crit = self.model.criterion
        device = next(self.model.parameters()).device
        t_x_ctx = torch.from_numpy(np.hstack((self._X_ctx_, ctx_meta))).to(device)
        t_y_ctx = torch.from_numpy(((self.y_train_ - self.y_mean_) / self.y_std_)[None]).to(device)
        qs = tuple(qs)
        buffers = {"mean": [], "std": []} if moments else {}
        if qs:
            buffers["quantiles"] = []
        if y_test is not None:
            buffers.update(crps=[], nll=[])
        if return_logits:
            buffers["logits"] = []

        with torch.inference_mode():
            for start in range(0, len(X_test), self._query_chunk_size_):
                stop = start + self._query_chunk_size_
                raw = X_test[start:stop]
                query = np.hstack((raw, np.broadcast_to(qry_meta, (len(raw), 2))))
                x = torch.cat((t_x_ctx, torch.from_numpy(query).to(device)), dim=0)
                logits = self.model(x.unsqueeze(0), t_y_ctx, len(t_x_ctx)).squeeze(0)
                if return_logits:
                    buffers["logits"].append(logits.float().cpu().numpy())
                if moments:
                    buffers["mean"].append((crit.mean(logits) * self.y_std_ + self.y_mean_).cpu().numpy())
                    buffers["std"].append((crit.std(logits) * self.y_std_).cpu().numpy())
                if qs:
                    quantiles = crit.quantiles(logits, qs) * self.y_std_ + self.y_mean_
                    buffers["quantiles"].append(quantiles.cpu().numpy())
                if y_test is not None:
                    y = torch.from_numpy((y_test[start:stop] - self.y_mean_) / self.y_std_).to(device)
                    buffers["crps"].append((crit.crps(logits, y) * self.y_std_).cpu().numpy())
                    buffers["nll"].append((crit.nll(logits, y, reduction="none") + np.log(self.y_std_)).cpu().numpy())

        empty_shapes = {"quantiles": (0, len(qs)), "logits": (0, crit.num_bins)}
        return {
            key: np.concatenate(chunks) if chunks else np.empty(
                empty_shapes.get(key, (0,)), dtype=np.float32,
            )
            for key, chunks in buffers.items()
        }

    def predict(self, X_test: np.ndarray, target_study_id: Optional[object] = None) -> np.ndarray:
        return self._predict_chunk_stats(X_test, target_study_id, moments=True)["mean"]

    def predict_quantiles(
        self,
        X_test: np.ndarray,
        qs: Sequence[float] = (0.05, 0.5, 0.95),
        target_study_id: Optional[object] = None,
    ) -> np.ndarray:
        qs = tuple(qs)
        stats = self._predict_chunk_stats(X_test, target_study_id, qs=qs)
        return stats["quantiles"] if qs else np.empty((len(X_test), 0), dtype=np.float32)

    def predict_with_uncertainty(
        self, X_test: np.ndarray, target_study_id: Optional[object] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean, std, q05, q95) in original target units."""
        stats = self._predict_chunk_stats(X_test, target_study_id, qs=(0.05, 0.95), moments=True)
        return stats["mean"], stats["std"], stats["quantiles"][:, 0], stats["quantiles"][:, 1]

    def predict_full(
        self, X_test: np.ndarray, y_test: Optional[np.ndarray] = None, *,
        target_study_id: Optional[object] = None, return_logits: bool = False,
    ) -> dict[str, np.ndarray | float]:
        stats = self._predict_chunk_stats(
            X_test, target_study_id, qs=(0.05, 0.5, 0.95), moments=True, y_test=y_test,
            return_logits=return_logits,
        )
        q05, q50, q95 = stats.pop("quantiles").T
        stats.update(q05=q05, q50=q50, q95=q95)
        if return_logits:
            return {**stats, "y_mean": self.y_mean_, "y_std": self.y_std_}
        return stats
