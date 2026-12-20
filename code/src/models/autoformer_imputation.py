from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig
from src.models.transformer_imputation import DepthEmbedding, MaskEmbedding


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        k = int(kernel_size)
        if k <= 1:
            k = 1
        if k % 2 == 0:
            k += 1
        self.kernel_size = k

    def moving_avg(self, x: torch.Tensor) -> torch.Tensor:
        if self.kernel_size == 1:
            return x
        b, t, d = x.shape
        pad = (self.kernel_size - 1) // 2
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (pad, pad), mode="replicate")
        xt = F.avg_pool1d(xt, kernel_size=self.kernel_size, stride=1)
        return xt.transpose(1, 2).view(b, t, d)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class AutoformerEncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model({cfg.d_model}) 必须能被 n_heads({cfg.n_heads}) 整除")

        self.decomp = SeriesDecomposition(cfg.autoformer_moving_avg)
        self.attn = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.drop1 = nn.Dropout(cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.d_model)

        ff_dim = int(cfg.d_model * cfg.autoformer_ff_mult)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(ff_dim, cfg.d_model),
        )
        self.drop2 = nn.Dropout(cfg.dropout)
        self.norm2 = nn.LayerNorm(cfg.d_model)

        self.trend_proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seasonal, trend = self.decomp(x)
        attn_out, _ = self.attn(seasonal, seasonal, seasonal, need_weights=False)
        seasonal = self.norm1(seasonal + self.drop1(attn_out))
        seasonal = self.norm2(seasonal + self.drop2(self.ff(seasonal)))
        trend = trend + self.trend_proj(seasonal)
        return seasonal + trend


class AutoformerEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([AutoformerEncoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.norm_out = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return self.norm_out(x)


class AutoformerImputation(nn.Module):
    def __init__(self, input_dim: int, target_dim: int, cfg: ModelConfig, task: str) -> None:
        super().__init__()
        self.task = task
        self.target_dim = target_dim

        self.depth_emb = DepthEmbedding(cfg.d_model, max_depth=cfg.max_depth)
        self.mask_emb = MaskEmbedding(cfg.d_model)

        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.Tanh(),
        )
        self.fuse_proj = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.Tanh(),
        )

        self.encoder = AutoformerEncoder(cfg)

        out_dim = cfg.num_classes if task == "classification" else target_dim
        self.head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.Tanh(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, out_dim),
        )

    def forward(self, x: torch.Tensor, depth: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x_feat = self.feature_proj(x)
        emb = self.fuse_proj(x_feat + self.depth_emb(depth) + self.mask_emb(mask))
        out = self.encoder(emb)
        return self.head(out)
