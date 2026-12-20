from __future__ import annotations

from dataclasses import dataclass
from math import log
from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.config import ModelConfig
from src.models.transformer_imputation import DepthEmbedding, MaskEmbedding


@dataclass
class InformerAttentionConfig:
    factor: int = 5
    dropout: float = 0.0


def _prob_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    sample_k: int,
    n_top: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, h, l_q, d = q.shape
    _, _, l_k, _ = k.shape

    sample_k = min(sample_k, l_k)
    n_top = min(n_top, l_q)

    idx = torch.randint(l_k, (l_q, sample_k), device=q.device)
    k_sample = k[:, :, idx, :]
    q_unsq = q.unsqueeze(-2)
    qk_sample = torch.matmul(q_unsq, k_sample.transpose(-1, -2)).squeeze(-2)

    m = qk_sample.max(dim=-1).values - qk_sample.mean(dim=-1)
    top_idx = m.topk(n_top, dim=-1, sorted=False).indices

    q_reduce = q.gather(dim=2, index=top_idx.unsqueeze(-1).expand(-1, -1, -1, d))
    qk = torch.matmul(q_reduce, k.transpose(-1, -2))
    return qk, top_idx


class ProbSparseSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, cfg: InformerAttentionConfig) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model({d_model}) 必须能被 n_heads({n_heads}) 整除")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.factor = cfg.factor
        self.drop = nn.Dropout(cfg.dropout)

        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        q = q.view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(b, l, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(b, l, self.n_heads, self.d_head).transpose(1, 2)

        u = max(1, int(self.factor * log(max(l, 2))))
        qk, top_idx = _prob_qk(q, k, sample_k=u, n_top=u)
        qk = qk / (self.d_head**0.5)
        attn = torch.softmax(qk, dim=-1)
        attn = self.drop(attn)

        ctx = v.mean(dim=2, keepdim=True).expand(-1, -1, l, -1).contiguous()
        ctx_top = torch.matmul(attn, v)
        ctx.scatter_(
            dim=2,
            index=top_idx.unsqueeze(-1).expand(-1, -1, -1, self.d_head),
            src=ctx_top,
        )

        out = ctx.transpose(1, 2).reshape(b, l, self.d_model)
        return self.out_proj(out)


class InformerEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float, factor: int, ff_mult: int = 4) -> None:
        super().__init__()
        self.attn = ProbSparseSelfAttention(
            d_model,
            n_heads,
            cfg=InformerAttentionConfig(factor=factor, dropout=dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.drop1(self.attn(x)))
        x = self.norm2(x + self.drop2(self.ff(x)))
        return x


class InformerEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        factor: int,
        distil: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [InformerEncoderLayer(d_model, n_heads, dropout=dropout, factor=factor) for _ in range(n_layers)]
        )
        self.distil = distil
        if distil and n_layers > 1:
            self.downsamples = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
                        nn.GELU(),
                        nn.MaxPool1d(kernel_size=2, stride=2),
                    )
                    for _ in range(n_layers - 1)
                ]
            )
        else:
            self.downsamples = nn.ModuleList([])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self.distil and i < len(self.downsamples):
                x = self.downsamples[i](x.transpose(1, 2)).transpose(1, 2)
        return x


class InformerImputation(nn.Module):
    def __init__(
        self,
        input_dim: int,
        target_dim: int,
        cfg: ModelConfig,
        task: str,
        *,
        factor: int = 5,
        distil: bool = False,
    ) -> None:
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

        self.encoder = InformerEncoder(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            dropout=cfg.dropout,
            factor=factor,
            distil=distil,
        )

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
