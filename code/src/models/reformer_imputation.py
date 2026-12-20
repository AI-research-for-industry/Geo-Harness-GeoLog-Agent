from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig
from src.models.transformer_imputation import DepthEmbedding, MaskEmbedding


class LSHSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        bucket_size: int,
        n_hashes: int,
        attn_dropout: float,
        lookback: int,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} 必须能整除 n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.bucket_size = int(bucket_size)
        self.n_hashes = int(n_hashes)
        self.lookback = int(lookback)

        self.to_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.to_out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(attn_dropout)

        max_buckets = 2048
        half = max(1, (max_buckets // 2))
        rot = torch.randn(n_heads, self.head_dim, self.n_hashes, half)
        self.register_buffer("rotations", rot, persistent=False)

    def _hash_buckets(self, q: torch.Tensor) -> torch.Tensor:
        B, H, T, E = q.shape
        n_buckets = max(2, T // max(1, self.bucket_size))
        if n_buckets % 2 == 1:
            n_buckets += 1
        half = max(1, n_buckets // 2)
        rot = self.rotations[:, :, :, :half]
        rotated = torch.einsum("bhte,hekr->bhtkr", q, rot)
        rotated = torch.cat([rotated, -rotated], dim=-1)
        return rotated.argmax(dim=-1)

    def _attention_one_hash(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, buckets: torch.Tensor) -> torch.Tensor:
        B, H, T, E = q.shape
        pos = torch.arange(T, device=q.device).view(1, 1, T)
        sort_key = buckets.to(torch.int64) * T + pos
        sorted_idx = sort_key.argsort(dim=-1)

        gather_idx = sorted_idx.unsqueeze(-1).expand(-1, -1, -1, E)
        q_s = q.gather(dim=2, index=gather_idx)
        k_s = k.gather(dim=2, index=gather_idx)
        v_s = v.gather(dim=2, index=gather_idx)

        pad = (-T) % self.bucket_size
        if pad:
            pad_q = q_s.new_zeros(B, H, pad, E)
            q_s = torch.cat([q_s, pad_q], dim=2)
            k_s = torch.cat([k_s, pad_q], dim=2)
            v_s = torch.cat([v_s, pad_q], dim=2)
        T_pad = q_s.size(2)
        n_chunks = T_pad // self.bucket_size

        q_c = q_s.view(B, H, n_chunks, self.bucket_size, E)
        k_c = k_s.view(B, H, n_chunks, self.bucket_size, E)
        v_c = v_s.view(B, H, n_chunks, self.bucket_size, E)

        valid = q.new_ones(T_pad, dtype=torch.bool)
        if pad:
            valid[-pad:] = False
        valid_c = valid.view(1, 1, n_chunks, self.bucket_size)

        look = max(0, self.lookback)
        if look == 0:
            k_ctx = k_c
            v_ctx = v_c
            valid_ctx = valid_c
        else:
            k_pad = k_c[:, :, :1].new_zeros(B, H, look, self.bucket_size, E)
            v_pad = v_c[:, :, :1].new_zeros(B, H, look, self.bucket_size, E)
            m_pad = valid_c[:, :, :1].new_zeros(1, 1, look, self.bucket_size)

            k_ext = torch.cat([k_pad, k_c], dim=2)
            v_ext = torch.cat([v_pad, v_c], dim=2)
            m_ext = torch.cat([m_pad, valid_c], dim=2)

            ks, vs, ms = [], [], []
            for i in range(n_chunks):
                ks.append(k_ext[:, :, i : i + look + 1])
                vs.append(v_ext[:, :, i : i + look + 1])
                ms.append(m_ext[:, :, i : i + look + 1])
            k_ctx = torch.cat(ks, dim=2)
            v_ctx = torch.cat(vs, dim=2)
            valid_ctx = torch.cat(ms, dim=2)

            k_ctx = k_ctx.view(B, H, n_chunks, (look + 1) * self.bucket_size, E)
            v_ctx = v_ctx.view(B, H, n_chunks, (look + 1) * self.bucket_size, E)
            valid_ctx = valid_ctx.view(1, 1, n_chunks, (look + 1) * self.bucket_size)

        scale = E**-0.5
        attn = torch.einsum("bhnte,bhnse->bhnts", q_c * scale, k_ctx)

        qv = valid_c
        kv = valid_ctx
        attn = attn.masked_fill(~kv.unsqueeze(-2), -1e9)
        attn = attn.masked_fill(~qv.unsqueeze(-1), -1e9)

        w = F.softmax(attn, dim=-1)
        w = self.dropout(w)
        out = torch.einsum("bhnts,bhnse->bhnte", w, v_ctx)

        out = out.reshape(B, H, T_pad, E)[:, :, :T]

        inv = torch.empty_like(sorted_idx)
        ar = torch.arange(T, device=q.device).view(1, 1, T).expand(B, H, T)
        inv.scatter_(dim=-1, index=sorted_idx, src=ar)

        out = out.gather(dim=2, index=inv.unsqueeze(-1).expand(-1, -1, -1, E))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.to_qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        buckets = self._hash_buckets(q)
        outs = []
        for h in range(self.n_hashes):
            out_h = self._attention_one_hash(q, k, v, buckets[:, :, :, h])
            outs.append(out_h)
        out = torch.stack(outs, dim=0).mean(dim=0)

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.to_out(out)


class ReformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = LSHSelfAttention(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            bucket_size=cfg.reformer_bucket_size,
            n_hashes=cfg.reformer_n_hashes,
            attn_dropout=cfg.reformer_attn_dropout,
            lookback=cfg.reformer_lookback,
        )
        self.drop1 = nn.Dropout(cfg.dropout)

        self.norm2 = nn.LayerNorm(cfg.d_model)
        ff_dim = int(cfg.d_model * cfg.reformer_ff_mult)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(ff_dim, cfg.d_model),
        )
        self.drop2 = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x)))
        x = x + self.drop2(self.ff(self.norm2(x)))
        return x


class ReformerImputation(nn.Module):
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

        self.blocks = nn.ModuleList([ReformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_out = nn.LayerNorm(cfg.d_model)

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
        for blk in self.blocks:
            emb = blk(emb)
        emb = self.norm_out(emb)
        return self.head(emb)

