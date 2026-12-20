from typing import Optional

import torch
import torch.nn as nn

from src.config import ModelConfig


class DepthEmbedding(nn.Module):
    """深度/行号嵌入，单模态序列场景。"""

    def __init__(self, d_model: int, max_depth: int = 10000) -> None:
        super().__init__()
        self.depth_emb = nn.Embedding(max_depth, d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, depth_seq: torch.Tensor) -> torch.Tensor:
        idx = depth_seq.squeeze(-1).long().clamp(0, self.depth_emb.num_embeddings - 1)
        return self.proj(self.depth_emb(idx))


class MaskEmbedding(nn.Module):
    """将 mask (0/1) 嵌入到 d_model 维，支持 [B,T] 或 [B,T,1/target_dim]。"""

    def __init__(self, embed_dim: int, hidden_dim: Optional[int] = None) -> None:
        super().__init__()
        hidden_dim = hidden_dim or embed_dim * 2
        self.embedding = nn.Embedding(2, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        # 兼容 [B,T], [B,T,1] 以及 [B,T,target_dim]（多目标场景）
        if mask.dim() == 3:
            if mask.size(-1) == 1:
                mask = mask.squeeze(-1)
            else:
                # 多目标：只要该时间步有任意缺失就视为 1
                mask = mask.any(dim=-1)
        emb = self.embedding(mask.long())
        return self.mlp(emb)


class TransformerImputation(nn.Module):
    """
    单模态 Transformer：兼容
    - classification（储层流体识别）
    - regression（曲线重构/插值）
    """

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

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads, dropout=cfg.dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=cfg.n_layers)

        out_dim = cfg.num_classes if task == "classification" else target_dim
        self.head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.Tanh(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, out_dim),
        )

    def forward(self, x: torch.Tensor, depth: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D]            输入特征（标准化后）
        depth: [B, T, 1]        深度序列
        mask: [B, T] 或 [B, T, target_dim] 目标掩码
        """
        x_feat = self.feature_proj(x)
        emb = self.fuse_proj(x_feat + self.depth_emb(depth) + self.mask_emb(mask))
        out = self.encoder(emb)
        return self.head(out)

