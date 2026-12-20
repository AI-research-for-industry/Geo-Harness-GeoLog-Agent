from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FacGanLossWeights:
    adv: float = 1.0
    l1_missing: float = 10.0


class _ResBlock1d(nn.Module):
    def __init__(self, channels: int, *, dropout: float = 0.0, dilation: int = 1) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class FacGanGenerator(nn.Module):
    def __init__(
        self,
        *,
        x_dim: int,
        target_dim: int,
        num_classes: int,
        d_model: int = 128,
        n_blocks: int = 6,
        dropout: float = 0.05,
        cond_emb_dim: int = 32,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.cond_emb = nn.Embedding(self.num_classes, int(cond_emb_dim))
        nn.init.normal_(self.cond_emb.weight, mean=0.0, std=0.25)

        in_dim = int(x_dim) + int(target_dim) + int(target_dim) + int(cond_emb_dim)
        self.in_proj = nn.Conv1d(in_dim, int(d_model), kernel_size=1)
        self.film_gamma = nn.Linear(int(cond_emb_dim), int(d_model))
        self.film_beta = nn.Linear(int(cond_emb_dim), int(d_model))
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

        blocks = []
        for i in range(int(n_blocks)):
            blocks.append(_ResBlock1d(int(d_model), dropout=float(dropout), dilation=2 ** (i % 3)))
        self.blocks = nn.ModuleList(blocks)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=4,
            dim_feedforward=int(d_model) * 2,
            dropout=float(dropout),
            batch_first=True,
            activation="gelu",
        )
        self.ctx_attn = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.use_ms_context = True
        self.out_norm = nn.GroupNorm(num_groups=min(8, int(d_model)), num_channels=int(d_model))
        self.out_proj = nn.Conv1d(int(d_model), int(target_dim), kernel_size=1)
        self.cond_skip = nn.Sequential(
            nn.Linear(int(x_dim) + int(cond_emb_dim), int(d_model)),
            nn.GELU(),
            nn.Linear(int(d_model), int(target_dim)),
        )

    def forward(
        self,
        x_obs: torch.Tensor,
        y_obs: torch.Tensor,
        mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        b, t, _ = x_obs.shape
        labels = labels.clamp(min=0, max=self.num_classes - 1).long()
        c = self.cond_emb(labels).view(b, t, -1)
        inp = torch.cat([x_obs, y_obs, mask, c], dim=-1).transpose(1, 2)
        h = self.in_proj(inp)
        gamma = self.film_gamma(c).transpose(1, 2)
        beta = self.film_beta(c).transpose(1, 2)
        for idx, blk in enumerate(self.blocks):
            h = blk(h)
            h = (1.0 + 0.25 * torch.tanh(gamma)) * h + 0.25 * beta
            if self.use_ms_context and idx == len(self.blocks) // 2 - 1:
                h = h + self.ctx_attn(h.transpose(1, 2)).transpose(1, 2)
        out = self.out_proj(F.gelu(self.out_norm(h))).transpose(1, 2)
        skip = self.cond_skip(torch.cat([x_obs, c], dim=-1))
        return out + skip


class FacGanDiscriminator(nn.Module):
    def __init__(
        self,
        *,
        target_dim: int,
        num_classes: int,
        d_model: int = 64,
        n_layers: int = 4,
        dropout: float = 0.0,
        cond_emb_dim: int = 32,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.cond_emb = nn.Embedding(self.num_classes, int(cond_emb_dim))

        in_dim = int(target_dim) + int(cond_emb_dim)
        layers = []
        ch = int(d_model)
        layers.append(nn.Conv1d(in_dim, ch, kernel_size=5, padding=2))
        layers.append(nn.LeakyReLU(0.2))
        for _ in range(int(n_layers) - 1):
            layers.append(nn.Conv1d(ch, ch, kernel_size=5, stride=2, padding=2))
            layers.append(nn.LeakyReLU(0.2))
            if dropout:
                layers.append(nn.Dropout(float(dropout)))
        self.feat = nn.Sequential(*layers)
        self.head = nn.Conv1d(ch, 1, kernel_size=1)

    def forward(self, y: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        b, t, _ = y.shape
        labels = labels.clamp(min=0, max=self.num_classes - 1).long()
        c = self.cond_emb(labels).view(b, t, -1)
        inp = torch.cat([y, c], dim=-1).transpose(1, 2)
        h = self.feat(inp)
        out = self.head(h)
        return out


def hinge_d_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    loss_real = torch.relu(1.0 - d_real).mean()
    loss_fake = torch.relu(1.0 + d_fake).mean()
    return loss_real + loss_fake


def hinge_g_loss(d_fake: torch.Tensor) -> torch.Tensor:
    return (-d_fake).mean()


def build_y_full(y_true: torch.Tensor, y_gen: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.bool()
    return torch.where(m, y_gen, y_true)


def prepare_y_obs(y_true: torch.Tensor, mask: torch.Tensor, *, fill_value: float = 0.0) -> torch.Tensor:
    y_obs = y_true.clone()
    y_obs[mask.bool()] = float(fill_value)
    return y_obs


def extract_label_from_scaled_x(
    x_scaled: torch.Tensor,
    *,
    label_index: int,
    mean: float,
    scale: float,
    num_classes: Optional[int] = None,
) -> Tuple[torch.Tensor, int]:
    raw = x_scaled[..., int(label_index)] * float(scale) + float(mean)
    labels = raw.round().long()
    if num_classes is None:
        k = int(labels.max().item() + 1) if labels.numel() else 1
    else:
        k = int(num_classes)
    labels = labels.clamp(min=0, max=k - 1)
    return labels, k

