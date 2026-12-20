"""
Clean, self-contained North Sea Well-Log Reconstruction Model Zoo (Protocol v2).

1. Baseline Models (8 architectures):
   - LSTM, BiLSTM: Canonical multi-layer recurrent sequence-to-sequence reconstructors.
   - DLinear, Transformer, Informer, Autoformer, PatchTST, TimesNet:
     Directly reuse the official, version-locked `thuml/Time-Series-Library`
     implementation vendored at `src/models/tslib_vendor/`
     (upstream commit `4e938a1767106324dd753b2a44832bf870a0252e`, verified via
     `src/models/tslib_vendor/VENDOR_LOCK.json`).
     * DLinear: Moving-average seasonal/trend decomposition (`series_decomp`) +
       pure linear temporal layers (`nn.Linear(seq_len, pred_len)`), with a linear
       channel readout `nn.Linear(enc_in=10, c_out=2)`. No GELU/MLP proxy.
     * Transformer: `DataEmbedding` + `Encoder` with `FullAttention` + linear projection.
     * Informer: `DataEmbedding` + `Encoder` with `ProbAttention` (O(L log L) ProbSparse
       self-attention) + linear projection.
     * Autoformer: `DataEmbedding_wo_pos` + `Encoder` with `AutoCorrelation` (FFT-based
       series autocorrelation) and progressive `series_decomp` + linear projection.
     * PatchTST: `PatchEmbedding(patch_len=16, stride=8)` enforcing strict channel
       independence (`[B, C, L] -> [B*C, P, d_model]`) + shared `Encoder` +
       `FlattenHead` + linear target readout `nn.Linear(enc_in=10, c_out=2)`.
     * TimesNet: `DataEmbedding` + stacked `TimesBlock`s using `FFT_for_Period` top-k
       frequency discovery and 2D multi-scale `Inception_Block_V1` + linear projection.

2. FAC-GAN (Figure-1-Faithful Architecture):
   Aligned item-by-item with locked Figure 1 (`FAC-GAN.pdf`) and Section 2 of `manuscript.tex`:
   - Stage-I discrete stratigraphic regime embedding `E = Embed(c_hat)` (`K=6, d_e=32`)
   - 6 cyclic dilated residual blocks (`r_l in {1, 2, 4, 1, 2, 4}`) with:
     `Dilated Conv1D (k=3) -> GroupNorm -> Per-block FiLM (gamma_l, beta_l) -> Gated Act (tanh * sigmoid) -> Dropout -> Dilated Conv1D (k=3) -> Residual`
   - 4-head Multi-Head Self-Attention (`d_model=128, nhead=4`)
   - Deterministic Observation-Preserving Fusion Gate: `Y_full = M * Y_gen + (1 - M) * Y_obs`
   - Conditional Projection Discriminator `D(Y_full, X, E)`:
     * Jointly conditioned on target logs `Y_full (2)` and conventional logs `X (6)` (`in_ch=8`)
     * 4-layer Spectral-Normalized Conv1D backbone (`k=3, s=2`)
     * Miyato-style Projection Conditioning head (`uncond_head(F) + <F, psi(E)>`)
   - Training Objective:
     * Discriminator: Hinge adversarial loss
     * Generator: `lambda_L1 * Masked_L1 + lambda_grad * Masked_Gradient_L1 + lambda_adv * Hinge_Adv`
"""

from __future__ import annotations

import contextlib
import os
import sys
from types import SimpleNamespace
from typing import Callable, Dict, Iterator, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

# Ensure the byte-for-byte vendored Time-Series-Library (commit 4e938a1767106324dd753b2a44832bf870a0252e)
# is importable via its native `layers.*` / `models.*` / `utils.*` namespace.
_TSLIB_VENDOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tslib_vendor")
if _TSLIB_VENDOR_DIR not in sys.path:
    sys.path.insert(0, _TSLIB_VENDOR_DIR)
if "reformer_pytorch" not in sys.modules:
    # Upstream `layers/SelfAttention_Family.py` has a top-level import of `reformer_pytorch.LSHSelfAttention`
    # for ReformerLayer (unused by our 8 baselines); shimming `sys.modules` keeps all vendored files
    # 100% byte-for-byte identical to upstream commit 4e938a1767106324dd753b2a44832bf870a0252e.
    sys.modules["reformer_pytorch"] = SimpleNamespace(LSHSelfAttention=None)

from models import (  # noqa: E402
    Autoformer as TSL_Autoformer,
    DLinear as TSL_DLinear,
    Informer as TSL_Informer,
    PatchTST as TSL_PatchTST,
    TimesNet as TSL_TimesNet,
    Transformer as TSL_Transformer,
)


@contextlib.contextmanager
def preserve_cpu_and_cuda_rng_for_eval(cpu_seed: int = 0) -> Iterator[None]:
    """Context manager for deterministic `eval()` forward passes on models whose vendored
    upstream implementation calls `torch.randint(...)` on the CPU default generator (specifically
    `ProbAttention._prob_QK` in `thuml/Time-Series-Library`).

    1. Saves the exact CPU default generator state (`torch.get_rng_state()`) AND, if CUDA is
       available and initialized, all CUDA device RNG states (`torch.cuda.get_rng_state_all()`).
    2. Seeds ONLY `torch.default_generator.manual_seed(cpu_seed)` (never calling `torch.manual_seed`,
       which would also mutate CUDA RNG states).
    3. Unconditionally restores both CPU and all CUDA RNG states upon exit, guaranteeing zero side
       effects on subsequent training dropout or stochastic layers on either CPU or CUDA.
    """
    cpu_state = torch.get_rng_state()
    cuda_active = torch.cuda.is_available() and torch.cuda.is_initialized()
    cuda_states = torch.cuda.get_rng_state_all() if cuda_active else None
    try:
        torch.default_generator.manual_seed(int(cpu_seed))
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def verify_eval_rng_preservation(fn: Callable[[], object]) -> object:
    """Executes `fn()` and verifies that both CPU `torch.get_rng_state()` and all initialized
    CUDA `torch.cuda.get_rng_state_all()` states are byte-for-byte identical before and after `fn()`.
    Raises RuntimeError if any CPU or CUDA RNG state was mutated.
    """
    cpu_before = torch.get_rng_state().clone()
    cuda_active = torch.cuda.is_available() and torch.cuda.is_initialized()
    cuda_before = [s.clone() for s in torch.cuda.get_rng_state_all()] if cuda_active else []

    out = fn()

    cpu_after = torch.get_rng_state()
    if not torch.equal(cpu_before, cpu_after):
        raise RuntimeError("Eval RNG preservation gate failed: CPU RNG state was mutated during eval forward!")

    if cuda_active:
        cuda_after = torch.cuda.get_rng_state_all()
        if len(cuda_before) != len(cuda_after) or any(
            not torch.equal(b, a) for b, a in zip(cuda_before, cuda_after)
        ):
            raise RuntimeError("Eval RNG preservation gate failed: CUDA RNG state was mutated during eval forward!")
    return out


def apply_fusion_gate(y_gen: torch.Tensor, y_obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Observation-preserving fusion gate (Eq. 6 of manuscript / Figure 1):
        Y_full = M * Y_gen + (1 - M) * Y_obs
    where mask == 1.0 indicates missing target positions to be reconstructed,
    and mask == 0.0 indicates observed positions preserved verbatim.
    """
    return mask * y_gen + (1.0 - mask) * y_obs


def compute_masked_l1_loss(
    y_gen: torch.Tensor,
    y_true: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Normalized L1 reconstruction loss strictly over missing positions (MASK == 1)."""
    denom = mask.sum().clamp_min(1.0)
    return (torch.abs(y_gen - y_true) * mask).sum() / denom


def compute_masked_gradient_loss(
    y_gen: torch.Tensor,
    y_true: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Vertical depth-gradient consistency loss (Figure 1 `Masked L1 + Gradient`):
    Penalizes first-difference error along depth on consecutive masked samples
    to preserve sharp petrophysical bed boundaries.
    """
    dy_gen = y_gen[:, 1:, :] - y_gen[:, :-1, :]
    dy_true = y_true[:, 1:, :] - y_true[:, :-1, :]
    grad_mask = mask[:, 1:, :] * mask[:, :-1, :]
    denom = grad_mask.sum().clamp_min(1.0)
    return (torch.abs(dy_gen - dy_true) * grad_mask).sum() / denom


# ============================================================================
# 1. Canonical Recurrent Baselines (LSTM, BiLSTM)
# ============================================================================

class LSTMImputation(nn.Module):
    def __init__(self, in_dim: int = 10, d_model: int = 128, num_layers: int = 2, out_dim: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.rnn = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor, y_obs: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, y_obs, m], dim=-1)
        h, _ = self.rnn(F.gelu(self.input_proj(inp)))
        y_gen = self.head(h)
        return apply_fusion_gate(y_gen, y_obs, m), y_gen


class BiLSTMImputation(nn.Module):
    def __init__(self, in_dim: int = 10, d_model: int = 128, num_layers: int = 2, out_dim: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.rnn = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor, y_obs: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, y_obs, m], dim=-1)
        h, _ = self.rnn(F.gelu(self.input_proj(inp)))
        y_gen = self.head(h)
        return apply_fusion_gate(y_gen, y_obs, m), y_gen


# ============================================================================
# 2. Official Time-Series-Library Baselines (Vendored @ 4e938a1767106324dd75)
# ============================================================================

class DLinearImputation(nn.Module):
    """
    Adapter around official `thuml/Time-Series-Library` `models.DLinear.Model`.
    Uses moving-average decomposition (`series_decomp`) + strictly linear temporal
    mappings (`Linear_Seasonal`, `Linear_Trend`: `nn.Linear(seq_len, seq_len)`),
    followed by a linear channel projection `nn.Linear(in_dim, out_dim)`.
    """

    def __init__(self, seq_len: int = 256, in_dim: int = 10, out_dim: int = 2, moving_avg: int = 25, individual: bool = False):
        super().__init__()
        configs = SimpleNamespace(
            task_name="imputation",
            seq_len=seq_len,
            pred_len=seq_len,
            enc_in=in_dim,
            moving_avg=moving_avg,
            individual=individual,
        )
        self.backbone = TSL_DLinear.Model(configs)
        self.channel_readout = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, y_obs: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, y_obs, m], dim=-1)  # [B, L, 10]
        feat = self.backbone.encoder(inp)       # [B, L, 10] via pure linear seasonal + trend projections
        y_gen = self.channel_readout(feat)      # [B, L, 2]
        return apply_fusion_gate(y_gen, y_obs, m), y_gen


class TransformerImputation(nn.Module):
    """
    Adapter around official `thuml/Time-Series-Library` `models.Transformer.Model`
    (`task_name='imputation'`, `FullAttention`).
    """

    def __init__(self, seq_len: int = 256, in_dim: int = 10, d_model: int = 128, nhead: int = 4, num_layers: int = 3, out_dim: int = 2, dropout: float = 0.1):
        super().__init__()
        configs = SimpleNamespace(
            task_name="imputation",
            seq_len=seq_len,
            label_len=seq_len // 2,
            pred_len=seq_len,
            enc_in=in_dim,
            dec_in=in_dim,
            c_out=out_dim,
            d_model=d_model,
            n_heads=nhead,
            e_layers=num_layers,
            d_layers=1,
            d_ff=d_model * 2,
            factor=3,
            dropout=dropout,
            embed="fixed",
            freq="h",
            activation="gelu",
        )
        self.backbone = TSL_Transformer.Model(configs)

    def forward(self, x: torch.Tensor, y_obs: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, y_obs, m], dim=-1)
        if not self.training:
            with preserve_cpu_and_cuda_rng_for_eval(0):
                y_gen = self.backbone.imputation(inp, None, None, None, None)
        else:
            y_gen = self.backbone.imputation(inp, None, None, None, None)
        return apply_fusion_gate(y_gen, y_obs, m), y_gen


class InformerImputation(nn.Module):
    """
    Adapter around official `thuml/Time-Series-Library` `models.Informer.Model`
    (`task_name='imputation'`, using `ProbAttention` O(L log L) ProbSparse attention).
    """

    def __init__(self, seq_len: int = 256, in_dim: int = 10, d_model: int = 128, nhead: int = 4, num_layers: int = 3, out_dim: int = 2, dropout: float = 0.1, factor: int = 5):
        super().__init__()
        configs = SimpleNamespace(
            task_name="imputation",
            seq_len=seq_len,
            label_len=seq_len // 2,
            pred_len=seq_len,
            enc_in=in_dim,
            dec_in=in_dim,
            c_out=out_dim,
            d_model=d_model,
            n_heads=nhead,
            e_layers=num_layers,
            d_layers=1,
            d_ff=d_model * 2,
            factor=factor,
            distil=True,
            dropout=dropout,
            embed="fixed",
            freq="h",
            activation="gelu",
        )
        self.backbone = TSL_Informer.Model(configs)

    def forward(self, x: torch.Tensor, y_obs: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, y_obs, m], dim=-1)
        if not self.training:
            with preserve_cpu_and_cuda_rng_for_eval(0):
                y_gen = self.backbone.imputation(inp, None, None, None, None)
        else:
            y_gen = self.backbone.imputation(inp, None, None, None, None)
        return apply_fusion_gate(y_gen, y_obs, m), y_gen


class AutoformerImputation(nn.Module):
    """
    Adapter around official `thuml/Time-Series-Library` `models.Autoformer.Model`
    (`task_name='imputation'`, using FFT `AutoCorrelation` and `series_decomp`).
    """

    def __init__(self, seq_len: int = 256, in_dim: int = 10, d_model: int = 128, nhead: int = 4, num_layers: int = 3, out_dim: int = 2, moving_avg: int = 25, dropout: float = 0.1):
        super().__init__()
        configs = SimpleNamespace(
            task_name="imputation",
            seq_len=seq_len,
            label_len=seq_len // 2,
            pred_len=seq_len,
            enc_in=in_dim,
            dec_in=in_dim,
            c_out=out_dim,
            d_model=d_model,
            n_heads=nhead,
            e_layers=num_layers,
            d_layers=1,
            d_ff=d_model * 2,
            moving_avg=moving_avg,
            factor=3,
            dropout=dropout,
            embed="fixed",
            freq="h",
            activation="gelu",
        )
        self.backbone = TSL_Autoformer.Model(configs)

    def forward(self, x: torch.Tensor, y_obs: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, y_obs, m], dim=-1)
        if not self.training:
            with preserve_cpu_and_cuda_rng_for_eval(0):
                y_gen = self.backbone.imputation(inp, None, None, None, None)
        else:
            y_gen = self.backbone.imputation(inp, None, None, None, None)
        return apply_fusion_gate(y_gen, y_obs, m), y_gen


class PatchTSTImputation(nn.Module):
    """
    Adapter around official `thuml/Time-Series-Library` `models.PatchTST.Model`.
    Preserves strict channel-independence in `PatchEmbedding` (`[B, C, L] -> [B*C, P, d_model]`)
    and shared Transformer `Encoder` + `FlattenHead` (`[B, L, C]`), followed by a linear
    cross-curve readout `nn.Linear(in_dim=10, out_dim=2)` to predict target logs `(DEN, AC)`.
    Note: Per-window zero-mask division inside `TSL_PatchTST.imputation` is bypassed because
    in M100 `y_obs` is 100% masked (which would divide by zero) and logs are globally
    standardized on `TRAIN_FIT_WELLS` where baseline shifts carry physical meaning.
    """

    def __init__(self, seq_len: int = 256, in_dim: int = 10, d_model: int = 128, nhead: int = 4, num_layers: int = 3, patch_len: int = 16, stride: int = 8, out_dim: int = 2, dropout: float = 0.1):
        super().__init__()
        configs = SimpleNamespace(
            task_name="imputation",
            seq_len=seq_len,
            pred_len=seq_len,
            enc_in=in_dim,
            c_out=in_dim,
            d_model=d_model,
            n_heads=nhead,
            e_layers=num_layers,
            d_ff=d_model * 2,
            factor=3,
            dropout=dropout,
            activation="gelu",
        )
        self.backbone = TSL_PatchTST.Model(configs, patch_len=patch_len, stride=stride)
        self.channel_readout = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, y_obs: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, y_obs, m], dim=-1)  # [B, L, C=10]
        # Exact channel-independent PatchTST forward path:
        x_perm = inp.permute(0, 2, 1)           # [B, C=10, L=256]
        enc_out, n_vars = self.backbone.patch_embedding(x_perm)  # [B * 10, patch_num, d_model]
        enc_out, _ = self.backbone.encoder(enc_out)              # [B * 10, patch_num, d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1])
        )                                                        # [B, 10, patch_num, d_model]
        enc_out = enc_out.permute(0, 1, 3, 2)                    # [B, 10, d_model, patch_num]
        dec_out = self.backbone.head(enc_out)                    # [B, 10, L=256]
        dec_out = dec_out.permute(0, 2, 1)                       # [B, L=256, 10]
        y_gen = self.channel_readout(dec_out)                    # [B, L=256, 2]
        return apply_fusion_gate(y_gen, y_obs, m), y_gen


class TimesNetImputation(nn.Module):
    """
    Adapter around official `thuml/Time-Series-Library` `models.TimesNet.Model`.
    Uses `FFT_for_Period` top-k dominant period discovery, 1D->2D reshaping, and 2D
    multi-scale `Inception_Block_V1` inside each `TimesBlock`.
    Note: Bypasses per-window zero-mask division in `TSL_TimesNet.imputation` to prevent
    `0/0` NaN when target logs are 100% masked in M100.
    """

    def __init__(self, seq_len: int = 256, in_dim: int = 10, d_model: int = 64, d_ff: int = 64, num_layers: int = 2, top_k: int = 3, num_kernels: int = 6, out_dim: int = 2, dropout: float = 0.1):
        super().__init__()
        configs = SimpleNamespace(
            task_name="imputation",
            seq_len=seq_len,
            label_len=0,
            pred_len=0,
            enc_in=in_dim,
            c_out=out_dim,
            d_model=d_model,
            d_ff=d_ff,
            e_layers=num_layers,
            top_k=top_k,
            num_kernels=num_kernels,
            embed="fixed",
            freq="h",
            dropout=dropout,
        )
        self.backbone = TSL_TimesNet.Model(configs)

    def forward(self, x: torch.Tensor, y_obs: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, y_obs, m], dim=-1)  # [B, L, 10]
        enc_out = self.backbone.enc_embedding(inp, None)  # [B, L, d_model]
        for i in range(self.backbone.layer):
            enc_out = self.backbone.layer_norm(self.backbone.model[i](enc_out))
        y_gen = self.backbone.projection(enc_out)  # [B, L, 2]
        return apply_fusion_gate(y_gen, y_obs, m), y_gen


# ============================================================================
# 3. Figure-1-Faithful FAC-GAN (Generator + Projection Discriminator)
# ============================================================================

class DilatedFiLMResBlock(nn.Module):
    """
    Single cyclic dilated residual block aligned with locked Figure 1 (`FAC-GAN.pdf`):
        Dilated Conv1D (k=3, d=r_l) -> GroupNorm(8) -> FiLM (gamma_l, beta_l)
        -> Gated Act (tanh(V_f) * sigmoid(V_g)) -> Dropout -> Dilated Conv1D (k=3, d=r_l)
        -> Residual Skip Connection.
    """

    def __init__(
        self,
        d_h: int = 128,
        d_e: int = 32,
        dilation: int = 1,
        dropout: float = 0.1,
        use_cond: bool = True,
        use_gated_act: bool = True,
    ):
        super().__init__()
        self.use_cond = use_cond
        self.use_gated_act = use_gated_act
        self.conv1 = nn.Conv1d(d_h, d_h, kernel_size=3, padding=dilation, dilation=dilation)
        self.gn = nn.GroupNorm(num_groups=8, num_channels=d_h)
        if use_cond:
            self.film_gamma = nn.Linear(d_e, d_h)
            self.film_beta = nn.Linear(d_e, d_h)
            nn.init.zeros_(self.film_gamma.weight)
            nn.init.zeros_(self.film_gamma.bias)
            nn.init.zeros_(self.film_beta.weight)
            nn.init.zeros_(self.film_beta.bias)
        if use_gated_act:
            self.gate_proj = nn.Conv1d(d_h, 2 * d_h, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(d_h, d_h, kernel_size=3, padding=dilation, dilation=dilation)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        # h: [B, d_h, W], e: [B, W, d_e]
        u = self.gn(self.conv1(h))
        if self.use_cond:
            gamma = self.film_gamma(e).transpose(1, 2)  # [B, d_h, W]
            beta = self.film_beta(e).transpose(1, 2)    # [B, d_h, W]
            v = (1.0 + gamma) * u + beta
        else:
            v = u
        if self.use_gated_act:
            vf, vg = torch.chunk(self.gate_proj(v), chunks=2, dim=1)
            a = torch.tanh(vf) * torch.sigmoid(vg)
        else:
            a = F.gelu(v)
        out = self.conv2(self.dropout(a))
        return h + out


class FacGanGeneratorAligned(nn.Module):
    """
    FAC-GAN Generator aligned item-by-item with Figure 1 (`FAC-GAN.pdf`) and Section 2:
    - Discrete 6-class stratigraphic regime embedding `E = Embed(c)` (`d_e = 32`)
    - 1x1 Conv1D input stem projecting `[X, Y_obs, M, E]` to `d_h = 128`
    - 6 cyclic dilated residual blocks (`r_l in {1, 2, 4, 1, 2, 4}`) with per-block FiLM
      and Gated Activation (`tanh ⊙ σ`)
    - 4-head Multi-Head Self-Attention (`d_model=128, nhead=4`)
    - Observation-preserving fusion gate `Y_full = M * Y_gen + (1 - M) * Y_obs`
    """

    def __init__(
        self,
        x_dim: int = 6,
        y_dim: int = 2,
        num_regimes: int = 6,
        d_e: int = 32,
        d_h: int = 128,
        nhead: int = 4,
        dropout: float = 0.1,
        use_cond: bool = True,
        use_dilation: bool = True,
        use_gated_act: bool = True,
    ):
        super().__init__()
        self.use_cond = use_cond
        self.use_dilation = use_dilation
        self.use_gated_act = use_gated_act
        self.d_e = d_e

        self.regime_embed = nn.Embedding(num_regimes, d_e)
        stem_in_dim = x_dim + y_dim + y_dim + (d_e if use_cond else 0)
        self.stem = nn.Conv1d(stem_in_dim, d_h, kernel_size=1)

        dilations = [1, 2, 4, 1, 2, 4] if use_dilation else [1, 1, 1, 1, 1, 1]
        self.blocks = nn.ModuleList(
            [
                DilatedFiLMResBlock(
                    d_h=d_h,
                    d_e=d_e,
                    dilation=r,
                    dropout=dropout,
                    use_cond=use_cond,
                    use_gated_act=use_gated_act,
                )
                for r in dilations
            ]
        )

        self.attn_norm = nn.LayerNorm(d_h)
        self.self_attn = nn.MultiheadAttention(embed_dim=d_h, num_heads=nhead, dropout=dropout, batch_first=True)
        self.out_conv = nn.Sequential(
            nn.Conv1d(d_h, d_h // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(d_h // 2, y_dim, kernel_size=1),
        )
        skip_in_dim = x_dim + (d_e if use_cond else 0)
        self.direct_skip = nn.Linear(skip_in_dim, y_dim)

    def forward(
        self,
        x: torch.Tensor,
        y_obs: torch.Tensor,
        m: torch.Tensor,
        c: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, W, 6], y_obs: [B, W, 2], m: [B, W, 2], c: [B, W]
        if self.use_cond:
            e = self.regime_embed(c.clamp(0, self.regime_embed.num_embeddings - 1))  # [B, W, d_e]
            inp = torch.cat([x, y_obs, m, e], dim=-1)
            skip_inp = torch.cat([x, e], dim=-1)
        else:
            e = torch.zeros(x.size(0), x.size(1), self.d_e, device=x.device, dtype=x.dtype)
            inp = torch.cat([x, y_obs, m], dim=-1)
            skip_inp = x

        h = self.stem(inp.transpose(1, 2))  # [B, d_h, W]
        for blk in self.blocks:
            h = blk(h, e)

        h_seq = h.transpose(1, 2)  # [B, W, d_h]
        h_norm = self.attn_norm(h_seq)
        attn_out, _ = self.self_attn(h_norm, h_norm, h_norm, need_weights=False)
        h_seq = h_seq + attn_out

        y_gen = self.out_conv(h_seq.transpose(1, 2)).transpose(1, 2) + self.direct_skip(skip_inp)
        y_full = apply_fusion_gate(y_gen, y_obs, m)
        return y_full, y_gen


class FacGanDiscriminatorAligned(nn.Module):
    """
    Conditional Projection Discriminator D_phi(Y, X, E) aligned with Figure 1 (`FAC-GAN.pdf`):
    - Conditioned on `(Y_full, X, E)` (`in_ch = y_dim + x_dim = 8` when `use_disc_x=True`)
    - 4-layer Spectral-Normalized Conv1D backbone (`k=3, s=2`) with LeakyReLU(0.2)
    - Miyato-style Projection Conditioning head:
        D(Y, X, E) = w^T F + <F, psi(pool(E))> / sqrt(C)
    """

    def __init__(
        self,
        y_dim: int = 2,
        x_dim: int = 6,
        num_regimes: int = 6,
        d_e: int = 32,
        base_ch: int = 64,
        use_cond: bool = True,
        use_disc_x: bool = True,
        use_proj_cond: bool = True,
    ):
        super().__init__()
        self.use_cond = use_cond
        self.use_disc_x = use_disc_x
        self.use_proj_cond = use_proj_cond
        self.d_e = d_e
        self.feat_ch = base_ch * 4

        self.regime_embed = nn.Embedding(num_regimes, d_e)
        in_ch = y_dim + (x_dim if use_disc_x else 0)

        self.conv_layers = nn.Sequential(
            spectral_norm(nn.Conv1d(in_ch, base_ch, kernel_size=3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv1d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv1d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv1d(base_ch * 4, self.feat_ch, kernel_size=3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.uncond_head = spectral_norm(nn.Conv1d(self.feat_ch, 1, kernel_size=1))
        if use_cond and use_proj_cond:
            self.cond_proj = spectral_norm(nn.Conv1d(d_e, self.feat_ch, kernel_size=1))

    def forward(self, y: torch.Tensor, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        # y: [B, W, 2], x: [B, W, 6], c: [B, W]
        inp = torch.cat([y, x], dim=-1) if self.use_disc_x else y
        feat = self.conv_layers(inp.transpose(1, 2))  # [B, feat_ch, W']
        out = self.uncond_head(feat)                  # [B, 1, W']

        if self.use_cond and self.use_proj_cond:
            e = self.regime_embed(c.clamp(0, self.regime_embed.num_embeddings - 1)).transpose(1, 2)  # [B, d_e, W]
            e_pooled = F.adaptive_avg_pool1d(e, feat.size(-1))  # [B, d_e, W']
            e_proj = self.cond_proj(e_pooled)                   # [B, feat_ch, W']
            proj_score = (feat * e_proj).sum(dim=1, keepdim=True) * (self.feat_ch ** -0.5)
            out = out + proj_score
        return out


BASELINE_REGISTRY: Dict[str, type] = {
    "LSTM": LSTMImputation,
    "BiLSTM": BiLSTMImputation,
    "DLinear": DLinearImputation,
    "Transformer": TransformerImputation,
    "Informer": InformerImputation,
    "Autoformer": AutoformerImputation,
    "PatchTST": PatchTSTImputation,
    "TimesNet": TimesNetImputation,
}
