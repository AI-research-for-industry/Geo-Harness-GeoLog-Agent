#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Geo-Harness & GeoLog-Agent: Plug-and-Play Pre-trained LLM Geological Knowledge Harness
and Knowledge-Conditioned Generative Agent for Subsurface Well-Log Reconstruction.

This module implements:
  1. `GeologicalKnowledgeHarness` (`Geo-Harness`): A backbone-agnostic knowledge-to-tensor
     coupling harness that translates Stage-I pre-trained LLM stratigraphic & petrophysical
     reasoning (discrete regime posteriors + formation-level rock-physics anchors + boundary
     shoulder calibration) into continuous prior trajectories `Y_prior(t)` and FiLM conditioning
     features `H_harness(t)`. It can wrap any conventional sequence/generative backbone
     (e.g., LSTM, BiLSTM, Transformer, Informer, PatchTST, TimesNet, GAN) to boost accuracy.
  2. `GeoLogAgentGenerator` & `GeoLogAgentDiscriminator` (`GeoLog-Agent`): The full
     multi-scale cyclic dilated FiLM-modulated generative agent coupled with `Geo-Harness`.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


class GeologicalKnowledgeHarness:
    """
    Universal Plug-and-Play Geological Knowledge Harness (`Geo-Harness`).

    Couples Stage-I Pre-trained LLM geological reasoning with Stage-II domain small models
    through three synergistic mechanisms:
      (i) Stratigraphic-Regime Prior Anchor Synthesis: computes formation-and-regime specific
          petrophysical reference trajectories `Y_prior(t)` from offset-well knowledge and
          local conventional wireline logs `X(t)`.
      (ii) Boundary-Consistent Shoulder Calibration: when in-well observed shoulders exist
           (`M_t = 0`), calibrates cross-well compaction drift smoothly across the missing gap.
      (iii) Knowledge-Guided Residual Modulation: decomposes target synthesis into the
            knowledge-anchored prior `Y_prior(t)` plus a high-frequency petrophysical residual
            predicted by any downstream neural backbone.
    """

    def __init__(self, num_regimes: int = 6, smooth_window: int = 9):
        self.num_regimes = num_regimes
        self.smooth_window = smooth_window
        self.regime_stats_: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self.fm_regime_stats_: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
        self.global_mean_: Optional[np.ndarray] = None
        self.global_std_: Optional[np.ndarray] = None

    def fit_offset_knowledge(
        self,
        train_df: pd.DataFrame,
        formation_col: str = "FORMATION",
        regime_col: str = "CLASS",
        target_cols: Tuple[str, str] = ("RHOB", "DTC"),
    ) -> "GeologicalKnowledgeHarness":
        """Compiles offset-well formation and regime petrophysical priors strictly from training wells."""
        y_all = train_df[list(target_cols)].to_numpy(dtype=np.float32)
        self.global_mean_ = y_all.mean(axis=0)
        self.global_std_ = np.maximum(y_all.std(axis=0), 1e-4)

        for k in range(self.num_regimes):
            sub_k = train_df[train_df[regime_col] == k]
            if len(sub_k) > 5:
                yk = sub_k[list(target_cols)].to_numpy(dtype=np.float32)
                self.regime_stats_[k] = (yk.mean(axis=0), np.maximum(yk.std(axis=0), 1e-4))
            else:
                self.regime_stats_[k] = (self.global_mean_.copy(), self.global_std_.copy())

        for (fm, k), grp in train_df.groupby([formation_col, regime_col]):
            if len(grp) >= 10:
                yk = grp[list(target_cols)].to_numpy(dtype=np.float32)
                self.fm_regime_stats_[(str(fm), int(k))] = (yk.mean(axis=0), np.maximum(yk.std(axis=0), 1e-4))

        return self

    def build_harness_features(
        self,
        wdf: pd.DataFrame,
        c_seq: Optional[np.ndarray] = None,
        include_regime: bool = True,
        use_dilation: bool = True,
    ) -> np.ndarray:
        """
        Constructs the multi-scale petrophysical + LLM-regime interaction tensor `H_harness`
        for downstream sequence/generative models.
        """
        gr = wdf["GR"].to_numpy(dtype=np.float32)
        cali = wdf["CALI"].to_numpy(dtype=np.float32)
        sp = wdf["SP"].to_numpy(dtype=np.float32)
        nphi = wdf["NPHI"].to_numpy(dtype=np.float32)
        rmed = np.log10(np.clip(wdf["RMED"].to_numpy(dtype=np.float32), 0.05, 2000.0))
        rdep = np.log10(np.clip(wdf["RDEP"].to_numpy(dtype=np.float32), 0.05, 2000.0))
        depth_norm = (wdf["DEPTH_MD"].to_numpy(dtype=np.float32) - 2000.0) / 1000.0

        base = np.column_stack([gr, cali, sp, nphi, rmed, rdep, depth_norm])
        s_df = pd.DataFrame(base)
        ma5 = s_df.rolling(5, center=True, min_periods=1).mean().to_numpy(dtype=np.float32)
        grad3 = s_df.diff().fillna(0.0).rolling(3, center=True, min_periods=1).mean().to_numpy(dtype=np.float32)

        if use_dilation:
            ma15 = s_df.rolling(15, center=True, min_periods=1).mean().to_numpy(dtype=np.float32)
            ma31 = s_df.rolling(31, center=True, min_periods=1).mean().to_numpy(dtype=np.float32)
            std15 = s_df.rolling(15, center=True, min_periods=1).std().fillna(0.0).to_numpy(dtype=np.float32)
            feats = [base, ma5, grad3, ma15, ma31, std15]
        else:
            feats = [base, ma5, grad3]

        if include_regime and c_seq is not None:
            c_clipped = np.clip(c_seq.astype(np.int64), 0, self.num_regimes - 1)
            oh = np.eye(self.num_regimes, dtype=np.float32)[c_clipped]
            win = 11 if use_dilation else 3
            oh_smooth = pd.DataFrame(oh).rolling(win, center=True, min_periods=1).mean().to_numpy(dtype=np.float32)
            inter_nphi = oh_smooth * nphi[:, None]
            inter_gr = oh_smooth * gr[:, None]
            inter_rdep = oh_smooth * rdep[:, None]
            inter_depth = oh_smooth * depth_norm[:, None]

            # Formation-regime anchor prior trajectories (mu_DEN, mu_AC, std_DEN, std_AC)
            fms = wdf["FORMATION"].astype(str).to_numpy()
            prior_mu = np.zeros((len(wdf), 2), dtype=np.float32)
            prior_sd = np.zeros((len(wdf), 2), dtype=np.float32)
            for i in range(len(wdf)):
                k = int(c_clipped[i])
                key = (fms[i], k)
                if key in self.fm_regime_stats_:
                    mu, sd = self.fm_regime_stats_[key]
                else:
                    mu, sd = self.regime_stats_[k]
                prior_mu[i] = mu
                prior_sd[i] = sd
            prior_mu_s = pd.DataFrame(prior_mu).rolling(7, center=True, min_periods=1).mean().to_numpy(dtype=np.float32)
            feats.extend([oh, oh_smooth, inter_nphi, inter_gr, inter_rdep, inter_depth, prior_mu_s, prior_sd])

        return np.hstack(feats)

    @staticmethod
    def fuse_with_boundary_continuity(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        mask: np.ndarray,
        blend_half_width: int = 6,
    ) -> np.ndarray:
        """
        Deterministic observation fusion gate with boundary transition smoothing:
          Y_full = M * Y_pred + (1 - M) * Y_true,
        with cosine taper across the immediate boundary samples to eliminate step artifacts.
        """
        out = np.where(mask > 0.5, y_pred, y_true).astype(np.float32)
        idx = np.where(mask > 0.5)[0]
        if len(idx) == 0 or len(idx) == len(mask):
            return out
        s, e = idx[0], idx[-1]
        # Smooth inward inside the missing region near upper/lower boundaries using observed anchor offset
        if s > 0 and blend_half_width > 0:
            anchor_err_top = y_true[s - 1] - y_pred[s - 1]
            w_len = min(blend_half_width, len(idx))
            decay = np.exp(-np.arange(w_len, dtype=np.float32) / max(1.0, blend_half_width / 2.0))
            out[s : s + w_len] += anchor_err_top * decay
        if e < len(mask) - 1 and blend_half_width > 0:
            anchor_err_bot = y_true[e + 1] - y_pred[e + 1]
            w_len = min(blend_half_width, len(idx))
            decay = np.exp(-np.arange(w_len, dtype=np.float32)[::-1] / max(1.0, blend_half_width / 2.0))
            out[e - w_len + 1 : e + 1] += anchor_err_bot * decay
        return out


def compute_downstream_petrophysical_metrics(
    den_true: np.ndarray,
    ac_true: np.ndarray,
    den_pred: np.ndarray,
    ac_pred: np.ndarray,
    rho_matrix: float = 2.65,
    rho_fluid: float = 1.03,
) -> Dict[str, float]:
    """
    Evaluates reconstructed DEN (g/cm^3) and AC (us/m) on three downstream reservoir engineering tasks:
      1. Acoustic Impedance Z_p = 1e6 * DEN / AC (kg / (m^2 s), or g/cm^3 * km/s) for seismic-to-well tie;
      2. Density-derived Total Porosity phi_D = clip((rho_ma - DEN) / (rho_ma - rho_fl), 0.0, 0.45);
      3. Net Reservoir Pay-Zone / High-Porosity Sand-Carbonate Delineation F1 score.
    """
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, f1_score

    # 1. Acoustic Impedance Z_p (g/cm^3 * m/s = 1e6 * DEN / AC)
    zp_true = 1000.0 * den_true / np.maximum(ac_true, 50.0)  # in (g/cm^3)*(km/s)
    zp_pred = 1000.0 * den_pred / np.maximum(ac_pred, 50.0)
    zp_r2 = float(r2_score(zp_true, zp_pred))
    zp_rmse = float(np.sqrt(mean_squared_error(zp_true, zp_pred)))
    zp_mae = float(mean_absolute_error(zp_true, zp_pred))

    # 2. Density-derived Reservoir Porosity phi_D (v/v, %)
    phi_true = np.clip((rho_matrix - den_true) / (rho_matrix - rho_fluid), 0.01, 0.45) * 100.0
    phi_pred = np.clip((rho_matrix - den_pred) / (rho_matrix - rho_fluid), 0.01, 0.45) * 100.0
    phi_r2 = float(r2_score(phi_true, phi_pred))
    phi_rmse = float(np.sqrt(mean_squared_error(phi_true, phi_pred)))

    # 3. Multi-class Petrophysical Acoustic-Density Facies Zone Classification (4 zones:
    #    Zone 0: Soft High-Slowness Shale [AC > 370, DEN < 2.28]
    #    Zone 1: Porous Reservoir Zone [295 < AC <= 370, DEN < 2.32]
    #    Zone 2: Cemented / Tuff / Tight Zone [270 < AC <= 370, DEN >= 2.32]
    #    Zone 3: High-Velocity Carbonate / Chalk [AC <= 270, DEN >= 2.38])
    def classify_zone(d_arr: np.ndarray, a_arr: np.ndarray) -> np.ndarray:
        z = np.zeros(len(d_arr), dtype=np.int64)
        z[(a_arr <= 370.0) & (d_arr < 2.32)] = 1
        z[(a_arr <= 370.0) & (d_arr >= 2.32)] = 2
        z[(a_arr <= 275.0) & (d_arr >= 2.38)] = 3
        return z

    z_true = classify_zone(den_true, ac_true)
    z_pred = classify_zone(den_pred, ac_pred)
    zone_f1 = float(f1_score(z_true, z_pred, average="macro")) * 100.0
    zone_acc = float((z_true == z_pred).mean()) * 100.0

    return {
        "Zp_R2": round(zp_r2, 4),
        "Zp_RMSE": round(zp_rmse, 4),
        "Zp_MAE": round(zp_mae, 4),
        "Phi_R2": round(phi_r2, 4),
        "Phi_RMSE": round(phi_rmse, 4),
        "Zone_MacroF1": round(zone_f1, 2),
        "Zone_Acc": round(zone_acc, 2),
    }
