import json
import csv
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.dataset_regression import RegressionDataset, fit_scaler
from src.data.dataset import build_row_missing_mask, list_data_files, read_table
from src.models.fac_gan import (
    FacGanDiscriminator,
    FacGanGenerator,
    build_y_full,
    extract_label_from_scaled_x,
    hinge_d_loss,
    hinge_g_loss,
    prepare_y_obs,
)
from src.utils.metrics import append_metrics_csv, save_history_csv, save_metrics_json


def collate(batch):
    xs, ys, depths, masks, metas = zip(*batch)
    return (
        torch.tensor(np.stack(xs), dtype=torch.float32),
        torch.tensor(np.stack(ys), dtype=torch.float32),
        torch.tensor(np.stack(depths), dtype=torch.float32),
        torch.tensor(np.stack(masks), dtype=torch.float32),
        metas,
    )


class FacGanRegressionTrainer:
    def __init__(self, data_cfg: DataConfig, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.force_no_condition = (model_cfg.type or "").lower() in {"gan", "vanilla_gan", "plain_gan"}

        self.scaler_x, self.scaler_y, input_cols = fit_scaler(data_cfg)
        if not data_cfg.input_cols:
            data_cfg.input_cols = input_cols

        self.use_meta_condition = (not self.force_no_condition) and bool(data_cfg.condition_col)
        if self.force_no_condition:
            self.label_index = -1
            self.label_mean = 0.0
            self.label_scale = 1.0
        elif not self.use_meta_condition:
            if "LABEL" not in (data_cfg.input_cols or []):
                raise ValueError("FAC-GAN 需要 input_cols 包含 LABEL，或设置 condition_col")
            self.label_index = (data_cfg.input_cols or []).index("LABEL")
            self.label_mean = float(self.scaler_x.mean_[self.label_index])
            self.label_scale = float(self.scaler_x.scale_[self.label_index])
        else:
            self.label_index = -1
            self.label_mean = 0.0
            self.label_scale = 1.0

        self.train_loader = self._build_loader("train")
        self.val_loader = self._build_loader("vali")
        self.test_loader: Optional[DataLoader] = None

        target_dim = len(data_cfg.target_cols)
        if target_dim <= 0:
            raise ValueError("target_cols 不能为空")

        self.num_classes = self._detect_num_classes()
        self.lambda_adv = float(getattr(model_cfg, "facgan_lambda_adv", 1.0) or 1.0)
        self.lambda_rec = float(getattr(model_cfg, "facgan_lambda_rec", 10.0) or 10.0)
        self.g = FacGanGenerator(
            x_dim=len(data_cfg.input_cols),
            target_dim=target_dim,
            num_classes=self.num_classes,
            d_model=int(model_cfg.d_model),
            n_blocks=max(3, int(model_cfg.n_layers) * 2),
            dropout=float(model_cfg.dropout),
            cond_emb_dim=int(getattr(model_cfg, "facgan_cond_embed_dim", 32) or 32),
        ).to(self.device)
        self.d = FacGanDiscriminator(
            target_dim=target_dim,
            num_classes=self.num_classes,
            d_model=max(32, int(getattr(model_cfg, "facgan_disc_channels", int(model_cfg.d_model) // 2)) or 32),
            n_layers=max(3, int(getattr(model_cfg, "facgan_disc_layers", model_cfg.n_layers) or 3)),
            dropout=float(model_cfg.dropout),
            cond_emb_dim=int(getattr(model_cfg, "facgan_cond_embed_dim", 32) or 32),
        ).to(self.device)

        g_lr = float(train_cfg.lr)
        d_lr = float(train_cfg.lr_d if train_cfg.lr_d is not None else train_cfg.lr)
        self.opt_g = torch.optim.Adam(self.g.parameters(), lr=g_lr, betas=(0.5, 0.999))
        self.opt_d = torch.optim.Adam(self.d.parameters(), lr=d_lr, betas=(0.5, 0.999))

        self.l1 = nn.L1Loss(reduction="mean")

        self.task_name = "recon"
        run_root = Path(train_cfg.save_dir) / self.task_name / train_cfg.run_name
        self.run_root = run_root
        self.ckpt_dir = run_root / "checkpoints"
        self.history_dir = run_root / "history"
        self.metrics_dir = run_root / "metrics"
        self.log_dir = run_root / "logs"
        self.log_path = self.log_dir / "train.log"
        for d in (self.ckpt_dir, self.history_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._save_config(run_root / "config.json")

    def _detect_num_classes(self) -> int:
        if self.force_no_condition:
            return 1
        if self.data_cfg.condition_num_classes:
            return int(self.data_cfg.condition_num_classes)
        train_folder = Path(self.data_cfg.root_path) / self.data_cfg.train_folder
        files = list(train_folder.glob("*.csv")) + list(train_folder.glob("*.xlsx")) + list(train_folder.glob("*.xls"))
        if not files:
            return 5
        import pandas as pd

        cond_col = self.data_cfg.condition_col or "LABEL"
        vals = []
        for f in files[:10]:
            df = pd.read_csv(f) if f.suffix.lower() == ".csv" else pd.read_excel(f)
            if cond_col in df.columns:
                vals.append(df[cond_col].to_numpy())
        if not vals:
            return 5
        mx = int(np.max(np.concatenate(vals, axis=0)))
        return max(2, mx + 1)

    def _labels_from_batch(self, x: torch.Tensor, metas) -> torch.Tensor:
        if self.force_no_condition:
            return torch.zeros(x.shape[:2], dtype=torch.long, device=self.device)
        if self.use_meta_condition:
            seq = np.stack([m.get("condition") for m in metas], axis=0)
            return torch.tensor(seq, dtype=torch.long, device=self.device)
        labels, _ = extract_label_from_scaled_x(
            x,
            label_index=self.label_index,
            mean=self.label_mean,
            scale=self.label_scale,
            num_classes=self.num_classes,
        )
        return labels

    def _build_loader(self, flag: str) -> DataLoader:
        ds = RegressionDataset(self.data_cfg, scaler_x=self.scaler_x, flag=flag, scaler_y=self.scaler_y)
        return DataLoader(
            ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=(flag == "train"),
            num_workers=self.train_cfg.num_workers,
            collate_fn=collate,
        )

    def _compute_recon_l1(self, y_hat: torch.Tensor, y_true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.bool()
        if m.any():
            return self.l1(y_hat[m], y_true[m])
        return torch.zeros((), dtype=y_hat.dtype, device=y_hat.device)

    def _evaluate_split_metrics(self, loader: DataLoader, prefix: str) -> Dict[str, float]:
        self.g.eval()
        preds, trues, masks, depths = [], [], [], []
        with torch.no_grad():
            for x, y, depth, mask, metas in loader:
                x = x.to(self.device)
                y = y.to(self.device)
                depth = depth.to(self.device)
                mask = mask.to(self.device)

                labels = self._labels_from_batch(x, metas)
                y_obs = prepare_y_obs(y, mask)
                y_gen = self.g(x, y_obs, mask, labels)

                preds.append(y_gen.detach().cpu().numpy())
                trues.append(y.detach().cpu().numpy())
                masks.append(mask.detach().cpu().numpy())
                depths.append(depth.detach().cpu().numpy())

        pred_np = np.concatenate(preds, axis=0)
        true_np = np.concatenate(trues, axis=0)
        mask_np = np.concatenate(masks, axis=0)
        depth_np = np.concatenate(depths, axis=0)

        # 反归一化到原始尺度再计算指标
        if self.scaler_y is not None:
            B, T, D = pred_np.shape
            pred_np = self.scaler_y.inverse_transform(pred_np.reshape(-1, D)).reshape(B, T, D)
            true_np = self.scaler_y.inverse_transform(true_np.reshape(-1, D)).reshape(B, T, D)

        pred_flat = pred_np.reshape(-1)
        true_flat = true_np.reshape(-1)
        finite = np.isfinite(pred_flat) & np.isfinite(true_flat)
        m_missing = mask_np.reshape(-1).astype(bool)
        valid_depth = np.abs(depth_np.reshape(-1)) > 1e-12
        target_dim = int(true_np.shape[-1])
        valid = np.repeat(valid_depth, target_dim)
        m_obs = ~m_missing & finite & valid
        m_miss = m_missing & finite & valid

        metrics: Dict[str, float] = {}
        if m_obs.any():
            metrics[f"{prefix}_obs_loss"] = float(root_mean_squared_error(true_flat[m_obs], pred_flat[m_obs]))
            metrics[f"{prefix}_obs_mae"] = float(mean_absolute_error(true_flat[m_obs], pred_flat[m_obs]))
            metrics[f"{prefix}_obs_rmse"] = float(root_mean_squared_error(true_flat[m_obs], pred_flat[m_obs]))
            metrics[f"{prefix}_obs_r2"] = float(r2_score(true_flat[m_obs], pred_flat[m_obs]))
        else:
            metrics[f"{prefix}_obs_loss"] = 0.0
            metrics[f"{prefix}_obs_mae"] = 0.0
            metrics[f"{prefix}_obs_rmse"] = 0.0
            metrics[f"{prefix}_obs_r2"] = 0.0

        if m_miss.any():
            metrics[f"{prefix}_miss_loss"] = float(root_mean_squared_error(true_flat[m_miss], pred_flat[m_miss]))
            metrics[f"{prefix}_miss_mae"] = float(mean_absolute_error(true_flat[m_miss], pred_flat[m_miss]))
            metrics[f"{prefix}_miss_rmse"] = float(root_mean_squared_error(true_flat[m_miss], pred_flat[m_miss]))
            metrics[f"{prefix}_miss_r2"] = float(r2_score(true_flat[m_miss], pred_flat[m_miss]))
        else:
            metrics[f"{prefix}_miss_loss"] = 0.0
            metrics[f"{prefix}_miss_mae"] = 0.0
            metrics[f"{prefix}_miss_rmse"] = 0.0
            metrics[f"{prefix}_miss_r2"] = 0.0

        self.g.train()
        return metrics

    def fit(self) -> Dict[str, str]:
        history = []
        best_metric = float("inf")
        best_path: Optional[Path] = None
        no_improve = 0
        min_delta = float(getattr(self.train_cfg, "early_stop_min_delta", 0.0) or 0.0)

        for epoch in range(1, int(self.train_cfg.epochs) + 1):
            d_loss_sum = 0.0
            g_loss_sum = 0.0
            recon_sum = 0.0
            n_steps = 0

            for x, y, depth, mask, metas in self.train_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                mask = mask.to(self.device)

                labels = self._labels_from_batch(x, metas)
                y_obs = prepare_y_obs(y, mask)

                with torch.no_grad():
                    y_gen_detached = self.g(x, y_obs, mask, labels)
                    y_fake_full = build_y_full(y, y_gen_detached, mask)

                self.opt_d.zero_grad(set_to_none=True)
                d_real = self.d(y, labels)
                d_fake = self.d(y_fake_full, labels)
                loss_d = hinge_d_loss(d_real, d_fake)
                loss_d.backward()
                self.opt_d.step()

                self.opt_g.zero_grad(set_to_none=True)
                y_gen = self.g(x, y_obs, mask, labels)
                y_full = build_y_full(y, y_gen, mask)
                d_fake_g = self.d(y_full, labels)
                loss_adv = hinge_g_loss(d_fake_g)
                loss_recon = self._compute_recon_l1(y_gen, y, mask)
                loss_g = self.lambda_adv * loss_adv + self.lambda_rec * loss_recon
                loss_g.backward()
                self.opt_g.step()

                d_loss_sum += float(loss_d.item())
                g_loss_sum += float(loss_g.item())
                recon_sum += float(loss_recon.item())
                n_steps += 1

            val_metrics = self._evaluate_split_metrics(self.val_loader, prefix="val")
            train_metrics = self._evaluate_split_metrics(self.train_loader, prefix="train")
            metrics = {
                "epoch": epoch,
                "train_d_loss": d_loss_sum / max(1, n_steps),
                "train_g_loss": g_loss_sum / max(1, n_steps),
                "train_recon_l1": recon_sum / max(1, n_steps),
                **train_metrics,
                **val_metrics,
            }
            history.append(metrics)
            append_metrics_csv(metrics, self.history_dir / "epoch_metrics.csv")

            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(
                    f"[Epoch {epoch}] "
                    f"d_loss={metrics['train_d_loss']:.6f} "
                    f"g_loss={metrics['train_g_loss']:.6f} "
                    f"recon_l1={metrics['train_recon_l1']:.6f} "
                    f"train_miss_r2={metrics.get('train_miss_r2', 0.0):.6f} "
                    f"val_miss_r2={metrics.get('val_miss_r2', 0.0):.6f} "
                    f"val_miss_mae={metrics.get('val_miss_mae', 0.0):.6f}\n"
                )

            monitor = float(val_metrics.get("val_miss_mae", 0.0))
            if (best_metric - monitor) > min_delta:
                best_metric = monitor
                best_path = self._save_checkpoint(epoch)
                save_metrics_json({**metrics, "best": True}, self.metrics_dir / "best_metrics.json")
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= int(self.train_cfg.early_stop_patience):
                    break

        save_history_csv(history, self.history_dir / "history.csv")
        if best_path:
            self.load_checkpoint(str(best_path))
        return {
            "best_checkpoint": str(best_path) if best_path else "",
            "history": str(self.history_dir / "history.csv"),
        }

    def evaluate_split(self, split: str = "test") -> Dict[str, float]:
        if split == "test":
            if not self.test_loader:
                self.test_loader = self._build_loader(flag="test")
            return self._evaluate_split_metrics(self.test_loader, prefix="test")
        if split == "train":
            return self._evaluate_split_metrics(self.train_loader, prefix="train")
        return self._evaluate_split_metrics(self.val_loader, prefix="val")

    def evaluate_test_fullcurve(self, *, trim_ratio: float = 0.0) -> Dict[str, float]:
        cfg = self.data_cfg
        test_folder = Path(cfg.root_path) / cfg.test_folder
        files = list_data_files(str(test_folder))
        if not files:
            raise FileNotFoundError(f"{test_folder} 内没有找到数据文件")

        ratio = float(cfg.target_mask_ratio_test if cfg.target_mask_ratio_test is not None else cfg.target_mask_ratio_train)
        target_cols = list(cfg.target_cols)
        input_cols = list(cfg.input_cols or [])
        depth_col = cfg.depth_column
        win = int(cfg.seq_len)
        stride = int(cfg.stride)

        cond_col = cfg.condition_col
        cond_mapper = None
        if cfg.condition_mapping:
            cond_mapper = {str(k): int(v) for k, v in cfg.condition_mapping.items()}

        self.g.eval()
        obs_true = []
        obs_pred = []
        miss_true = []
        miss_pred = []

        for file in files:
            df = read_table(
                file,
                usecols=lambda c: (c in input_cols) or (c in target_cols) or (c == depth_col) or (cond_col is not None and c == cond_col),
            )
            if len(df) == 0:
                continue
            x_raw = df[input_cols].to_numpy()
            y_true = df[target_cols].to_numpy(dtype=np.float32)

            cond_vals = None
            if cond_col:
                raw = df[cond_col].to_numpy()
                if cond_mapper is not None:
                    labels = [str(v) for v in raw.reshape(-1)]
                    cond_vals = np.array([cond_mapper[v] for v in labels], dtype=np.int64)
                else:
                    cond_vals = raw.astype(np.int64).reshape(-1)

            miss_1d = build_row_missing_mask(
                n_rows=len(df),
                ratio=ratio,
                seed=int(cfg.target_mask_seed),
                key=f"{Path(file).name}::test",
                mode=cfg.target_mask_mode,
            )
            mask = np.repeat(miss_1d[:, None], len(target_cols), axis=1).astype(np.float32)

            x_scaled = self.scaler_x.transform(x_raw).astype(np.float32)
            y_true_scaled = y_true
            if self.scaler_y is not None:
                y_true_scaled = self.scaler_y.transform(y_true).astype(np.float32)
            n = len(df)
            pred_sum = np.zeros((n, len(target_cols)), dtype=np.float32)
            pred_cnt = np.zeros((n, 1), dtype=np.int32)

            def _run_window(xw: np.ndarray, yw: np.ndarray, mw: np.ndarray, cw: Optional[np.ndarray]) -> np.ndarray:
                xt = torch.from_numpy(xw[None, :, :]).to(self.device)
                yt = torch.from_numpy(yw[None, :, :]).to(self.device)
                mt = torch.from_numpy(mw[None, :, :]).to(self.device)
                if self.force_no_condition:
                    labels = torch.zeros((1, xt.shape[1]), dtype=torch.long, device=self.device)
                elif self.use_meta_condition:
                    if cw is None:
                        raise ValueError("condition_col 未提供，无法评估条件标签")
                    labels = torch.from_numpy(cw[None, :]).to(self.device).long()
                else:
                    labels, _ = extract_label_from_scaled_x(
                        xt,
                        label_index=self.label_index,
                        mean=self.label_mean,
                        scale=self.label_scale,
                        num_classes=self.num_classes,
                    )
                y_obs = prepare_y_obs(yt, mt)
                with torch.no_grad():
                    y_gen = self.g(xt, y_obs, mt, labels)
                    y_full = build_y_full(yt, y_gen, mt)
                return y_full.detach().cpu().numpy()[0].astype(np.float32)

            if n >= win:
                for start in range(0, n - win + 1, stride):
                    end = start + win
                    cw = cond_vals[start:end] if cond_vals is not None else None
                    pw = _run_window(x_scaled[start:end], y_true_scaled[start:end], mask[start:end], cw)
                    pred_sum[start:end] += pw
                    pred_cnt[start:end] += 1

            remain = n % win
            if remain:
                start = n - remain
                pad_len = win - remain
                xw = np.vstack([x_scaled[start:], np.zeros((pad_len, x_scaled.shape[1]), dtype=np.float32)])
                yw = np.vstack([y_true_scaled[start:], np.zeros((pad_len, y_true_scaled.shape[1]), dtype=np.float32)])
                mw = np.vstack([mask[start:], np.zeros((pad_len, mask.shape[1]), dtype=np.float32)])
                cw = None
                if cond_vals is not None:
                    cw = np.concatenate([cond_vals[start:], np.zeros((pad_len,), dtype=np.int64)], axis=0)
                pw = _run_window(xw, yw, mw, cw)[:remain]
                pred_sum[start:] += pw
                pred_cnt[start:] += 1

            y_pred = pred_sum / np.maximum(pred_cnt.astype(np.float32), 1.0)
            if self.scaler_y is not None:
                y_pred = self.scaler_y.inverse_transform(y_pred).astype(np.float32)

            if trim_ratio and n >= 2:
                k0 = int(np.floor(float(trim_ratio) * n))
                k1 = int(np.ceil((1.0 - float(trim_ratio)) * n))
                k0 = max(0, min(k0, n))
                k1 = max(k0, min(k1, n))
                y_true = y_true[k0:k1]
                y_pred = y_pred[k0:k1]
                miss_1d = miss_1d[k0:k1]

            miss_mask = np.repeat(miss_1d[:, None], len(target_cols), axis=1).astype(bool)
            obs_mask = ~miss_mask

            if obs_mask.any():
                obs_true.append(y_true[obs_mask].reshape(-1))
                obs_pred.append(y_pred[obs_mask].reshape(-1))
            if miss_mask.any():
                miss_true.append(y_true[miss_mask].reshape(-1))
                miss_pred.append(y_pred[miss_mask].reshape(-1))

        self.g.train()

        metrics: Dict[str, float] = {}
        if obs_true:
            yt = np.concatenate(obs_true, axis=0)
            yp = np.concatenate(obs_pred, axis=0)
            fin = np.isfinite(yt) & np.isfinite(yp)
            if fin.any():
                yt, yp = yt[fin], yp[fin]
            metrics["test_obs_loss"] = float(root_mean_squared_error(yt, yp))
            metrics["test_obs_mae"] = float(mean_absolute_error(yt, yp))
            metrics["test_obs_rmse"] = float(root_mean_squared_error(yt, yp))
            metrics["test_obs_r2"] = float(r2_score(yt, yp))
        else:
            metrics["test_obs_loss"] = 0.0
            metrics["test_obs_mae"] = 0.0
            metrics["test_obs_rmse"] = 0.0
            metrics["test_obs_r2"] = 0.0

        if miss_true:
            yt = np.concatenate(miss_true, axis=0)
            yp = np.concatenate(miss_pred, axis=0)
            fin = np.isfinite(yt) & np.isfinite(yp)
            if fin.any():
                yt, yp = yt[fin], yp[fin]
            metrics["test_miss_loss"] = float(root_mean_squared_error(yt, yp))
            metrics["test_miss_mae"] = float(mean_absolute_error(yt, yp))
            metrics["test_miss_rmse"] = float(root_mean_squared_error(yt, yp))
            metrics["test_miss_r2"] = float(r2_score(yt, yp))
        else:
            metrics["test_miss_loss"] = 0.0
            metrics["test_miss_mae"] = 0.0
            metrics["test_miss_rmse"] = 0.0
            metrics["test_miss_r2"] = 0.0

        return metrics

    def export_test_predictions(self, *, trim_ratio: float = 0.0) -> Path:
        cfg = self.data_cfg
        pred_dir = self.run_root / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)

        test_folder = Path(cfg.root_path) / cfg.test_folder
        files = list_data_files(str(test_folder))
        if not files:
            raise FileNotFoundError(f"{test_folder} 内没有找到数据文件")

        ratio = float(cfg.target_mask_ratio_test if cfg.target_mask_ratio_test is not None else cfg.target_mask_ratio_train)
        target_cols = list(cfg.target_cols)
        input_cols = list(cfg.input_cols or [])
        depth_col = cfg.depth_column
        win = int(cfg.seq_len)
        stride = int(cfg.stride)

        cond_col = cfg.condition_col
        cond_mapper = None
        if cfg.condition_mapping:
            cond_mapper = {str(k): int(v) for k, v in cfg.condition_mapping.items()}

        self.g.eval()
        for file in files:
            df = read_table(
                file,
                usecols=lambda c: (c in input_cols) or (c in target_cols) or (c == depth_col) or (cond_col is not None and c == cond_col),
            )
            if len(df) == 0:
                continue
            x_raw = df[input_cols].to_numpy()
            y_true = df[target_cols].to_numpy(dtype=np.float32)
            depth = df[[depth_col]].to_numpy(dtype=np.float32)

            cond_vals = None
            if cond_col:
                raw = df[cond_col].to_numpy()
                if cond_mapper is not None:
                    labels = [str(v) for v in raw.reshape(-1)]
                    cond_vals = np.array([cond_mapper[v] for v in labels], dtype=np.int64)
                else:
                    cond_vals = raw.astype(np.int64).reshape(-1)

            miss_1d = build_row_missing_mask(
                n_rows=len(df),
                ratio=ratio,
                seed=int(cfg.target_mask_seed),
                key=f"{Path(file).name}::test",
                mode=cfg.target_mask_mode,
            )
            mask = np.repeat(miss_1d[:, None], len(target_cols), axis=1).astype(np.float32)

            x_scaled = self.scaler_x.transform(x_raw).astype(np.float32)
            # 归一化 y_true 以匹配模型训练时的输入尺度
            y_true_scaled = y_true
            if self.scaler_y is not None:
                y_true_scaled = self.scaler_y.transform(y_true).astype(np.float32)
            n = len(df)
            pred_sum = np.zeros((n, len(target_cols)), dtype=np.float32)
            pred_cnt = np.zeros((n, 1), dtype=np.int32)

            def _run_window(xw: np.ndarray, yw: np.ndarray, mw: np.ndarray, cw: Optional[np.ndarray]) -> np.ndarray:
                xt = torch.from_numpy(xw[None, :, :]).to(self.device)
                yt = torch.from_numpy(yw[None, :, :]).to(self.device)
                mt = torch.from_numpy(mw[None, :, :]).to(self.device)
                if self.force_no_condition:
                    labels = torch.zeros((1, xt.shape[1]), dtype=torch.long, device=self.device)
                elif self.use_meta_condition:
                    if cw is None:
                        raise ValueError("condition_col 未提供，无法导出条件标签")
                    labels = torch.from_numpy(cw[None, :]).to(self.device).long()
                else:
                    labels, _ = extract_label_from_scaled_x(
                        xt,
                        label_index=self.label_index,
                        mean=self.label_mean,
                        scale=self.label_scale,
                        num_classes=self.num_classes,
                    )
                y_obs = prepare_y_obs(yt, mt)
                with torch.no_grad():
                    y_gen = self.g(xt, y_obs, mt, labels)
                    y_full = build_y_full(yt, y_gen, mt)
                return y_full.detach().cpu().numpy()[0].astype(np.float32)

            if n >= win:
                for start in range(0, n - win + 1, stride):
                    end = start + win
                    cw = cond_vals[start:end] if cond_vals is not None else None
                    pw = _run_window(x_scaled[start:end], y_true_scaled[start:end], mask[start:end], cw)
                    pred_sum[start:end] += pw
                    pred_cnt[start:end] += 1

            remain = n % win
            if remain:
                start = n - remain
                pad_len = win - remain
                xw = np.vstack([x_scaled[start:], np.zeros((pad_len, x_scaled.shape[1]), dtype=np.float32)])
                yw = np.vstack([y_true_scaled[start:], np.zeros((pad_len, y_true_scaled.shape[1]), dtype=np.float32)])
                mw = np.vstack([mask[start:], np.zeros((pad_len, mask.shape[1]), dtype=np.float32)])
                cw = None
                if cond_vals is not None:
                    cw = np.concatenate([cond_vals[start:], np.zeros((pad_len,), dtype=np.int64)], axis=0)
                pw = _run_window(xw, yw, mw, cw)[:remain]
                pred_sum[start:] += pw
                pred_cnt[start:] += 1

            denom = np.maximum(pred_cnt.astype(np.float32), 1.0)
            y_pred = pred_sum / denom

            # 反归一化到原始尺度
            if self.scaler_y is not None:
                y_pred = self.scaler_y.inverse_transform(y_pred).astype(np.float32)

            n_full = len(df)
            if trim_ratio and n_full >= 2:
                k0 = int(np.floor(float(trim_ratio) * n_full))
                k1 = int(np.ceil((1.0 - float(trim_ratio)) * n_full))
                k0 = max(0, min(k0, n_full))
                k1 = max(k0, min(k1, n_full))
                depth = depth[k0:k1]
                x_raw = x_raw[k0:k1]
                y_true = y_true[k0:k1]
                y_pred = y_pred[k0:k1]
                miss_1d = miss_1d[k0:k1]

            stem = Path(file).stem
            out_path = pred_dir / f"{stem}.csv"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                header = (
                    ["DEPTH"]
                    + list(input_cols)
                    + [f"true_{c}" for c in target_cols]
                    + [f"pred_{c}" for c in target_cols]
                    + ["target_missing"]
                )
                w.writerow(header)
                depth_1d = depth.reshape(-1)
                miss_1d_int = miss_1d.reshape(-1).astype(int)
                for i in range(len(depth_1d)):
                    row = (
                        [depth_1d[i]]
                        + x_raw[i].tolist()
                        + y_true[i].tolist()
                        + y_pred[i].tolist()
                        + [int(miss_1d_int[i])]
                    )
                    w.writerow(row)

        self.g.train()
        return pred_dir

    def load_checkpoint(self, path: str) -> None:
        state = torch.load(path, map_location=self.device)
        self.g.load_state_dict(state["g"])
        self.d.load_state_dict(state["d"])
        self.num_classes = int(state.get("num_classes", self.num_classes))
        self.use_meta_condition = bool(state.get("use_meta_condition", self.use_meta_condition))

    def _save_checkpoint(self, epoch: int) -> Path:
        path = self.ckpt_dir / f"{self.train_cfg.run_name}_epoch{epoch}.pt"
        state = {
            "g": self.g.state_dict(),
            "d": self.d.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "num_classes": self.num_classes,
            "label_index": self.label_index,
            "use_meta_condition": self.use_meta_condition,
        }
        torch.save(state, path)
        return path

    def _save_config(self, path: Path) -> None:
        data = {
            "data": self.data_cfg.__dict__,
            "model": self.model_cfg.__dict__,
            "train": self.train_cfg.__dict__,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
