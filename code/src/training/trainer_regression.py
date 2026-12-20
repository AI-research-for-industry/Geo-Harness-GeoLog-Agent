"""
回归任务专用训练器（测井曲线重构）。
逻辑与分类解耦，便于初学者阅读与修改。
"""
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.dataset import build_row_missing_mask, list_data_files, read_table
from src.data.dataset_regression import RegressionDataset, fit_scaler
from src.models.autoformer_imputation import AutoformerImputation
from src.models.informer_imputation import InformerImputation
from src.models.reformer_imputation import ReformerImputation
from src.models.transformer_imputation import TransformerImputation
from src.models.rnn import BiRNNModel, RNNModel
from src.models.lstm import LSTMModel
from src.models.gru import BiGRUModel, GRUModel
from src.models.bilstm import BiLSTMModel
from src.utils.metrics import append_metrics_csv, save_history_csv, save_metrics_json


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate(batch):
    xs, ys, depths, masks, metas = zip(*batch)
    return (
        torch.tensor(np.stack(xs), dtype=torch.float32),
        torch.tensor(np.stack(ys), dtype=torch.float32),
        torch.tensor(np.stack(depths), dtype=torch.float32),
        torch.tensor(np.stack(masks), dtype=torch.float32),
        metas,
    )


class RegressionTrainer:
    """仅包含回归分支，训练/验证/测试指标为 loss、MAE、RMSE、R2。"""

    class _LocalAccelerator:
        def __init__(self, device: torch.device) -> None:
            self.device = device

        def prepare(self, *args):
            return args

        def backward(self, loss: torch.Tensor) -> None:
            loss.backward()

        def clip_grad_norm_(self, parameters, max_norm: float) -> None:
            torch.nn.utils.clip_grad_norm_(parameters, max_norm)

        def gather(self, tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        def unwrap_model(self, model: nn.Module) -> nn.Module:
            return model

        def print(self, *args, **kwargs) -> None:
            print(*args, **kwargs)

    def __init__(self, data_cfg: DataConfig, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.model_type = (model_cfg.type or "transformer").lower()

        if train_cfg.use_accelerate:
            ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
            self.accelerator = Accelerator(
                kwargs_handlers=[ddp_kwargs],
                mixed_precision=train_cfg.mixed_precision,
            )
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.accelerator = self._LocalAccelerator(device)

        set_seed(42)
        self.scaler_x, self.scaler_y, input_cols = fit_scaler(data_cfg)
        if not data_cfg.input_cols:
            data_cfg.input_cols = input_cols

        self.task_name = "recon"
        self.train_loader = self._build_loader(flag="train")
        self.val_loader = self._build_loader(flag="vali")
        self.test_loader: Optional[DataLoader] = None

        target_dim = len(data_cfg.target_cols)
        if self.model_type == "transformer":
            self.model = TransformerImputation(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                cfg=model_cfg,
                task="regression",
            )
        elif self.model_type == "informer":
            self.model = InformerImputation(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                cfg=model_cfg,
                task="regression",
                factor=int(model_cfg.informer_factor),
                distil=bool(model_cfg.informer_distil),
            )
        elif self.model_type == "reformer":
            self.model = ReformerImputation(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                cfg=model_cfg,
                task="regression",
            )
        elif self.model_type == "autoformer":
            self.model = AutoformerImputation(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                cfg=model_cfg,
                task="regression",
            )
        elif self.model_type == "rnn":
            self.model = RNNModel(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                hidden_size=model_cfg.rnn_hidden,
                num_layers=model_cfg.rnn_layers,
                dropout=model_cfg.rnn_dropout,
                task="regression",
            )
        elif self.model_type == "birnn":
            self.model = BiRNNModel(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                hidden_size=model_cfg.rnn_hidden,
                num_layers=model_cfg.rnn_layers,
                dropout=model_cfg.rnn_dropout,
                task="regression",
            )
        elif self.model_type == "lstm":
            self.model = LSTMModel(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                hidden_size=model_cfg.rnn_hidden,
                num_layers=model_cfg.rnn_layers,
                dropout=model_cfg.rnn_dropout,
                task="regression",
            )
        elif self.model_type == "gru":
            self.model = GRUModel(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                hidden_size=model_cfg.rnn_hidden,
                num_layers=model_cfg.rnn_layers,
                dropout=model_cfg.rnn_dropout,
                task="regression",
            )
        elif self.model_type == "bigru":
            self.model = BiGRUModel(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                hidden_size=model_cfg.rnn_hidden,
                num_layers=model_cfg.rnn_layers,
                dropout=model_cfg.rnn_dropout,
                task="regression",
            )
        elif self.model_type == "bilstm":
            self.model = BiLSTMModel(
                input_dim=len(data_cfg.input_cols),
                target_dim=target_dim,
                hidden_size=model_cfg.rnn_hidden,
                num_layers=model_cfg.rnn_layers,
                dropout=model_cfg.rnn_dropout,
                task="regression",
            )
        else:
            raise ValueError(f"暂不支持的模型类型: {self.model_type}")

        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
        if train_cfg.use_accelerate:
            (
                self.model,
                self.optimizer,
                self.train_loader,
                self.val_loader,
            ) = self.accelerator.prepare(self.model, self.optimizer, self.train_loader, self.val_loader)
        else:
            self.model = self.model.to(self.accelerator.device)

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

    def _build_loader(self, flag: str) -> DataLoader:
        ds = RegressionDataset(self.data_cfg, scaler_x=self.scaler_x, flag=flag, scaler_y=self.scaler_y)
        return DataLoader(
            ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=(flag == "train"),
            num_workers=self.train_cfg.num_workers,
            collate_fn=collate,
        )

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.bool()
        if m.any():
            return self.criterion(pred[m], target[m])
        return torch.zeros((), dtype=pred.dtype, device=pred.device)

    def _evaluate(self, loader: DataLoader, prefix: str, *, mode: str = "observed") -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        preds, trues, masks, depths = [], [], [], []
        with torch.no_grad():
            for batch_x, batch_y, batch_depth, batch_mask, _ in loader:
                batch_x = batch_x.to(self.accelerator.device)
                batch_y = batch_y.to(self.accelerator.device)
                batch_depth = batch_depth.to(self.accelerator.device)
                batch_mask = batch_mask.to(self.accelerator.device)

                pred = self.model(batch_x, batch_depth, batch_mask)
                loss = self._compute_loss(pred, batch_y, batch_mask)
                total_loss += loss.item()

                preds.append(self.accelerator.gather(pred.detach()).cpu().numpy())
                trues.append(self.accelerator.gather(batch_y.detach()).cpu().numpy())
                masks.append(self.accelerator.gather(batch_mask.detach()).cpu().numpy())
                depths.append(self.accelerator.gather(batch_depth.detach()).cpu().numpy())

        self.model.train()
        pred_np = np.concatenate(preds, axis=0)
        true_np = np.concatenate(trues, axis=0)
        mask_np = np.concatenate(masks, axis=0)
        depth_np = np.concatenate(depths, axis=0)

        metrics: Dict[str, float] = {f"{prefix}_loss": total_loss / max(1, len(loader))}

        # 反归一化到原始尺度再计算指标
        if self.scaler_y is not None:
            B, T, D = pred_np.shape
            pred_np = self.scaler_y.inverse_transform(pred_np.reshape(-1, D)).reshape(B, T, D)
            true_np = self.scaler_y.inverse_transform(true_np.reshape(-1, D)).reshape(B, T, D)

        pred_flat = pred_np.reshape(-1)
        true_flat = true_np.reshape(-1)

        m_missing = mask_np.reshape(-1).astype(bool)
        valid_depth = np.abs(depth_np.reshape(-1)) > 1e-12
        target_dim = int(true_np.shape[-1])
        valid = np.repeat(valid_depth, target_dim)
        finite = np.isfinite(pred_flat) & np.isfinite(true_flat)
        m = ((~m_missing) if mode == "observed" else m_missing) & valid & finite
        if m.any():
            metrics[f"{prefix}_mae"] = mean_absolute_error(true_flat[m], pred_flat[m])
            metrics[f"{prefix}_rmse"] = root_mean_squared_error(true_flat[m], pred_flat[m])
            metrics[f"{prefix}_r2"] = r2_score(true_flat[m], pred_flat[m])
        else:
            metrics[f"{prefix}_mae"] = metrics[f"{prefix}_rmse"] = metrics[f"{prefix}_r2"] = 0.0
        return metrics

    def fit(self, *, resume_checkpoint: Optional[str] = None, start_epoch: int = 1) -> Dict[str, float]:
        if resume_checkpoint:
            self.load_checkpoint(resume_checkpoint)

        best_metric = -float("inf")
        best_path = None
        best_metrics: Dict[str, float] = {}
        history: List[Dict[str, float]] = []
        no_improve = 0
        min_delta = float(getattr(self.train_cfg, "early_stop_min_delta", 0.0) or 0.0)

        best_metrics_path = self.metrics_dir / "best_metrics.json"
        if best_metrics_path.exists():
            try:
                loaded_best = json.loads(best_metrics_path.read_text(encoding="utf-8"))
            except Exception:
                loaded_best = {}
            if isinstance(loaded_best, dict):
                monitor = -loaded_best.get("val_mae", loaded_best.get("val_loss", 0.0))
                best_metric = float(monitor)
                best_metrics = {k: float(v) if isinstance(v, (int, float)) else v for k, v in loaded_best.items()}  # type: ignore
                best_epoch = loaded_best.get("epoch")
                if best_epoch is not None:
                    ckpt_candidate = self.ckpt_dir / f"{self.train_cfg.run_name}_epoch{int(best_epoch)}.pt"
                    if ckpt_candidate.exists():
                        best_path = ckpt_candidate

        start_epoch = int(start_epoch)
        if start_epoch < 1:
            start_epoch = 1

        for epoch in range(start_epoch, self.train_cfg.epochs + 1):
            total_loss = 0.0
            for batch_x, batch_y, batch_depth, batch_mask, _ in self.train_loader:
                batch_x = batch_x.to(self.accelerator.device)
                batch_y = batch_y.to(self.accelerator.device)
                batch_depth = batch_depth.to(self.accelerator.device)
                batch_mask = batch_mask.to(self.accelerator.device)

                pred = self.model(batch_x, batch_depth, batch_mask)
                loss = self._compute_loss(pred, batch_y, batch_mask)
                self.optimizer.zero_grad()
                self.accelerator.backward(loss)
                if self.train_cfg.grad_clip:
                    self.accelerator.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip)
                self.optimizer.step()

                total_loss += loss.item()

            val_metrics = self._evaluate(self.val_loader, prefix="val", mode="missing")
            train_metrics = self._evaluate(self.train_loader, prefix="train", mode="missing")
            train_metrics["train_loss"] = total_loss / max(1, len(self.train_loader))
            metrics = {**train_metrics, **val_metrics, "epoch": epoch}
            history.append(metrics)
            if getattr(self.accelerator, "is_main_process", True):
                append_metrics_csv(metrics, self.history_dir / "epoch_metrics.csv")

            monitor = -metrics.get("val_mae", metrics["val_loss"])
            should_stop = False
            if (monitor - best_metric) > min_delta:
                best_metric = monitor
                best_metrics = {**metrics, "epoch": epoch, "model_name": self.model.__class__.__name__}
                best_path = self._save_checkpoint(epoch)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.train_cfg.early_stop_patience:
                    should_stop = True

            self.accelerator.print(
                f"[Epoch {epoch}] "
                f"train_loss={metrics['train_loss']:.4f} "
                f"val_loss={metrics['val_loss']:.4f} "
                f"train_r2={metrics['train_r2']:.4f} "
                f"val_r2={metrics['val_r2']:.4f} "
                f"val_mae={metrics['val_mae']:.4f} "
                f"val_rmse={metrics['val_rmse']:.4f}"
            )
            if getattr(self.accelerator, "is_main_process", True):
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(
                        f"[Epoch {epoch}] "
                        f"train_loss={metrics['train_loss']:.6f} "
                        f"val_loss={metrics['val_loss']:.6f} "
                        f"train_r2={metrics['train_r2']:.6f} "
                        f"val_r2={metrics['val_r2']:.6f} "
                        f"val_mae={metrics['val_mae']:.6f} "
                        f"val_rmse={metrics['val_rmse']:.6f}\n"
                    )

            if should_stop:
                self.accelerator.print("⛔ 早停触发")
                break

        save_history_csv(history, self.history_dir / "history.csv")
        if best_path:
            save_metrics_json(best_metrics, self.metrics_dir / "best_metrics.json")
            self.load_checkpoint(str(best_path))
        return {
            "best_checkpoint": str(best_path),
            "best_metric": best_metric,
            "history": str(self.history_dir / "history.csv"),
            "model_name": self.model.__class__.__name__,
        }

    def evaluate_split(self, split: str = "test") -> Dict[str, float]:
        if split == "test":
            if not self.test_loader:
                self.test_loader = self._build_loader(flag="test")
            metrics = {
                **self._evaluate(self.test_loader, prefix="test_obs", mode="observed"),
                **self._evaluate(self.test_loader, prefix="test_miss", mode="missing"),
            }
        elif split == "train":
            metrics = self._evaluate(self.train_loader, prefix="train", mode="observed")
        else:
            metrics = self._evaluate(self.val_loader, prefix="val", mode="observed")
        return metrics

    def _save_checkpoint(self, epoch: int) -> Path:
        """仅保存 state_dict，确保产出是单个 .pt 文件，便于加载。"""
        path = self.ckpt_dir / f"{self.train_cfg.run_name}_epoch{epoch}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.is_dir():
            import shutil
            shutil.rmtree(path)
        to_save = self.accelerator.unwrap_model(self.model).state_dict()
        torch.save(to_save, path)
        return path

    def load_checkpoint(self, path: str) -> None:
        state = torch.load(path, map_location=self.accelerator.device)
        self.model.load_state_dict(state)

    def _save_config(self, path: Path) -> None:
        data = {
            "data": self.data_cfg.__dict__,
            "model": self.model_cfg.__dict__,
            "train": self.train_cfg.__dict__,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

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

        self.model.eval()
        device = self.accelerator.device

        for file in files:
            df = read_table(
                file,
                usecols=lambda c: (c in input_cols) or (c in target_cols) or (c == depth_col),
            )
            if len(df) == 0:
                continue
            x_raw = df[input_cols].to_numpy()
            y_true = df[target_cols].to_numpy(dtype=np.float32)
            depth = df[[depth_col]].to_numpy(dtype=np.float32)

            miss_1d = build_row_missing_mask(
                n_rows=len(df),
                ratio=ratio,
                seed=int(cfg.target_mask_seed),
                key=f"{Path(file).name}::test",
                mode=cfg.target_mask_mode,
            )
            mask = np.repeat(miss_1d[:, None], len(target_cols), axis=1).astype(np.float32)

            x_scaled = self.scaler_x.transform(x_raw).astype(np.float32)
            n = len(df)
            pred_sum = np.zeros((n, len(target_cols)), dtype=np.float32)
            pred_cnt = np.zeros((n, 1), dtype=np.int32)

            def _run_window(xw: np.ndarray, dw: np.ndarray, mw: np.ndarray) -> np.ndarray:
                xt = torch.from_numpy(xw[None, :, :]).to(device)
                dt = torch.from_numpy(dw[None, :, :]).to(device)
                mt = torch.from_numpy(mw[None, :, :]).to(device)
                with torch.no_grad():
                    out = self.model(xt, dt, mt)
                return out.detach().cpu().numpy()[0].astype(np.float32)

            if n >= win:
                for start in range(0, n - win + 1, stride):
                    end = start + win
                    pw = _run_window(x_scaled[start:end], depth[start:end], mask[start:end])
                    pred_sum[start:end] += pw
                    pred_cnt[start:end] += 1

            remain = n % win
            if remain:
                start = n - remain
                pad_len = win - remain
                xw = np.vstack([x_scaled[start:], np.zeros((pad_len, x_scaled.shape[1]), dtype=np.float32)])
                dw = np.vstack([depth[start:], np.zeros((pad_len, depth.shape[1]), dtype=np.float32)])
                mw = np.vstack([mask[start:], np.zeros((pad_len, mask.shape[1]), dtype=np.float32)])
                pw = _run_window(xw, dw, mw)[:remain]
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

        return pred_dir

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
        device = self.accelerator.device

        self.model.eval()
        obs_true: List[np.ndarray] = []
        obs_pred: List[np.ndarray] = []
        miss_true: List[np.ndarray] = []
        miss_pred: List[np.ndarray] = []

        for file in files:
            df = read_table(
                file,
                usecols=lambda c: (c in input_cols) or (c in target_cols) or (c == depth_col),
            )
            if len(df) == 0:
                continue
            x_raw = df[input_cols].to_numpy()
            y_true = df[target_cols].to_numpy(dtype=np.float32)
            depth = df[[depth_col]].to_numpy(dtype=np.float32)

            miss_1d = build_row_missing_mask(
                n_rows=len(df),
                ratio=ratio,
                seed=int(cfg.target_mask_seed),
                key=f"{Path(file).name}::test",
                mode=cfg.target_mask_mode,
            )
            mask = np.repeat(miss_1d[:, None], len(target_cols), axis=1).astype(np.float32)

            x_scaled = self.scaler_x.transform(x_raw).astype(np.float32)
            n = len(df)
            pred_sum = np.zeros((n, len(target_cols)), dtype=np.float32)
            pred_cnt = np.zeros((n, 1), dtype=np.int32)

            def _run_window(xw: np.ndarray, dw: np.ndarray, mw: np.ndarray) -> np.ndarray:
                xt = torch.from_numpy(xw[None, :, :]).to(device)
                dt = torch.from_numpy(dw[None, :, :]).to(device)
                mt = torch.from_numpy(mw[None, :, :]).to(device)
                with torch.no_grad():
                    out = self.model(xt, dt, mt)
                return out.detach().cpu().numpy()[0].astype(np.float32)

            if n >= win:
                for start in range(0, n - win + 1, stride):
                    end = start + win
                    pw = _run_window(x_scaled[start:end], depth[start:end], mask[start:end])
                    pred_sum[start:end] += pw
                    pred_cnt[start:end] += 1

            remain = n % win
            if remain:
                start = n - remain
                pad_len = win - remain
                xw = np.vstack([x_scaled[start:], np.zeros((pad_len, x_scaled.shape[1]), dtype=np.float32)])
                dw = np.vstack([depth[start:], np.zeros((pad_len, depth.shape[1]), dtype=np.float32)])
                mw = np.vstack([mask[start:], np.zeros((pad_len, mask.shape[1]), dtype=np.float32)])
                pw = _run_window(xw, dw, mw)[:remain]
                pred_sum[start:] += pw
                pred_cnt[start:] += 1

            denom = np.maximum(pred_cnt.astype(np.float32), 1.0)
            y_pred = pred_sum / denom

            # 反归一化到原始尺度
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

        if obs_true:
            yt = np.concatenate(obs_true, axis=0)
            yp = np.concatenate(obs_pred, axis=0)
            fin = np.isfinite(yt) & np.isfinite(yp)
            if fin.any():
                yt, yp = yt[fin], yp[fin]
            metrics: Dict[str, float] = {"test_obs_loss": float(root_mean_squared_error(yt, yp))}
            metrics["test_obs_mae"] = float(mean_absolute_error(yt, yp))
            metrics["test_obs_rmse"] = float(root_mean_squared_error(yt, yp))
            metrics["test_obs_r2"] = float(r2_score(yt, yp))
        else:
            metrics = {"test_obs_loss": 0.0, "test_obs_mae": 0.0, "test_obs_rmse": 0.0, "test_obs_r2": 0.0}
            metrics["test_obs_mae"] = metrics["test_obs_rmse"] = metrics["test_obs_r2"] = 0.0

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
            metrics["test_miss_mae"] = metrics["test_miss_rmse"] = metrics["test_miss_r2"] = 0.0

        return metrics
