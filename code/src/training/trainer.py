import json
import os
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error, r2_score
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.dataset import ImputationDataset, fit_scaler
from src.models.transformer_imputation import TransformerImputation
from src.utils.metrics import save_history_csv, save_metrics_json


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


class Trainer:
    """统一的分类/回归训练器。"""

    def __init__(self, data_cfg: DataConfig, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg

        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(
            kwargs_handlers=[ddp_kwargs] if train_cfg.use_accelerate else [],
            mixed_precision=train_cfg.mixed_precision,
        )

        set_seed(42)
        self.scaler_x, _, input_cols = fit_scaler(data_cfg)
        if not data_cfg.input_cols:
            data_cfg.input_cols = input_cols

        self.task_name = "recon" if data_cfg.task == "regression" else "fluid"
        self.train_loader = self._build_loader(flag="train")
        self.val_loader = self._build_loader(flag="vali")
        self.test_loader: Optional[DataLoader] = None

        target_dim = len(data_cfg.target_cols)
        if data_cfg.task == "classification":
            if model_cfg.num_classes is None and data_cfg.class_mapping:
                model_cfg.num_classes = len(data_cfg.class_mapping)
            elif model_cfg.num_classes is None:
                raise ValueError("classification 需要提供 num_classes 或 class_mapping")
        self.model = TransformerImputation(
            input_dim=len(data_cfg.input_cols),
            target_dim=target_dim,
            cfg=model_cfg,
            task=data_cfg.task,
        )

        self.criterion = (
            nn.CrossEntropyLoss()
            if data_cfg.task == "classification"
            else nn.MSELoss()
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

        (
            self.model,
            self.optimizer,
            self.train_loader,
            self.val_loader,
        ) = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.val_loader
        )

        run_root = Path(train_cfg.save_dir) / self.task_name / train_cfg.run_name
        self.run_root = run_root
        self.ckpt_dir = run_root / "checkpoints"
        self.log_dir = run_root / "logs"
        self.history_dir = run_root / "history"
        self.metrics_dir = run_root / "metrics"
        for d in (self.ckpt_dir, self.log_dir, self.history_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._save_config(run_root / "config.json")

    def _build_loader(self, flag: str) -> DataLoader:
        """根据 flag(train/vali/test) 构建 DataLoader。"""
        ds = ImputationDataset(self.data_cfg, scaler_x=self.scaler_x, flag=flag)
        return DataLoader(
            ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=(flag == "train"),
            num_workers=self.train_cfg.num_workers,
            collate_fn=collate,
        )

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.data_cfg.task == "classification":
            # pred: [B, T, C], target: [B, T, 1]
            B, T, C = pred.shape
            pred = pred.reshape(-1, C)
            tgt = target.reshape(-1).long()
            m = mask.reshape(-1).bool()
            return self.criterion(pred[m], tgt[m])

        # regression
        m = mask.bool()
        return self.criterion(pred[m], target[m])

    def _evaluate(self, loader: DataLoader, prefix: str) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        preds, trues, masks = [], [], []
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

        self.model.train()
        pred_np = np.concatenate(preds, axis=0)
        true_np = np.concatenate(trues, axis=0)
        mask_np = np.concatenate(masks, axis=0)

        metrics: Dict[str, float] = {f"{prefix}_loss": total_loss / max(1, len(loader))}
        if self.data_cfg.task == "classification":
            pred_cls = pred_np.argmax(axis=-1).reshape(-1)
            true_cls = true_np.reshape(-1)
            m = mask_np.reshape(-1).astype(bool)
            metrics[f"{prefix}_acc"] = accuracy_score(true_cls[m], pred_cls[m]) if m.any() else 0.0
            metrics[f"{prefix}_f1"] = f1_score(true_cls[m], pred_cls[m], average="macro") if m.any() else 0.0
        else:
            pred_flat = pred_np.reshape(-1)
            true_flat = true_np.reshape(-1)
            m = mask_np.reshape(-1).astype(bool)
            if m.any():
                pred_flat = pred_flat[m]
                true_flat = true_flat[m]
                metrics[f"{prefix}_mae"] = mean_absolute_error(true_flat, pred_flat)
                metrics[f"{prefix}_rmse"] = root_mean_squared_error(true_flat, pred_flat)
                metrics[f"{prefix}_r2"] = r2_score(true_flat, pred_flat)
            else:
                metrics[f"{prefix}_mae"] = metrics[f"{prefix}_rmse"] = metrics[f"{prefix}_r2"] = 0.0
        return metrics

    def fit(self) -> Dict[str, float]:
        best_metric = -float("inf")
        best_path = None
        best_metrics: Dict[str, float] = {}
        history = []
        no_improve = 0

        for epoch in range(1, self.train_cfg.epochs + 1):
            total_loss = 0.0
            for step, (batch_x, batch_y, batch_depth, batch_mask, _) in enumerate(self.train_loader, start=1):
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

                if step % self.train_cfg.log_every == 0:
                    self.accelerator.print(f"[Epoch {epoch}] Step {step}: loss={loss.item():.4f}")

            val_metrics = self._evaluate(self.val_loader, prefix="val")
            train_metrics = self._evaluate(self.train_loader, prefix="train")
            train_metrics["train_loss"] = total_loss / max(1, len(self.train_loader))
            metrics = {**train_metrics, **val_metrics, "epoch": epoch}
            history.append(metrics)

            # 监控指标
            monitor = (
                metrics.get("val_f1", metrics.get("val_acc", 0.0))
                if self.data_cfg.task == "classification"
                else -metrics.get("val_mae", metrics["val_loss"])
            )
            if monitor > best_metric:
                best_metric = monitor
                best_metrics = {**metrics, "epoch": epoch}
                best_path = self._save_checkpoint(epoch)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.train_cfg.early_stop_patience:
                    self.accelerator.print("⛔ 早停触发")
                    break

            # 简洁的逐 epoch 汇总打印
            if self.data_cfg.task == "classification":
                self.accelerator.print(
                    f"[Epoch {epoch}] "
                    f"train_loss={metrics['train_loss']:.4f} "
                    f"val_loss={metrics['val_loss']:.4f} "
                    f"val_acc={metrics['val_acc']:.4f} "
                    f"val_f1={metrics['val_f1']:.4f}"
                )
            else:
                self.accelerator.print(
                    f"[Epoch {epoch}] "
                    f"train_loss={metrics['train_loss']:.4f} "
                    f"val_loss={metrics['val_loss']:.4f} "
                    f"train_r2={metrics['train_r2']:.4f} "
                    f"val_r2={metrics['val_r2']:.4f} "
                    f"val_mae={metrics['val_mae']:.4f} "
                    f"val_rmse={metrics['val_rmse']:.4f}"
                )

        # 保存历史与最佳指标
        history_path = self.history_dir / "history.csv"
        save_history_csv(history, history_path)
        if best_metrics:
            save_metrics_json(best_metrics, self.metrics_dir / "best_metrics.json")
        return {"best_checkpoint": str(best_path), "best_metric": best_metric, "history": str(history_path)}

    def evaluate_split(self, split: str = "test") -> Dict[str, float]:
        """
        外部调用的测试接口：
        - split="test" 评估 test_data
        - split="vali" 复用验证集评估
        """
        if split == "test":
            if self.test_loader is None:
                self.test_loader = self._build_loader(flag="test")
            return self._evaluate(self.test_loader)
        if split == "vali":
            return self._evaluate(self.val_loader)
        raise ValueError("split 仅支持 test 或 vali")

    def load_checkpoint(self, path: str) -> None:
        """加载已训练权重，用于测试/推理。"""
        state = torch.load(path, map_location="cpu")
        self.accelerator.unwrap_model(self.model).load_state_dict(state)

    def _save_config(self, path: Path) -> None:
        data = {
            "data": self.data_cfg.__dict__,
            "model": self.model_cfg.__dict__,
            "train": self.train_cfg.__dict__,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_checkpoint(self, epoch: int) -> str:
        path = self.ckpt_dir / f"{self.train_cfg.run_name}_epoch{epoch}.pt"
        to_save = self.accelerator.unwrap_model(self.model).state_dict()
        self.accelerator.save(to_save, path)
        return str(path)

