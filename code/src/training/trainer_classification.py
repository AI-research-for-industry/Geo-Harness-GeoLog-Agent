"""
分类任务专用训练器（储层流体识别）。
逻辑与回归解耦，便于初学者阅读与修改。
"""
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.dataset_classification import ClassificationDataset, fit_scaler
from src.models.transformer_imputation import TransformerImputation
from src.models.rnn import RNNModel
from src.models.lstm import LSTMModel
from src.models.gru import GRUModel
from src.models.bilstm import BiLSTMModel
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


class ClassificationTrainer:
    """仅包含分类分支，训练/验证/测试指标为 loss、acc、F1。"""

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
        self.scaler_x, _, input_cols = fit_scaler(data_cfg)
        if not data_cfg.input_cols:
            data_cfg.input_cols = input_cols

        self.task_name = "fluid"
        self.train_loader = self._build_loader(flag="train")
        self.val_loader = self._build_loader(flag="vali")
        self.test_loader: Optional[DataLoader] = None

        if model_cfg.num_classes is None and data_cfg.class_mapping:
            model_cfg.num_classes = len(data_cfg.class_mapping)

        if self.model_type in {"transformer", "rnn", "lstm", "gru", "bilstm"}:
            if self.model_type == "transformer":
                self.model = TransformerImputation(
                    input_dim=len(data_cfg.input_cols),
                    target_dim=1,
                    cfg=model_cfg,
                    task="classification",
                )
            else:
                if self.model_type == "rnn":
                    self.model = RNNModel(
                        input_dim=len(data_cfg.input_cols),
                        target_dim=1,
                        hidden_size=model_cfg.rnn_hidden,
                        num_layers=model_cfg.rnn_layers,
                        dropout=model_cfg.rnn_dropout,
                        task="classification",
                        num_classes=model_cfg.num_classes,
                    )
                elif self.model_type == "lstm":
                    self.model = LSTMModel(
                        input_dim=len(data_cfg.input_cols),
                        target_dim=1,
                        hidden_size=model_cfg.rnn_hidden,
                        num_layers=model_cfg.rnn_layers,
                        dropout=model_cfg.rnn_dropout,
                        task="classification",
                        num_classes=model_cfg.num_classes,
                    )
                elif self.model_type == "gru":
                    self.model = GRUModel(
                        input_dim=len(data_cfg.input_cols),
                        target_dim=1,
                        hidden_size=model_cfg.rnn_hidden,
                        num_layers=model_cfg.rnn_layers,
                        dropout=model_cfg.rnn_dropout,
                        task="classification",
                        num_classes=model_cfg.num_classes,
                    )
                else:  # bilstm
                    self.model = BiLSTMModel(
                        input_dim=len(data_cfg.input_cols),
                        target_dim=1,
                        hidden_size=model_cfg.rnn_hidden,
                        num_layers=model_cfg.rnn_layers,
                        dropout=model_cfg.rnn_dropout,
                        task="classification",
                        num_classes=model_cfg.num_classes,
                    )

            self.criterion = nn.CrossEntropyLoss()
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)

            if train_cfg.use_accelerate:
                (
                    self.model,
                    self.optimizer,
                    self.train_loader,
                    self.val_loader,
                ) = self.accelerator.prepare(
                    self.model, self.optimizer, self.train_loader, self.val_loader
                )
            else:
                self.model = self.model.to(self.accelerator.device)
        else:
            raise ValueError(f"暂不支持的模型类型: {self.model_type}")

        run_root = Path(train_cfg.save_dir) / self.task_name / train_cfg.run_name
        self.run_root = run_root
        self.ckpt_dir = run_root / "checkpoints"
        self.history_dir = run_root / "history"
        self.metrics_dir = run_root / "metrics"
        for d in (self.ckpt_dir, self.history_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._save_config(run_root / "config.json")

    def _build_loader(self, flag: str) -> DataLoader:
        ds = ClassificationDataset(self.data_cfg, scaler_x=self.scaler_x, flag=flag)
        return DataLoader(
            ds,
            batch_size=self.train_cfg.batch_size,
            shuffle=(flag == "train"),
            num_workers=self.train_cfg.num_workers,
            collate_fn=collate,
        )

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, C = pred.shape
        pred = pred.reshape(-1, C)
        tgt = target.reshape(-1).long()
        m = mask.reshape(-1).bool()
        return self.criterion(pred[m], tgt[m])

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
        pred_cls = pred_np.argmax(axis=-1).reshape(-1)
        true_cls = true_np.reshape(-1)
        m = mask_np.reshape(-1).astype(bool)
        metrics[f"{prefix}_acc"] = accuracy_score(true_cls[m], pred_cls[m]) if m.any() else 0.0
        metrics[f"{prefix}_f1"] = f1_score(true_cls[m], pred_cls[m], average="macro") if m.any() else 0.0
        return metrics

    def fit(self) -> Dict[str, float]:
        best_metric = -float("inf")
        best_path = None
        best_metrics: Dict[str, float] = {}
        history = []
        no_improve = 0

        for epoch in range(1, self.train_cfg.epochs + 1):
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

            val_metrics = self._evaluate(self.val_loader, prefix="val")
            train_metrics = self._evaluate(self.train_loader, prefix="train")
            train_metrics["train_loss"] = total_loss / max(1, len(self.train_loader))
            metrics = {**train_metrics, **val_metrics, "epoch": epoch}
            history.append(metrics)

            monitor = metrics.get("val_f1", metrics.get("val_acc", 0.0))
            if monitor > best_metric:
                best_metric = monitor
                best_metrics = {**metrics, "epoch": epoch, "model_name": self.model.__class__.__name__}
                best_path = self._save_checkpoint(epoch)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.train_cfg.early_stop_patience:
                    self.accelerator.print("⛔ 早停触发")
                    break

            self.accelerator.print(
                f"[Epoch {epoch}] "
                f"train_loss={metrics['train_loss']:.4f} "
                f"val_loss={metrics['val_loss']:.4f} "
                f"val_acc={metrics['val_acc']:.4f} "
                f"val_f1={metrics['val_f1']:.4f}"
            )

        save_history_csv(history, self.history_dir / "history.csv")
        if best_path:
            save_metrics_json(best_metrics, self.metrics_dir / "best_metrics.json")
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
            metrics = self._evaluate(self.test_loader, prefix="test")
        elif split == "train":
            metrics = self._evaluate(self.train_loader, prefix="train")
        else:
            metrics = self._evaluate(self.val_loader, prefix="val")
        return metrics

    def _save_checkpoint(self, epoch: int) -> Path:
        """仅保存 state_dict，确保产出是单个 .pt 文件，便于加载。"""
        path = self.ckpt_dir / f"{self.train_cfg.run_name}_epoch{epoch}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.is_dir():
            # 之前若误生成了同名目录，先清理，以免 torch.save 报错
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
