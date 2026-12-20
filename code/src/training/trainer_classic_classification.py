"""
传统 ML 分类训练器（储层流体识别）：
- RandomForest / XGBoost / SVM
- 简化思路：把一个窗口 [T,D] 池化成一个向量 [D]，窗口标签用"众数(多数票)"聚合成单个类别。
"""
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.dataset import ImputationDataset, fit_scaler
from src.utils.metrics import save_history_csv, save_metrics_json
from src.models.classic_rf import build_rf_classifier
from src.models.classic_xgb import build_xgb_classifier
from src.models.classic_svr import build_svm_classifier


def _pool_x(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "last":
        return x[:, -1, :]
    return x.mean(axis=1)


def _mode_label(y: np.ndarray) -> np.ndarray:
    # y: [B,T,1] -> [B]
    y2 = y.reshape(y.shape[0], -1).astype(int)
    out = []
    for row in y2:
        vals, counts = np.unique(row, return_counts=True)
        out.append(int(vals[counts.argmax()]))
    return np.array(out, dtype=int)


class ClassicClassificationTrainer:
    def __init__(self, data_cfg: DataConfig, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg

        self.model_type = (model_cfg.type or "").lower()
        if self.model_type not in {"random_forest", "xgboost", "svm"}:
            raise ValueError(f"ClassicClassificationTrainer 不支持 type={self.model_type}")

        self.scaler_x, _, input_cols = fit_scaler(data_cfg)
        if not data_cfg.input_cols:
            data_cfg.input_cols = input_cols

        self.task_name = "fluid"
        run_root = Path(train_cfg.save_dir) / self.task_name / train_cfg.run_name
        self.run_root = run_root
        self.ckpt_dir = run_root / "checkpoints"
        self.history_dir = run_root / "history"
        self.metrics_dir = run_root / "metrics"
        for d in (self.ckpt_dir, self.history_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._save_config(run_root / "config.json")

        self.model = self._build_model()

    def _build_model(self):
        if self.model_type == "random_forest":
            return build_rf_classifier(self.model_cfg.rf_n_estimators, self.model_cfg.rf_max_depth)
        if self.model_type == "svm":
            return build_svm_classifier(self.model_cfg.svr_c, self.model_cfg.svr_gamma)
        # xgboost
        return build_xgb_classifier(self.model_cfg.xgb_n_estimators, self.model_cfg.xgb_max_depth, self.model_cfg.xgb_lr)

    def _build_dataset(self, flag: str) -> ImputationDataset:
        return ImputationDataset(self.data_cfg, scaler_x=self.scaler_x, flag=flag)

    def _collect(self, flag: str) -> Tuple[np.ndarray, np.ndarray]:
        ds = self._build_dataset(flag)
        xs, ys = [], []
        for i in range(len(ds)):
            x, y, _, _, _ = ds[i]  # y:[T,1]
            xs.append(x)
            ys.append(y)
        x_np = np.stack(xs, axis=0)
        y_np = np.stack(ys, axis=0)
        X = _pool_x(x_np, self.model_cfg.classic_pool)
        Y = _mode_label(y_np)
        return X, Y

    def fit(self) -> Dict[str, str]:
        X_train, y_train = self._collect("train")
        X_val, y_val = self._collect("vali")

        self.model.fit(X_train, y_train)
        pred_val = self.model.predict(X_val)

        val_acc = float(accuracy_score(y_val, pred_val))
        val_f1 = float(f1_score(y_val, pred_val, average="macro"))

        metrics = {
            "epoch": 1,
            "train_loss": 0.0,
            "val_loss": 0.0,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "model_name": self.model.__class__.__name__,
        }

        save_history_csv([metrics], self.history_dir / "history.csv")
        save_metrics_json(metrics, self.metrics_dir / "best_metrics.json")

        import joblib

        ckpt_path = self.ckpt_dir / f"{self.train_cfg.run_name}_{self.model_type}.joblib"
        joblib.dump(self.model, ckpt_path)
        return {"best_checkpoint": str(ckpt_path), "history": str(self.history_dir / "history.csv")}

    def load_checkpoint(self, path: str) -> None:
        import joblib

        self.model = joblib.load(path)

    def evaluate_split(self, split: str = "test") -> Dict[str, float]:
        flag = "test" if split == "test" else ("train" if split == "train" else "vali")
        X, y = self._collect(flag)
        pred = self.model.predict(X)
        return {
            f"{split}_loss": 0.0,
            f"{split}_acc": float(accuracy_score(y, pred)),
            f"{split}_f1": float(f1_score(y, pred, average="macro")),
        }

    def _save_config(self, path: Path) -> None:
        data = {"data": self.data_cfg.__dict__, "model": self.model_cfg.__dict__, "train": self.train_cfg.__dict__}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
