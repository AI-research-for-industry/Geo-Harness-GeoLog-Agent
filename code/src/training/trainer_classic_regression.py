"""
传统 ML 回归训练器（测井曲线重构）：
- RandomForest / XGBoost / SVR
- 简化思路：把一个窗口 [T,D] 池化成一个向量 [D]，对应一个目标向量 [target_dim]，再训练回归器。
"""
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.dataset import ImputationDataset, fit_scaler
from src.models.classic_rf import build_rf_regressor
from src.models.classic_xgb import build_xgb_regressor
from src.models.classic_svr import build_svr_multioutput
from src.utils.metrics import save_history_csv, save_metrics_json


def _pool_x(x: np.ndarray, mode: str) -> np.ndarray:
    # x: [B,T,D]
    if mode == "last":
        return x[:, -1, :]
    return x.mean(axis=1)


def _pool_y(y: np.ndarray, mode: str) -> np.ndarray:
    # y: [B,T,target_dim]
    if mode == "last":
        return y[:, -1, :]
    return y.mean(axis=1)


class ClassicRegressionTrainer:
    def __init__(self, data_cfg: DataConfig, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg

        self.model_type = (model_cfg.type or "").lower()
        if self.model_type not in {"random_forest", "xgboost", "svr"}:
            raise ValueError(f"ClassicRegressionTrainer 不支持 type={self.model_type}")

        self.scaler_x, _scaler_y, input_cols = fit_scaler(data_cfg)
        if not data_cfg.input_cols:
            data_cfg.input_cols = input_cols

        self.task_name = "recon"
        run_root = Path(train_cfg.save_dir) / self.task_name / train_cfg.run_name
        self.run_root = run_root
        self.ckpt_dir = run_root / "checkpoints"
        self.history_dir = run_root / "history"
        self.metrics_dir = run_root / "metrics"
        for d in (self.ckpt_dir, self.history_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._save_config(run_root / "config.json")

        self.model = self._build_model()
        self.y_scaler = StandardScaler()

    def _build_model(self):
        if self.model_type == "random_forest":
            return build_rf_regressor(self.model_cfg.rf_n_estimators, self.model_cfg.rf_max_depth)
        if self.model_type == "svr":
            return build_svr_multioutput(self.model_cfg.svr_c, self.model_cfg.svr_gamma)
        # xgboost
        return build_xgb_regressor(self.model_cfg.xgb_n_estimators, self.model_cfg.xgb_max_depth, self.model_cfg.xgb_lr)

    def _build_dataset(self, flag: str) -> ImputationDataset:
        return ImputationDataset(self.data_cfg, scaler_x=self.scaler_x, flag=flag)

    def _collect(self, flag: str) -> Tuple[np.ndarray, np.ndarray]:
        ds = self._build_dataset(flag)
        xs, ys = [], []
        for i in range(len(ds)):
            x, y, _, _, _ = ds[i]  # x:[T,D], y:[T,target_dim]
            xs.append(x)
            ys.append(y)
        x_np = np.stack(xs, axis=0)
        y_np = np.stack(ys, axis=0)
        X = _pool_x(x_np, self.model_cfg.classic_pool)
        Y = _pool_y(y_np, self.model_cfg.classic_pool)
        return X, Y

    def fit(self) -> Dict[str, str]:
        X_train, y_train = self._collect("train")
        X_val, y_val = self._collect("vali")

        # 对 Y 做标准化（对 SVR 特别重要），评估时再反标准化
        y_train_s = self.y_scaler.fit_transform(y_train)
        y_val_s = self.y_scaler.transform(y_val)

        self.model.fit(X_train, y_train_s)
        pred_val_s = self.model.predict(X_val)
        pred_val = self.y_scaler.inverse_transform(pred_val_s)

        val_mae = float(mean_absolute_error(y_val, pred_val))
        val_rmse = float(root_mean_squared_error(y_val, pred_val))
        val_r2 = float(r2_score(y_val, pred_val))

        metrics = {
            "epoch": 1,
            "train_loss": 0.0,
            "val_loss": val_rmse,
            "val_mae": val_mae,
            "val_rmse": val_rmse,
            "val_r2": val_r2,
            "model_name": self.model.__class__.__name__,
        }

        save_history_csv([metrics], self.history_dir / "history.csv")
        save_metrics_json(metrics, self.metrics_dir / "best_metrics.json")

        # 保存模型
        import joblib

        ckpt_path = self.ckpt_dir / f"{self.train_cfg.run_name}_{self.model_type}.joblib"
        joblib.dump({"model": self.model, "y_scaler": self.y_scaler}, ckpt_path)
        return {"best_checkpoint": str(ckpt_path), "history": str(self.history_dir / "history.csv")}

    def load_checkpoint(self, path: str) -> None:
        import joblib

        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.y_scaler = bundle.get("y_scaler", StandardScaler())

    def evaluate_split(self, split: str = "test") -> Dict[str, float]:
        flag = "test" if split == "test" else ("train" if split == "train" else "vali")
        X, y = self._collect(flag)
        pred_s = self.model.predict(X)
        pred = self.y_scaler.inverse_transform(pred_s)
        rmse = float(root_mean_squared_error(y, pred))
        return {
            f"{split}_loss": rmse,
            f"{split}_mae": float(mean_absolute_error(y, pred)),
            f"{split}_rmse": rmse,
            f"{split}_r2": float(r2_score(y, pred)),
        }

    def _save_config(self, path: Path) -> None:
        data = {"data": self.data_cfg.__dict__, "model": self.model_cfg.__dict__, "train": self.train_cfg.__dict__}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
