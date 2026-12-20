"""
传统 ML（行级、多变量回归）训练器：
- 不做滑窗、不做时序建模
- 每一行(深度点)作为一个样本：X = 同行输入曲线，Y = 同行目标曲线（可多输出）

这更符合"多变量回归/插值"范式：用其他曲线预测缺失曲线的数值。
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.dataset import list_data_files, read_table, auto_detect_input_cols
from src.models.classic_rf import build_rf_regressor
from src.models.classic_xgb import build_xgb_regressor
from src.models.classic_svr import build_svr_multioutput
from src.utils.metrics import save_history_csv, save_metrics_json


def _stable_int(s: str) -> int:
    import zlib

    return int(zlib.adler32(s.encode("utf-8")) & 0xFFFFFFFF)


def _build_row_missing_mask(n_rows: int, *, ratio: float, seed: int, key: str) -> np.ndarray:
    if ratio <= 0:
        return np.zeros(n_rows, dtype=bool)
    if ratio >= 1:
        return np.ones(n_rows, dtype=bool)
    rng = np.random.default_rng(seed + _stable_int(key))
    return rng.random(n_rows) < float(ratio)


class TabularRegressionTrainer:
    """
    支持：
    - model.type = random_forest | xgboost | svr
    """

    def __init__(self, data_cfg: DataConfig, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.model_type = (model_cfg.type or "").lower()
        if self.model_type not in {"random_forest", "xgboost", "svr"}:
            raise ValueError(f"TabularRegressionTrainer 不支持 type={self.model_type}")

        run_root = Path(train_cfg.save_dir) / "recon" / train_cfg.run_name
        self.run_root = run_root
        self.ckpt_dir = run_root / "checkpoints"
        self.history_dir = run_root / "history"
        self.metrics_dir = run_root / "metrics"
        for d in (self.ckpt_dir, self.history_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._save_config(run_root / "config.json")

        self.input_cols = self.data_cfg.input_cols  # 可能为空，后面自动推断
        self.model = self._build_model()
        self.scaler = StandardScaler()
        self.y_scaler = StandardScaler()
        self.fill_values: Dict[str, float] = {}

    def _build_model(self):
        if self.model_type == "random_forest":
            return build_rf_regressor(self.model_cfg.rf_n_estimators, self.model_cfg.rf_max_depth)
        if self.model_type == "svr":
            return build_svr_multioutput(self.model_cfg.svr_c, self.model_cfg.svr_gamma)

        # xgboost
        return build_xgb_regressor(self.model_cfg.xgb_n_estimators, self.model_cfg.xgb_max_depth, self.model_cfg.xgb_lr)

    def _list_split_files(self, split: str) -> List[str]:
        folder_map = {
            "train": self.data_cfg.train_folder,
            "vali": self.data_cfg.vali_folder or self.data_cfg.train_folder,
            "test": self.data_cfg.test_folder,
        }
        folder = Path(self.data_cfg.root_path) / folder_map[split]
        files = list_data_files(str(folder))
        if not files:
            raise FileNotFoundError(f"{folder} 内没有找到数据文件")

        # 如果 train/vali 共用目录，按序切分
        if split in {"train", "vali"} and folder_map["vali"] == self.data_cfg.train_folder:
            split_idx = max(1, int(len(files) * (1 - self.data_cfg.vali_split_ratio)))
            train_files = files[:split_idx]
            vali_files = files[split_idx:] or train_files[-1:]
            return train_files if split == "train" else vali_files

        return files

    def _load_xy(self, split: str) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        files = self._list_split_files(split)

        # 自动推断 input_cols（用 train 的首文件）
        if not self.input_cols:
            self.input_cols = auto_detect_input_cols(files[0], self.data_cfg)
            self.data_cfg.input_cols = self.input_cols

        use_cols = set(self.input_cols + self.data_cfg.target_cols)
        dfs = []
        miss_masks = []
        for f in files:
            df = read_table(f, usecols=lambda c: c in use_cols)
            if split == "train":
                ratio = float(self.data_cfg.target_mask_ratio_train)
            elif split == "vali":
                ratio = float(
                    self.data_cfg.target_mask_ratio_vali
                    if self.data_cfg.target_mask_ratio_vali is not None
                    else self.data_cfg.target_mask_ratio_train
                )
            else:
                ratio = float(
                    self.data_cfg.target_mask_ratio_test
                    if self.data_cfg.target_mask_ratio_test is not None
                    else self.data_cfg.target_mask_ratio_train
                )
            miss = _build_row_missing_mask(
                len(df),
                ratio=ratio,
                seed=int(self.data_cfg.target_mask_seed),
                key=f"{Path(f).name}::{split}",
            )
            miss_masks.append(miss)
            dfs.append(df)
        df_all = pd.concat(dfs, ignore_index=True)
        miss_all = np.concatenate(miss_masks, axis=0) if miss_masks else np.zeros(len(df_all), dtype=bool)

        X = df_all[self.input_cols].copy()
        Y = df_all[self.data_cfg.target_cols].copy()
        return X, Y, miss_all

    def _fit_preprocess(self, X_train: pd.DataFrame) -> np.ndarray:
        # 计算并保存输入缺失的填充值（列均值）
        self.fill_values = {c: float(X_train[c].mean()) for c in X_train.columns}
        X_filled = X_train.fillna(self.fill_values)
        X_scaled = self.scaler.fit_transform(X_filled.values)
        return X_scaled

    def _transform_X(self, X: pd.DataFrame) -> np.ndarray:
        X_filled = X.fillna(self.fill_values)
        return self.scaler.transform(X_filled.values)

    def fit(self) -> Dict[str, str]:
        X_train, Y_train, miss_train = self._load_xy("train")
        X_val, Y_val, miss_val = self._load_xy("vali")

        train_mask = miss_train & (~Y_train.isna().any(axis=1).values)
        val_mask = miss_val & (~Y_val.isna().any(axis=1).values)
        X_train = X_train.loc[train_mask]
        Y_train = Y_train.loc[train_mask]
        X_val = X_val.loc[val_mask]
        Y_val = Y_val.loc[val_mask]

        X_train_np = self._fit_preprocess(X_train)
        X_val_np = self._transform_X(X_val)

        # 对 Y 做标准化（对 SVR 特别重要），评估时再反标准化
        y_train_s = self.y_scaler.fit_transform(Y_train.values)
        y_val_s = self.y_scaler.transform(Y_val.values)

        self.model.fit(X_train_np, y_train_s)
        pred_val_s = self.model.predict(X_val_np)
        pred_val = self.y_scaler.inverse_transform(pred_val_s)

        val_mae = float(mean_absolute_error(Y_val.values, pred_val))
        val_rmse = float(root_mean_squared_error(Y_val.values, pred_val))
        val_r2 = float(r2_score(Y_val.values, pred_val))

        metrics = {
            "epoch": 1,
            "val_loss": val_rmse,
            "val_mae": val_mae,
            "val_rmse": val_rmse,
            "val_r2": val_r2,
            "model_name": self.model.__class__.__name__,
        }
        save_history_csv([metrics], self.history_dir / "history.csv")
        save_metrics_json(metrics, self.metrics_dir / "best_metrics.json")

        import joblib

        ckpt_path = self.ckpt_dir / f"{self.train_cfg.run_name}_{self.model_type}_tabular.joblib"
        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "y_scaler": self.y_scaler,
                "fill": self.fill_values,
                "input_cols": self.input_cols,
            },
            ckpt_path,
        )
        return {"best_checkpoint": str(ckpt_path), "history": str(self.history_dir / "history.csv")}

    def load_checkpoint(self, path: str) -> None:
        import joblib

        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.y_scaler = bundle.get("y_scaler", StandardScaler())
        self.fill_values = bundle["fill"]
        self.input_cols = bundle["input_cols"]

    def evaluate_split(self, split: str = "test") -> Dict[str, float]:
        X, Y, miss = self._load_xy("test" if split == "test" else ("train" if split == "train" else "vali"))
        ok = ~Y.isna().any(axis=1).values

        def _score(tag: str, sel: np.ndarray) -> Dict[str, float]:
            if not sel.any():
                return {f"{split}_{tag}_loss": 0.0, f"{split}_{tag}_mae": 0.0, f"{split}_{tag}_rmse": 0.0, f"{split}_{tag}_r2": 0.0}
            X_np = self._transform_X(X.loc[sel])
            pred_s = self.model.predict(X_np)
            pred = self.y_scaler.inverse_transform(pred_s)
            y_true = Y.loc[sel].values
            rmse = float(root_mean_squared_error(y_true, pred))
            return {
                f"{split}_{tag}_loss": rmse,
                f"{split}_{tag}_mae": float(mean_absolute_error(y_true, pred)),
                f"{split}_{tag}_rmse": rmse,
                f"{split}_{tag}_r2": float(r2_score(y_true, pred)),
            }

        obs_sel = ok & (~miss)
        miss_sel = ok & miss
        return {**_score("obs", obs_sel), **_score("miss", miss_sel)}

    def _save_config(self, path: Path) -> None:
        data = {"data": self.data_cfg.__dict__, "model": self.model_cfg.__dict__, "train": self.train_cfg.__dict__}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
