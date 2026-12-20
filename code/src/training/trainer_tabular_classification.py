"""
传统 ML（行级分类）训练器：储层流体识别
- 不做滑窗、不做时序建模
- 每一行(深度点)作为一个样本：X = 同行输入曲线，Y = 同行 LABEL（单列）

这更符合"多变量分类"范式：用同一深度点的多条曲线识别流体类别。
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.config import DataConfig, ModelConfig, TrainConfig
from src.data.dataset import auto_detect_input_cols, list_data_files, read_table
from src.models.classic_rf import build_rf_classifier
from src.models.classic_svr import build_svm_classifier
from src.models.classic_xgb import build_xgb_classifier
from src.utils.metrics import save_history_csv, save_metrics_json


class TabularClassificationTrainer:
    """
    支持：
    - model.type = random_forest | xgboost | svm
    """

    def __init__(self, data_cfg: DataConfig, model_cfg: ModelConfig, train_cfg: TrainConfig) -> None:
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.model_type = (model_cfg.type or "").lower()
        if self.model_type not in {"random_forest", "xgboost", "svm"}:
            raise ValueError(f"TabularClassificationTrainer 不支持 type={self.model_type}")

        run_root = Path(train_cfg.save_dir) / "fluid" / train_cfg.run_name
        self.run_root = run_root
        self.ckpt_dir = run_root / "checkpoints"
        self.history_dir = run_root / "history"
        self.metrics_dir = run_root / "metrics"
        for d in (self.ckpt_dir, self.history_dir, self.metrics_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._save_config(run_root / "config.json")

        self.input_cols = self.data_cfg.input_cols  # 可为空，后面自动推断
        self.model = self._build_model()
        self.scaler = StandardScaler()
        self.fill_values: Dict[str, float] = {}
        self.label_mapping: Dict[str, int] = {}

    def _build_model(self):
        if self.model_type == "random_forest":
            return build_rf_classifier(self.model_cfg.rf_n_estimators, self.model_cfg.rf_max_depth)
        if self.model_type == "svm":
            return build_svm_classifier(self.model_cfg.svr_c, self.model_cfg.svr_gamma)
        return build_xgb_classifier(self.model_cfg.xgb_n_estimators, self.model_cfg.xgb_max_depth, self.model_cfg.xgb_lr)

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

        # 如果 train/vali 共用目录，按序切分（按文件切）
        if split in {"train", "vali"} and folder_map["vali"] == self.data_cfg.train_folder:
            split_idx = max(1, int(len(files) * (1 - self.data_cfg.vali_split_ratio)))
            train_files = files[:split_idx]
            vali_files = files[split_idx:] or train_files[-1:]
            return train_files if split == "train" else vali_files

        return files

    def _load_xy(self, split: str) -> Tuple[pd.DataFrame, pd.Series]:
        files = self._list_split_files(split)

        # 自动推断 input_cols（用 train 的首文件）
        if not self.input_cols:
            self.input_cols = auto_detect_input_cols(files[0], self.data_cfg)
            self.data_cfg.input_cols = self.input_cols

        label_col = self.data_cfg.target_cols[0]
        use_cols = set(self.input_cols + [label_col])
        dfs = []
        for f in files:
            df = read_table(f, usecols=lambda c: c in use_cols)
            dfs.append(df)
        df_all = pd.concat(dfs, ignore_index=True)

        X = df_all[self.input_cols].copy()
        y = df_all[label_col].copy()
        return X, y

    def _fit_preprocess(self, X_train: pd.DataFrame) -> np.ndarray:
        self.fill_values = {c: float(X_train[c].mean()) for c in X_train.columns}
        X_filled = X_train.fillna(self.fill_values)
        return self.scaler.fit_transform(X_filled.values)

    def _transform_X(self, X: pd.DataFrame) -> np.ndarray:
        X_filled = X.fillna(self.fill_values)
        return self.scaler.transform(X_filled.values)

    def _fit_label_mapping(self, y_train: pd.Series) -> None:
        # 优先使用配置里的 class_mapping（支持 key 为数字/字符串）
        if self.data_cfg.class_mapping:
            self.label_mapping = {str(k): int(v) for k, v in self.data_cfg.class_mapping.items()}
            return

        # 否则自动编码（按出现的唯一值）
        uniq = sorted({str(v) for v in y_train.dropna().tolist()})
        self.label_mapping = {u: i for i, u in enumerate(uniq)}

    def _map_y(self, y: pd.Series) -> np.ndarray:
        y_str = y.astype(str)
        missing = set(y_str.unique()) - set(self.label_mapping.keys())
        if missing:
            raise KeyError(f"标签值 {missing} 不在 class_mapping 中，已知键: {list(self.label_mapping.keys())}")
        return y_str.map(self.label_mapping).astype(int).values

    def fit(self) -> Dict[str, str]:
        X_train, y_train = self._load_xy("train")
        X_val, y_val = self._load_xy("vali")

        # 训练/验证只用标签非缺失的行
        train_mask = ~y_train.isna()
        val_mask = ~y_val.isna()
        X_train = X_train.loc[train_mask]
        y_train = y_train.loc[train_mask]
        X_val = X_val.loc[val_mask]
        y_val = y_val.loc[val_mask]

        self._fit_label_mapping(y_train)
        y_train_np = self._map_y(y_train)
        y_val_np = self._map_y(y_val)

        X_train_np = self._fit_preprocess(X_train)
        X_val_np = self._transform_X(X_val)

        self.model.fit(X_train_np, y_train_np)
        pred_val = self.model.predict(X_val_np)

        val_acc = float(accuracy_score(y_val_np, pred_val))
        val_f1 = float(f1_score(y_val_np, pred_val, average="macro"))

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

        ckpt_path = self.ckpt_dir / f"{self.train_cfg.run_name}_{self.model_type}_tabular.joblib"
        joblib.dump(
            {
                "model": self.model,
                "scaler": self.scaler,
                "fill": self.fill_values,
                "input_cols": self.input_cols,
                "label_mapping": self.label_mapping,
            },
            ckpt_path,
        )
        return {"best_checkpoint": str(ckpt_path), "history": str(self.history_dir / "history.csv")}

    def load_checkpoint(self, path: str) -> None:
        import joblib

        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.fill_values = bundle["fill"]
        self.input_cols = bundle["input_cols"]
        self.label_mapping = bundle.get("label_mapping", {})

    def evaluate_split(self, split: str = "test") -> Dict[str, float]:
        X, y = self._load_xy("test" if split == "test" else ("train" if split == "train" else "vali"))
        mask = ~y.isna()
        X = X.loc[mask]
        y = y.loc[mask]
        y_np = self._map_y(y)
        X_np = self._transform_X(X)
        pred = self.model.predict(X_np)
        return {
            f"{split}_loss": 0.0,
            f"{split}_acc": float(accuracy_score(y_np, pred)),
            f"{split}_f1": float(f1_score(y_np, pred, average="macro")),
        }

    def _save_config(self, path: Path) -> None:
        data = {"data": self.data_cfg.__dict__, "model": self.model_cfg.__dict__, "train": self.train_cfg.__dict__}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
