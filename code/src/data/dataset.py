import os
import zlib
from glob import glob
from typing import Callable, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from src.config import DataConfig


def list_data_files(folder: str) -> List[str]:
    """返回目录下的 csv/xlsx/xls 文件，已排序。"""
    patterns = ["*.csv", "*.xlsx", "*.xls"]
    files: List[str] = []
    for p in patterns:
        files.extend(glob(os.path.join(folder, p)))
    return sorted(files)


def read_table(path: str, usecols: Optional[Callable] = None, nrows: Optional[int] = None) -> pd.DataFrame:
    """统一读取 CSV/XLSX/XLS。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path, usecols=usecols, nrows=nrows)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path, usecols=usecols, nrows=nrows, engine=None)
    raise ValueError(f"不支持的文件类型: {path}")


def _stable_int(s: str) -> int:
    return int(zlib.adler32(s.encode("utf-8")) & 0xFFFFFFFF)


def build_row_missing_mask(
    n_rows: int,
    *,
    ratio: float,
    seed: int,
    key: str,
    mode: Literal["random", "center_block"] = "random",
) -> np.ndarray:
    if ratio <= 0:
        return np.zeros(n_rows, dtype=bool)
    if ratio >= 1:
        return np.ones(n_rows, dtype=bool)
    if mode == "center_block":
        seg_len = int(round(float(ratio) * n_rows))
        seg_len = max(1, min(seg_len, n_rows))
        start = (n_rows - seg_len) // 2
        m = np.zeros(n_rows, dtype=bool)
        m[start : start + seg_len] = True
        return m
    rng = np.random.default_rng(seed + _stable_int(key))
    return rng.random(n_rows) < float(ratio)


def auto_detect_input_cols(file_path: str, cfg: DataConfig) -> List[str]:
    """从首个文件推断输入列：排除 target 与 depth 之后的数值列。"""
    df_head = read_table(file_path, nrows=5)
    exclude = set(cfg.target_cols + [cfg.depth_column])
    if cfg.condition_col:
        exclude.add(cfg.condition_col)
    return [c for c in df_head.columns if c not in exclude]


def fit_scaler(cfg: DataConfig) -> Tuple[StandardScaler, Optional[StandardScaler], List[str]]:
    """拟合输入/输出标准化器，返回 (scaler_x, scaler_y, input_cols)。
    回归任务时 scaler_y 为 StandardScaler；分类任务时 scaler_y 为 None。
    """
    train_folder = os.path.join(cfg.root_path, cfg.train_folder)
    files = list_data_files(train_folder)
    if not files:
        raise FileNotFoundError(f"未在 {train_folder} 找到训练文件，请检查 root_path 与 train_folder 配置")

    step = max(1, len(files) // max(1, cfg.n_files_to_fit))
    sampled = files[::step]

    input_cols = cfg.input_cols or auto_detect_input_cols(sampled[0], cfg)
    all_inputs: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    for f in sampled:
        df = read_table(f, usecols=lambda c: (c in input_cols) or (c in cfg.target_cols))
        missing = [c for c in input_cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"{f} 缺少列: {missing}")
        all_inputs.append(df[input_cols].values)
        if cfg.task == "regression" and all(c in df.columns for c in cfg.target_cols):
            all_targets.append(df[cfg.target_cols].values)

    scaler_x = StandardScaler()
    scaler_x.fit(np.concatenate(all_inputs, axis=0))

    scaler_y: Optional[StandardScaler] = None
    if cfg.task == "regression" and all_targets:
        scaler_y = StandardScaler()
        scaler_y.fit(np.concatenate(all_targets, axis=0))

    return scaler_x, scaler_y, input_cols


class ImputationDataset(Dataset):
    """
    兼容分类/回归的滑窗数据集。
    返回: (x, y, depth, mask, meta)
    x: 标准化后的输入，shape [T, D]
    y: 目标值/类别，shape [T, target_dim] or [T, 1]
    depth: 深度列 [T, 1]
    mask: 1 表示需要计算 loss 的位置
    meta: 包含 filename 与原始第一列取值
    """

    def __init__(
        self,
        cfg: DataConfig,
        scaler_x: StandardScaler,
        flag: str = "train",
        scaler_y: Optional[StandardScaler] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.scaler_x = scaler_x
        self.scaler_y = scaler_y
        self.folder_map = {"train": "train_data", "vali": "vali_data", "test": "test_data"}
        if flag not in self.folder_map:
            raise ValueError(f"flag 必须是 train/vali/test 之一, got {flag}")
        self.flag = flag
        self.input_cols = cfg.input_cols or []
        self.seq_x_list: List[np.ndarray] = []
        self.seq_y_list: List[np.ndarray] = []
        self.seq_depth_list: List[np.ndarray] = []
        self.seq_mask_list: List[np.ndarray] = []
        self.meta_info: List[dict] = []
        self._load_all()

    def _iter_files(self) -> List[str]:
        # 选择目录：可自定义 train/vali/test；vali_folder 为空时用 train_folder 并按比例切分
        folder_map = {
            "train": self.cfg.train_folder,
            "vali": self.cfg.vali_folder or self.cfg.train_folder,
            "test": self.cfg.test_folder,
        }
        folder = os.path.join(self.cfg.root_path, folder_map[self.flag])
        all_files = list_data_files(folder)
        if not all_files:
            raise FileNotFoundError(f"{folder} 内没有找到数据文件")

        # 当 train/vali 共用目录时，按序分割
        if folder_map["vali"] == self.cfg.train_folder:
            split_idx = max(1, int(len(all_files) * (1 - self.cfg.vali_split_ratio)))
            train_files = all_files[:split_idx]
            vali_files = all_files[split_idx:] or train_files[-1:]
            if self.flag == "train":
                all_files = train_files
            elif self.flag == "vali":
                all_files = vali_files

        if self.flag == "train" and self.cfg.train_ratio < 1.0:
            n_select = max(1, int(len(all_files) * self.cfg.train_ratio))
            if self.cfg.sample_mode == "random":
                rng = np.random.default_rng(42)
                all_files = sorted(rng.choice(all_files, size=n_select, replace=False).tolist())
            else:
                all_files = all_files[:n_select]
        return all_files

    def _load_all(self) -> None:
        for file in self._iter_files():
            df = read_table(
                file,
                usecols=lambda c: (c in self.input_cols)
                or (c in self.cfg.target_cols)
                or (c == self.cfg.depth_column)
                or (self.cfg.condition_col is not None and c == self.cfg.condition_col),
            )
            self._append_df(df, file)

    def _append_df(self, df: pd.DataFrame, filename: str) -> None:
        x_raw = df[self.input_cols].values
        y_raw = df[self.cfg.target_cols].values
        depth = df[[self.cfg.depth_column]].values
        first_col_vals = df.iloc[:, 0].values

        condition_vals = None
        if self.cfg.condition_col:
            if self.cfg.condition_col not in df.columns:
                raise RuntimeError(f"{filename} 缺少 condition_col={self.cfg.condition_col}")
            raw = df[self.cfg.condition_col].values
            mapper = None
            if self.cfg.condition_mapping:
                mapper = {str(k): int(v) for k, v in self.cfg.condition_mapping.items()}
            elif self.cfg.class_mapping and self.cfg.task != "classification":
                mapper = {str(k): int(v) for k, v in self.cfg.class_mapping.items()}
            if mapper is not None:
                labels = [str(v) for v in raw.reshape(-1)]
                missing = {v for v in labels if v not in mapper}
                if missing:
                    raise KeyError(
                        f"condition_col={self.cfg.condition_col} 的值 {missing} 不在映射中，已知键: {list(mapper.keys())}"
                    )
                condition_vals = np.array([mapper[v] for v in labels], dtype=np.int64)
            else:
                if np.issubdtype(raw.dtype, np.number):
                    condition_vals = raw.astype(np.int64).reshape(-1)
                else:
                    raise ValueError(
                        f"condition_col={self.cfg.condition_col} 是非数值类型，需提供 condition_mapping"
                    )

        # 标准化输入
        x_scaled = self.scaler_x.transform(x_raw)

        # 任务处理
        if self.cfg.task == "classification":
            if not self.cfg.class_mapping:
                raise ValueError("classification 任务需要提供 class_mapping")
            # 支持标签为数字或字符串，统一转成字符串再查映射，避免 KeyError
            mapper = {str(k): int(v) for k, v in self.cfg.class_mapping.items()}
            labels = [str(v) for v in y_raw.ravel()]
            missing = {v for v in labels if v not in mapper}
            if missing:
                raise KeyError(f"标签值 {missing} 不在 class_mapping 中，已知键: {list(mapper.keys())}")
            y = np.array([mapper[v] for v in labels], dtype=np.int64).reshape(-1, 1)
            mask = np.ones_like(y, dtype=int)
        else:
            y = y_raw.astype(np.float32)
            if self.scaler_y is not None:
                y = self.scaler_y.transform(y).astype(np.float32)
            if self.flag == "train":
                ratio = float(self.cfg.target_mask_ratio_train)
            elif self.flag == "vali":
                ratio = float(
                    self.cfg.target_mask_ratio_vali
                    if self.cfg.target_mask_ratio_vali is not None
                    else self.cfg.target_mask_ratio_train
                )
            else:
                ratio = float(
                    self.cfg.target_mask_ratio_test
                    if self.cfg.target_mask_ratio_test is not None
                    else self.cfg.target_mask_ratio_train
                )

            miss_1d = build_row_missing_mask(
                n_rows=len(df),
                ratio=ratio,
                seed=int(self.cfg.target_mask_seed),
                key=f"{os.path.basename(filename)}::{self.flag}",
                mode=self.cfg.target_mask_mode,
            )
            mask = np.repeat(miss_1d[:, None], y.shape[1], axis=1).astype(int)
            if self.cfg.mask_targets_in_input:
                for col in self.cfg.target_cols:
                    if col in self.input_cols:
                        idx = self.input_cols.index(col)
                        x_scaled[miss_1d.astype(bool), idx] = 0.0

        # 滑窗
        step = self.cfg.stride
        win = self.cfg.seq_len
        for start in range(0, len(df) - win + 1, step):
            end = start + win
            self.seq_x_list.append(x_scaled[start:end])
            self.seq_y_list.append(y[start:end])
            self.seq_depth_list.append(depth[start:end])
            self.seq_mask_list.append(mask[start:end])
            meta = {"filename": os.path.basename(filename), "info": first_col_vals[start:end]}
            if condition_vals is not None:
                meta["condition"] = condition_vals[start:end]
            self.meta_info.append(meta)

        # 末尾 padding
        remain = len(df) % win
        if remain and len(df) >= 1:
            pad_len = win - remain
            pad_x = np.zeros((pad_len, x_scaled.shape[1]), dtype=np.float32)
            pad_y = np.zeros((pad_len, y.shape[1]), dtype=np.float32)
            pad_d = np.zeros((pad_len, depth.shape[1]), dtype=np.float32)
            pad_m = np.zeros((pad_len, mask.shape[1]), dtype=np.int64)
            self.seq_x_list.append(np.vstack([x_scaled[-remain:], pad_x]))
            self.seq_y_list.append(np.vstack([y[-remain:], pad_y]))
            self.seq_depth_list.append(np.vstack([depth[-remain:], pad_d]))
            self.seq_mask_list.append(np.vstack([mask[-remain:], pad_m]))
            meta = {
                "filename": os.path.basename(filename),
                "info": np.concatenate([first_col_vals[-remain:], np.zeros(pad_len)]),
            }
            if condition_vals is not None:
                meta["condition"] = np.concatenate([condition_vals[-remain:], np.zeros(pad_len, dtype=np.int64)])
            self.meta_info.append(meta)

    def __len__(self) -> int:
        return len(self.seq_x_list)

    def __getitem__(self, idx: int):
        return (
            self.seq_x_list[idx].astype(np.float32),
            self.seq_y_list[idx].astype(np.float32),
            self.seq_depth_list[idx].astype(np.float32),
            self.seq_mask_list[idx].astype(np.float32),
            self.meta_info[idx],
        )
