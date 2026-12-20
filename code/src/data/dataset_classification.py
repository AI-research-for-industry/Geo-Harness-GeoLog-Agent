"""
分类任务专用数据集包装。
- 依赖通用的 ImputationDataset，但显式固定 task="classification"，便于初学者区分。
"""

from src.data.dataset import ImputationDataset, fit_scaler
from src.config import DataConfig


class ClassificationDataset(ImputationDataset):
    def __init__(self, cfg: DataConfig, scaler_x, flag: str = "train") -> None:
        cfg.task = "classification"
        super().__init__(cfg, scaler_x=scaler_x, flag=flag)

