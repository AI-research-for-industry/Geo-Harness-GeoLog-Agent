from datetime import datetime
from src.config import DataConfig, ModelConfig, TrainConfig, ExperimentConfig


def build_config() -> ExperimentConfig:
    """
    曲线重构（回归）基础模板：
    - root 指向测井曲线重构数据根目录
    - target_cols 可按需覆盖
    - input_cols 默认自动推断（首文件排除 target 与 DEPTH）
    """
    run_name = f"recon_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    data = DataConfig(
        root_path="data/测井曲线重构/5口井新数据",
        train_folder="训练集和验证集",
        vali_folder=None,              # 与训练集同目录，按 vali_split_ratio 切分
        test_folder="测试集",
        vali_split_ratio=0.2,
        depth_column="DEPTH",
        target_cols=["K", "KTH", "TH", "PE"],  # 可根据实际重构目标修改
        task="regression",
        seq_len=256,
        stride=128,
        n_files_to_fit=10,
        mask_targets_in_input=True,
        sample_mode="sequential",
    )
    model = ModelConfig(
        d_model=128,
        n_heads=4,
        n_layers=3,
        dropout=0.3,
    )
    train = TrainConfig(
        epochs=50,
        batch_size=16,
        lr=5e-4,
        early_stop_patience=10,
        run_name=run_name,
        save_dir="runs",
        log_every=200,
    )
    return ExperimentConfig(data=data, model=model, train=train)
