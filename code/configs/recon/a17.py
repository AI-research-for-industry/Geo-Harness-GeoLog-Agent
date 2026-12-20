"""
A17 井示例：如需特定目标列/超参，可在此修改。
"""
from datetime import datetime
from src.config import DataConfig, ModelConfig, TrainConfig, ExperimentConfig


def build_config() -> ExperimentConfig:
    run_name = f"recon_a17_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    data = DataConfig(
        root_path="data/测井曲线重构/5口井新数据",
        train_folder="训练集和验证集",
        vali_folder=None,
        test_folder="测试集",
        vali_split_ratio=0.2,
        depth_column="DEPTH",
        target_cols=["K", "KTH", "TH", "PE"],
        task="regression",
        seq_len=256,
        stride=128,
        n_files_to_fit=5,
        mask_targets_in_input=True,
        sample_mode="sequential",
    )
    model = ModelConfig(
        d_model=128,
        n_heads=4,
        n_layers=3,
        dropout=0.05,
    )
    train = TrainConfig(
        epochs=60,
        batch_size=12,
        lr=3e-4,
        early_stop_patience=12,
        run_name=run_name,
        save_dir="runs",
        log_every=200,
    )
    return ExperimentConfig(data=data, model=model, train=train)
