from datetime import datetime
from src.config import DataConfig, ModelConfig, TrainConfig, ExperimentConfig


def build_config() -> ExperimentConfig:
    run_name = f"recon_rf_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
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
        n_files_to_fit=10,
        mask_targets_in_input=True,
        sample_mode="sequential",
    )
    model = ModelConfig(
        type="random_forest",
        classic_pool="mean",
        rf_n_estimators=300,
        rf_max_depth=None,
    )
    train = TrainConfig(
        # 传统 ML 不使用 epochs，这里仅用于输出目录/一致性
        epochs=1,
        batch_size=256,
        lr=0.0,
        early_stop_patience=1,
        run_name=run_name,
        save_dir="runs",
        log_every=200,
    )
    return ExperimentConfig(data=data, model=model, train=train)

