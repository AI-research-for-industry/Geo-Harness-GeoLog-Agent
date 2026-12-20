from datetime import datetime
from src.config import DataConfig, ModelConfig, TrainConfig, ExperimentConfig


def build_config() -> ExperimentConfig:
    run_name = f"recon_tab_xgb_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    data = DataConfig(
        root_path="data/测井曲线重构/5口井新数据",
        train_folder="训练集和验证集",
        vali_folder=None,
        test_folder="测试集",
        vali_split_ratio=0.2,
        depth_column="DEPTH",
        target_cols=["K", "KTH", "TH", "PE"],
        task="regression",
    )
    model = ModelConfig(
        type="xgboost",
        xgb_n_estimators=1200,
        xgb_max_depth=6,
        xgb_lr=0.05,
    )
    train = TrainConfig(
        epochs=1,
        batch_size=1,
        lr=0.0,
        early_stop_patience=1,
        run_name=run_name,
        save_dir="runs",
        log_every=200,
    )
    return ExperimentConfig(data=data, model=model, train=train)

