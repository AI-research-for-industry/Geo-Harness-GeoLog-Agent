from datetime import datetime
from src.config import DataConfig, ModelConfig, TrainConfig, ExperimentConfig


def build_config() -> ExperimentConfig:
    run_name = f"fluid_xgb_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    data = DataConfig(
        root_path="data/储层流体识别",
        train_folder="训练集和验证集",
        vali_folder=None,
        test_folder="测试集",
        vali_split_ratio=0.2,
        depth_column="DEPTH",
        target_cols=["LABEL"],
        class_mapping={"0": 0, "1": 1, "2": 2, "3": 3, "4": 4},
        task="classification",
        seq_len=256,
        stride=128,
        n_files_to_fit=10,
        mask_targets_in_input=False,
        sample_mode="sequential",
    )
    model = ModelConfig(
        type="xgboost",
        classic_pool="mean",
        xgb_n_estimators=800,
        xgb_max_depth=6,
        xgb_lr=0.05,
        num_classes=5,
    )
    train = TrainConfig(
        epochs=1,
        batch_size=256,
        lr=0.0,
        early_stop_patience=1,
        run_name=run_name,
        save_dir="runs",
        log_every=200,
    )
    return ExperimentConfig(data=data, model=model, train=train)

