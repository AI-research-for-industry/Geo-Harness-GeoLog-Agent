from datetime import datetime
from src.config import DataConfig, ModelConfig, TrainConfig, ExperimentConfig


def build_config() -> ExperimentConfig:
    run_name = f"recon_bilstm_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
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
        type="bilstm",
        rnn_hidden=160,
        rnn_layers=2,
        rnn_dropout=0.1,
        rnn_bidirectional=True,
    )
    train = TrainConfig(
        epochs=60,
        batch_size=32,
        lr=8e-4,
        early_stop_patience=8,
        run_name=run_name,
        save_dir="runs",
        log_every=200,
    )
    return ExperimentConfig(data=data, model=model, train=train)

