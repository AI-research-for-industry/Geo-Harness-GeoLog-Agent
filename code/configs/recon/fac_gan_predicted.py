from datetime import datetime

from src.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig


def build_config() -> ExperimentConfig:
    run_name = f"recon_facgan_pred_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    data = DataConfig(
        root_path="runs/fluid/predicted_data",
        train_folder="训练集和验证集",
        vali_folder=None,
        test_folder="测试集",
        vali_split_ratio=0.2,
        depth_column="DEPTH",
        target_cols=["DEN", "AC"],
        condition_col="PRED_LABEL",
        condition_mapping={"0": 0, "1": 1, "2": 2, "3": 3, "4": 4},
        condition_num_classes=5,
        task="regression",
        seq_len=256,
        stride=128,
        n_files_to_fit=10,
        mask_targets_in_input=True,
        target_mask_ratio_train=0.3,
        target_mask_mode="center_block",
        sample_mode="sequential",
    )
    model = ModelConfig(
        type="fac_gan",
        d_model=128,
        n_heads=4,
        n_layers=3,
        dropout=0.05,
        missing_token=0.0,
        facgan_cond_embed_dim=32,
        facgan_cond_inject="film",
        facgan_disc_channels=128,
        facgan_disc_layers=4,
        facgan_lambda_rec=1.0,
        facgan_lambda_cons=1.0,
        facgan_lambda_adv=0.1,
        facgan_lambda_grad=0.0,
    )
    train = TrainConfig(
        epochs=50,
        batch_size=16,
        lr=5e-4,
        lr_d=5e-4,
        early_stop_patience=10,
        run_name=run_name,
        save_dir="runs",
        log_every=200,
    )
    return ExperimentConfig(data=data, model=model, train=train)

