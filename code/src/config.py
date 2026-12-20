from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional


@dataclass
class DataConfig:
    """数据相关配置：root_path 下可自定义 train/vali/test 子目录名，支持同一目录切分。"""
    root_path: str
    target_cols: List[str]
    depth_column: str = "DEPTH"
    input_cols: Optional[List[str]] = None
    class_mapping: Optional[Dict[str, int]] = None
    condition_col: Optional[str] = None
    condition_mapping: Optional[Dict[str, int]] = None
    condition_num_classes: Optional[int] = None
    task: Literal["regression", "classification"] = "regression"
    train_ratio: float = 1.0                      # 训练文件抽样比例
    seq_len: int = 512                            # 滑窗长度
    stride: int = 128                             # 滑窗步长
    sample_mode: Literal["random", "sequential"] = "random"
    n_files_to_fit: int = 10
    mask_targets_in_input: bool = True
    target_mask_ratio_train: float = 0.0
    target_mask_ratio_vali: Optional[float] = None
    target_mask_ratio_test: Optional[float] = None
    target_mask_seed: int = 42
    target_mask_mode: Literal["random", "center_block"] = "random"
    test_trim_ratio: float = 0.0
    # 新增：自定义目录与切分
    train_folder: str = "train_data"
    vali_folder: Optional[str] = None             # None 则与 train_folder 同目录内切分
    test_folder: str = "test_data"
    vali_split_ratio: float = 0.1                 # 当共享目录时，后部比例作为验证集


@dataclass
class ModelConfig:
    """模型结构超参。"""
    type: str = "transformer"  # transformer/informer/reformer/autoformer/rnn/birnn/lstm/gru/bigru/bilstm/random_forest/xgboost/svr
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.0
    max_depth: int = 10000
    num_classes: Optional[int] = None  # 分类任务必填
    use_image_reducer: bool = False
    reducer_out_dim: int = 24
    reducer_hidden: int = 64
    reducer_blocks: int = 4
    missing_token: float = 0.0  # 用于 regression 输入缺失值占位

    # FAC-GAN（回归/插补）
    facgan_cond_embed_dim: int = 32
    facgan_cond_inject: Literal["concat", "film"] = "film"
    facgan_disc_channels: int = 128
    facgan_disc_layers: int = 4
    facgan_lambda_rec: float = 1.0
    facgan_lambda_cons: float = 1.0
    facgan_lambda_adv: float = 0.1
    facgan_lambda_grad: float = 0.0
    # RNN 系列
    rnn_hidden: int = 128
    rnn_layers: int = 2
    rnn_dropout: float = 0.1
    rnn_bidirectional: bool = False

    # Informer
    informer_factor: int = 5
    informer_distil: bool = False

    # Reformer
    reformer_bucket_size: int = 32
    reformer_n_hashes: int = 4
    reformer_attn_dropout: float = 0.0
    reformer_lookback: int = 1
    reformer_ff_mult: float = 4.0

    # Autoformer
    autoformer_moving_avg: int = 25
    autoformer_ff_mult: float = 4.0

    # 传统 ML（简化管线：对窗口做池化得到 [B,D]，再训练）
    classic_pool: Literal["mean", "last"] = "mean"
    # RandomForest
    rf_n_estimators: int = 300
    rf_max_depth: Optional[int] = None
    # XGBoost
    xgb_n_estimators: int = 500
    xgb_max_depth: int = 6
    xgb_lr: float = 0.05
    # SVR / SVM
    svr_c: float = 10.0
    svr_gamma: str = "scale"


@dataclass
class TrainConfig:
    """训练/评估配置。"""
    epochs: int = 50
    batch_size: int = 16
    lr: float = 5e-5
    lr_d: Optional[float] = None
    weight_decay: float = 0.0
    early_stop_patience: int = 20
    early_stop_min_delta: float = 0.0
    num_workers: int = 0
    grad_clip: Optional[float] = 1.0
    use_accelerate: bool = True
    mixed_precision: Literal["no", "fp16", "bf16"] = "no"
    save_dir: str = "artifacts"
    run_name: str = "default"
    log_every: int = 200


@dataclass
class ExperimentConfig:
    """统一的实验配置包装。"""
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
