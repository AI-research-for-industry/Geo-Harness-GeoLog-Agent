import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional


def plot_history_loss(path_csv: Path, out_path: Path, extra_y: List[str] = None):
    extra_y = extra_y or []
    df = pd.read_csv(path_csv)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(df["epoch"], df["train_loss"], label="train_loss", color="tab:blue")
    ax1.plot(df["epoch"], df["val_loss"], label="val_loss", color="tab:orange")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    for name, color in zip(extra_y, ["tab:green", "tab:red", "tab:purple"]):
        if name in df.columns:
            ax1.plot(df["epoch"], df[name], label=name, color=color, linestyle="--")
    ax1.legend()
    # 只有 1 个 epoch 时，matplotlib 会把 x 轴缩放到 0.96~1.04 这种区间，看起来像 "epoch 错了"
    # 这里强制把 x 轴刻度设为整数 epoch，便于初学者阅读
    try:
        epochs = df["epoch"].astype(int).tolist()
        ax1.set_xticks(epochs)
        ax1.set_xlim(min(epochs) - 1, max(epochs) + 1)
    except Exception:
        pass
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_metric_curve(path_csv: Path, metric: str, out_path: Path):
    df = pd.read_csv(path_csv)
    if metric not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["epoch"], df[metric], label=metric, color="tab:red")
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric)
    ax.legend()
    try:
        epochs = df["epoch"].astype(int).tolist()
        ax.set_xticks(epochs)
        ax.set_xlim(min(epochs) - 1, max(epochs) + 1)
    except Exception:
        pass
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_vertical_true_pred_curves(
    pred_csv: Path,
    out_dir: Path,
    *,
    depth_col: str = "DEPTH",
    missing_col: str = "target_missing",
    fig_width: float = 3.0,
    fig_height: float = 24.0,
    dpi: int = 220,
) -> List[Path]:
    df = pd.read_csv(pred_csv)
    if depth_col not in df.columns:
        raise ValueError(f"未找到深度列: {depth_col} in {pred_csv}")

    depth = df[depth_col].to_numpy(dtype=float)
    true_cols = [c for c in df.columns if c.startswith("true_")]
    pred_cols = {c[len("pred_") :]: c for c in df.columns if c.startswith("pred_")}
    targets = [c[len("true_") :] for c in true_cols if c[len("true_") :] in pred_cols]
    if not targets:
        raise ValueError(f"未找到 true_*/pred_* 配对列: {pred_csv}")

    missing: Optional[np.ndarray] = None
    if missing_col in df.columns:
        missing = df[missing_col].to_numpy(dtype=float) > 0.5

    def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true = y_true.astype(float)
        y_pred = y_pred.astype(float)
        m = np.isfinite(y_true) & np.isfinite(y_pred)
        if not m.any():
            return float("nan")
        yt = y_true[m]
        yp = y_pred[m]
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
        if ss_tot <= 1e-12:
            return 0.0
        return 1.0 - ss_res / ss_tot

    out_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    for t in targets:
        y_true = df[f"true_{t}"].to_numpy(dtype=float)
        y_pred = df[pred_cols[t]].to_numpy(dtype=float)
        r2_all = _r2(y_true, y_pred)
        r2_miss = _r2(y_true[missing], y_pred[missing]) if missing is not None else float("nan")

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        ax.plot(y_true, depth, label=f"true_{t}", color="black", linewidth=1.2)
        ax.plot(y_pred, depth, label=f"pred_{t}", color="tab:red", linewidth=1.0, alpha=0.9)
        ax.set_xlabel(t)
        ax.set_ylabel(depth_col)
        if np.all(np.diff(depth) >= 0):
            ax.invert_yaxis()
        if missing is not None and np.isfinite(r2_miss):
            title = f"{pred_csv.stem} | {t} | R2(miss)={r2_miss:.4f}"
        else:
            title = f"{pred_csv.stem} | {t} | R2={r2_all:.4f}"
        ax.set_title(title)
        ax.legend(loc="best")
        fig.tight_layout()

        out_path = out_dir / f"{pred_csv.stem}__{t}__vertical.png"
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        created.append(out_path)

    return created
