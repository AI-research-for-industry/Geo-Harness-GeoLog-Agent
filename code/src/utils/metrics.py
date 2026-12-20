import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def save_history_csv(history: List[Dict], path: Path) -> None:
    df = pd.DataFrame(history)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _to_serializable(obj: Any):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    return obj


def save_metrics_json(metrics: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: _to_serializable(v) for k, v in metrics.items()}, f, ensure_ascii=False, indent=2)


def append_metrics_csv(metrics: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([metrics])
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
