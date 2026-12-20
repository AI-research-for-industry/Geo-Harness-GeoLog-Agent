import torch
import torch.nn as nn


class GRUModel(nn.Module):
    """GRU。输出按任务区分：分类 num_classes，回归 target_dim。"""

    def __init__(
        self,
        input_dim: int,
        target_dim: int,
        *,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        task: str = "regression",
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        self.task = task

        self.gru = nn.GRU(
            input_dim,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        head_out = num_classes if task == "classification" else target_dim
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, head_out),
        )

    def forward(self, x: torch.Tensor, depth: torch.Tensor = None, mask: torch.Tensor = None) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out)


class BiGRUModel(nn.Module):
    """双向 GRU。输出按任务区分：分类 num_classes，回归 target_dim。"""

    def __init__(
        self,
        input_dim: int,
        target_dim: int,
        *,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        task: str = "regression",
        num_classes: int = 5,
    ) -> None:
        super().__init__()
        self.task = task

        self.gru = nn.GRU(
            input_dim,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        out_dim = hidden_size * 2
        head_out = num_classes if task == "classification" else target_dim
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, head_out),
        )

    def forward(self, x: torch.Tensor, depth: torch.Tensor = None, mask: torch.Tensor = None) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out)
