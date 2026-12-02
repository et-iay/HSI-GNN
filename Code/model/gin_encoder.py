"""共享的三层GIN分子编码器。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINConv, GraphNorm
from torch_geometric.utils import dropout_edge


class GINMLP(nn.Module):
    """GIN更新函数：Linear -> ReLU -> Linear。"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear1 = nn.Linear(in_channels, out_channels)
        self.linear2 = nn.Linear(out_channels, out_channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.relu(self.linear1(inputs)))


class MolecularGINEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 38,
        hidden_channels: int = 128,
        dropout: float = 0.15,
        normalization: str = "batch",
        edge_dropout: float = 0.0,
    ):
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout必须位于[0, 1)区间")
        if normalization not in {"batch", "graph"}:
            raise ValueError("normalization必须为'batch'或'graph'")
        if not 0.0 <= edge_dropout < 1.0:
            raise ValueError("edge_dropout必须位于[0, 1)区间")
        self.dropout = dropout
        self.normalization = normalization
        self.edge_dropout = edge_dropout
        self.convolutions = nn.ModuleList(
            [
                GINConv(
                    GINMLP(in_channels, hidden_channels),
                    eps=0.0,
                    train_eps=True,
                ),
                GINConv(
                    GINMLP(hidden_channels, hidden_channels),
                    eps=0.0,
                    train_eps=True,
                ),
                GINConv(
                    GINMLP(hidden_channels, hidden_channels),
                    eps=0.0,
                    train_eps=True,
                ),
            ]
        )
        normalization_class = (
            nn.BatchNorm1d if normalization == "batch" else GraphNorm
        )
        self.normalizations = nn.ModuleList(
            [normalization_class(hidden_channels) for _ in range(3)]
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.normalization == "graph" and batch_index is None:
            raise ValueError("GraphNorm需要batch_index")
        if self.edge_dropout > 0.0:
            edge_index, _ = dropout_edge(
                edge_index,
                p=self.edge_dropout,
                force_undirected=True,
                training=self.training,
            )

        layer_outputs: list[torch.Tensor] = []
        hidden = x
        for convolution, normalization in zip(self.convolutions, self.normalizations):
            hidden = convolution(hidden, edge_index)
            if self.normalization == "graph":
                hidden = normalization(hidden, batch_index)
            else:
                hidden = normalization(hidden)
            hidden = F.relu(hidden)
            # 同时正则化跨层传播和多尺度输出；评估模式下不会改变表示。
            hidden = F.dropout(hidden, p=self.dropout, training=self.training)
            layer_outputs.append(hidden)

        return torch.stack(layer_outputs, dim=0).sum(dim=0)
