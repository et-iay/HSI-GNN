"""无V投影的双向温度缩放余弦交叉注意力评分。"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import to_dense_batch


class BidirectionalCrossAttentionScorer(nn.Module):
    def __init__(
        self,
        hidden_channels: int = 128,
        dropout: float = 0.10,
        temperature: float = 0.5,
    ):
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout必须位于[0, 1)区间")
        if temperature <= 0.0:
            raise ValueError("temperature必须为正数")
        self.hidden_channels = hidden_channels
        self.temperature = float(temperature)
        # 两侧共用同一归一化层；小幅dropout仅在训练时正则化注意力输入。
        self.input_normalization = nn.LayerNorm(hidden_channels)
        self.input_dropout = nn.Dropout(dropout)

        # A/B两侧严格共享参数；Q和K投影彼此独立，均不使用偏置。
        self.query_projection = nn.Linear(
            hidden_channels, hidden_channels, bias=False
        )
        self.key_projection = nn.Linear(
            hidden_channels, hidden_channels, bias=False
        )
        nn.init.xavier_uniform_(self.query_projection.weight)
        nn.init.xavier_uniform_(self.key_projection.weight)

    @staticmethod
    def _masked_row_softmax(
        scores: torch.Tensor,
        query_mask: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        # 只在键维度写入负无穷；查询padding行在softmax后清零，避免全-inf行。
        scores = scores.masked_fill(~key_mask.unsqueeze(1), float("-inf"))
        probabilities = F.softmax(scores, dim=-1, dtype=torch.float32)
        return probabilities.masked_fill(~query_mask.unsqueeze(-1), 0.0)

    def forward(
        self,
        substructures_a: torch.Tensor,
        graph_index_a: torch.Tensor,
        substructures_b: torch.Tensor,
        graph_index_b: torch.Tensor,
        num_pairs: int,
    ):
        dense_a, mask_a = to_dense_batch(
            substructures_a, graph_index_a, batch_size=num_pairs
        )
        dense_b, mask_b = to_dense_batch(
            substructures_b, graph_index_b, batch_size=num_pairs
        )

        normalized_a = self.input_dropout(self.input_normalization(dense_a))
        normalized_b = self.input_dropout(self.input_normalization(dense_b))
        # 投影后逐向量L2归一化，使相似度只反映方向而不受向量范数膨胀影响。
        query_a = F.normalize(
            self.query_projection(normalized_a).float(), p=2, dim=-1, eps=1e-12
        )
        key_a = F.normalize(
            self.key_projection(normalized_a).float(), p=2, dim=-1, eps=1e-12
        )
        query_b = F.normalize(
            self.query_projection(normalized_b).float(), p=2, dim=-1, eps=1e-12
        )
        key_b = F.normalize(
            self.key_projection(normalized_b).float(), p=2, dim=-1, eps=1e-12
        )

        # 即使外层启用AMP，温度缩放余弦分数与softmax也始终在float32中完成。
        score_ab = torch.bmm(
            query_a.float(), key_b.float().transpose(1, 2)
        ) / self.temperature
        attention_ab = self._masked_row_softmax(
            score_ab, query_mask=mask_a, key_mask=mask_b
        )

        score_ba = torch.bmm(
            query_b.float(), key_a.float().transpose(1, 2)
        ) / self.temperature
        attention_ba = self._masked_row_softmax(
            score_ba, query_mask=mask_b, key_mask=mask_a
        )
        interaction = 0.5 * (attention_ab + attention_ba.transpose(1, 2))

        valid = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)
        interaction = interaction.masked_fill(~valid, 0.0)

        auxiliary = {
            "score_ab": score_ab.masked_fill(~valid, 0.0),
            "score_ba": score_ba.masked_fill(~valid.transpose(1, 2), 0.0),
            "attention_ab": attention_ab,
            "attention_ba": attention_ba,
            "interaction_matrix": interaction,
            "mask_a": mask_a,
            "mask_b": mask_b,
            "dense_substructures_a": dense_a,
            "dense_substructures_b": dense_b,
            "temperature": self.temperature,
        }
        return interaction, mask_a, mask_b, attention_ab, attention_ba, auxiliary
