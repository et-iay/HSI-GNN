"""交换不变的交互统计、全局表示融合与MLP预测头。"""

from __future__ import annotations

import torch
from torch import nn

from profiles import EQUAL_DIRECTION_PAIR_WEIGHT_MODE

from .rich_interaction import SymmetricRichInteractionEncoder


def attention_concentration(
    attention: torch.Tensor,
    query_mask: torch.Tensor,
    key_mask: torch.Tensor,
) -> torch.Tensor:
    """归一化熵的补量：均匀分布为0，集中分布趋近1。"""
    key_count = key_mask.sum(dim=1).to(attention.dtype)
    query_count = query_mask.sum(dim=1).clamp(min=1).to(attention.dtype)

    positive_attention = attention.clamp_min(torch.finfo(attention.dtype).tiny)
    entropy = -(attention * positive_attention.log()).sum(dim=-1)
    denominator = key_count.clamp(min=2).log().unsqueeze(1)
    row_concentration = 1.0 - entropy / denominator
    row_concentration = torch.where(
        (key_count > 1).unsqueeze(1),
        row_concentration,
        torch.zeros_like(row_concentration),
    )
    row_concentration = row_concentration.clamp(0.0, 1.0)
    return (row_concentration * query_mask).sum(dim=1) / query_count


class SymmetricInteractionPredictor(nn.Module):
    def __init__(
        self,
        hidden_channels: int = 128,
        top_t: int = 15,
        mlp_hidden1: int = 256,
        mlp_hidden2: int = 128,
        dropout: float = 0.3,
        multi_statistic: bool = True,
        branch_channels: int = 64,
        rich_substructure_interaction: bool = True,
        rich_interaction_channels: int = 128,
        rich_pair_weight_mode: str = EQUAL_DIRECTION_PAIR_WEIGHT_MODE,
        gated_residual_fusion: bool = True,
        auxiliary_branch_heads: bool = True,
        gate_initial_bias: float = -1.0,
    ):
        super().__init__()
        if top_t < 1:
            raise ValueError("top_t必须为正整数")
        self.top_t = top_t
        self.multi_statistic = multi_statistic
        self.branch_channels = branch_channels
        self.rich_substructure_interaction = rich_substructure_interaction
        self.rich_interaction_channels = rich_interaction_channels
        self.rich_pair_weight_mode = rich_pair_weight_mode
        self.gated_residual_fusion = gated_residual_fusion
        self.auxiliary_branch_heads = auxiliary_branch_heads
        self.gate_initial_bias = float(gate_initial_bias)
        if branch_channels < 1:
            raise ValueError("branch_channels必须为正整数")
        if rich_interaction_channels < 2:
            raise ValueError("rich_interaction_channels必须至少为2")
        if rich_substructure_interaction and not multi_statistic:
            raise ValueError("丰富子结构交互必须保留五项基础交互统计")
        if not auxiliary_branch_heads:
            raise ValueError("正式模型及消融均需保留分支辅助监督")

        self.statistic_channels = 5 if multi_statistic else 1
        global_channels = 2 * hidden_channels
        if rich_substructure_interaction:
            self.rich_interaction_encoder = SymmetricRichInteractionEncoder(
                hidden_channels=hidden_channels,
                output_channels=rich_interaction_channels,
                pair_weight_mode=rich_pair_weight_mode,
            )
        else:
            self.rich_interaction_encoder = None

        raw_interaction_channels = self.statistic_channels + (
            rich_interaction_channels if rich_substructure_interaction else 0
        )
        self.predictor_interaction_channels = raw_interaction_channels
        self.predictor_global_channels = global_channels
        input_channels = (
            self.predictor_interaction_channels + self.predictor_global_channels
        )
        self.input_channels = input_channels

        if gated_residual_fusion:
            # 全局分支保持原预测头的两层隐藏宽度；交互分支学习可独立
            # 判别的对数几率，再作为受门控的残差证据加入全局对数几率。
            self.mlp = None
            self.global_head = self._make_prediction_mlp(
                self.predictor_global_channels,
                mlp_hidden1,
                mlp_hidden2,
                dropout,
            )
            self.interaction_head = self._make_prediction_mlp(
                self.predictor_interaction_channels,
                mlp_hidden1,
                mlp_hidden2,
                dropout,
            )
            self.fusion_gate = nn.Linear(input_channels, 1)
            nn.init.zeros_(self.fusion_gate.weight)
            nn.init.constant_(self.fusion_gate.bias, self.gate_initial_bias)
        else:
            self.mlp = self._make_prediction_mlp(
                input_channels, mlp_hidden1, mlp_hidden2, dropout
            )
            # 直接拼接消融仍保留轻量分支辅助头，使其与完整模型共享相同的
            # 分支监督目标；这些辅助头不参与最终logit，避免把“去门控”与
            # “去辅助监督”混为同一个变化。
            self.global_head = self._make_auxiliary_head(
                self.predictor_global_channels,
                branch_channels,
                dropout,
            )
            self.interaction_head = self._make_auxiliary_head(
                self.predictor_interaction_channels,
                branch_channels,
                dropout,
            )
            self.fusion_gate = None

    @staticmethod
    def _make_prediction_mlp(
        input_channels: int,
        hidden1: int,
        hidden2: int,
        dropout: float,
    ) -> nn.Sequential:
        mlp = nn.Sequential(
            nn.Linear(input_channels, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, 1),
        )
        for module in mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        return mlp

    @staticmethod
    def _make_auxiliary_head(
        input_channels: int,
        hidden_channels: int,
        dropout: float,
    ) -> nn.Sequential:
        """仅用于直接拼接变体训练监督的轻量分支预测头。"""
        head = nn.Sequential(
            nn.Linear(input_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )
        for module in head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        return head

    @staticmethod
    def _first_linear(module: nn.Sequential) -> nn.Linear:
        for layer in module:
            if isinstance(layer, nn.Linear):
                return layer
        raise RuntimeError("预测分支中没有找到Linear层")

    def predict_from_features(
        self,
        predictor_input: torch.Tensor,
        return_branch_outputs: bool = False,
    ):
        """从已拼接特征重放预测头，供训练辅助损失与分支诊断共用。"""
        if predictor_input.ndim != 2:
            raise ValueError("predictor_input必须是二维张量")
        if predictor_input.size(1) != self.input_channels:
            raise ValueError(
                "预测头输入维数不一致："
                f"{predictor_input.size(1)} != {self.input_channels}"
            )

        split = self.predictor_interaction_channels
        interaction_features = predictor_input[:, :split]
        global_features = predictor_input[:, split:]

        if not self.gated_residual_fusion:
            logits = self.mlp(predictor_input).squeeze(1)
            if not return_branch_outputs:
                return logits
            interaction_logits = self.interaction_head(
                interaction_features
            ).squeeze(1)
            global_logits = self.global_head(global_features).squeeze(1)
            return logits, {
                "global_logits": global_logits,
                "interaction_logits": interaction_logits,
                "gate": None,
                "residual_logits": None,
                "fusion_mode": "direct_concatenation",
            }

        interaction_logits = self.interaction_head(interaction_features).squeeze(1)
        global_logits = self.global_head(global_features).squeeze(1)
        gate = torch.sigmoid(self.fusion_gate(predictor_input).squeeze(1))
        residual_logits = gate * interaction_logits
        logits = global_logits + residual_logits
        if not return_branch_outputs:
            return logits
        return logits, {
            "global_logits": global_logits,
            "interaction_logits": interaction_logits,
            "gate": gate,
            "residual_logits": residual_logits,
            "fusion_mode": "gated_residual",
        }

    def first_stage_weight_matrix(self) -> torch.Tensor:
        """返回各预测路径首个仿射映射组成的统一诊断矩阵。"""
        if not self.gated_residual_fusion:
            main_weight = self._first_linear(self.mlp).weight
            interaction_weight = self._first_linear(self.interaction_head).weight
            global_weight = self._first_linear(self.global_head).weight
            interaction_block = torch.cat(
                (
                    interaction_weight,
                    interaction_weight.new_zeros(
                        (
                            interaction_weight.size(0),
                            self.predictor_global_channels,
                        )
                    ),
                ),
                dim=1,
            )
            global_block = torch.cat(
                (
                    global_weight.new_zeros(
                        (
                            global_weight.size(0),
                            self.predictor_interaction_channels,
                        )
                    ),
                    global_weight,
                ),
                dim=1,
            )
            return torch.cat((main_weight, interaction_block, global_block), dim=0)

        interaction_weight = self._first_linear(self.interaction_head).weight
        global_weight = self._first_linear(self.global_head).weight
        interaction_block = torch.cat(
            (
                interaction_weight,
                interaction_weight.new_zeros(
                    (interaction_weight.size(0), self.predictor_global_channels)
                ),
            ),
            dim=1,
        )
        global_block = torch.cat(
            (
                global_weight.new_zeros(
                    (global_weight.size(0), self.predictor_interaction_channels)
                ),
                global_weight,
            ),
            dim=1,
        )
        return torch.cat(
            (interaction_block, global_block, self.fusion_gate.weight), dim=0
        )

    def _statistics(
        self,
        interaction: torch.Tensor,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
        attention_ab: torch.Tensor,
        attention_ba: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = interaction.size(0)
        valid = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)
        masked = interaction.masked_fill(~valid, float("-inf"))

        global_maximum = masked.flatten(1).max(dim=1).values

        concentration_ab = attention_concentration(
            attention_ab, query_mask=mask_a, key_mask=mask_b
        )
        concentration_ba = attention_concentration(
            attention_ba, query_mask=mask_b, key_mask=mask_a
        )
        concentration = 0.5 * (concentration_ab + concentration_ba)

        row_maximum = masked.max(dim=2).values.masked_fill(~mask_a, 0.0)
        column_maximum = masked.max(dim=1).values.masked_fill(~mask_b, 0.0)
        row_summary = row_maximum.sum(dim=1) / mask_a.sum(dim=1).clamp(min=1)
        column_summary = column_maximum.sum(dim=1) / mask_b.sum(dim=1).clamp(min=1)
        row_column_mean = 0.5 * (row_summary + column_summary)
        row_column_difference = (row_summary - column_summary).abs()

        top_t_mean = torch.empty(
            batch_size, dtype=interaction.dtype, device=interaction.device
        )
        for sample_id in range(batch_size):
            sample_values = interaction[sample_id][valid[sample_id]]
            sample_t = min(self.top_t, int(sample_values.numel()))
            top_t_mean[sample_id] = sample_values.topk(sample_t).values.mean()

        values = {
            "global_maximum": global_maximum,
            "attention_concentration": concentration,
            "row_column_mean": row_column_mean,
            "row_column_difference": row_column_difference,
            "top_t_mean": top_t_mean,
        }
        statistics = torch.stack(list(values.values()), dim=1)
        return statistics, values

    def forward(
        self,
        interaction: torch.Tensor,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
        attention_ab: torch.Tensor,
        attention_ba: torch.Tensor,
        dense_substructures_a: torch.Tensor | None,
        dense_substructures_b: torch.Tensor | None,
        global_a: torch.Tensor,
        global_b: torch.Tensor,
        return_aux: bool = False,
        return_branch_outputs: bool = False,
    ):
        rich_interaction_aux: dict[str, torch.Tensor] | None = None
        rich_interaction_vector: torch.Tensor | None = None
        if not torch.isfinite(interaction).all():
            raise FloatingPointError("交互矩阵包含NaN或Inf")
        all_statistics, statistic_values = self._statistics(
            interaction, mask_a, mask_b, attention_ab, attention_ba
        )
        if self.multi_statistic:
            model_statistics = all_statistics
        else:
            # V3仅保留逐样本Top-t均值。
            model_statistics = statistic_values["top_t_mean"].unsqueeze(1)

        interaction_parts = [model_statistics]
        if self.rich_substructure_interaction:
            if dense_substructures_a is None or dense_substructures_b is None:
                raise ValueError("启用丰富子结构交互时必须提供两侧稠密子结构表示")
            encoded = self.rich_interaction_encoder(
                dense_a=dense_substructures_a,
                dense_b=dense_substructures_b,
                mask_a=mask_a,
                mask_b=mask_b,
                attention_ab=attention_ab,
                attention_ba=attention_ba,
                return_aux=return_aux,
            )
            if return_aux:
                rich_interaction_vector, rich_interaction_aux = encoded
            else:
                rich_interaction_vector = encoded
            rich_interaction_vector = rich_interaction_vector.to(model_statistics.dtype)
            interaction_parts.append(rich_interaction_vector)
        raw_interaction_features = torch.cat(interaction_parts, dim=1)

        global_pair_mean = 0.5 * (global_a + global_b)
        global_pair_difference = (global_a - global_b).abs()
        global_pair_mean = global_pair_mean.to(model_statistics.dtype)
        global_pair_difference = global_pair_difference.to(model_statistics.dtype)
        global_pair_features = torch.cat(
            (global_pair_mean, global_pair_difference), dim=1
        )
        predictor_input = torch.cat(
            (raw_interaction_features, global_pair_features), dim=1
        )
        needs_branch_outputs = return_aux or return_branch_outputs
        prediction = self.predict_from_features(
            predictor_input,
            return_branch_outputs=needs_branch_outputs,
        )
        if needs_branch_outputs:
            logits, branch_outputs = prediction
        else:
            logits = prediction
            branch_outputs = None
        if not return_aux:
            if return_branch_outputs:
                return logits, branch_outputs
            return logits
        return logits, {
            "statistics": statistic_values,
            "model_statistics": model_statistics,
            "raw_interaction_features": raw_interaction_features,
            "rich_interaction": rich_interaction_aux,
            "rich_interaction_vector": rich_interaction_vector,
            "global_pair_mean": global_pair_mean,
            "global_pair_difference": global_pair_difference,
            "global_pair_features": global_pair_features,
            "predictor_input": predictor_input,
            "branch_outputs": branch_outputs,
        }
