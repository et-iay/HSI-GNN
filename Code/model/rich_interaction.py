"""Attention-weighted substructure-pair content encoder."""

from __future__ import annotations

import torch
from torch import nn

from profiles import EQUAL_DIRECTION_PAIR_WEIGHT_MODE


class SymmetricRichInteractionEncoder(nn.Module):
    """Encode pairwise substructure content without materializing a full 2H tensor.

    两个方向的注意力各自归一化后等权聚合；子结构对描述为
    ``|h_i-h_j|`` 与 ``h_i*h_j``。
    """

    def __init__(
        self,
        hidden_channels: int,
        output_channels: int,
        pair_chunk_size: int = 16,
        pair_weight_mode: str = EQUAL_DIRECTION_PAIR_WEIGHT_MODE,
    ) -> None:
        super().__init__()
        if hidden_channels < 1:
            raise ValueError("hidden_channels必须为正整数")
        if output_channels < 2:
            raise ValueError("output_channels必须至少为2，避免LayerNorm退化")
        if pair_chunk_size < 1:
            raise ValueError("pair_chunk_size必须为正整数")
        if pair_weight_mode != EQUAL_DIRECTION_PAIR_WEIGHT_MODE:
            raise ValueError("仅支持已采纳的equal_direction双向权重模式")

        self.hidden_channels = int(hidden_channels)
        self.output_channels = int(output_channels)
        self.pair_chunk_size = int(pair_chunk_size)
        self.pair_weight_mode = pair_weight_mode
        self.projector = nn.Sequential(
            nn.Linear(2 * hidden_channels, output_channels),
            nn.GELU(),
            nn.LayerNorm(output_channels),
        )
        linear = self.projector[0]
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)

    @staticmethod
    def _validate_shapes(
        dense_a: torch.Tensor,
        dense_b: torch.Tensor,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
        attention_ab: torch.Tensor,
        attention_ba: torch.Tensor,
    ) -> None:
        if dense_a.ndim != 3 or dense_b.ndim != 3:
            raise ValueError("稠密子结构表示必须是[B, S, H]三维张量")
        if mask_a.shape != dense_a.shape[:2] or mask_b.shape != dense_b.shape[:2]:
            raise ValueError("子结构掩码与稠密子结构表示的形状不匹配")
        expected_ab = (dense_a.size(0), dense_a.size(1), dense_b.size(1))
        if tuple(attention_ab.shape) != expected_ab:
            raise ValueError(
                f"attention_ab形状应为{expected_ab}，实际为{tuple(attention_ab.shape)}"
            )
        expected_ba = (dense_a.size(0), dense_b.size(1), dense_a.size(1))
        if tuple(attention_ba.shape) != expected_ba:
            raise ValueError(
                f"attention_ba形状应为{expected_ba}，实际为{tuple(attention_ba.shape)}"
            )
        if dense_a.size(0) != dense_b.size(0):
            raise ValueError("A、B两侧的批量大小必须相同")
        if dense_a.size(2) != dense_b.size(2):
            raise ValueError("A、B两侧的子结构表示维数必须相同")

    def symmetric_pair_weights(
        self,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
        attention_ab: torch.Tensor,
        attention_ba: torch.Tensor,
    ) -> torch.Tensor:
        """Return [B, S_A, S_B] weights with unit mass for every sample."""
        valid = mask_a.unsqueeze(2) & mask_b.unsqueeze(1)
        count_a = mask_a.sum(dim=1)
        count_b = mask_b.sum(dim=1)
        if torch.any(count_a == 0) or torch.any(count_b == 0):
            raise ValueError("每个样本的两侧都必须至少包含一个有效子结构")
        if not torch.isfinite(attention_ab).all() or not torch.isfinite(attention_ba).all():
            raise FloatingPointError("注意力权重包含NaN或Inf")

        weights_ab = attention_ab.float().masked_fill(~valid, 0.0)
        weights_ba = attention_ba.float().transpose(1, 2).masked_fill(
            ~valid, 0.0
        )
        mass_ab = weights_ab.sum(dim=(1, 2), keepdim=True)
        mass_ba = weights_ba.sum(dim=(1, 2), keepdim=True)
        if (
            torch.any(mass_ab <= 0.0)
            or torch.any(mass_ba <= 0.0)
            or not torch.isfinite(mass_ab).all()
            or not torch.isfinite(mass_ba).all()
        ):
            raise FloatingPointError("双向丰富交互权重无法分别归一化")
        pair_weights = 0.5 * (weights_ab / mass_ab + weights_ba / mass_ba)

        # 每个样本独立归一化。
        total_mass = pair_weights.sum(dim=(1, 2), keepdim=True)
        if torch.any(total_mass <= 0.0) or not torch.isfinite(total_mass).all():
            raise FloatingPointError("丰富交互权重无法归一化")
        pair_weights = pair_weights / total_mass
        return pair_weights.masked_fill(~valid, 0.0)

    def _aggregate_pair_content(
        self,
        dense_a: torch.Tensor,
        dense_b: torch.Tensor,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
        pair_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Padding is zeroed before arithmetic so its stored value cannot leak
        # through a masked weight (including the 0 * inf corner case).
        safe_a = dense_a.float().masked_fill(~mask_a.unsqueeze(-1), 0.0)
        safe_b = dense_b.float().masked_fill(~mask_b.unsqueeze(-1), 0.0)
        batch_size, count_a, channels = safe_a.shape
        absolute_difference = safe_a.new_zeros((batch_size, channels))
        elementwise_product = safe_a.new_zeros((batch_size, channels))

        # The absolute-difference term cannot be factorized; chunking the A
        # dimension bounds peak memory for molecules with many substructures.
        for start in range(0, count_a, self.pair_chunk_size):
            stop = min(start + self.pair_chunk_size, count_a)
            weights = pair_weights[:, start:stop, :].to(safe_a.dtype)
            chunk_a = safe_a[:, start:stop, :]
            pair_difference = (
                chunk_a.unsqueeze(2) - safe_b.unsqueeze(1)
            ).abs()
            absolute_difference = absolute_difference + (
                weights.unsqueeze(-1) * pair_difference
            ).sum(dim=(1, 2))
            elementwise_product = elementwise_product + torch.einsum(
                "bij,bih,bjh->bh", weights, chunk_a, safe_b
            )
        return absolute_difference, elementwise_product

    def forward(
        self,
        dense_a: torch.Tensor,
        dense_b: torch.Tensor,
        mask_a: torch.Tensor,
        mask_b: torch.Tensor,
        attention_ab: torch.Tensor,
        attention_ba: torch.Tensor,
        return_aux: bool = False,
    ):
        self._validate_shapes(
            dense_a, dense_b, mask_a, mask_b, attention_ab, attention_ba
        )
        if dense_a.size(2) != self.hidden_channels:
            raise ValueError(
                "子结构表示维数与丰富交互编码器不一致："
                f"{dense_a.size(2)} != {self.hidden_channels}"
            )

        pair_weights = self.symmetric_pair_weights(
            mask_a, mask_b, attention_ab, attention_ba
        )
        absolute_difference, elementwise_product = self._aggregate_pair_content(
            dense_a, dense_b, mask_a, mask_b, pair_weights
        )
        raw_pair_summary = torch.cat(
            (absolute_difference, elementwise_product), dim=1
        )
        if not torch.isfinite(raw_pair_summary).all():
            raise FloatingPointError("丰富交互聚合结果包含NaN或Inf")
        rich_vector = self.projector(raw_pair_summary)
        if not return_aux:
            return rich_vector
        return rich_vector, {
            "pair_weights": pair_weights,
            "absolute_difference_summary": absolute_difference,
            "elementwise_product_summary": elementwise_product,
            "raw_pair_summary": raw_pair_summary,
            "projected_pair_summary": rich_vector,
        }
