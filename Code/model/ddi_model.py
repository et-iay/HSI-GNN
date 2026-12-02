"""HSI-GNN整合模型；完整模型在确定性评估时严格交换不变。"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

from profiles import EQUAL_DIRECTION_PAIR_WEIGHT_MODE
from variants import VariantSpec, get_variant

from .cross_attention import BidirectionalCrossAttentionScorer
from .gin_encoder import MolecularGINEncoder
from .predictor import SymmetricInteractionPredictor
from .substructure_pool import AdaptiveSubstructurePool


class HSIGNN(nn.Module):
    def __init__(
        self,
        in_channels: int = 38,
        hidden_channels: int = 128,
        pool_ratio: float = 0.7,
        top_t: int = 15,
        mlp_hidden1: int = 256,
        mlp_hidden2: int = 128,
        dropout: float = 0.4,
        encoder_dropout: float = 0.15,
        attention_dropout: float = 0.10,
        attention_temperature: float = 0.5,
        normalization: str = "batch",
        edge_dropout: float = 0.0,
        variant: str = "full",
        branch_channels: int = 64,
        rich_interaction_channels: int = 128,
        rich_pair_weight_mode: str = EQUAL_DIRECTION_PAIR_WEIGHT_MODE,
        gate_initial_bias: float = -1.0,
    ):
        super().__init__()
        self.variant: VariantSpec = get_variant(variant)
        self.hidden_channels = hidden_channels
        self.encoder = MolecularGINEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            dropout=encoder_dropout,
            normalization=normalization,
            edge_dropout=edge_dropout,
        )
        self.substructure_pool = AdaptiveSubstructurePool(
            hidden_channels=hidden_channels,
            pool_ratio=pool_ratio,
            adaptive=self.variant.adaptive_pool,
        )
        self.cross_attention = BidirectionalCrossAttentionScorer(
            hidden_channels=hidden_channels,
            dropout=attention_dropout,
            temperature=attention_temperature,
        )
        self.predictor = SymmetricInteractionPredictor(
            hidden_channels=hidden_channels,
            top_t=top_t,
            mlp_hidden1=mlp_hidden1,
            mlp_hidden2=mlp_hidden2,
            dropout=dropout,
            multi_statistic=self.variant.multi_statistic,
            branch_channels=branch_channels,
            rich_substructure_interaction=(
                self.variant.rich_substructure_interaction
            ),
            rich_interaction_channels=rich_interaction_channels,
            rich_pair_weight_mode=rich_pair_weight_mode,
            gated_residual_fusion=self.variant.gated_residual_fusion,
            auxiliary_branch_heads=(
                self.variant.auxiliary_branch_supervision
            ),
            gate_initial_bias=gate_initial_bias,
        )

    def _joint_encode(self, batch_a, batch_b):
        """两侧图一次编码，使BatchNorm统计与药物所在侧无关。"""
        num_pairs_a = int(batch_a.num_graphs)
        num_pairs_b = int(batch_b.num_graphs)
        if num_pairs_a != num_pairs_b:
            raise ValueError("一个药物对批次的A、B两侧图数量必须相同")

        num_nodes_a = int(batch_a.x.size(0))
        x = torch.cat((batch_a.x, batch_b.x), dim=0)
        edge_index = torch.cat(
            (batch_a.edge_index, batch_b.edge_index + num_nodes_a), dim=1
        )
        joint_batch_index = torch.cat(
            (batch_a.batch, batch_b.batch + num_pairs_a), dim=0
        )

        joint_embeddings = self.encoder(x, edge_index, joint_batch_index)
        embeddings_a = joint_embeddings[:num_nodes_a]
        embeddings_b = joint_embeddings[num_nodes_a:]
        batch_index_a = joint_batch_index[:num_nodes_a]
        batch_index_b = joint_batch_index[num_nodes_a:] - num_pairs_a
        return embeddings_a, batch_index_a, embeddings_b, batch_index_b

    def forward(
        self,
        batch_a,
        batch_b,
        return_aux: bool = False,
        return_branch_outputs: bool = False,
    ):
        embeddings_a, batch_index_a, embeddings_b, batch_index_b = self._joint_encode(
            batch_a, batch_b
        )
        global_a = global_mean_pool(embeddings_a, batch_index_a)
        global_b = global_mean_pool(embeddings_b, batch_index_b)

        pooled_a = self.substructure_pool(
            embeddings_a,
            batch_index_a,
            batch_a.edge_index,
            return_aux=return_aux,
        )
        pooled_b = self.substructure_pool(
            embeddings_b,
            batch_index_b,
            batch_b.edge_index,
            return_aux=return_aux,
        )

        if return_aux:
            sub_a, graph_a, num_pairs, pool_aux_a = pooled_a
            sub_b, graph_b, _, pool_aux_b = pooled_b
        else:
            sub_a, graph_a, num_pairs = pooled_a
            sub_b, graph_b, _ = pooled_b

        (
            interaction,
            mask_a,
            mask_b,
            attention_ab,
            attention_ba,
            attention_aux,
        ) = self.cross_attention(sub_a, graph_a, sub_b, graph_b, num_pairs)

        prediction = self.predictor(
            interaction=interaction,
            mask_a=mask_a,
            mask_b=mask_b,
            attention_ab=attention_ab,
            attention_ba=attention_ba,
            dense_substructures_a=attention_aux["dense_substructures_a"],
            dense_substructures_b=attention_aux["dense_substructures_b"],
            global_a=global_a,
            global_b=global_b,
            return_aux=return_aux,
            return_branch_outputs=return_branch_outputs,
        )
        if not return_aux:
            return prediction

        logits, predictor_aux = prediction
        pool_aux_a["selected_original_atom_id"] = batch_a.original_atom_id[
            pool_aux_a["selected_nodes"]
        ]
        pool_aux_b["selected_original_atom_id"] = batch_b.original_atom_id[
            pool_aux_b["selected_nodes"]
        ]
        auxiliary = {
            "variant": self.variant.key,
            "global_a": global_a,
            "global_b": global_b,
            "pool_a": pool_aux_a,
            "pool_b": pool_aux_b,
            "attention": attention_aux,
            "predictor": predictor_aux,
        }
        return logits, auxiliary
