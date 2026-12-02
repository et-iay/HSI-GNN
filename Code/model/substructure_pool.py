"""自适应节点保留、重要性加权和连通分量子结构聚合。"""

from __future__ import annotations

import math

import torch
from torch import nn


def connected_component_labels(
    edge_index: torch.Tensor,
    selected_mask: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """用收敛式标签传播求诱导子图的精确连通分量。

    不使用固定迭代上限；任意无向图最多经过 ``num_nodes - 1`` 轮传播收敛。
    """
    device = selected_mask.device
    labels = torch.arange(num_nodes, device=device, dtype=torch.long)
    if edge_index.numel() == 0 or selected_mask.sum() <= 1:
        return labels

    source, target = edge_index
    valid_edge = selected_mask[source] & selected_mask[target]
    source = source[valid_edge]
    target = target[valid_edge]
    if source.numel() == 0:
        return labels

    for _ in range(max(1, num_nodes - 1)):
        previous = labels
        updated = labels.clone()
        edge_minimum = torch.minimum(labels[source], labels[target])
        updated.scatter_reduce_(
            0, source, edge_minimum, reduce="amin", include_self=True
        )
        updated.scatter_reduce_(
            0, target, edge_minimum, reduce="amin", include_self=True
        )
        labels = updated
        if torch.equal(labels, previous):
            break
    return labels


class AdaptiveSubstructurePool(nn.Module):
    def __init__(
        self,
        hidden_channels: int = 128,
        pool_ratio: float = 0.7,
        adaptive: bool = True,
    ):
        super().__init__()
        if not 0.0 < pool_ratio <= 1.0:
            raise ValueError("pool_ratio必须位于(0, 1]区间")
        self.pool_ratio = pool_ratio
        self.adaptive = adaptive
        if adaptive:
            self.importance_weight = nn.Parameter(torch.empty(hidden_channels, 1))
            nn.init.xavier_uniform_(self.importance_weight)
        else:
            self.register_parameter("importance_weight", None)

    def _select_nodes(
        self,
        node_scores: torch.Tensor,
        batch_index: torch.Tensor,
        num_graphs: int,
    ) -> torch.Tensor:
        selected = torch.zeros_like(node_scores, dtype=torch.bool)
        if not self.adaptive:
            selected.fill_(True)
            return selected

        # 按分子独立确定保留数量，绝不使用批内最小值。
        for graph_id in range(num_graphs):
            graph_nodes = torch.nonzero(
                batch_index == graph_id, as_tuple=False
            ).flatten()
            node_count = int(graph_nodes.numel())
            if node_count == 0:
                raise RuntimeError(f"批次中的第{graph_id}个分子没有节点")
            retain_count = max(1, math.ceil(self.pool_ratio * node_count))
            local_order = torch.topk(
                node_scores[graph_nodes],
                k=retain_count,
                largest=True,
                sorted=False,
            ).indices
            selected[graph_nodes[local_order]] = True
        return selected

    def forward(
        self,
        node_embeddings: torch.Tensor,
        batch_index: torch.Tensor,
        edge_index: torch.Tensor,
        return_aux: bool = False,
    ):
        num_nodes, channels = node_embeddings.shape
        if num_nodes == 0:
            raise ValueError("不能对空节点集合执行子结构池化")
        num_graphs = int(batch_index.max().item()) + 1

        if self.adaptive:
            # 只学习投影方向，避免权重范数增长使tanh门控过早饱和。
            weight_norm = torch.linalg.vector_norm(self.importance_weight).clamp_min(
                torch.finfo(self.importance_weight.dtype).eps
            )
            normalized_weight = self.importance_weight / weight_norm
            node_scores = (node_embeddings @ normalized_weight).squeeze(-1)
        else:
            node_scores = torch.zeros(
                num_nodes,
                dtype=node_embeddings.dtype,
                device=node_embeddings.device,
            )

        selected_mask = self._select_nodes(node_scores, batch_index, num_graphs)
        selected_nodes = torch.nonzero(selected_mask, as_tuple=False).flatten()
        selected_embeddings = node_embeddings[selected_nodes]
        selected_scores = node_scores[selected_nodes]

        if self.adaptive:
            selected_embeddings = selected_embeddings * torch.tanh(
                selected_scores
            ).unsqueeze(-1)

        labels = connected_component_labels(edge_index, selected_mask, num_nodes)
        selected_labels = labels[selected_nodes]
        selected_graphs = batch_index[selected_nodes]

        # graph_id与分量最小节点编号共同构成全局唯一、可排序的分量键。
        component_keys = selected_graphs * (num_nodes + 1) + selected_labels
        unique_keys, component_id = torch.unique(
            component_keys, sorted=True, return_inverse=True
        )
        num_components = int(unique_keys.numel())

        component_embeddings = torch.zeros(
            (num_components, channels),
            dtype=selected_embeddings.dtype,
            device=selected_embeddings.device,
        )
        component_embeddings.index_add_(0, component_id, selected_embeddings)
        component_sizes = torch.bincount(
            component_id, minlength=num_components
        ).to(selected_embeddings.dtype)
        component_embeddings = component_embeddings / component_sizes.unsqueeze(-1)
        component_graph_index = torch.div(
            unique_keys, num_nodes + 1, rounding_mode="floor"
        )

        if not return_aux:
            return component_embeddings, component_graph_index, num_graphs

        auxiliary = {
            "node_scores": node_scores,
            "selected_mask": selected_mask,
            "selected_nodes": selected_nodes,
            "selected_scores": selected_scores,
            "selected_graph_index": selected_graphs,
            "selected_component_id": component_id,
            "component_graph_index": component_graph_index,
            "component_sizes": component_sizes,
        }
        return component_embeddings, component_graph_index, num_graphs, auxiliary
