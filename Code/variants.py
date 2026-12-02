"""最终采用的完整模型与三项非冷启动消融。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VariantSpec:
    key: str
    experiment_id: str
    display_name: str
    adaptive_pool: bool = True
    multi_statistic: bool = True
    rich_substructure_interaction: bool = True
    gated_residual_fusion: bool = True
    auxiliary_branch_supervision: bool = True


VARIANTS: dict[str, VariantSpec] = {
    "full": VariantSpec(
        key="full",
        experiment_id="V1",
        display_name="Full HSI-GNN",
    ),
    "no_adaptive_pool": VariantSpec(
        key="no_adaptive_pool",
        experiment_id="V2",
        display_name="w/o Adaptive Top-t Pooling",
        adaptive_pool=False,
    ),
    "simplified_interaction": VariantSpec(
        key="simplified_interaction",
        experiment_id="V3",
        display_name="Simplified Interaction Representation",
        multi_statistic=False,
        rich_substructure_interaction=False,
    ),
    "no_gated_fusion": VariantSpec(
        key="no_gated_fusion",
        experiment_id="V4",
        display_name="w/o Gated Residual Fusion",
        gated_residual_fusion=False,
    ),
}

DEFAULT_ABLATION_VARIANTS = tuple(VARIANTS)
ALIASES = {f"v{index}": key for index, key in enumerate(VARIANTS, 1)}


def normalize_variant(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    normalized = ALIASES.get(normalized, normalized)
    if normalized not in VARIANTS:
        choices = ", ".join(VARIANTS)
        raise ValueError(f"未知变体 {name!r}；可选值：{choices}")
    return normalized


def get_variant(name: str) -> VariantSpec:
    return VARIANTS[normalize_variant(name)]
