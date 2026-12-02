
from __future__ import annotations

from dataclasses import dataclass


EQUAL_DIRECTION_PAIR_WEIGHT_MODE = "equal_direction"


@dataclass(frozen=True)
class ExperimentProfile:
    key: str = "c3_combined"
    display_name: str = "C3 rebalanced supervision and equal-direction interaction"
    aux_global_loss_weight: float = 0.0
    aux_interaction_loss_weight: float = 0.20
    gate_initial_bias: float = -1.0
    rich_pair_weight_mode: str = EQUAL_DIRECTION_PAIR_WEIGHT_MODE


FINAL_PROFILE = ExperimentProfile()


def normalize_profile(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    if normalized in {"c3", FINAL_PROFILE.key}:
        return FINAL_PROFILE.key
    raise ValueError("仅支持已采纳的 C3 配置：c3 或 c3_combined")


def get_profile(name: str) -> ExperimentProfile:
    normalize_profile(name)
    return FINAL_PROFILE
