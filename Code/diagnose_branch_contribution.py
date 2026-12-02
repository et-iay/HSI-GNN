"""仅用验证集诊断完整模型中全局分支与交互分支的实际贡献。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataloader import DDIPairDataset, _seed_worker, collate_ddi, load_graph_map
from graph_setup import build_graph_cache
from metrics import compute_metrics
from model import HSIGNN


METRIC_NAMES = ("loss", "auc", "auprc", "acc", "f1")
IMPACT_NAMES = (
    "mean_absolute_probability_change",
    "q95_absolute_probability_change",
    "maximum_absolute_probability_change",
    "probability_correlation",
    "prediction_change_fraction",
)


@dataclass(frozen=True)
class FeatureLayout:
    interaction_start: int
    interaction_end: int
    global_start: int
    global_end: int

    @property
    def interaction_dim(self) -> int:
        return self.interaction_end - self.interaction_start

    @property
    def global_dim(self) -> int:
        return self.global_end - self.global_start

    @property
    def total_dim(self) -> int:
        return self.global_end

    def slice_for(self, group: str) -> slice:
        if group == "interaction":
            return slice(self.interaction_start, self.interaction_end)
        if group == "global":
            return slice(self.global_start, self.global_end)
        raise ValueError(f"未知特征分支：{group}")

    def to_dict(self) -> dict[str, dict[str, int]]:
        return {
            "interaction": {
                "start": self.interaction_start,
                "end_exclusive": self.interaction_end,
                "dimensions": self.interaction_dim,
            },
            "global": {
                "start": self.global_start,
                "end_exclusive": self.global_end,
                "dimensions": self.global_dim,
            },
            "total_dimensions": self.total_dim,
        }


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了CUDA设备，但当前PyTorch检测不到CUDA")
    return device


def build_validation_loader(args: argparse.Namespace, device: torch.device):
    data_dir = args.data_dir.resolve()
    validation_csv = data_dir / "val.csv"
    drug_info_csv = data_dir / "drug_info.csv"
    graph_cache = args.graph_cache.resolve()
    if not validation_csv.exists():
        raise FileNotFoundError(f"缺少验证集：{validation_csv}")
    if not graph_cache.exists():
        if not drug_info_csv.exists():
            raise FileNotFoundError(f"缺少药物信息文件：{drug_info_csv}")
        print("图缓存不存在，正在根据drug_info.csv生成……")
        build_graph_cache(drug_info_csv, graph_cache)

    graph_map = load_graph_map(graph_cache)
    dataset = DDIPairDataset(validation_csv, graph_map)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_ddi,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        worker_init_fn=_seed_worker,
    )
    return validation_csv, loader


def infer_feature_layout(model: HSIGNN) -> FeatureLayout:
    predictor = model.predictor
    interaction_dim = int(predictor.predictor_interaction_channels)
    global_dim = int(predictor.predictor_global_channels)
    layout = FeatureLayout(
        interaction_start=0,
        interaction_end=interaction_dim,
        global_start=interaction_dim,
        global_end=interaction_dim + global_dim,
    )
    if int(predictor.input_channels) != layout.total_dim:
        raise RuntimeError(
            "预测头输入维数与当前分支布局不一致："
            f"predictor={predictor.input_channels}, layout={layout.total_dim}"
        )
    return layout


def infer_feature_groups(
    model: HSIGNN, layout: FeatureLayout
) -> dict[str, slice]:
    """返回主分支，以及丰富交互模型的两个交互子组。"""
    groups = {
        "interaction": layout.slice_for("interaction"),
        "global": layout.slice_for("global"),
    }
    predictor = model.predictor
    if predictor.rich_substructure_interaction:
        statistic_end = int(predictor.statistic_channels)
        rich_end = statistic_end + int(predictor.rich_interaction_channels)
        if rich_end != layout.interaction_end:
            raise RuntimeError(
                "丰富交互子布局与预测头交互分支维数不一致："
                f"{rich_end} != {layout.interaction_end}"
            )
        groups["interaction_statistics"] = slice(0, statistic_end)
        groups["rich_interaction"] = slice(statistic_end, rich_end)
    return groups


def feature_groups_to_dict(groups: dict[str, slice]) -> dict[str, dict[str, int]]:
    return {
        name: {
            "start": int(feature_slice.start),
            "end_exclusive": int(feature_slice.stop),
            "dimensions": int(feature_slice.stop - feature_slice.start),
        }
        for name, feature_slice in groups.items()
    }


def collect_validation_features(
    model: HSIGNN,
    loader,
    device: torch.device,
    max_batches: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """收集进入预测器的精确拼接特征与原始前向输出。"""
    feature_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    logit_batches: list[torch.Tensor] = []
    progress = tqdm(loader, desc="Collect validation features", leave=False)
    with torch.no_grad():
        for batch_id, (batch_a, batch_b, labels) in enumerate(progress):
            if max_batches > 0 and batch_id >= max_batches:
                break
            batch_a = batch_a.to(device, non_blocking=True)
            batch_b = batch_b.to(device, non_blocking=True)
            logits, auxiliary = model(batch_a, batch_b, return_aux=True)
            predictor_input = auxiliary["predictor"]["predictor_input"]
            feature_batches.append(predictor_input.detach().float().cpu())
            label_batches.append(labels.float().cpu())
            logit_batches.append(logits.detach().float().cpu())

    if not feature_batches:
        raise RuntimeError("验证集诊断没有产生任何有效批次")
    return (
        torch.cat(feature_batches, dim=0),
        torch.cat(label_batches, dim=0),
        torch.cat(logit_batches, dim=0),
    )


def predict_logits(
    predictor: torch.nn.Module,
    features: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, int(features.size(0)), batch_size):
            inputs = features[start : start + batch_size].to(
                device, non_blocking=True
            )
            outputs.append(
                predictor.predict_from_features(inputs).float().cpu()
            )
    return torch.cat(outputs, dim=0)


def gated_fusion_diagnostics(
    model: HSIGNN,
    features: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict | None:
    """汇总门控值和两条logit路径；直接拼接变体返回None。"""
    if not model.predictor.gated_residual_fusion:
        return None

    collected = {
        "global_logits": [],
        "interaction_logits": [],
        "gate": [],
        "residual_logits": [],
    }
    with torch.no_grad():
        for start in range(0, int(features.size(0)), batch_size):
            inputs = features[start : start + batch_size].to(
                device, non_blocking=True
            )
            _, branches = model.predictor.predict_from_features(
                inputs, return_branch_outputs=True
            )
            for name in collected:
                collected[name].append(branches[name].detach().float().cpu())

    values = {name: torch.cat(parts) for name, parts in collected.items()}
    return {
        "formula": "global_logits + gate * interaction_logits",
        "global_logits": tensor_summary(values["global_logits"]),
        "interaction_logits": tensor_summary(values["interaction_logits"]),
        "gate": tensor_summary(values["gate"]),
        "gated_interaction_residual_logits": tensor_summary(
            values["residual_logits"]
        ),
        "mean_absolute_global_logit": float(
            values["global_logits"].abs().mean().item()
        ),
        "mean_absolute_interaction_logit": float(
            values["interaction_logits"].abs().mean().item()
        ),
        "mean_absolute_gated_interaction_residual_logit": float(
            values["residual_logits"].abs().mean().item()
        ),
    }


def replace_feature_group(
    features: torch.Tensor,
    feature_slice: slice,
    replacement: torch.Tensor,
) -> torch.Tensor:
    if features.ndim != 2:
        raise ValueError("features必须是二维张量")
    width = feature_slice.stop - feature_slice.start
    if replacement.ndim == 1:
        if replacement.numel() != width:
            raise ValueError("一维replacement的长度与待替换分支不一致")
    elif replacement.ndim == 2:
        if replacement.shape != (features.size(0), width):
            raise ValueError("二维replacement的形状与待替换分支不一致")
    else:
        raise ValueError("replacement必须是一维或二维张量")
    modified = features.clone()
    modified[:, feature_slice] = replacement.to(features.dtype)
    return modified


def binary_cross_entropy_from_logits(
    labels: np.ndarray, logits: np.ndarray
) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    losses = np.maximum(logits, 0.0) - logits * labels + np.log1p(
        np.exp(-np.abs(logits))
    )
    return float(losses.mean())


def evaluate_logits(
    labels: np.ndarray,
    logits: np.ndarray,
    threshold: float,
) -> tuple[dict[str, float], np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    probabilities = np.empty_like(logits)
    nonnegative = logits >= 0.0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
    negative_exponential = np.exp(logits[~nonnegative])
    probabilities[~nonnegative] = negative_exponential / (
        1.0 + negative_exponential
    )
    metrics = compute_metrics(labels, probabilities, threshold=threshold)
    return {
        "loss": binary_cross_entropy_from_logits(labels, logits),
        **{name: float(value) for name, value in metrics.items()},
    }, probabilities


def prediction_impact(
    baseline_probabilities: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | None]:
    baseline = np.asarray(baseline_probabilities, dtype=np.float64)
    current = np.asarray(probabilities, dtype=np.float64)
    differences = np.abs(current - baseline)
    if np.std(baseline) == 0.0 or np.std(current) == 0.0:
        correlation = None
    else:
        correlation = float(np.corrcoef(baseline, current)[0, 1])
    return {
        "mean_absolute_probability_change": float(differences.mean()),
        "q95_absolute_probability_change": float(np.quantile(differences, 0.95)),
        "maximum_absolute_probability_change": float(differences.max()),
        "probability_correlation": correlation,
        "prediction_change_fraction": float(
            np.mean((baseline >= threshold) != (current >= threshold))
        ),
    }


def make_scenario_record(
    name: str,
    metrics: dict[str, float],
    probabilities: np.ndarray,
    baseline_metrics: dict[str, float],
    baseline_probabilities: np.ndarray,
    threshold: float,
    repeat: int | None = None,
) -> dict:
    return {
        "scenario": name,
        "repeat": repeat,
        "metrics": metrics,
        "delta_from_baseline": {
            metric: float(metrics[metric] - baseline_metrics[metric])
            for metric in METRIC_NAMES
        },
        "prediction_impact": prediction_impact(
            baseline_probabilities, probabilities, threshold
        ),
    }


def summarize_numbers(values: Iterable[float | None]) -> dict[str, float | int | None]:
    finite = np.asarray(
        [value for value in values if value is not None and math.isfinite(value)],
        dtype=np.float64,
    )
    if finite.size == 0:
        return {
            "count": 0,
            "mean": None,
            "sample_std": None,
            "minimum": None,
            "maximum": None,
        }
    return {
        "count": int(finite.size),
        "mean": float(finite.mean()),
        "sample_std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "minimum": float(finite.min()),
        "maximum": float(finite.max()),
    }


def summarize_repeated_records(records: list[dict]) -> dict:
    return {
        "repeats": len(records),
        "metrics": {
            name: summarize_numbers(record["metrics"][name] for record in records)
            for name in METRIC_NAMES
        },
        "delta_from_baseline": {
            name: summarize_numbers(
                record["delta_from_baseline"][name] for record in records
            )
            for name in METRIC_NAMES
        },
        "prediction_impact": {
            name: summarize_numbers(
                record["prediction_impact"][name] for record in records
            )
            for name in IMPACT_NAMES
        },
        "individual_runs": records,
    }


def tensor_summary(values: torch.Tensor) -> dict[str, float | int]:
    values = values.detach().float().cpu().reshape(-1)
    quantiles = torch.quantile(values, torch.tensor([0.05, 0.5, 0.95]))
    return {
        "count": int(values.numel()),
        "minimum": float(values.min().item()),
        "q05": float(quantiles[0].item()),
        "median": float(quantiles[1].item()),
        "mean": float(values.mean().item()),
        "q95": float(quantiles[2].item()),
        "maximum": float(values.max().item()),
    }


def first_layer_contribution_diagnostics(
    model: HSIGNN,
    features: torch.Tensor,
    layout: FeatureLayout,
    device: torch.device,
    batch_size: int,
) -> dict:
    weight = model.predictor.first_stage_weight_matrix().detach()
    feature_mean = features.mean(dim=0)
    results: dict[str, dict] = {}
    mean_l2: dict[str, float] = {}
    centered_mean_l2: dict[str, float] = {}

    feature_groups = infer_feature_groups(model, layout)
    for group, feature_slice in feature_groups.items():
        group_weight = weight[:, feature_slice]
        raw_norms: list[torch.Tensor] = []
        centered_norms: list[torch.Tensor] = []
        for start in range(0, int(features.size(0)), batch_size):
            values = features[start : start + batch_size, feature_slice].to(
                device, non_blocking=True
            )
            centered = values - feature_mean[feature_slice].to(device)
            raw_norms.append(
                torch.linalg.vector_norm(values @ group_weight.T, dim=1).cpu()
            )
            centered_norms.append(
                torch.linalg.vector_norm(centered @ group_weight.T, dim=1).cpu()
            )
        raw = torch.cat(raw_norms)
        centered = torch.cat(centered_norms)
        mean_l2[group] = float(raw.mean().item())
        centered_mean_l2[group] = float(centered.mean().item())
        column_norms = torch.linalg.vector_norm(group_weight, dim=0).cpu()
        results[group] = {
            "dimensions": feature_slice.stop - feature_slice.start,
            "first_layer_weight_frobenius_norm": float(
                torch.linalg.vector_norm(group_weight).item()
            ),
            "first_layer_weight_column_norm": tensor_summary(column_norms),
            "raw_activation_contribution_l2": tensor_summary(raw),
            "mean_centered_activation_contribution_l2": tensor_summary(centered),
        }

    results["ratios_interaction_over_global"] = {
        "raw_activation_contribution_l2_mean": mean_l2["interaction"]
        / max(mean_l2["global"], np.finfo(np.float64).tiny),
        "mean_centered_activation_contribution_l2_mean": centered_mean_l2[
            "interaction"
        ]
        / max(centered_mean_l2["global"], np.finfo(np.float64).tiny),
    }
    if "rich_interaction" in mean_l2:
        results["ratios_rich_interaction_over_global"] = {
            "raw_activation_contribution_l2_mean": mean_l2["rich_interaction"]
            / max(mean_l2["global"], np.finfo(np.float64).tiny),
            "mean_centered_activation_contribution_l2_mean": centered_mean_l2[
                "rich_interaction"
            ]
            / max(centered_mean_l2["global"], np.finfo(np.float64).tiny),
        }
    return results


def gradient_sensitivity_diagnostics(
    model: HSIGNN,
    features: torch.Tensor,
    layout: FeatureLayout,
    device: torch.device,
    batch_size: int,
) -> dict:
    feature_mean = features.mean(dim=0).to(device)
    feature_groups = infer_feature_groups(model, layout)
    values: dict[str, dict[str, list[torch.Tensor]]] = {
        group: {"l2": [], "rms": [], "gradient_x_centered_input_l2": []}
        for group in feature_groups
    }
    absolute_gradient_sums = {group: 0.0 for group in feature_groups}
    gradient_counts = {group: 0 for group in feature_groups}

    for start in range(0, int(features.size(0)), batch_size):
        inputs = (
            features[start : start + batch_size]
            .to(device, non_blocking=True)
            .detach()
            .requires_grad_(True)
        )
        logits = model.predictor.predict_from_features(inputs)
        gradients = torch.autograd.grad(logits.sum(), inputs)[0]
        centered_inputs = inputs - feature_mean
        for group, feature_slice in feature_groups.items():
            group_gradients = gradients[:, feature_slice]
            dimensions = feature_slice.stop - feature_slice.start
            values[group]["l2"].append(
                torch.linalg.vector_norm(group_gradients, dim=1).detach().cpu()
            )
            values[group]["rms"].append(
                torch.sqrt(group_gradients.square().mean(dim=1)).detach().cpu()
            )
            gradient_x_input = (
                group_gradients * centered_inputs[:, feature_slice]
            )
            values[group]["gradient_x_centered_input_l2"].append(
                torch.linalg.vector_norm(gradient_x_input, dim=1).detach().cpu()
            )
            absolute_gradient_sums[group] += float(
                group_gradients.detach().abs().sum().item()
            )
            gradient_counts[group] += int(group_gradients.numel())
            if dimensions <= 0:
                raise RuntimeError("分支维数必须为正数")

    results: dict[str, dict] = {}
    group_means: dict[str, dict[str, float]] = {}
    for group in feature_groups:
        l2 = torch.cat(values[group]["l2"])
        rms = torch.cat(values[group]["rms"])
        gradient_x_input = torch.cat(
            values[group]["gradient_x_centered_input_l2"]
        )
        group_means[group] = {
            "l2": float(l2.mean().item()),
            "rms": float(rms.mean().item()),
            "gradient_x_centered_input_l2": float(gradient_x_input.mean().item()),
        }
        results[group] = {
            "gradient_l2": tensor_summary(l2),
            "gradient_rms_per_coordinate": tensor_summary(rms),
            "mean_absolute_gradient_per_coordinate": absolute_gradient_sums[group]
            / gradient_counts[group],
            "gradient_times_mean_centered_input_l2": tensor_summary(
                gradient_x_input
            ),
        }

    results["ratios_interaction_over_global"] = {
        name: group_means["interaction"][name]
        / max(group_means["global"][name], np.finfo(np.float64).tiny)
        for name in group_means["interaction"]
    }
    if "rich_interaction" in group_means:
        results["ratios_rich_interaction_over_global"] = {
            name: group_means["rich_interaction"][name]
            / max(group_means["global"][name], np.finfo(np.float64).tiny)
            for name in group_means["rich_interaction"]
        }
    return results


def write_metrics_csv(path: Path, records: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scenario",
                "repeat",
                *METRIC_NAMES,
                *[f"delta_{name}" for name in METRIC_NAMES],
                *IMPACT_NAMES,
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record["scenario"],
                    "" if record["repeat"] is None else record["repeat"],
                    *[record["metrics"][name] for name in METRIC_NAMES],
                    *[
                        record["delta_from_baseline"][name]
                        for name in METRIC_NAMES
                    ],
                    *[
                        record["prediction_impact"][name]
                        for name in IMPACT_NAMES
                    ],
                ]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--graph-cache", type=Path, default=config.DRUG_GRAPH_CACHE)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--threshold", type=float, default=config.THRESHOLD)
    parser.add_argument(
        "--shuffle-repeats",
        type=int,
        default=20,
        help="分别随机打乱每个分支的重复次数",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=20260915,
        help="分支随机打乱的独立随机种子，不改变模型参数",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=0,
        help="0表示诊断完整验证集；正数用于快速抽查",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size必须为正整数")
    if args.num_workers < 0:
        raise ValueError("--num-workers不能为负数")
    if args.shuffle_repeats < 1:
        raise ValueError("--shuffle-repeats必须为正整数")
    if args.max_batches < 0:
        raise ValueError("--max-batches不能为负数")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold必须位于[0, 1]区间")

    device = resolve_device(args.device)
    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"检查点不存在：{checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "model_kwargs" not in checkpoint or "model_state" not in checkpoint:
        raise KeyError("检查点缺少model_kwargs或model_state")
    model = HSIGNN(**checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    layout = infer_feature_layout(model)

    validation_csv, loader = build_validation_loader(args, device)
    features, labels_tensor, forward_logits = collect_validation_features(
        model=model,
        loader=loader,
        device=device,
        max_batches=args.max_batches,
    )
    if features.size(1) != layout.total_dim:
        raise RuntimeError(
            f"捕获到{features.size(1)}维特征，预期{layout.total_dim}维"
        )

    replay_logits = predict_logits(
        model.predictor, features, device, args.batch_size
    )
    replay_error = float((replay_logits - forward_logits).abs().max().item())
    if replay_error > 1e-5:
        raise RuntimeError(
            "捕获特征重新送入预测头后不能复现原始输出："
            f"max_abs_logit_error={replay_error:.3e}"
        )

    labels = labels_tensor.numpy().astype(np.int64)
    baseline_logits = replay_logits.numpy().astype(np.float64)
    baseline_metrics, baseline_probabilities = evaluate_logits(
        labels, baseline_logits, args.threshold
    )
    baseline_record = make_scenario_record(
        "baseline",
        baseline_metrics,
        baseline_probabilities,
        baseline_metrics,
        baseline_probabilities,
        args.threshold,
    )
    all_records = [baseline_record]
    deterministic_records: dict[str, dict] = {"baseline": baseline_record}
    deterministic_probabilities: dict[str, np.ndarray] = {
        "baseline": baseline_probabilities
    }
    feature_mean = features.mean(dim=0)
    feature_groups = infer_feature_groups(model, layout)

    for group, feature_slice in feature_groups.items():
        replacements = {
            f"zero_{group}": torch.zeros(feature_slice.stop - feature_slice.start),
            f"mean_{group}": feature_mean[feature_slice],
        }
        for scenario, replacement in replacements.items():
            modified = replace_feature_group(features, feature_slice, replacement)
            logits = predict_logits(
                model.predictor, modified, device, args.batch_size
            ).numpy()
            metrics, probabilities = evaluate_logits(labels, logits, args.threshold)
            record = make_scenario_record(
                scenario,
                metrics,
                probabilities,
                baseline_metrics,
                baseline_probabilities,
                args.threshold,
            )
            deterministic_records[scenario] = record
            deterministic_probabilities[scenario] = probabilities
            all_records.append(record)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.shuffle_seed)
    permutations = [
        torch.randperm(features.size(0), generator=generator)
        for _ in range(args.shuffle_repeats)
    ]
    shuffled_summaries: dict[str, dict] = {}
    for group, feature_slice in feature_groups.items():
        records: list[dict] = []
        for repeat, permutation in enumerate(permutations, start=1):
            modified = replace_feature_group(
                features,
                feature_slice,
                features[permutation, feature_slice],
            )
            logits = predict_logits(
                model.predictor, modified, device, args.batch_size
            ).numpy()
            metrics, probabilities = evaluate_logits(labels, logits, args.threshold)
            record = make_scenario_record(
                f"shuffle_{group}",
                metrics,
                probabilities,
                baseline_metrics,
                baseline_probabilities,
                args.threshold,
                repeat=repeat,
            )
            records.append(record)
            all_records.append(record)
        shuffled_summaries[f"shuffle_{group}"] = summarize_repeated_records(records)

    first_layer = first_layer_contribution_diagnostics(
        model, features, layout, device, args.batch_size
    )
    gradient_sensitivity = gradient_sensitivity_diagnostics(
        model, features, layout, device, args.batch_size
    )
    gated_fusion = gated_fusion_diagnostics(
        model, features, device, args.batch_size
    )

    payload = {
        "schema_version": 3,
        "checkpoint": str(checkpoint_path),
        "checkpoint_variant": checkpoint.get("variant", model.variant.key),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_seed": checkpoint.get("seed"),
        "split": "validation",
        "validation_csv": str(validation_csv),
        "evaluated_pairs": int(features.size(0)),
        "max_batches": args.max_batches,
        "decision_threshold": args.threshold,
        "shuffle_seed": args.shuffle_seed,
        "shuffle_repeats": args.shuffle_repeats,
        "feature_layout": layout.to_dict(),
        "feature_groups": feature_groups_to_dict(feature_groups),
        "predictor_replay_max_absolute_logit_error": replay_error,
        "deterministic_scenarios": deterministic_records,
        "shuffled_scenarios": shuffled_summaries,
        "first_layer_contribution": first_layer,
        "gradient_sensitivity": gradient_sensitivity,
        "gated_fusion": gated_fusion,
        "method_notes": [
            "本脚本只读取验证集，不读取测试集，也不更新模型参数。",
            "zero_*将指定分支置零；mean_*以验证集该分支逐维均值替换。",
            "shuffle_*在样本间整体打乱指定分支，保留该分支边缘分布但破坏其与标签及另一分支的对应关系。",
            "第一阶段贡献范数不包含偏置；中心化贡献以验证集逐维均值为参照。门控模型将交互头首层、全局头首层和门控线性层拼为统一诊断矩阵，因此该项只作为结构尺度参考。",
            "梯度敏感度是检查点在当前验证样本处的局部量，不能单独证明因果贡献。",
            "丰富交互模型的interaction_statistics与rich_interaction彼此不重叠，但二者都包含在整体interaction中，因此不能再与interaction贡献相加。",
            "gated_fusion汇总直接来自真实门控重放路径，可用于检查门控是否接近0或1，以及交互残差相对全局logit的实际尺度。",
        ],
    }

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else checkpoint_path.parent.parent / "branch_diagnostics"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "validation_branch_contribution.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_metrics_csv(output_dir / "validation_branch_metrics.csv", all_records)

    prediction_path = output_dir / "validation_branch_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        scenario_names = list(deterministic_probabilities)
        writer.writerow(["label", *[f"{name}_probability" for name in scenario_names]])
        writer.writerows(
            zip(
                labels.tolist(),
                *[deterministic_probabilities[name].tolist() for name in scenario_names],
            )
        )

    print(f"Validation pairs: {features.size(0)}")
    print(
        f"Baseline | loss={baseline_metrics['loss']:.4f}, "
        f"AUC={baseline_metrics['auc']:.4f}, "
        f"PR-AUC={baseline_metrics['auprc']:.4f}"
    )
    for group in feature_groups:
        mean_record = deterministic_records[f"mean_{group}"]
        shuffled = shuffled_summaries[f"shuffle_{group}"]
        print(
            f"Remove {group:11s} (mean replacement) | "
            f"delta AUC={mean_record['delta_from_baseline']['auc']:+.4f}, "
            f"delta PR-AUC={mean_record['delta_from_baseline']['auprc']:+.4f}"
        )
        print(
            f"Shuffle {group:10s} ({args.shuffle_repeats}x) | "
            f"mean delta AUC="
            f"{shuffled['delta_from_baseline']['auc']['mean']:+.4f}, "
            f"mean delta PR-AUC="
            f"{shuffled['delta_from_baseline']['auprc']['mean']:+.4f}"
        )
    print(
        "First-layer centered contribution ratio (interaction/global): "
        f"{first_layer['ratios_interaction_over_global']['mean_centered_activation_contribution_l2_mean']:.4f}"
    )
    print(
        "Gradient x centered-input ratio (interaction/global): "
        f"{gradient_sensitivity['ratios_interaction_over_global']['gradient_x_centered_input_l2']:.4f}"
    )
    if gated_fusion is not None:
        residual_to_global = (
            gated_fusion["mean_absolute_gated_interaction_residual_logit"]
            / max(
                gated_fusion["mean_absolute_global_logit"],
                np.finfo(np.float64).tiny,
            )
        )
        print(
            "Gated fusion | "
            f"gate mean={gated_fusion['gate']['mean']:.4f}, "
            "|residual|/|global|="
            f"{residual_to_global:.4f}"
        )
    print(f"诊断结果：{output_dir}")


if __name__ == "__main__":
    main()
