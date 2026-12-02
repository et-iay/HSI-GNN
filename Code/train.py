"""训练完整HSI-GNN或任一消融变体。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

import config
from dataloader import build_dataloaders
from graph_setup import build_graph_cache
from metrics import compute_metrics, find_optimal_threshold
from model import HSIGNN
from profiles import get_profile, normalize_profile
from variants import get_variant, normalize_variant
from visualization import plot_training_history


def set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了CUDA设备，但当前PyTorch检测不到CUDA")
    return device


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(device: torch.device, enabled: bool):
    # CPU上无条件禁用AMP，避免旧实现中把CUDA autocast用于CPU。
    return torch.autocast(device_type=device.type, enabled=enabled)


def compose_training_objective(
    primary_loss: torch.Tensor,
    global_aux_loss: torch.Tensor | None,
    interaction_aux_loss: torch.Tensor | None,
    auxiliary_branch_supervision: bool,
    aux_global_loss_weight: float,
    aux_interaction_loss_weight: float,
) -> torch.Tensor:
    """组合主任务与分支辅助损失；验证阶段只返回主损失。"""
    if not auxiliary_branch_supervision:
        return primary_loss
    if global_aux_loss is None or interaction_aux_loss is None:
        raise ValueError("启用分支辅助监督时必须提供两个分支损失")
    return (
        primary_loss
        + aux_global_loss_weight * global_aux_loss
        + aux_interaction_loss_weight * interaction_aux_loss
    )


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
    amp_enabled: bool,
    optimizer: AdamW | None = None,
    scaler=None,
    grad_clip_norm: float = 1.0,
    description: str = "Evaluation",
    auxiliary_branch_supervision: bool = False,
    aux_global_loss_weight: float = 0.0,
    aux_interaction_loss_weight: float = 0.0,
) -> tuple[
    float,
    dict[str, float],
    np.ndarray,
    np.ndarray,
    int,
    dict,
]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    valid_samples = 0
    skipped_batches = 0
    primary_loss_total = 0.0
    global_aux_loss_total = 0.0
    interaction_aux_loss_total = 0.0
    all_labels: list[float] = []
    all_probabilities: list[float] = []
    all_global_probabilities: list[float] = []
    all_interaction_probabilities: list[float] = []
    all_gate_values: list[float] = []
    variant_spec = getattr(model, "variant", None)
    gated_fusion = bool(
        getattr(variant_spec, "gated_residual_fusion", False)
    )
    branch_outputs_enabled = bool(
        gated_fusion
        or getattr(variant_spec, "auxiliary_branch_supervision", False)
    )
    if auxiliary_branch_supervision and not branch_outputs_enabled:
        raise ValueError("分支辅助监督要求模型提供全局与交互分支输出")

    progress = tqdm(loader, desc=description, leave=False, ncols=105)
    grad_context = torch.enable_grad if training else torch.no_grad
    with grad_context():
        for batch_a, batch_b, labels in progress:
            batch_a = batch_a.to(device, non_blocking=True)
            batch_b = batch_b.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp_enabled):
                prediction = model(
                    batch_a,
                    batch_b,
                    return_branch_outputs=branch_outputs_enabled,
                )
                if branch_outputs_enabled:
                    logits, branch_outputs = prediction
                    if branch_outputs is None:
                        raise RuntimeError("启用分支分析的变体没有返回分支输出")
                else:
                    logits = prediction
                    branch_outputs = None

                primary_loss = criterion(logits, labels)
                loss = primary_loss
                if branch_outputs_enabled:
                    global_aux_loss = criterion(
                        branch_outputs["global_logits"], labels
                    )
                    interaction_aux_loss = criterion(
                        branch_outputs["interaction_logits"], labels
                    )
                    loss = compose_training_objective(
                        primary_loss=primary_loss,
                        global_aux_loss=global_aux_loss,
                        interaction_aux_loss=interaction_aux_loss,
                        auxiliary_branch_supervision=(
                            training and auxiliary_branch_supervision
                        ),
                        aux_global_loss_weight=aux_global_loss_weight,
                        aux_interaction_loss_weight=aux_interaction_loss_weight,
                    )

            if not torch.isfinite(loss):
                skipped_batches += 1
                if training:
                    optimizer.zero_grad(set_to_none=True)
                continue

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()

            batch_size = int(labels.numel())
            total_loss += float(loss.item()) * batch_size
            primary_loss_total += float(primary_loss.item()) * batch_size
            if branch_outputs_enabled:
                global_aux_loss_total += float(global_aux_loss.item()) * batch_size
                interaction_aux_loss_total += (
                    float(interaction_aux_loss.item()) * batch_size
                )
            valid_samples += batch_size
            all_labels.extend(labels.detach().cpu().tolist())
            all_probabilities.extend(logits.detach().sigmoid().float().cpu().tolist())
            if branch_outputs_enabled:
                all_global_probabilities.extend(
                    branch_outputs["global_logits"]
                    .detach()
                    .sigmoid()
                    .float()
                    .cpu()
                    .tolist()
                )
                all_interaction_probabilities.extend(
                    branch_outputs["interaction_logits"]
                    .detach()
                    .sigmoid()
                    .float()
                    .cpu()
                    .tolist()
                )
                if gated_fusion:
                    all_gate_values.extend(
                        branch_outputs["gate"].detach().float().cpu().tolist()
                    )
            progress.set_postfix(loss=f"{loss.item():.4f}")

    if valid_samples == 0:
        raise RuntimeError(f"{description}没有产生任何有效批次")
    labels_array = np.asarray(all_labels, dtype=np.int64)
    probabilities_array = np.asarray(all_probabilities, dtype=np.float64)
    metrics = compute_metrics(labels_array, probabilities_array, threshold)
    details: dict = {
        "objective_loss": total_loss / valid_samples,
        "primary_loss": primary_loss_total / valid_samples,
        "auxiliary_branch_supervision": bool(
            training and auxiliary_branch_supervision
        ),
        "aux_global_loss_weight": float(
            aux_global_loss_weight
            if training and auxiliary_branch_supervision
            else 0.0
        ),
        "aux_interaction_loss_weight": float(
            aux_interaction_loss_weight
            if training and auxiliary_branch_supervision
            else 0.0
        ),
        "global_aux_loss": None,
        "interaction_aux_loss": None,
        "global_metrics": None,
        "interaction_metrics": None,
        "gate": None,
    }
    if branch_outputs_enabled:
        global_probabilities = np.asarray(
            all_global_probabilities, dtype=np.float64
        )
        interaction_probabilities = np.asarray(
            all_interaction_probabilities, dtype=np.float64
        )
        details.update(
            {
                "global_aux_loss": global_aux_loss_total / valid_samples,
                "interaction_aux_loss": (
                    interaction_aux_loss_total / valid_samples
                ),
                "global_metrics": compute_metrics(
                    labels_array, global_probabilities, threshold
                ),
                "interaction_metrics": compute_metrics(
                    labels_array, interaction_probabilities, threshold
                ),
            }
        )
        if gated_fusion:
            gate_values = np.asarray(all_gate_values, dtype=np.float64)
            details["gate"] = {
                "mean": float(gate_values.mean()),
                "sample_std": float(gate_values.std(ddof=1))
                if gate_values.size > 1
                else 0.0,
                "minimum": float(gate_values.min()),
                "maximum": float(gate_values.max()),
            }
    return (
        total_loss / valid_samples,
        metrics,
        labels_array,
        probabilities_array,
        skipped_batches,
        details,
    )


def write_history(history: dict[str, list[float]], path: Path) -> None:
    keys = list(history)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *keys])
        for epoch in range(len(history[keys[0]])):
            writer.writerow([epoch + 1, *[history[key][epoch] for key in keys]])


def validation_selection_score(
    metrics: dict[str, float], selection_metric: str
) -> float:
    if selection_metric == "auc":
        score = metrics["auc"]
    elif selection_metric == "auprc":
        score = metrics["auprc"]
    elif selection_metric == "auc_auprc_mean":
        score = 0.5 * (metrics["auc"] + metrics["auprc"])
    else:
        raise ValueError(f"未知模型选择指标：{selection_metric}")
    return float(score)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default=config.DEFAULT_VARIANT)
    parser.add_argument(
        "--profile",
        default=config.DEFAULT_PROFILE,
        help="固定为已采纳的C3配置；保留该参数以兼容原运行命令",
    )
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--graph-cache", type=Path, default=config.DRUG_GRAPH_CACHE)
    parser.add_argument("--output-root", type=Path, default=config.RESULTS_ROOT)
    parser.add_argument(
        "--run-name",
        default=None,
        help="可选的输出目录标签，用于区分同一种子下的不同调参配置",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--learning-rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--lr-factor", type=float, default=config.LR_FACTOR)
    parser.add_argument("--lr-patience", type=int, default=config.LR_PATIENCE)
    parser.add_argument(
        "--min-learning-rate", type=float, default=config.MIN_LEARNING_RATE
    )
    parser.add_argument(
        "--selection-metric",
        choices=("auc", "auprc", "auc_auprc_mean"),
        default=config.SELECTION_METRIC,
    )
    parser.add_argument(
        "--early-stopping",
        action=argparse.BooleanOptionalAction,
        default=config.EARLY_STOPPING,
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=config.EARLY_STOPPING_PATIENCE,
    )
    parser.add_argument(
        "--early-stopping-min-epochs",
        type=int,
        default=config.EARLY_STOPPING_MIN_EPOCHS,
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=config.EARLY_STOPPING_MIN_DELTA,
    )
    parser.add_argument("--threshold", type=float, default=config.THRESHOLD)
    parser.add_argument(
        "--threshold-mode",
        choices=("fixed", "val_f1", "val_accuracy", "val_acc_f1_mean"),
        default=config.THRESHOLD_MODE,
        help="固定阈值，或仅根据最佳检查点的验证集预测选择测试阈值",
    )
    parser.add_argument("--hidden-channels", type=int, default=config.HIDDEN_CHANNELS)
    parser.add_argument("--pool-ratio", type=float, default=config.POOL_RATIO)
    parser.add_argument("--top-t", type=int, default=config.TOP_T)
    parser.add_argument(
        "--branch-channels",
        type=int,
        default=config.BRANCH_CHANNELS,
        help="V4直接拼接消融中轻量辅助头的隐藏维数",
    )
    parser.add_argument(
        "--rich-interaction-channels",
        type=int,
        default=config.RICH_INTERACTION_CHANNELS,
        help="注意力加权子结构对内容的投影维数",
    )
    parser.add_argument("--mlp-hidden1", type=int, default=config.MLP_HIDDEN1)
    parser.add_argument("--mlp-hidden2", type=int, default=config.MLP_HIDDEN2)
    parser.add_argument(
        "--encoder-dropout", type=float, default=config.ENCODER_DROPOUT
    )
    parser.add_argument(
        "--attention-dropout", type=float, default=config.ATTENTION_DROPOUT
    )
    parser.add_argument(
        "--attention-temperature",
        type=float,
        default=config.ATTENTION_TEMPERATURE,
        help="L2归一化Q/K余弦分数的Softmax温度，必须大于0",
    )
    parser.add_argument("--dropout", type=float, default=config.DROPOUT)
    parser.add_argument(
        "--normalization",
        choices=("batch", "graph"),
        default=config.NORMALIZATION,
    )
    parser.add_argument("--edge-dropout", type=float, default=config.EDGE_DROPOUT)
    parser.add_argument("--grad-clip", type=float, default=config.GRAD_CLIP_NORM)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=config.USE_AMP,
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--rebuild-graphs",
        action="store_true",
        help="忽略已有缓存并用新38维定义重新构图",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.profile = normalize_profile(args.profile)
    profile = get_profile(args.profile)
    args.gate_initial_bias = profile.gate_initial_bias
    args.aux_global_loss_weight = profile.aux_global_loss_weight
    args.aux_interaction_loss_weight = profile.aux_interaction_loss_weight
    args.rich_pair_weight_mode = profile.rich_pair_weight_mode
    if not 0.0 < args.lr_factor < 1.0:
        raise ValueError("--lr-factor必须位于(0, 1)区间")
    if args.lr_patience < 0:
        raise ValueError("--lr-patience不能为负数")
    if args.min_learning_rate < 0.0:
        raise ValueError("--min-learning-rate不能为负数")
    if args.early_stopping_patience < 1:
        raise ValueError("--early-stopping-patience必须为正整数")
    if args.early_stopping_min_epochs < 1:
        raise ValueError("--early-stopping-min-epochs必须为正整数")
    if args.early_stopping_min_delta < 0.0:
        raise ValueError("--early-stopping-min-delta不能为负数")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("--threshold必须位于[0, 1]区间")
    if args.attention_temperature <= 0.0:
        raise ValueError("--attention-temperature必须为正数")
    if args.branch_channels < 1:
        raise ValueError("--branch-channels必须为正整数")
    if args.rich_interaction_channels < 2:
        raise ValueError("--rich-interaction-channels必须至少为2")
    if not math.isfinite(args.gate_initial_bias):
        raise ValueError("--gate-initial-bias必须是有限数")
    if args.aux_global_loss_weight < 0.0:
        raise ValueError("--aux-global-loss-weight不能为负数")
    if args.aux_interaction_loss_weight < 0.0:
        raise ValueError("--aux-interaction-loss-weight不能为负数")
    if args.run_name is not None:
        args.run_name = args.run_name.strip() or None
        if args.run_name is not None and any(
            separator in args.run_name for separator in ("/", "\\")
        ):
            raise ValueError("--run-name不能包含路径分隔符")
    args.variant = normalize_variant(args.variant)
    variant = get_variant(args.variant)
    auxiliary_supervision_enabled = bool(
        variant.auxiliary_branch_supervision
        and (
            args.aux_global_loss_weight > 0.0
            or args.aux_interaction_loss_weight > 0.0
        )
    )
    if (
        variant.auxiliary_branch_supervision
        and (
            args.aux_global_loss_weight == 0.0
            and args.aux_interaction_loss_weight == 0.0
        )
    ):
        raise ValueError("启用辅助监督的模型至少需要一个非零分支损失权重")
    data_dir = args.data_dir.resolve()
    graph_cache = args.graph_cache.resolve()
    output_root = args.output_root.resolve()
    device = resolve_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    set_seed(args.seed, args.deterministic)

    required_csv = {
        "train": data_dir / "train.csv",
        "validation": data_dir / "val.csv",
        "test": data_dir / "test.csv",
        "drug_info": data_dir / "drug_info.csv",
    }
    missing_files = [str(path) for path in required_csv.values() if not path.exists()]
    if missing_files:
        raise FileNotFoundError("缺少数据文件：\n" + "\n".join(missing_files))

    if args.rebuild_graphs or not graph_cache.exists():
        print("正在用新的38维原子特征生成图缓存……")
        build_graph_cache(required_csv["drug_info"], graph_cache)

    run_labels: list[str] = []
    run_labels.append(args.profile)
    if args.run_name:
        run_labels.append(args.run_name.strip())
    run_directory = f"seed_{args.seed}"
    if run_labels:
        run_directory += "__" + "__".join(run_labels)
    experiment_dir = (
        output_root / f"{variant.experiment_id}_{variant.key}" / run_directory
    )
    model_dir = experiment_dir / "models"
    log_dir = experiment_dir / "logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"Experiment : {variant.experiment_id} — {variant.display_name}")
    print(f"Profile    : {profile.display_name} ({args.profile})")
    print(f"Seed       : {args.seed}")
    print(f"Device     : {device}")
    print(f"AMP        : {amp_enabled}")
    print(
        f"Optimizer  : AdamW(lr={args.learning_rate:.2e}, "
        f"weight_decay={args.weight_decay:.2e})"
    )
    print(
        f"Selection  : {args.selection_metric}; "
        f"early_stopping={args.early_stopping}"
    )
    print(
        f"Regularize : encoder={args.encoder_dropout:.2f}, "
        f"attention={args.attention_dropout:.2f}, head={args.dropout:.2f}, "
        f"edge={args.edge_dropout:.2f}"
    )
    print(
        "Attention  : L2-normalized Q/K, "
        f"temperature={args.attention_temperature:g}"
    )
    if variant.gated_residual_fusion:
        interaction_description = (
            f"rich_channels={args.rich_interaction_channels}"
            if variant.rich_substructure_interaction
            else "rich_pair_encoding=disabled"
        )
        print(
            "Fusion     : gated residual logit fusion, "
            f"gate_bias={args.gate_initial_bias:g}; "
            f"{interaction_description}"
        )
        if variant.rich_substructure_interaction:
            print(f"Rich pairs : {args.rich_pair_weight_mode}")
        if auxiliary_supervision_enabled:
            print(
                "Auxiliary  : global="
                f"{args.aux_global_loss_weight:g}, interaction="
                f"{args.aux_interaction_loss_weight:g}"
            )
        else:
            print("Auxiliary  : disabled")
    elif variant.auxiliary_branch_supervision:
        print(
            "Fusion     : direct concatenation MLP with lightweight "
            "auxiliary branch heads"
        )
        if variant.rich_substructure_interaction:
            print(f"Rich pairs : {args.rich_pair_weight_mode}")
        if auxiliary_supervision_enabled:
            print(
                "Auxiliary  : global="
                f"{args.aux_global_loss_weight:g}, interaction="
                f"{args.aux_interaction_loss_weight:g}"
            )
        else:
            print("Auxiliary  : disabled")
    print(f"Threshold  : {args.threshold_mode}")
    print(f"Data       : {data_dir}")
    print(f"Output     : {experiment_dir}")
    print("=" * 72)

    train_loader, val_loader, test_loader = build_dataloaders(
        train_csv=required_csv["train"],
        val_csv=required_csv["validation"],
        test_csv=required_csv["test"],
        graph_cache=graph_cache,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        pin_memory=device.type == "cuda",
    )
    print(
        f"Samples    : train={len(train_loader.dataset)}, "
        f"val={len(val_loader.dataset)}, test={len(test_loader.dataset)}"
    )

    model_kwargs = {
        "in_channels": config.IN_CHANNELS,
        "hidden_channels": args.hidden_channels,
        "pool_ratio": args.pool_ratio,
        "top_t": args.top_t,
        "branch_channels": args.branch_channels,
        "rich_interaction_channels": args.rich_interaction_channels,
        "rich_pair_weight_mode": args.rich_pair_weight_mode,
        "gate_initial_bias": args.gate_initial_bias,
        "mlp_hidden1": args.mlp_hidden1,
        "mlp_hidden2": args.mlp_hidden2,
        "dropout": args.dropout,
        "encoder_dropout": args.encoder_dropout,
        "attention_dropout": args.attention_dropout,
        "attention_temperature": args.attention_temperature,
        "normalization": args.normalization,
        "edge_dropout": args.edge_dropout,
        "variant": args.variant,
    }
    model = HSIGNN(**model_kwargs).to(device)
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    print(f"Parameters : {parameter_count:,}")
    total_feature_channels = (
        model.predictor.predictor_interaction_channels
        + model.predictor.predictor_global_channels
    )
    print(
        "Features   : "
        f"interaction={model.predictor.predictor_interaction_channels}, "
        f"global={model.predictor.predictor_global_channels}, "
        f"total={total_feature_channels}"
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=args.lr_factor,
        patience=args.lr_patience,
        threshold=args.early_stopping_min_delta,
        threshold_mode="abs",
        min_lr=args.min_learning_rate,
    )
    scaler = make_scaler(amp_enabled)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_auc": [],
        "val_auc": [],
        "train_auprc": [],
        "val_auprc": [],
        "train_acc": [],
        "val_acc": [],
        "train_f1": [],
        "val_f1": [],
        "selection_score": [],
        "learning_rate": [],
    }
    branch_outputs_enabled = bool(
        variant.gated_residual_fusion
        or variant.auxiliary_branch_supervision
    )
    if branch_outputs_enabled:
        history.update(
            {
                "train_primary_loss": [],
                "train_global_aux_loss": [],
                "train_interaction_aux_loss": [],
            }
        )
    if variant.gated_residual_fusion:
        history.update({"train_gate_mean": [], "val_gate_mean": []})
    best_selection_score = -math.inf
    epochs_without_improvement = 0
    checkpoint_written = False
    best_checkpoint = model_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        current_learning_rate = float(optimizer.param_groups[0]["lr"])
        (
            train_loss,
            train_metrics,
            _,
            _,
            train_skipped,
            train_details,
        ) = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            threshold=args.threshold,
            amp_enabled=amp_enabled,
            optimizer=optimizer,
            scaler=scaler,
            grad_clip_norm=args.grad_clip,
            description=f"Epoch {epoch:03d} Train",
            auxiliary_branch_supervision=(
                auxiliary_supervision_enabled
            ),
            aux_global_loss_weight=args.aux_global_loss_weight,
            aux_interaction_loss_weight=args.aux_interaction_loss_weight,
        )
        (
            val_loss,
            val_metrics,
            _,
            _,
            val_skipped,
            val_details,
        ) = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=args.threshold,
            amp_enabled=amp_enabled,
            description=f"Epoch {epoch:03d} Val",
        )
        selection_score = validation_selection_score(
            val_metrics, args.selection_metric
        )
        if not math.isfinite(selection_score):
            raise RuntimeError(
                f"第{epoch}轮的验证选择指标不是有限值：{selection_score}"
            )
        scheduler.step(selection_score)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        for metric_name in ("auc", "auprc", "acc", "f1"):
            history[f"train_{metric_name}"].append(train_metrics[metric_name])
            history[f"val_{metric_name}"].append(val_metrics[metric_name])
        history["selection_score"].append(selection_score)
        history["learning_rate"].append(current_learning_rate)
        if branch_outputs_enabled:
            history["train_primary_loss"].append(train_details["primary_loss"])
            history["train_global_aux_loss"].append(
                train_details["global_aux_loss"]
            )
            history["train_interaction_aux_loss"].append(
                train_details["interaction_aux_loss"]
            )
        if variant.gated_residual_fusion:
            history["train_gate_mean"].append(train_details["gate"]["mean"])
            history["val_gate_mean"].append(val_details["gate"]["mean"])

        elapsed = time.perf_counter() - started
        print(
            f"Epoch {epoch:03d}/{args.epochs} ({elapsed:.1f}s) | "
            f"train loss={train_loss:.4f}, AUC={train_metrics['auc']:.4f}, "
            f"PR-AUC={train_metrics['auprc']:.4f} | "
            f"val loss={val_loss:.4f}, AUC={val_metrics['auc']:.4f}, "
            f"PR-AUC={val_metrics['auprc']:.4f}, select={selection_score:.4f} | "
            f"lr={current_learning_rate:.2e}"
        )
        if branch_outputs_enabled:
            branch_message = (
                "  Branches: "
                f"main={train_details['primary_loss']:.4f}, "
                f"global={train_details['global_aux_loss']:.4f}, "
                f"interaction={train_details['interaction_aux_loss']:.4f}"
            )
            if variant.gated_residual_fusion:
                branch_message += (
                    f", gate(train/val)={train_details['gate']['mean']:.4f}/"
                    f"{val_details['gate']['mean']:.4f}"
                )
            print(branch_message)
        if train_skipped or val_skipped:
            print(
                f"  Non-finite batches skipped: train={train_skipped}, val={val_skipped}"
            )

        improved = (
            selection_score
            > best_selection_score + args.early_stopping_min_delta
        )
        if improved:
            best_selection_score = selection_score
            epochs_without_improvement = 0
            torch.save(
                {
                    "checkpoint_schema_version": 6,
                    "epoch": epoch,
                    "variant": args.variant,
                    "variant_id": variant.experiment_id,
                    "profile": args.profile,
                    "model_kwargs": model_kwargs,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "selection_metric": args.selection_metric,
                    "best_selection_score": best_selection_score,
                    "best_val_auc": float(val_metrics["auc"]),
                    "best_val_auprc": float(val_metrics["auprc"]),
                    "auxiliary_loss_weights": {
                        "global": float(args.aux_global_loss_weight)
                        if auxiliary_supervision_enabled
                        else 0.0,
                        "interaction": float(args.aux_interaction_loss_weight)
                        if auxiliary_supervision_enabled
                        else 0.0,
                    },
                    "seed": args.seed,
                },
                best_checkpoint,
            )
            checkpoint_written = True
        else:
            epochs_without_improvement += 1

        if (
            args.early_stopping
            and epoch >= args.early_stopping_min_epochs
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(
                f"Early stopping at epoch {epoch}: "
                f"{args.selection_metric}连续{epochs_without_improvement}轮未显著提升"
            )
            break

    if not checkpoint_written:
        raise RuntimeError("训练期间没有产生有效的最优模型")
    checkpoint = torch.load(best_checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    (
        best_val_loss,
        best_val_metrics,
        best_val_labels,
        best_val_probabilities,
        best_val_skipped,
        best_val_details,
    ) = run_epoch(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        threshold=args.threshold,
        amp_enabled=amp_enabled,
        description="Best checkpoint validation",
    )
    decision_threshold = float(args.threshold)
    threshold_objective = None
    threshold_objective_value = None
    if args.threshold_mode != "fixed":
        threshold_objective = args.threshold_mode.removeprefix("val_")
        decision_threshold, threshold_objective_value = find_optimal_threshold(
            best_val_labels,
            best_val_probabilities,
            objective=threshold_objective,
            reference_threshold=args.threshold,
        )
        print(
            f"Validation-selected threshold: {decision_threshold:.6f} "
            f"({threshold_objective}={threshold_objective_value:.4f})"
        )

    (
        test_loss,
        test_metrics,
        test_labels,
        test_probabilities,
        test_skipped,
        test_details,
    ) = run_epoch(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        threshold=decision_threshold,
        amp_enabled=amp_enabled,
        description="Test",
    )
    fixed_threshold_metrics = compute_metrics(
        test_labels, test_probabilities, threshold=args.threshold
    )

    metrics_payload = {
        "variant": args.variant,
        "variant_id": variant.experiment_id,
        "display_name": variant.display_name,
        "checkpoint_schema_version": int(
            checkpoint.get("checkpoint_schema_version", 1)
        ),
        "seed": args.seed,
        "profile": args.profile,
        "profile_display_name": profile.display_name,
        "run_name": args.run_name,
        "best_epoch": int(checkpoint["epoch"]),
        "selection_metric": checkpoint["selection_metric"],
        "best_selection_score": float(checkpoint["best_selection_score"]),
        "best_val_auc": float(checkpoint["best_val_auc"]),
        "best_val_auprc": float(checkpoint["best_val_auprc"]),
        "best_checkpoint_validation_loss": float(best_val_loss),
        "best_checkpoint_validation_metrics_at_fixed_threshold": {
            key: float(value) for key, value in best_val_metrics.items()
        },
        "skipped_best_validation_batches": int(best_val_skipped),
        "threshold_mode": args.threshold_mode,
        "decision_threshold": decision_threshold,
        "threshold_objective": threshold_objective,
        "threshold_objective_value_on_validation": threshold_objective_value,
        "reference_threshold": float(args.threshold),
        "test_loss": float(test_loss),
        **{key: float(value) for key, value in test_metrics.items()},
        "test_metrics_at_reference_threshold": {
            key: float(value) for key, value in fixed_threshold_metrics.items()
        },
        "skipped_test_batches": int(test_skipped),
        "trainable_parameter_count": int(parameter_count),
        "feature_dimensions": {
            "interaction": int(model.predictor.predictor_interaction_channels),
            "global": int(model.predictor.predictor_global_channels),
            "total": int(total_feature_channels),
        },
    }
    if variant.gated_residual_fusion:
        metrics_payload["gated_fusion"] = {
            "formula": "global_logits + gate * interaction_logits",
            "gate_initial_bias": float(args.gate_initial_bias),
            "rich_pair_weight_mode": args.rich_pair_weight_mode,
            "auxiliary_branch_supervision": bool(
                auxiliary_supervision_enabled
            ),
            "auxiliary_loss_weights": checkpoint.get(
                "auxiliary_loss_weights",
                {"global": 0.0, "interaction": 0.0},
            ),
            "validation": best_val_details,
            "test": test_details,
        }
    elif variant.auxiliary_branch_supervision:
        metrics_payload["direct_fusion"] = {
            "formula": "MLP([interaction_features, global_features])",
            "rich_pair_weight_mode": args.rich_pair_weight_mode,
            "auxiliary_branch_supervision": bool(
                auxiliary_supervision_enabled
            ),
            "auxiliary_loss_weights": checkpoint.get(
                "auxiliary_loss_weights",
                {"global": 0.0, "interaction": 0.0},
            ),
            "validation": best_val_details,
            "test": test_details,
        }
    (log_dir / "test_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (log_dir / "test_predictions.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "probability", "prediction"])
        writer.writerows(
            zip(
                test_labels.tolist(),
                test_probabilities.tolist(),
                (test_probabilities >= decision_threshold).astype(np.int64).tolist(),
            )
        )

    serializable_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    (log_dir / "run_config.json").write_text(
        json.dumps(serializable_args, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_history(history, log_dir / "training_history.csv")
    plot_training_history(history, log_dir)

    print("-" * 72)
    print(
        f"Test (threshold={decision_threshold:.6f}) | "
        f"loss={test_loss:.4f}, AUC={test_metrics['auc']:.4f}, "
        f"PR-AUC={test_metrics['auprc']:.4f}, ACC={test_metrics['acc']:.4f}, "
        f"F1={test_metrics['f1']:.4f}"
    )
    print(f"Best checkpoint: {best_checkpoint}")


if __name__ == "__main__":
    main()
