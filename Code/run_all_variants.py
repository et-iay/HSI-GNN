"""按“正式变体 × 随机种子”顺序运行四组实验，随后汇总绘图。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import config
from profiles import normalize_profile
from variants import DEFAULT_ABLATION_VARIANTS, normalize_variant


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variants", nargs="+", default=list(DEFAULT_ABLATION_VARIANTS)
    )
    parser.add_argument("--profile", default=config.DEFAULT_PROFILE)
    parser.add_argument("--seeds", nargs="+", type=int, default=[config.SEED])
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--graph-cache", type=Path, default=config.DRUG_GRAPH_CACHE)
    parser.add_argument("--output-root", type=Path, default=config.RESULTS_ROOT)
    parser.add_argument("--run-name", default=None)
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
    )
    parser.add_argument("--pool-ratio", type=float, default=config.POOL_RATIO)
    parser.add_argument("--top-t", type=int, default=config.TOP_T)
    parser.add_argument(
        "--branch-channels", type=int, default=config.BRANCH_CHANNELS
    )
    parser.add_argument(
        "--rich-interaction-channels",
        type=int,
        default=config.RICH_INTERACTION_CHANNELS,
    )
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
    )
    parser.add_argument("--dropout", type=float, default=config.DROPOUT)
    parser.add_argument(
        "--normalization",
        choices=("batch", "graph"),
        default=config.NORMALIZATION,
    )
    parser.add_argument("--edge-dropout", type=float, default=config.EDGE_DROPOUT)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    variants = [normalize_variant(item) for item in args.variants]
    profile = normalize_profile(args.profile)
    failures: list[tuple[str, int]] = []

    for variant in variants:
        for seed in args.seeds:
            command = [
                sys.executable,
                str(script_dir / "train.py"),
                "--variant",
                variant,
                "--profile",
                profile,
                "--seed",
                str(seed),
                "--data-dir",
                str(args.data_dir),
                "--graph-cache",
                str(args.graph_cache),
                "--output-root",
                str(args.output_root),
                "--device",
                args.device,
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--num-workers",
                str(args.num_workers),
                "--learning-rate",
                str(args.learning_rate),
                "--weight-decay",
                str(args.weight_decay),
                "--lr-factor",
                str(args.lr_factor),
                "--lr-patience",
                str(args.lr_patience),
                "--min-learning-rate",
                str(args.min_learning_rate),
                "--selection-metric",
                args.selection_metric,
                "--early-stopping-patience",
                str(args.early_stopping_patience),
                "--early-stopping-min-epochs",
                str(args.early_stopping_min_epochs),
                "--early-stopping-min-delta",
                str(args.early_stopping_min_delta),
                "--threshold",
                str(args.threshold),
                "--threshold-mode",
                args.threshold_mode,
                "--pool-ratio",
                str(args.pool_ratio),
                "--top-t",
                str(args.top_t),
                "--branch-channels",
                str(args.branch_channels),
                "--rich-interaction-channels",
                str(args.rich_interaction_channels),
                "--encoder-dropout",
                str(args.encoder_dropout),
                "--attention-dropout",
                str(args.attention_dropout),
                "--attention-temperature",
                str(args.attention_temperature),
                "--dropout",
                str(args.dropout),
                "--normalization",
                args.normalization,
                "--edge-dropout",
                str(args.edge_dropout),
            ]
            if args.run_name:
                command.extend(("--run-name", args.run_name))
            command.append(
                "--early-stopping" if args.early_stopping else "--no-early-stopping"
            )
            if args.no_amp:
                command.append("--no-amp")
            print(f"\n>>> Running variant={variant}, seed={seed}")
            result = subprocess.run(command, cwd=script_dir, check=False)
            if result.returncode != 0:
                failures.append((variant, seed))
                if not args.continue_on_error:
                    raise SystemExit(result.returncode)

    if any(variant in DEFAULT_ABLATION_VARIANTS for variant in variants):
        plot_command = [
            sys.executable,
            str(script_dir / "plot_ablation.py"),
            "--results-root",
            str(args.output_root),
            "--output-dir",
            str(args.output_root / "summary"),
            "--profile",
            profile,
        ]
        subprocess.run(plot_command, cwd=script_dir, check=True)
    else:
        print("本次未运行V1--V4非冷启动主消融，跳过主消融汇总图。")
    if failures:
        print(f"以下实验运行失败：{failures}")


if __name__ == "__main__":
    main()
