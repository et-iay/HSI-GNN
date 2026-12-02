"""汇总不同种子与消融变体，绘制结果图。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from profiles import normalize_profile
from variants import DEFAULT_ABLATION_VARIANTS, VARIANTS


METRICS = {
    "auc": "ROC-AUC",
    "auprc": "PR-AUC",
    "acc": "Accuracy",
    "f1": "F1-score",
}


def collect_results(results_root: Path, profile: str = config.DEFAULT_PROFILE) -> pd.DataFrame:
    profile = normalize_profile(profile)
    records: list[dict] = []
    for variant_name in DEFAULT_ABLATION_VARIANTS:
        specification = VARIANTS[variant_name]
        pattern = (
            f"{specification.experiment_id}_{variant_name}"
            "/*/logs/test_metrics.json"
        )
        for path in results_root.glob(pattern):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("variant") != variant_name:
                raise ValueError(
                    f"{path}中的变体名与目录不一致："
                    f"{payload.get('variant')!r} != {variant_name!r}"
                )
            payload_profile = payload.get("profile")
            if payload_profile != profile:
                continue
            payload["profile"] = payload_profile
            payload["source"] = str(path)
            records.append(payload)
    if not records:
        raise FileNotFoundError(
            f"在{results_root}下没有找到profile={profile}的正式消融结果"
        )
    frame = pd.DataFrame.from_records(records)
    required = {"variant", "seed", *METRICS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"指标文件缺少字段：{sorted(missing)}")
    return frame


def aggregate_results(frame: pd.DataFrame) -> pd.DataFrame:
    order = {
        name: index for index, name in enumerate(DEFAULT_ABLATION_VARIANTS)
    }
    rows: list[dict] = []
    for variant_name, group in frame.groupby("variant", sort=False):
        if variant_name not in DEFAULT_ABLATION_VARIANTS:
            continue
        row = {
            "variant": variant_name,
            "variant_id": VARIANTS[variant_name].experiment_id,
            "display_name": VARIANTS[variant_name].display_name,
            "runs": int(len(group)),
        }
        for metric in METRICS:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)
    summary = pd.DataFrame(rows)
    if summary.empty:
        raise ValueError("没有可识别的消融变体结果")
    summary["order"] = summary["variant"].map(order)
    return summary.sort_values("order").drop(columns="order").reset_index(drop=True)


def tight_limits(means: np.ndarray, errors: np.ndarray) -> tuple[float, float]:
    """不强制从0起始，但保留合理留白并限制在[0,1]。"""
    lower_data = float(np.min(means - errors))
    upper_data = float(np.max(means + errors))
    spread = max(upper_data - lower_data, 0.01)
    padding = max(0.006, spread * 0.28)
    lower = max(0.0, lower_data - padding)
    upper = min(1.0, upper_data + padding)
    if upper - lower < 0.025:
        center = 0.5 * (upper + lower)
        lower = max(0.0, center - 0.0125)
        upper = min(1.0, center + 0.0125)
    return lower, upper


def plot_absolute(summary: pd.DataFrame, output_dir: Path) -> None:
    labels = summary["variant_id"].tolist()
    x = np.arange(len(summary))
    colors = ["#2457A6"] + ["#89A9D6"] * (len(summary) - 1)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for axis, (metric, title) in zip(axes.flat, METRICS.items()):
        means = summary[f"{metric}_mean"].to_numpy(float)
        errors = summary[f"{metric}_std"].to_numpy(float)
        bars = axis.bar(
            x,
            means,
            yerr=errors if np.any(errors > 0) else None,
            capsize=3,
            color=colors,
            edgecolor="white",
            linewidth=0.8,
        )
        axis.set_ylim(*tight_limits(means, errors))
        axis.set_title(title)
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.22, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.bar_label(bars, labels=[f"{value:.4f}" for value in means], padding=3, fontsize=8)
    fig.suptitle("HSI-GNN Ablation Results (truncated y-axes)", fontsize=14)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"ablation_metrics.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_relative_drop(summary: pd.DataFrame, output_dir: Path) -> None:
    full_rows = summary[summary["variant"] == "full"]
    if full_rows.empty or len(summary) == 1:
        return
    full = full_rows.iloc[0]
    ablations = summary[summary["variant"] != "full"].copy()
    matrix = np.asarray(
        [
            [full[f"{metric}_mean"] - row[f"{metric}_mean"] for metric in METRICS]
            for _, row in ablations.iterrows()
        ],
        dtype=float,
    )
    scale = float(np.max(np.abs(matrix)))
    scale = max(scale, 1e-4)
    fig, axis = plt.subplots(figsize=(9.5, 5.5))
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-scale, vmax=scale, aspect="auto")
    axis.set_xticks(np.arange(len(METRICS)), list(METRICS.values()))
    axis.set_yticks(
        np.arange(len(ablations)),
        [f"{row.variant_id}  {row.display_name}" for row in ablations.itertuples()],
    )
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:+.4f}",
                ha="center",
                va="center",
                fontsize=9,
            )
    axis.set_title("Performance drop relative to Full HSI-GNN")
    colorbar = fig.colorbar(image, ax=axis, shrink=0.88)
    colorbar.set_label("Full minus ablation")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(output_dir / f"ablation_relative_drop.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=config.RESULTS_ROOT)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS_ROOT / "summary")
    parser.add_argument("--profile", default=config.DEFAULT_PROFILE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = collect_results(args.results_root.resolve(), args.profile)
    summary = aggregate_results(raw)
    raw.to_csv(output_dir / "all_runs.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "ablation_summary.csv", index=False, encoding="utf-8-sig")
    plot_absolute(summary, output_dir)
    plot_relative_drop(summary, output_dir)
    print(summary.to_string(index=False))
    print(f"汇总图与表格已保存至：{output_dir}")


if __name__ == "__main__":
    main()
