"""单次训练的曲线绘制。"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_history(history: dict[str, list[float]], output_dir: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    panels = (
        ("loss", "Loss"),
        ("auc", "ROC-AUC"),
        ("auprc", "PR-AUC"),
        ("acc", "Accuracy"),
        ("f1", "F1-score"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for axis, (key, title) in zip(axes.flat, panels):
        train_values = history[f"train_{key}"]
        train_label = "Train"
        if key == "loss" and "train_primary_loss" in history:
            # 分支辅助监督的优化目标还包含两个分支损失；主损失才与验证损失同口径。
            train_values = history["train_primary_loss"]
            has_auxiliary_objective = any(
                abs(objective - primary) > 1e-12
                for objective, primary in zip(
                    history["train_loss"], history["train_primary_loss"]
                )
            )
            if has_auxiliary_objective:
                train_label = "Train primary"
                axis.plot(
                    epochs,
                    history["train_loss"],
                    label="Train objective",
                    linewidth=1.25,
                    linestyle="--",
                    alpha=0.8,
                )
        axis.plot(epochs, train_values, label=train_label, linewidth=1.7)
        axis.plot(epochs, history[f"val_{key}"], label="Validation", linewidth=1.7)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.22, linewidth=0.7)
        axis.legend(frameon=False)
    learning_rate_axis = axes.flat[-1]
    if "learning_rate" in history:
        learning_rate_axis.plot(
            epochs, history["learning_rate"], color="#8C2D04", linewidth=1.7
        )
        learning_rate_axis.set_yscale("log")
        learning_rate_axis.set_title("Learning rate")
        learning_rate_axis.set_xlabel("Epoch")
        learning_rate_axis.grid(alpha=0.22, linewidth=0.7)
    else:
        learning_rate_axis.axis("off")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(
            output_dir / f"training_curves.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)
