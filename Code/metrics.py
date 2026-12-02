"""实验指标"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


THRESHOLD_OBJECTIVES = {"f1", "accuracy", "acc_f1_mean"}


def compute_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.shape != probabilities.shape:
        raise ValueError("labels与probabilities形状必须一致")
    if labels.size == 0:
        raise ValueError("不能对空预测计算指标")

    predictions = (probabilities >= threshold).astype(np.int64)
    if np.unique(labels).size < 2:
        roc_auc = float("nan")
        pr_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(labels, probabilities))
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        # sklearn返回的recall单调递减；auc可正确处理递减横坐标。
        pr_auc = float(auc(recall, precision))

    return {
        "auc": roc_auc,
        "auprc": pr_auc,
        "acc": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
    }


def find_optimal_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    objective: str = "f1",
    reference_threshold: float = 0.5,
) -> tuple[float, float]:
    """仅用验证集选择二分类阈值，并返回阈值及对应目标值。

    对每个不同预测概率形成的分类边界只计算一次；目标值相同时选择最接近
    ``reference_threshold`` 的阈值，以避免不必要的极端阈值。
    """
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.shape != probabilities.shape:
        raise ValueError("labels与probabilities形状必须一致")
    if labels.size == 0:
        raise ValueError("不能对空预测选择阈值")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities包含NaN或Inf")
    if objective not in THRESHOLD_OBJECTIVES:
        raise ValueError(
            f"未知阈值目标{objective!r}；可选值：{sorted(THRESHOLD_OBJECTIVES)}"
        )

    order = np.argsort(-probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    sorted_labels = labels[order]
    cumulative_true_positive = np.cumsum(sorted_labels == 1)
    cumulative_false_positive = np.cumsum(sorted_labels == 0)

    # 同一概率必须同时归入正类，因此只在每组相同概率的末尾评估。
    group_ends = np.flatnonzero(
        np.r_[sorted_probabilities[:-1] != sorted_probabilities[1:], True]
    )
    true_positive = cumulative_true_positive[group_ends].astype(np.float64)
    false_positive = cumulative_false_positive[group_ends].astype(np.float64)
    false_negative = float((labels == 1).sum()) - true_positive
    true_negative = float((labels == 0).sum()) - false_positive
    thresholds = sorted_probabilities[group_ends]

    f1_denominator = 2.0 * true_positive + false_positive + false_negative
    f1_values = np.divide(
        2.0 * true_positive,
        f1_denominator,
        out=np.zeros_like(true_positive),
        where=f1_denominator > 0,
    )
    accuracy_values = (true_positive + true_negative) / labels.size

    # 加入“全部预测为负类”的合法候选。
    negative_only_threshold = np.nextafter(sorted_probabilities[0], np.inf)
    thresholds = np.r_[negative_only_threshold, thresholds]
    f1_values = np.r_[0.0, f1_values]
    accuracy_values = np.r_[float((labels == 0).mean()), accuracy_values]

    if objective == "f1":
        objective_values = f1_values
    elif objective == "accuracy":
        objective_values = accuracy_values
    else:
        objective_values = 0.5 * (accuracy_values + f1_values)

    best_value = float(objective_values.max())
    tied = np.flatnonzero(np.isclose(objective_values, best_value, atol=1e-12))
    best_index = tied[
        np.argmin(np.abs(thresholds[tied] - float(reference_threshold)))
    ]
    return float(thresholds[best_index]), best_value
