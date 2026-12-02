"""只读核查现有数据规模、标签平衡、重复与跨集合泄漏。"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import config


def unordered_pairs(frame: pd.DataFrame) -> set[tuple[str, str]]:
    return {
        tuple(sorted((str(a), str(b))))
        for a, b in zip(frame["drug1_id"], frame["drug2_id"])
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--expected-drugs", type=int, default=645)
    parser.add_argument("--expected-positives", type=int, default=63472)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    drugs = pd.read_csv(data_dir / "drug_info.csv")
    splits = {
        name: pd.read_csv(data_dir / filename)
        for name, filename in {
            "train": "train.csv",
            "validation": "val.csv",
            "test": "test.csv",
        }.items()
    }

    if len(drugs) != args.expected_drugs:
        raise AssertionError(f"药物数为{len(drugs)}，期望{args.expected_drugs}")

    pair_sets: dict[str, set[tuple[str, str]]] = {}
    positives = 0
    negatives = 0
    for name, frame in splits.items():
        if (frame["drug1_id"] == frame["drug2_id"]).any():
            raise AssertionError(f"{name}包含自相互作用药物对")
        pairs = unordered_pairs(frame)
        if len(pairs) != len(frame):
            raise AssertionError(f"{name}包含重复或反向重复药物对")
        pair_sets[name] = pairs
        positives += int((frame["label"] == 1).sum())
        negatives += int((frame["label"] == 0).sum())
        print(
            f"{name:10s}: samples={len(frame):6d}, "
            f"positive={(frame['label'] == 1).sum():6d}, "
            f"negative={(frame['label'] == 0).sum():6d}"
        )

    names = list(pair_sets)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlap = pair_sets[left].intersection(pair_sets[right])
            if overlap:
                raise AssertionError(f"{left}与{right}存在{len(overlap)}个重叠药物对")

    if positives != args.expected_positives:
        raise AssertionError(f"正样本为{positives}，期望{args.expected_positives}")
    if negatives != positives:
        raise AssertionError(f"正负样本不平衡：positive={positives}, negative={negatives}")
    print(f"检查通过：drugs={len(drugs)}, positive={positives}, negative={negatives}")


if __name__ == "__main__":
    main()

