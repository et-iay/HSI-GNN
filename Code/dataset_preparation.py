from __future__ import annotations

import argparse
import logging
import math
import random
from functools import lru_cache
from pathlib import Path

import networkx as nx
import pandas as pd
from rdkit import Chem


RAW_DATA_PATH = Path("/cloud/cloud-ssd1/Raw_Dataset/twosides_ge_500.csv")
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "processed"

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
POS_NEG_RATIO = 1.0
RANDOM_SEED = 42

RAW_COLUMNS = ["Drug1_ID", "Drug1", "Drug2_ID", "Drug2"]
PAIR_COLUMNS = ["drug1_id", "drug1_smiles", "drug2_id", "drug2_smiles", "label"]

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def validate_smiles(smiles: str) -> bool:
    if not isinstance(smiles, str) or not smiles.strip():
        return False
    mol = Chem.MolFromSmiles(smiles.strip())
    return mol is not None and mol.GetNumAtoms() > 0


def load_raw_data(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=RAW_COLUMNS)
    frame["Drug1_ID"] = frame["Drug1_ID"].astype(str)
    frame["Drug2_ID"] = frame["Drug2_ID"].astype(str)
    logger.info("原始记录数：%d", len(frame))
    return frame


def build_drug_info(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.rename(
        columns={
            "Drug1_ID": "drug1_id",
            "Drug1": "drug1_smiles",
            "Drug2_ID": "drug2_id",
            "Drug2": "drug2_smiles",
        }
    )[PAIR_COLUMNS[:-1]].copy()

    valid = frame["drug1_smiles"].apply(validate_smiles) & frame[
        "drug2_smiles"
    ].apply(validate_smiles)
    logger.info("移除含无效 SMILES 的记录：%d", int((~valid).sum()))
    frame = frame.loc[valid].copy()

    swapped = frame["drug1_id"] > frame["drug2_id"]
    frame.loc[swapped, ["drug1_id", "drug2_id"]] = frame.loc[
        swapped, ["drug2_id", "drug1_id"]
    ].to_numpy()
    frame.loc[swapped, ["drug1_smiles", "drug2_smiles"]] = frame.loc[
        swapped, ["drug2_smiles", "drug1_smiles"]
    ].to_numpy()
    frame = frame.drop_duplicates(subset=["drug1_id", "drug2_id"])

    id2smiles = {}
    for drug1, smiles1, drug2, smiles2 in frame.itertuples(index=False, name=None):
        id2smiles[drug1] = smiles1
        id2smiles[drug2] = smiles2

    if not id2smiles:
        raise ValueError("原始数据中没有具有有效 SMILES 的药物。")

    drug_info = pd.DataFrame(
        [(drug_id, id2smiles[drug_id]) for drug_id in sorted(id2smiles)],
        columns=["drug_id", "smiles"],
    )
    logger.info("有效药物数：%d", len(drug_info))
    return drug_info


def extract_positive_pairs(
    raw: pd.DataFrame, valid_drugs: set[str]
) -> set[tuple[str, str]]:
    valid = raw["Drug1_ID"].isin(valid_drugs) & raw["Drug2_ID"].isin(valid_drugs)
    pairs = set()
    for drug1, drug2 in raw.loc[valid, ["Drug1_ID", "Drug2_ID"]].itertuples(
        index=False, name=None
    ):
        if drug1 != drug2:
            pairs.add(tuple(sorted((drug1, drug2))))
    if not pairs:
        raise ValueError("过滤后没有有效的正样本药物对。")
    logger.info("有效正样本对数：%d", len(pairs))
    return pairs


def split_positive_pairs(
    positive_pairs: set[tuple[str, str]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    ratios = (train_ratio, val_ratio, test_ratio)
    if not all(0 <= ratio <= 1 for ratio in ratios) or not math.isclose(
        sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError("划分比例须位于 [0, 1]，且总和为 1。")

    graph = nx.Graph()
    graph.add_edges_from(positive_pairs)
    train_edges = set()
    for component in nx.connected_components(graph):
        tree = nx.minimum_spanning_tree(graph.subgraph(component))
        for drug1, drug2 in tree.edges():
            train_edges.add(tuple(sorted((drug1, drug2))))

    train_count = int(len(positive_pairs) * train_ratio)
    val_count = int(len(positive_pairs) * val_ratio)
    if len(train_edges) > train_count:
        raise ValueError("目标训练集容量不足以容纳覆盖全部药物节点的生成森林。")

    remaining_edges = list(positive_pairs - train_edges)
    random.shuffle(remaining_edges)
    needed = train_count - len(train_edges)
    train_edges.update(remaining_edges[:needed])
    leftover_edges = remaining_edges[needed:]
    val_edges = set(leftover_edges[:val_count])
    test_edges = set(leftover_edges[val_count:])

    train_nodes = {node for edge in train_edges for node in edge}
    held_out_nodes = {node for edge in val_edges | test_edges for node in edge}
    if not held_out_nodes.issubset(train_nodes):
        raise ValueError("验证集或测试集中存在训练集未覆盖的药物。")

    return list(train_edges), list(val_edges), list(test_edges)


def generate_negative_pairs(
    count: int, positive_pairs: set[tuple[str, str]], valid_drugs: set[str]
) -> list[tuple[str, str]]:
    available = len(valid_drugs) * (len(valid_drugs) - 1) // 2 - len(positive_pairs)
    if count < 0 or count > available:
        raise ValueError(f"负样本需求量为 {count}，可用药物对数量为 {available}。")

    drug_ids = list(valid_drugs)
    negative_pairs = set()
    while len(negative_pairs) < count:
        drug1, drug2 = random.sample(drug_ids, 2)
        pair = tuple(sorted((drug1, drug2)))
        if pair not in positive_pairs and pair not in negative_pairs:
            negative_pairs.add(pair)
    return list(negative_pairs)


def build_dataframe(
    positive_pairs: list[tuple[str, str]],
    negative_pairs: list[tuple[str, str]],
    id2smiles: dict[str, str],
) -> pd.DataFrame:
    rows = []
    for pairs, label in ((positive_pairs, 1), (negative_pairs, 0)):
        for drug1, drug2 in pairs:
            rows.append((drug1, id2smiles[drug1], drug2, id2smiles[drug2], label))
    frame = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    return frame.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 TWOSIDES 二分类药物对数据集。")
    parser.add_argument("--raw-data", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    random.seed(RANDOM_SEED)
    if not math.isfinite(POS_NEG_RATIO) or POS_NEG_RATIO <= 0:
        raise ValueError("POS_NEG_RATIO 须为有限正数。")

    raw = load_raw_data(args.raw_data)
    drug_info = build_drug_info(raw)
    id2smiles = dict(zip(drug_info["drug_id"], drug_info["smiles"]))
    valid_drugs = set(drug_info["drug_id"])
    positive_pairs = extract_positive_pairs(raw, valid_drugs)
    del raw

    train_pos, val_pos, test_pos = split_positive_pairs(
        positive_pairs, TRAIN_RATIO, VAL_RATIO, TEST_RATIO
    )
    negative_count = int(len(positive_pairs) / POS_NEG_RATIO)
    negatives = generate_negative_pairs(negative_count, positive_pairs, valid_drugs)
    train_neg_count = int(negative_count * TRAIN_RATIO)
    val_neg_count = int(negative_count * VAL_RATIO)
    train_neg = negatives[:train_neg_count]
    val_neg = negatives[train_neg_count : train_neg_count + val_neg_count]
    test_neg = negatives[train_neg_count + val_neg_count :]

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    drug_info.to_csv(output_dir / "drug_info.csv", index=False)
    for filename, positives, negative_pairs in (
        ("train.csv", train_pos, train_neg),
        ("val.csv", val_pos, val_neg),
        ("test.csv", test_pos, test_neg),
    ):
        frame = build_dataframe(positives, negative_pairs, id2smiles)
        frame.to_csv(output_dir / filename, index=False)
        logger.info(
            "%s：总计 %d，正样本 %d，负样本 %d",
            filename,
            len(frame),
            len(positives),
            len(negative_pairs),
        )
    logger.info("输出目录：%s", output_dir)


if __name__ == "__main__":
    main()
