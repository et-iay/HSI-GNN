"""DDI药物对数据集与可复现的数据加载器。"""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data


class DDIPairDataset(Dataset):
    def __init__(self, csv_path: Path, graph_map: dict[str, Data]):
        frame = pd.read_csv(
            csv_path,
            dtype={"drug1_id": str, "drug2_id": str, "label": np.float32},
        )
        required = {"drug1_id", "drug2_id", "label"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{csv_path}缺少列：{sorted(missing)}")

        unknown = sorted(
            set(frame["drug1_id"]).union(frame["drug2_id"]).difference(graph_map)
        )
        if unknown:
            raise KeyError(
                f"{csv_path}中有{len(unknown)}个药物缺少图缓存，例如：{unknown[:10]}"
            )

        self.drug1_ids = frame["drug1_id"].to_numpy()
        self.drug2_ids = frame["drug2_id"].to_numpy()
        self.labels = frame["label"].to_numpy(dtype=np.float32)
        self.graph_map = graph_map

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[Data, Data, float]:
        drug1_id = str(self.drug1_ids[index])
        drug2_id = str(self.drug2_ids[index])
        return (
            self.graph_map[drug1_id],
            self.graph_map[drug2_id],
            float(self.labels[index]),
        )


def collate_ddi(samples: list[tuple[Data, Data, float]]) -> tuple[Batch, Batch, torch.Tensor]:
    graphs_a, graphs_b, labels = zip(*samples)
    return (
        Batch.from_data_list(list(graphs_a)),
        Batch.from_data_list(list(graphs_b)),
        torch.tensor(labels, dtype=torch.float32),
    )


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_graph_map(cache_path: Path) -> dict[str, Data]:
    with cache_path.open("rb") as handle:
        graph_map = pickle.load(handle)
    if not graph_map:
        raise ValueError(f"图缓存为空：{cache_path}")
    first_graph = next(iter(graph_map.values()))
    if first_graph.x.ndim != 2 or first_graph.x.size(1) != 38:
        raise ValueError("图缓存不是本工程定义的38维原子特征，请重新运行graph_setup.py")
    return graph_map


def build_dataloaders(
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
    graph_cache: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    graph_map = load_graph_map(graph_cache)
    train_set = DDIPairDataset(train_csv, graph_map)
    val_set = DDIPairDataset(val_csv, graph_map)
    test_set = DDIPairDataset(test_csv, graph_map)

    generator = torch.Generator()
    generator.manual_seed(seed)
    common = {
        "batch_size": batch_size,
        "collate_fn": collate_ddi,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "worker_init_fn": _seed_worker,
    }
    train_loader = DataLoader(
        train_set,
        shuffle=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader

