"""将药物 SMILES 构造成采用新38维原子特征的重原子分子图。"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Data

import config


ELEMENTS = ("C", "O", "N", "S", "P", "F", "Cl", "Br", "I")
HYBRIDIZATIONS = (
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
)


def _one_hot_with_overflow(value: int, exact_values: tuple[int, ...]) -> list[float]:
    """对若干精确值编码，末维表示大于最后一个精确值。"""
    return [float(value == item) for item in exact_values] + [
        float(value > exact_values[-1])
    ]


def _formal_charge_features(charge: int) -> list[float]:
    categories = (
        charge <= -2,
        charge == -1,
        charge == 0,
        charge == 1,
        charge >= 2,
    )
    return [float(flag) for flag in categories]


def _chirality_features(label: str | None) -> list[float]:
    """非手性、R、S、未指定或其他，共4维。"""
    categories = (
        label is None,
        label == "R",
        label == "S",
        label not in (None, "R", "S"),
    )
    return [float(flag) for flag in categories]


def atom_features(atom: Chem.Atom, chirality_label: str | None) -> np.ndarray:
    """构建经审定的38维原子特征。"""
    symbol = atom.GetSymbol()
    atom_type = [float(symbol == item) for item in ELEMENTS]
    atom_type.append(float(symbol not in ELEMENTS))

    degree = _one_hot_with_overflow(atom.GetDegree(), (0, 1, 2, 3))

    hybridization = [
        float(atom.GetHybridization() == item) for item in HYBRIDIZATIONS
    ]
    hybridization.append(float(atom.GetHybridization() not in HYBRIDIZATIONS))

    formal_charge = _formal_charge_features(atom.GetFormalCharge())
    total_hydrogens = _one_hot_with_overflow(atom.GetTotalNumHs(True), (0, 1, 2, 3))

    features = (
        atom_type
        + degree
        + hybridization
        + formal_charge
        + total_hydrogens
        + [float(atom.GetIsAromatic())]
        + [float(atom.IsInRing())]
        + _chirality_features(chirality_label)
        + [atom.GetAtomicNum() / 118.0]
    )

    if len(features) != 38:
        raise RuntimeError(f"原子特征维数错误：期望38，实际{len(features)}")
    return np.asarray(features, dtype=np.float32)


def smiles_to_graph(smiles: str) -> Data:
    """解析一个SMILES；保留全部片段，不显式添加氢，不强制Kekulize。"""
    mol = Chem.MolFromSmiles(smiles, sanitize=True)
    if mol is None:
        raise ValueError(f"RDKit无法解析SMILES：{smiles}")

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    centers = Chem.FindMolChiralCenters(
        mol,
        force=True,
        includeUnassigned=True,
        includeCIP=True,
        useLegacyImplementation=False,
    )
    chirality_by_atom = {int(atom_id): str(label) for atom_id, label in centers}

    features = np.stack(
        [
            atom_features(atom, chirality_by_atom.get(atom.GetIdx()))
            for atom in mol.GetAtoms()
        ],
        axis=0,
    )

    directed_edges: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        directed_edges.extend(((begin, end), (end, begin)))

    if directed_edges:
        edge_index = torch.tensor(directed_edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    num_atoms = mol.GetNumAtoms()
    return Data(
        x=torch.from_numpy(features),
        edge_index=edge_index,
        # 名称避免包含“index”，以免PyG批处理时自动累加该字段。
        original_atom_id=torch.arange(num_atoms, dtype=torch.long),
        num_nodes=num_atoms,
    )


def build_graph_cache(drug_info_csv: Path, output_path: Path) -> dict[str, Data]:
    """为全部药物建立图缓存；任何失败都会汇总报告，不静默删样本。"""
    frame = pd.read_csv(drug_info_csv, dtype={"drug_id": str, "smiles": str})
    required = {"drug_id", "smiles"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"drug_info.csv缺少列：{sorted(missing)}")
    if frame["drug_id"].duplicated().any():
        duplicates = frame.loc[frame["drug_id"].duplicated(), "drug_id"].tolist()
        raise ValueError(f"drug_id存在重复：{duplicates[:10]}")

    graph_map: dict[str, Data] = {}
    failures: list[tuple[str, str]] = []
    for row in frame.itertuples(index=False):
        drug_id = str(row.drug_id)
        smiles = str(row.smiles)
        try:
            graph_map[drug_id] = smiles_to_graph(smiles)
        except Exception as exc:  # 汇总后统一终止，便于一次定位全部坏数据。
            failures.append((drug_id, str(exc)))

    if failures:
        preview = "\n".join(f"  {drug_id}: {message}" for drug_id, message in failures[:20])
        raise RuntimeError(
            f"共有{len(failures)}个药物构图失败，未写入缓存：\n{preview}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(graph_map, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return graph_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drug-info", type=Path, default=config.DRUG_INFO_CSV)
    parser.add_argument("--output", type=Path, default=config.DRUG_GRAPH_CACHE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph_map = build_graph_cache(args.drug_info.resolve(), args.output.resolve())
    atom_count = sum(graph.num_nodes for graph in graph_map.values())
    print(f"已生成{len(graph_map)}个药物图，共{atom_count}个重原子节点。")
    print(f"图缓存：{args.output.resolve()}")


if __name__ == "__main__":
    main()

