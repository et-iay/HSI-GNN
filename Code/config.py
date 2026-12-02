"""HSI-GNN 默认配置。

所有路径均以本文件所在目录为基准；命令行参数可以覆盖训练配置。
原始 CSV 只读，新的分子图缓存与实验结果写入本工程目录。
"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

# 服务器默认目录结构：data、model、tests均位于项目根目录下，
# 原始CSV存放在data/processed。必要时仍可用HSI_DATA_DIR覆盖。
DATA_DIR = Path(
    os.environ.get(
        "HSI_DATA_DIR",
        str(PROJECT_ROOT / "data" / "processed"),
    )
).resolve()

TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "val.csv"
TEST_CSV = DATA_DIR / "test.csv"
DRUG_INFO_CSV = DATA_DIR / "drug_info.csv"

CACHE_DIR = PROJECT_ROOT / "data" / "cache"
DRUG_GRAPH_CACHE = CACHE_DIR / "drug_mol_graphs_38d.pkl"
RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_VARIANT = os.environ.get("HSI_VARIANT", "full")
DEFAULT_PROFILE = "c3_combined"

IN_CHANNELS = 38
HIDDEN_CHANNELS = 128
POOL_RATIO = 0.7
TOP_T = 15
MLP_HIDDEN1 = 256
MLP_HIDDEN2 = 128
# 直接拼接消融中轻量辅助头的隐藏维数。
BRANCH_CHANNELS = 64
# 完整模型将注意力加权的2H维子结构对内容投影到该维数。
RICH_INTERACTION_CHANNELS = 128
ENCODER_DROPOUT = 0.15
ATTENTION_DROPOUT = 0.10
# Q/K归一化后的余弦相似度除以该温度；0.5时logit理论范围为[-2, 2]。
ATTENTION_TEMPERATURE = 0.5
DROPOUT = 0.40

NORMALIZATION = "batch"
EDGE_DROPOUT = 0.0

# 训练默认值。
SEED = 1024
BATCH_SIZE = 32
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 5e-4
EPOCHS = 70
LR_FACTOR = 0.5
LR_PATIENCE = 4
MIN_LEARNING_RATE = 1e-5
SELECTION_METRIC = "auc_auprc_mean"
EARLY_STOPPING = True
EARLY_STOPPING_PATIENCE = 15
EARLY_STOPPING_MIN_EPOCHS = 30
EARLY_STOPPING_MIN_DELTA = 1e-4
THRESHOLD = 0.5
THRESHOLD_MODE = "val_f1"
NUM_WORKERS = 4
USE_AMP = False
GRAD_CLIP_NORM = 1.0
