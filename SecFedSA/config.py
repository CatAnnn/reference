"""
SecFedSA: 基于安全差分隐私的联邦学习方法
用于智能网络物理电网稳定性评估

配置文件和超参数设置，对应论文中的表I、表II、表III参数。
"""
import os

# ============================================================
# 项目路径
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
DATA_DIR = os.path.join(BASE_DIR, "data")

for d in [RESULTS_DIR, MODELS_DIR, DATA_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# 表I: 数据库描述
# ============================================================
# 案例1: IEEE 39节点系统, 8个N-1故障, 负荷范围0.8-1.2
# 案例2: IEEE 39节点系统, 21个N-1故障, 负荷范围0.5-1.5
# 案例3: Illinois 200节点系统, 21个N-1故障, 负荷范围0.5-1.5
CASE_CONFIG = {
    1: {
        "system": "case39",
        "n_faults": 8,
        "load_range": (0.8, 1.2),
        "n_samples": 4800,       # 每个故障约600个样本
        "description": "IEEE 39-bus, 8 faults, load 0.8-1.2",
    },
    2: {
        "system": "case39",
        "n_faults": 21,
        "load_range": (0.5, 1.5),
        "n_samples": 10500,      # 每个故障约500个样本
        "description": "IEEE 39-bus, 21 faults, load 0.5-1.5",
    },
    3: {
        "system": "case200",
        "n_faults": 21,
        "load_range": (0.5, 1.5),
        "n_samples": 10500,      # 每个故障约500个样本
        "description": "Illinois 200-bus, 21 faults, load 0.5-1.5",
    },
}

# ============================================================
# 表II: 选定特征
# ============================================================
# 39节点: 92个支路特征 + 136个节点特征 = 228个特征
# 200节点: 490个支路特征 + 714个节点特征 = 1204个特征
FEATURE_CONFIG = {
    "case39": {
        "branch_features": 92,
        "bus_features": 136,
        "total_features": 228,
    },
    "case200": {
        "branch_features": 490,
        "bus_features": 714,
        "total_features": 1204,
    },
}

# ============================================================
# 表III: 超参数设置（与论文一致）
# ============================================================
HYPERPARAMS = {
    # 联邦学习设置
    "num_clients": 4,               # 联邦学习客户端数量
    "communication_rounds": 50,     # T: 总通信轮数
    "local_epochs": 5,              # E: 每轮本地训练轮数
    "batch_size": 64,               # B: 批量大小
    "learning_rate": 0.005,         # η: 学习率
    "train_ratio": 0.7,             # 70%训练集, 30%测试集

    # MLP 网络结构
    "mlp_hidden": [128, 64, 32],

    # LSTM 网络结构
    "lstm_hidden_size": 64,
    "lstm_num_layers": 2,
    "lstm_fc_hidden": 32,

    # CNN 网络结构
    "cnn_channels": [32, 64],
    "cnn_kernel_size": 3,
    "cnn_fc_hidden": 64,

    # 差分隐私参数
    "dp_epsilon": 1.0,             # ε: 隐私预算
    "dp_delta": 1e-5,              # δ: 失败概率
    "dp_clip_norm": 1.0,           # 梯度裁剪范数

    # 训练优化
    "weight_decay": 1e-4,
    "use_cuda": True,
    "seed": 42,
    "num_workers": 0,
}

# ============================================================
# 对比方法
# ============================================================
LOCAL_METHODS = ["DT", "ELM", "RVFL", "MLP", "CNN", "LSTM"]
FL_METHODS = ["FL-MLP", "FL-LSTM", "FL-CNN"]
SECFEDSA_METHODS = ["SecFedSA-MLP", "SecFedSA-LSTM", "SecFedSA-CNN"]
ALL_METHODS = LOCAL_METHODS + FL_METHODS + SECFEDSA_METHODS

# 评估指标
METRICS = ["Accuracy", "Precision", "F1-score", "Specificity"]
