"""
神经网络模型：MLP、LSTM、CNN，用于稳定性评估。
同时包含传统机器学习模型：DT、ELM、RVFL。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix



# 用于联邦学习的PyTorch模型


class MLP(nn.Module):
    """多层感知器，用于稳定性评估(SA)。"""
    def __init__(self, input_dim, hidden_dims=[128, 64, 32], num_classes=2, dropout=0.2):
        super(MLP, self).__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class LSTMModel(nn.Module):
    """长短期记忆网络模型，用于稳定性评估(SA)。"""
    def __init__(self, input_dim, hidden_size=64, num_layers=2, fc_hidden=32,
                 num_classes=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # 将输入重塑为序列：将特征分割为多个块
        self.seq_len = max(1, input_dim // 16)
        self.feat_per_step = (input_dim + self.seq_len - 1) // self.seq_len
        self.input_proj = nn.Linear(self.feat_per_step, hidden_size)

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.fc1 = nn.Linear(hidden_size, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size = x.size(0)
        # 填充并重塑为 (batch, seq_len, feat_per_step)
        padded_len = self.seq_len * self.feat_per_step
        if x.size(1) < padded_len:
            x = F.pad(x, (0, padded_len - x.size(1)))
        else:
            x = x[:, :padded_len]
        x = x.view(batch_size, self.seq_len, self.feat_per_step)
        x = self.input_proj(x)

        # LSTM前向传播
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -1, :]  # 取最后一个时间步

        out = self.dropout(F.relu(self.fc1(out)))
        out = self.fc2(out)
        return out


class CNNModel(nn.Module):
    """一维卷积神经网络模型，用于稳定性评估(SA)。"""
    def __init__(self, input_dim, channels=[32, 64], kernel_size=3,
                 fc_hidden=64, num_classes=2, dropout=0.2):
        super(CNNModel, self).__init__()
        self.input_dim = input_dim

        layers = []
        in_ch = 1
        for out_ch in channels:
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.MaxPool1d(2))
            layers.append(nn.Dropout(dropout))
            in_ch = out_ch

        self.conv = nn.Sequential(*layers)

        # 计算卷积后的输出尺寸
        conv_out_size = input_dim
        for _ in channels:
            conv_out_size = conv_out_size // 2

        self.fc1 = nn.Linear(channels[-1] * conv_out_size, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, features) -> (batch, 1, features)，增加通道维度
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


def create_model(model_name, input_dim, config):
    """工厂函数，用于创建模型。"""
    if model_name == "MLP":
        return MLP(input_dim, hidden_dims=config["mlp_hidden"])
    elif model_name == "LSTM":
        return LSTMModel(
            input_dim,
            hidden_size=config["lstm_hidden_size"],
            num_layers=config["lstm_num_layers"],
            fc_hidden=config["lstm_fc_hidden"],
        )
    elif model_name == "CNN":
        return CNNModel(
            input_dim,
            channels=config["cnn_channels"],
            kernel_size=config["cnn_kernel_size"],
            fc_hidden=config["cnn_fc_hidden"],
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ============================================================
# 传统机器学习模型（本地基线方法）
# ============================================================

class ELMClassifier:
    """极限学习机(ELM)分类器。"""
    def __init__(self, n_hidden=500, random_state=42):
        self.n_hidden = n_hidden
        self.random_state = random_state
        self.W = None
        self.b = None
        self.beta = None

    def fit(self, X, y):
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        # 随机隐藏层
        self.W = np.random.randn(n_features, self.n_hidden).astype(np.float32) * 0.1
        self.b = np.random.randn(1, self.n_hidden).astype(np.float32) * 0.1

        # 隐藏层输出
        H = self._sigmoid(X @ self.W + self.b)

        # 对目标进行one-hot编码
        Y = np.eye(n_classes)[y]

        # Moore-Penrose伪逆矩阵
        self.beta = np.linalg.pinv(H) @ Y

    def predict(self, X):
        H = self._sigmoid(X @ self.W + self.b)
        output = H @ self.beta
        return np.argmax(output, axis=1)

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


class RVFLClassifier:
    """随机向量函数链接(RVFL)分类器。"""
    def __init__(self, n_hidden=500, regularization=1e-3, random_state=42):
        self.n_hidden = n_hidden
        self.reg = regularization
        self.random_state = random_state
        self.W = None
        self.b = None
        self.beta = None

    def fit(self, X, y):
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        # 随机隐藏层
        self.W = np.random.randn(n_features, self.n_hidden).astype(np.float32) * 0.1
        self.b = np.random.randn(1, self.n_hidden).astype(np.float32) * 0.1

        # 增强特征: [X, H(X)]，直接链接输入和隐藏层
        H = self._sigmoid(X @ self.W + self.b)
        D = np.hstack([X, H])

        # 对目标进行one-hot编码
        Y = np.eye(n_classes)[y]

        # 正则化最小二乘法
        I = np.eye(D.shape[1]) * self.reg
        self.beta = np.linalg.solve(D.T @ D + I, D.T @ Y)

    def predict(self, X):
        H = self._sigmoid(X @ self.W + self.b)
        D = np.hstack([X, H])
        output = D @ self.beta
        return np.argmax(output, axis=1)

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def train_local_model(model_name, X_train, y_train, X_test, y_test):
    """训练本地（非联邦）机器学习模型。"""
    if model_name == "DT":
        clf = DecisionTreeClassifier(max_depth=15, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
    elif model_name == "ELM":
        clf = ELMClassifier(n_hidden=500)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
    elif model_name == "RVFL":
        clf = RVFLClassifier(n_hidden=500)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
    else:
        raise ValueError(f"Unknown local method: {model_name}")

    return compute_metrics(y_test, y_pred)


def compute_metrics(y_true, y_pred):
    """计算稳定性评估(SA)评价指标。"""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='binary', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='binary', zero_division=0)

    # 特异性 = TN / (TN + FP)
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        specificity = acc

    return {
        "Accuracy": acc * 100,
        "Precision": prec * 100,
        "F1-score": f1 * 100,
        "Specificity": specificity * 100,
    }
