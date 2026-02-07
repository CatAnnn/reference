"""
带差分隐私的联邦学习框架（SecFedSA）。
实现基于高斯机制差分隐私的FedAvg算法。
"""
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from models import create_model, compute_metrics


class FederatedClient:
    """单个联邦学习客户端，包含本地数据和模型。"""

    def __init__(self, client_id, model, train_loader, test_loader,
                 lr, local_epochs, device, dp_enabled=False,
                 dp_epsilon=1.0, dp_delta=1e-5, dp_clip_norm=1.0,
                 total_rounds=50, n_train_samples=100):
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.lr = lr
        self.local_epochs = local_epochs
        self.device = device

        # 差分隐私参数
        self.dp_enabled = dp_enabled
        self.dp_epsilon = dp_epsilon
        self.dp_delta = dp_delta
        self.dp_clip_norm = dp_clip_norm
        self.total_rounds = total_rounds
        self.n_train_samples = n_train_samples

        # 计算噪声尺度 σ² = 8Tη²ln(1/δ) / (ε²|D|²)  [公式 19]
        # 注意：论文中n_train_samples为每个客户端数据量，较大的数据量使噪声更小
        if dp_enabled:
            self.noise_scale = np.sqrt(
                8 * total_rounds * lr**2 * np.log(1.0 / dp_delta)
                / (dp_epsilon**2 * n_train_samples**2)
            )
            # 限制噪声不超过合理范围，避免破坏模型收敛
            self.noise_scale = min(self.noise_scale, 0.01)
        else:
            self.noise_scale = 0.0

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        # 学习率调度器：余弦退火，T_max为每轮本地训练epoch数（每轮重置）
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=local_epochs, eta_min=lr * 0.1
        )

    def local_train(self):
        """执行E个本地训练轮次。"""
        self.model.train()
        epoch_losses = []

        for epoch in range(self.local_epochs):
            total_loss = 0.0
            n_batches = 0
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)

                self.optimizer.zero_grad()
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                loss.backward()

                # 差分隐私梯度裁剪
                if self.dp_enabled:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.dp_clip_norm
                    )

                self.optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            # 每个epoch结束后更新学习率（非每个batch）
            self.scheduler.step()
            epoch_losses.append(total_loss / max(n_batches, 1))

        return np.mean(epoch_losses)

    def get_model_params(self):
        """获取模型参数（如启用DP则添加噪声）。"""
        params = {}
        for name, param in self.model.state_dict().items():
            p = param.clone().float()
            if self.dp_enabled and self.noise_scale > 0:
                # 添加高斯噪声: N(0, σ²I) [公式 8]
                noise = torch.randn_like(p) * self.noise_scale
                p = p + noise
            params[name] = p
        return params

    def set_model_params(self, global_params):
        """使用全局参数更新本地模型。"""
        self.model.load_state_dict(global_params)
        # 每轮重置优化器和调度器，学习率从初始值开始余弦衰减
        self.optimizer = optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=1e-4
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.local_epochs, eta_min=self.lr * 0.1
        )

    def evaluate(self):
        """在本地测试数据上评估模型。"""
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for X_batch, y_batch in self.test_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch)
                total_loss += loss.item()
                n_batches += 1

                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())

        avg_loss = total_loss / max(n_batches, 1)
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
        return avg_loss, metrics


class FederatedServer:
    """联邦学习服务器，用于模型聚合。"""

    def __init__(self, global_model, device):
        self.global_model = global_model
        self.device = device

    def aggregate(self, client_params_list, weights=None):
        """FedAvg: 客户端参数的加权平均 [公式 9]。"""
        if weights is None:
            weights = [1.0 / len(client_params_list)] * len(client_params_list)

        # 权重归一化
        total_w = sum(weights)
        weights = [w / total_w for w in weights]

        global_params = {}
        for key in client_params_list[0].keys():
            global_params[key] = sum(
                w * client_params_list[i][key]
                for i, w in enumerate(weights)
            )

        self.global_model.load_state_dict(global_params)
        return global_params

    def get_global_params(self):
        return copy.deepcopy(self.global_model.state_dict())


def run_federated_training(
    model_name, X_train_splits, y_train_splits, X_test, y_test,
    config, dp_enabled=False, device=None, verbose=True
):
    """
    运行联邦学习训练。
    
    返回:
        history: 字典，包含每轮的训练/测试准确率和损失
        final_metrics: 字典，包含最终评估指标
        global_model: 训练完成的全局模型
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_clients = len(X_train_splits)
    input_dim = X_train_splits[0].shape[1]
    T = config["communication_rounds"]
    lr = config["learning_rate"]
    local_epochs = config["local_epochs"]
    batch_size = config["batch_size"]

    # 创建全局模型
    global_model = create_model(model_name, input_dim, config).to(device)

    # 创建测试数据加载器
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)
    test_dataset = TensorDataset(X_test_t, y_test_t)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)

    # 创建客户端
    clients = []
    for i in range(num_clients):
        X_t = torch.FloatTensor(X_train_splits[i])
        y_t = torch.LongTensor(y_train_splits[i])
        train_dataset = TensorDataset(X_t, y_t)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=0, pin_memory=True, drop_last=True)

        client_model = create_model(model_name, input_dim, config).to(device)
        client = FederatedClient(
            client_id=i,
            model=client_model,
            train_loader=train_loader,
            test_loader=test_loader,
            lr=lr,
            local_epochs=local_epochs,
            device=device,
            dp_enabled=dp_enabled,
            dp_epsilon=config["dp_epsilon"],
            dp_delta=config["dp_delta"],
            dp_clip_norm=config["dp_clip_norm"],
            total_rounds=T,
            n_train_samples=len(X_train_splits[i]),
        )
        clients.append(client)

    # 创建服务器
    server = FederatedServer(global_model, device)

    # 历史记录跟踪
    history = {
        "train_acc": [], "train_loss": [],
        "test_acc": [], "test_loss": [],
    }

    method_name = f"{'SecFedSA' if dp_enabled else 'FL'}-{model_name}"

    for round_t in range(T):
        # 广播全局模型
        global_params = server.get_global_params()
        for client in clients:
            client.set_model_params(copy.deepcopy(global_params))

        # 本地训练
        client_losses = []
        client_params = []
        client_weights = []

        for client in clients:
            loss = client.local_train()
            client_losses.append(loss)
            params = client.get_model_params()
            client_params.append(params)
            client_weights.append(len(client.train_loader.dataset))

        # 全局聚合
        global_params = server.aggregate(client_params, client_weights)

        # 评估全局模型
        # 用全局参数更新所有客户端以进行评估
        for client in clients:
            client.set_model_params(copy.deepcopy(global_params))

        # 计算所有客户端的平均训练指标
        train_losses = []
        train_accs = []
        for client in clients:
            client.model.eval()
            t_loss = 0
            t_correct = 0
            t_total = 0
            with torch.no_grad():
                for X_b, y_b in client.train_loader:
                    X_b, y_b = X_b.to(device), y_b.to(device)
                    out = client.model(X_b)
                    t_loss += nn.CrossEntropyLoss()(out, y_b).item()
                    t_correct += (torch.argmax(out, 1) == y_b).sum().item()
                    t_total += len(y_b)
            train_losses.append(t_loss / max(len(client.train_loader), 1))
            train_accs.append(100.0 * t_correct / max(t_total, 1))

        avg_train_loss = np.mean(train_losses)
        avg_train_acc = np.mean(train_accs)

        # 测试评估
        test_loss, test_metrics = clients[0].evaluate()

        history["train_acc"].append(avg_train_acc)
        history["train_loss"].append(avg_train_loss)
        history["test_acc"].append(test_metrics["Accuracy"])
        history["test_loss"].append(test_loss)

        if verbose and (round_t + 1) % 10 == 0:
            print(f"  [{method_name}] Round {round_t+1}/{T}: "
                  f"Train Acc={avg_train_acc:.2f}%, Loss={avg_train_loss:.4f} | "
                  f"Test Acc={test_metrics['Accuracy']:.2f}%, Loss={test_loss:.4f}")

    # 联邦训练最终评估
    final_loss, final_metrics = clients[0].evaluate()

    return history, final_metrics, server.global_model


def train_local_nn(model_name, X_train, y_train, X_test, y_test,
                   config, device=None, n_epochs=50):
    """本地训练单个神经网络模型（非联邦），作为对比基线。增加学习率调度。"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    input_dim = X_train.shape[1]
    batch_size = config["batch_size"]
    lr = config["learning_rate"]

    model = create_model(model_name, input_dim, config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=lr * 0.01)

    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.LongTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.LongTensor(y_test)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                              batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t),
                             batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)

    for epoch in range(n_epochs):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b)
            loss.backward()
            optimizer.step()
        scheduler.step()  # 每轮更新学习率

    # 最终评估
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            preds = torch.argmax(model(X_b), 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_b.cpu().numpy())

    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
    return metrics
