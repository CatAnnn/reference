"""
SecFedSA: 主执行脚本。
复现论文实验：数据生成、模型训练和评估。
生成图4-7和表I-IV。
"""
import os
import sys
import time
import copy
import pickle
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    CASE_CONFIG, HYPERPARAMS, LOCAL_METHODS,
    RESULTS_DIR, MODELS_DIR, DATA_DIR
)
from data_generation import generate_all_data
from models import train_local_model, compute_metrics
from federated_learning import (
    run_federated_training, train_local_nn
)
from visualization import (
    plot_training_testing_results, plot_comparison_bar_chart,
    generate_table_iv, generate_table_i, generate_table_ii, generate_table_iii
)


def set_seed(seed=42):
    """设置随机种子以确保可重复性。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True  # 速度优化


def prepare_data(X, y, config, num_clients=4):
    """
    数据准备：标准化、划分训练/测试集，然后为联邦学习客户端进行数据分配。
    """
    # 训练/测试集分割
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1 - config["train_ratio"],
        random_state=config["seed"], stratify=y
    )

    # 特征标准化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 将训练数据分配给联邦学习客户端（IID分布）
    indices = np.random.permutation(len(X_train))
    split_indices = np.array_split(indices, num_clients)

    X_train_splits = [X_train[idx] for idx in split_indices]
    y_train_splits = [y_train[idx] for idx in split_indices]

    return X_train, y_train, X_test, y_test, X_train_splits, y_train_splits, scaler


def run_experiment(case_id, X, y, config, device):
    """对单个案例运行所有实验。"""
    print(f"\n{'#'*70}")
    print(f"# Running experiments for Case {case_id}")
    print(f"# Samples: {len(y)}, Features: {X.shape[1]}")
    print(f"# Stable: {np.sum(y==1)}, Unstable: {np.sum(y==0)}")
    print(f"{'#'*70}")

    # 数据准备
    (X_train, y_train, X_test, y_test,
     X_train_splits, y_train_splits, scaler) = prepare_data(
        X, y, config, num_clients=config["num_clients"]
    )

    results = {}
    histories = {}

    # ============================================================
    # 1. 本地机器学习方法 (DT, ELM, RVFL)
    # ============================================================
    print("\n--- 本地机器学习方法 ---")
    for method in ["DT", "ELM", "RVFL"]:
        print(f"  Training {method}...")
        t0 = time.time()
        metrics = train_local_model(method, X_train, y_train, X_test, y_test)
        dt = time.time() - t0
        results[method] = metrics
        print(f"    {method}: Acc={metrics['Accuracy']:.2f}%, "
              f"F1={metrics['F1-score']:.2f}%, Time={dt:.1f}s")

    # ============================================================
    # 2. 本地神经网络方法 (MLP, LSTM, CNN - 本地训练，非联邦)
    # ============================================================
    print("\n--- 本地神经网络方法 ---")
    for nn_model in ["MLP", "LSTM", "CNN"]:
        print(f"  Training local {nn_model}...")
        t0 = time.time()
        metrics = train_local_nn(
            nn_model, X_train, y_train, X_test, y_test,
            config, device=device, n_epochs=50
        )
        dt = time.time() - t0
        results[nn_model] = metrics
        print(f"    {nn_model}: Acc={metrics['Accuracy']:.2f}%, "
              f"F1={metrics['F1-score']:.2f}%, Time={dt:.1f}s")

    # ============================================================
    # 3. 无差分隐私的联邦学习 (FedAvg)
    # ============================================================
    print("\n--- 联邦学习（无差分隐私） ---")
    for nn_model in ["MLP", "LSTM", "CNN"]:
        method_key = f"FL-{nn_model}"
        print(f"  Training {method_key}...")
        t0 = time.time()
        history, metrics, model = run_federated_training(
            nn_model, X_train_splits, y_train_splits, X_test, y_test,
            config, dp_enabled=False, device=device, verbose=True
        )
        dt = time.time() - t0
        results[method_key] = metrics
        histories[method_key] = history
        print(f"    {method_key}: Acc={metrics['Accuracy']:.2f}%, "
              f"F1={metrics['F1-score']:.2f}%, Time={dt:.1f}s")

    # ============================================================
    # 4. SecFedSA (联邦学习 + 差分隐私)
    # ============================================================
    print("\n--- SecFedSA (联邦学习 + 差分隐私) ---")
    best_model = None
    best_acc = 0
    for nn_model in ["MLP", "LSTM", "CNN"]:
        method_key = f"SecFedSA-{nn_model}"
        print(f"  Training {method_key}...")
        t0 = time.time()
        history, metrics, model = run_federated_training(
            nn_model, X_train_splits, y_train_splits, X_test, y_test,
            config, dp_enabled=True, device=device, verbose=True
        )
        dt = time.time() - t0
        results[method_key] = metrics
        histories[method_key] = history
        print(f"    {method_key}: Acc={metrics['Accuracy']:.2f}%, "
              f"F1={metrics['F1-score']:.2f}%, Time={dt:.1f}s")

        # 跟踪最佳模型
        if metrics["Accuracy"] > best_acc:
            best_acc = metrics["Accuracy"]
            best_model = (model, nn_model, scaler)

    # 保存最佳模型
    if best_model:
        model_obj, model_name, scaler_obj = best_model
        save_path = os.path.join(MODELS_DIR, f"best_model_case{case_id}.pt")
        torch.save({
            'model_state_dict': model_obj.state_dict(),
            'model_name': model_name,
            'config': config,
            'case_id': case_id,
            'accuracy': best_acc,
            'input_dim': X.shape[1],
        }, save_path)

        scaler_path = os.path.join(MODELS_DIR, f"scaler_case{case_id}.pkl")
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler_obj, f)

        print(f"\n  Best model saved: {model_name} (Acc={best_acc:.2f}%)")
        print(f"  Model path: {save_path}")
        print(f"  Scaler path: {scaler_path}")

    return results, histories


def main():
    """主入口函数。"""
    total_start = time.time()

    print("=" * 70)
    print("SecFedSA: Secure Differential-Privacy-Based Federated Learning")
    print("for Smart Cyber-Physical Grid Stability Assessment")
    print("=" * 70)

    # 初始化设置
    set_seed(HYPERPARAMS["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() and HYPERPARAMS["use_cuda"] else "cpu")
    print(f"\nDevice: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    config = HYPERPARAMS.copy()

    # ============================================================
    # 步骤1: 生成表I、表II、表III
    # ============================================================
    print("\n--- 生成表 I, II, III ---")
    generate_table_i()
    generate_table_ii()
    generate_table_iii()

    # ============================================================
    # 步骤2: 生成电力系统数据
    # ============================================================
    print("\n--- 生成电力系统数据 ---")
    datasets = generate_all_data(force_regenerate=True)  # 强制重新生成优化数据

    # ============================================================
    # 步骤3: 对所有案例运行实验
    # ============================================================
    all_results = {}
    all_histories = {}

    for case_id in [1, 2, 3]:
        X, y = datasets[case_id]
        results, histories = run_experiment(case_id, X, y, config, device)
        all_results[case_id] = results
        all_histories[case_id] = histories

    # ============================================================
    # 步骤4: 生成图表
    # ============================================================
    print("\n\n" + "=" * 70)
    print("生成图表")
    print("=" * 70)

    # 图4, 5, 6: 每个案例的训练/测试曲线
    for case_id in [1, 2, 3]:
        print(f"\n  Generating Figure {case_id + 3} (Case {case_id})...")
        plot_training_testing_results(all_histories[case_id], case_id)

    # 图7: 对比柱状图
    print("\n  Generating Figure 7 (Comparison)...")
    plot_comparison_bar_chart(all_results)

    # ============================================================
    # 步骤5: 生成表IV
    # ============================================================
    print("\n  Generating Table IV (Comparison Results)...")
    generate_table_iv(all_results)

    # ============================================================
    # 汇总
    # ============================================================
    total_time = time.time() - total_start
    print(f"\n\n{'='*70}")
    print(f"Experiment completed in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Results saved to: {RESULTS_DIR}")
    print(f"Models saved to: {MODELS_DIR}")
    print(f"{'='*70}")

    # 打印最终汇总表
    print("\n--- 最终结果汇总 ---")
    for case_id in [1, 2, 3]:
        print(f"\nCase {case_id}:")
        res = all_results[case_id]
        print(f"  {'Method':<20} {'Accuracy':>10} {'Precision':>10} {'F1-score':>10} {'Specificity':>10}")
        print(f"  {'-'*60}")
        for method, metrics in res.items():
            print(f"  {method:<20} "
                  f"{metrics['Accuracy']:>9.2f}% "
                  f"{metrics['Precision']:>9.2f}% "
                  f"{metrics['F1-score']:>9.2f}% "
                  f"{metrics['Specificity']:>9.2f}%")


if __name__ == "__main__":
    main()
