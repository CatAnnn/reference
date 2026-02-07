"""
可视化工具，用于生成图4-7和表IV。
与论文图表风格一致。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import os
from config import RESULTS_DIR, METRICS


# 论文风格的绘图设置
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

COLORS = {
    'MLP': '#1f77b4',
    'LSTM': '#ff7f0e',
    'CNN': '#2ca02c',
}

LINE_STYLES = {
    'train_acc': '-',
    'test_acc': '--',
    'train_loss': '-',
    'test_loss': '--',
}


def plot_training_testing_results(histories, case_id, save_dir=RESULTS_DIR):
    """
    生成图4/5/6: 每个案例的训练和测试结果。
    每张图包含3个子图 (a) MLP, (b) LSTM, (c) CNN。
    每个子图显示准确率和损失曲线。
    """
    model_names = ["MLP", "LSTM", "CNN"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    subplot_labels = ['(a)', '(b)', '(c)']

    for idx, model_name in enumerate(model_names):
        ax1 = axes[idx]
        ax2 = ax1.twinx()

        key = f"SecFedSA-{model_name}"
        if key not in histories:
            key = f"FL-{model_name}"
        if key not in histories:
            continue

        h = histories[key]
        rounds = range(1, len(h["train_acc"]) + 1)

        # 绘制准确率（左侧y轴）
        l1, = ax1.plot(rounds, h["train_acc"], '-', color='#1f77b4',
                       linewidth=1.5, label='Train Accuracy')
        l2, = ax1.plot(rounds, h["test_acc"], '--', color='#1f77b4',
                       linewidth=1.5, label='Test Accuracy')

        # 绘制损失（右侧y轴）
        l3, = ax2.plot(rounds, h["train_loss"], '-', color='#ff7f0e',
                       linewidth=1.5, label='Train Loss')
        l4, = ax2.plot(rounds, h["test_loss"], '--', color='#ff7f0e',
                       linewidth=1.5, label='Test Loss')

        ax1.set_xlabel('Communication Round')
        ax1.set_ylabel('Accuracy (%)', color='#1f77b4')
        ax2.set_ylabel('Loss', color='#ff7f0e')

        ax1.set_ylim([50, 102])
        ax1.tick_params(axis='y', labelcolor='#1f77b4')
        ax2.tick_params(axis='y', labelcolor='#ff7f0e')

        ax1.set_title(f'{subplot_labels[idx]} Local SA model trained via {model_name}')

        lines = [l1, l2, l3, l4]
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc='center right', fontsize=8)
        ax1.grid(True, alpha=0.3)

    fig.suptitle(
        f'Figure {case_id + 3}: Training and testing results of SecFedSA '
        f'(SA accuracy and loss) for Case {case_id}',
        fontsize=13, y=1.02
    )
    plt.tight_layout()

    save_path = os.path.join(save_dir, f"figure_{case_id + 3}_case{case_id}.png")
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")
    return save_path


def plot_comparison_bar_chart(all_results, save_dir=RESULTS_DIR):
    """
    生成图7: 测试SA准确率对比柱状图。
    显示不同方法在三个案例下的准确率。
    """
    methods = list(all_results[1].keys()) if 1 in all_results else []
    if not methods:
        print("No results to plot for Figure 7")
        return

    n_cases = len(all_results)
    n_methods = len(methods)
    
    fig, ax = plt.subplots(figsize=(16, 6))

    x = np.arange(n_methods)
    width = 0.25
    
    colors = ['#4472C4', '#ED7D31', '#70AD47']
    case_labels = ['Case 1', 'Case 2', 'Case 3']

    for ci, case_id in enumerate(sorted(all_results.keys())):
        accs = [all_results[case_id].get(m, {}).get("Accuracy", 0) for m in methods]
        bars = ax.bar(x + ci * width, accs, width, label=case_labels[ci],
                      color=colors[ci], edgecolor='black', linewidth=0.5)
        
        # 在柱状图上添加数值标签
        for bar, acc in zip(bars, accs):
            if acc > 0:
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.3,
                        f'{acc:.1f}', ha='center', va='bottom', fontsize=7)

    ax.set_xlabel('Methods')
    ax.set_ylabel('Testing SA Accuracy (%)')
    ax.set_title('Figure 7: Testing results of SA accuracy for different methods under three different cases')
    ax.set_xticks(x + width)
    ax.set_xticklabels(methods, rotation=45, ha='right', fontsize=9)
    ax.legend()
    ax.set_ylim([60, 105])
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "figure_7_comparison.png")
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {save_path}")
    return save_path


def generate_table_iv(all_results, save_dir=RESULTS_DIR):
    """
    生成表IV: 不同方法的平均SA性能。
    同时保存为CSV和格式化文本。
    """
    rows = []

    for case_id in sorted(all_results.keys()):
        case_results = all_results[case_id]
        for method in case_results:
            metrics = case_results[method]
            row = {
                "Case": f"Case {case_id}",
                "Method": method,
                "Accuracy (%)": f"{metrics.get('Accuracy', 0):.2f}",
                "Precision (%)": f"{metrics.get('Precision', 0):.2f}",
                "F1-score (%)": f"{metrics.get('F1-score', 0):.2f}",
                "Specificity (%)": f"{metrics.get('Specificity', 0):.2f}",
            }
            rows.append(row)

    df = pd.DataFrame(rows)

    # 保存为CSV文件
    csv_path = os.path.join(save_dir, "table_iv_results.csv")
    df.to_csv(csv_path, index=False)

    # 保存为格式化文本
    txt_path = os.path.join(save_dir, "table_iv_results.txt")
    with open(txt_path, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write("TABLE IV: AVERAGE SA PERFORMANCES OF DIFFERENT ML-BASED SA METHODS\n")
        f.write("UNDER THREE DIFFERENT CASES\n")
        f.write("=" * 100 + "\n\n")
        f.write(df.to_string(index=False))
        f.write("\n\n" + "=" * 100 + "\n")

    # 同时创建表格图片
    fig, ax = plt.subplots(figsize=(16, max(4, len(rows) * 0.3 + 2)))
    ax.axis('off')

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.3)

    # 设置表头样式
    for j, col in enumerate(df.columns):
        table[0, j].set_facecolor('#4472C4')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # 交替行颜色
    for i in range(1, len(rows) + 1):
        color = '#D9E2F3' if i % 2 == 0 else 'white'
        for j in range(len(df.columns)):
            table[i, j].set_facecolor(color)

    ax.set_title(
        'TABLE IV: Average SA Performances of Different ML-Based SA Methods\nUnder Three Different Cases',
        fontsize=12, fontweight='bold', pad=20
    )

    table_path = os.path.join(save_dir, "table_iv_figure.png")
    fig.savefig(table_path, bbox_inches='tight')
    plt.close(fig)

    print(f"  Saved: {csv_path}")
    print(f"  Saved: {txt_path}")
    print(f"  Saved: {table_path}")

    return csv_path, txt_path, table_path


def generate_table_i(save_dir=RESULTS_DIR):
    """生成表I: 数据库描述。"""
    from config import CASE_CONFIG

    data = []
    for case_id, cfg in CASE_CONFIG.items():
        data.append({
            "Case": f"Case {case_id}",
            "Testing System": cfg["description"],
            "N-1 Faults": cfg["n_faults"],
            "Load Range": f"{cfg['load_range'][0]}-{cfg['load_range'][1]}",
            "Total Samples": cfg["n_samples"],
        })

    df = pd.DataFrame(data)
    csv_path = os.path.join(save_dir, "table_i_database.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")


def generate_table_ii(save_dir=RESULTS_DIR):
    """生成表II: 选定特征。"""
    from config import FEATURE_CONFIG

    data = []
    for sys_name, feat_cfg in FEATURE_CONFIG.items():
        data.append({
            "System": sys_name,
            "Branch Features": feat_cfg["branch_features"],
            "Bus Features": feat_cfg["bus_features"],
            "Total Features": feat_cfg["total_features"],
        })

    df = pd.DataFrame(data)
    csv_path = os.path.join(save_dir, "table_ii_features.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")


def generate_table_iii(save_dir=RESULTS_DIR):
    """生成表III: 超参数设置。"""
    from config import HYPERPARAMS

    data = {
        "Parameter": [
            "Number of Clients (N)",
            "Communication Rounds (T)",
            "Local Epochs (E)",
            "Batch Size (B)",
            "Learning Rate (η)",
            "Train/Test Split",
            "MLP Hidden Layers",
            "LSTM Hidden Size",
            "CNN Channels",
            "DP Epsilon (ε)",
            "DP Delta (δ)",
            "DP Clip Norm",
        ],
        "Value": [
            HYPERPARAMS["num_clients"],
            HYPERPARAMS["communication_rounds"],
            HYPERPARAMS["local_epochs"],
            HYPERPARAMS["batch_size"],
            HYPERPARAMS["learning_rate"],
            f"{HYPERPARAMS['train_ratio']*100:.0f}%/{(1-HYPERPARAMS['train_ratio'])*100:.0f}%",
            str(HYPERPARAMS["mlp_hidden"]),
            HYPERPARAMS["lstm_hidden_size"],
            str(HYPERPARAMS["cnn_channels"]),
            HYPERPARAMS["dp_epsilon"],
            HYPERPARAMS["dp_delta"],
            HYPERPARAMS["dp_clip_norm"],
        ],
    }

    df = pd.DataFrame(data)
    csv_path = os.path.join(save_dir, "table_iii_hyperparameters.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")
