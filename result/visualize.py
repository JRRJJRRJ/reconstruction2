"""
结果可视化：从 result/csv/ 读取实验 CSV，生成图表保存到 result/fig/。
可直接运行以根据已有 CSV 绘图：python result/visualize.py
"""

import sys
import os
import glob

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import config


def load_csv(name: str):
    """加载 result/csv/ 下指定名称的 CSV（不含后缀）。"""
    path = os.path.join(config.CSV_DIR, f"{name}.csv")
    if not os.path.isfile(path):
        return None
    import pandas as pd
    return pd.read_csv(path, encoding="utf-8")


def plot_precision():
    """精度对比：F1 / P_edge / E_dist 柱状图。"""
    df = load_csv("precision_exp")
    if df is None or df.empty:
        print("未找到 precision_exp.csv，跳过精度图")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    config.ensure_dirs()
    agg = df.groupby("method").agg({"F1": "mean", "P_edge": "mean", "E_dist": "mean"}).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    x = range(len(agg))
    w = 0.4
    axes[0].bar([i - w/2 for i in x], agg["F1"], width=w, color="steelblue")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(agg["method"])
    axes[0].set_ylabel("F1")
    axes[0].set_title("F1 分数对比")

    axes[1].bar([i - w/2 for i in x], agg["P_edge"], width=w, color="coral")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(agg["method"])
    axes[1].set_ylabel("P_edge")
    axes[1].set_title("P_edge 对比")

    axes[2].bar([i - w/2 for i in x], agg["E_dist"], width=w, color="seagreen")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(agg["method"])
    axes[2].set_ylabel("E_dist")
    axes[2].set_title("E_dist 对比")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        out = os.path.join(config.FIG_DIR, f"precision_comparison.{ext}")
        fig.savefig(out, bbox_inches="tight")
        print("已保存:", out)
    plt.close()


def plot_efficiency():
    """效率对比：运行时间 vs 节点数 N 折线图（对数纵轴）。"""
    df = load_csv("efficiency_exp")
    if df is None or df.empty:
        print("未找到 efficiency_exp.csv，跳过效率图")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    config.ensure_dirs()
    agg = df.groupby(["N", "method"])["time_sec"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in agg["method"].unique():
        sub = agg[agg["method"] == method]
        ax.plot(sub["N"], sub["time_sec"], "o-", label=method)
    ax.set_xlabel("节点数 N")
    ax.set_ylabel("运行时间 (秒)")
    ax.set_title("运行时间 vs 网络规模")
    ax.legend()
    ax.set_yscale("log")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        out = os.path.join(config.FIG_DIR, f"efficiency_running_time.{ext}")
        fig.savefig(out, bbox_inches="tight")
        print("已保存:", out)
    plt.close()


def plot_robust():
    """鲁棒性：翻转比例 vs F1 折线图。"""
    df = load_csv("robust_exp")
    if df is None or df.empty:
        print("未找到 robust_exp.csv，跳过鲁棒性图")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    config.ensure_dirs()
    agg = df.groupby(["flip_ratio", "method"])["F1"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in agg["method"].unique():
        sub = agg[agg["method"] == method]
        ax.plot(sub["flip_ratio"] * 100, sub["F1"], "o-", label=method)
    ax.set_xlabel("翻转比例 (%)")
    ax.set_ylabel("F1 分数")
    ax.set_title("鲁棒性：数据扰动下 F1 衰减")
    ax.legend()
    plt.tight_layout()
    for ext in ("pdf", "png"):
        out = os.path.join(config.FIG_DIR, f"robust_flip_f1.{ext}")
        fig.savefig(out, bbox_inches="tight")
        print("已保存:", out)
    plt.close()


def plot_param_sensitive():
    """参数敏感性：eta × theta_R 热力图。"""
    df = load_csv("param_sensitive")
    if df is None or df.empty:
        print("未找到 param_sensitive.csv，跳过参数敏感性图")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    config.ensure_dirs()
    agg = df.groupby(["eta", "theta_R"])["F1"].mean().reset_index()
    pivot = agg.pivot(index="eta", columns="theta_R", values="F1")
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{x:.2f}" for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{y:.2f}" for y in pivot.index])
    ax.set_xlabel("theta_R")
    ax.set_ylabel("eta")
    ax.set_title("HRDC 参数敏感性 (F1)")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        out = os.path.join(config.FIG_DIR, f"param_sensitive_heatmap.{ext}")
        fig.savefig(out, bbox_inches="tight")
        print("已保存:", out)
    plt.close()


def plot_all():
    """根据 result/csv/ 下现有 CSV 绘制全部可用图表。"""
    config.ensure_dirs()
    plot_precision()
    plot_efficiency()
    plot_robust()
    plot_param_sensitive()


if __name__ == "__main__":
    plot_all()
