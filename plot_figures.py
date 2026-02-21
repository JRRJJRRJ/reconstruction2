"""
仅绘图脚本：只读 result/csv/*.csv，输出 result/fig/*.pdf 与 *.png。
不依赖 main、model、experiment，直接运行即可：python plot_figures.py
"""

import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]

# 本脚本所在目录为项目根
ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(ROOT, "result", "csv")
FIG_DIR = os.path.join(ROOT, "result", "fig")
os.makedirs(FIG_DIR, exist_ok=True)

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def load(name):
    path = os.path.join(CSV_DIR, f"{name}.csv")
    if not os.path.isfile(path):
        return None
    return pd.read_csv(path, encoding="utf-8")


def plot_precision():
    df = load("precision_exp")
    if df is None or df.empty:
        print("跳过 precision_exp（无 CSV）")
        return
    # 使用默认中文字体，避免 TNR 缺中文字形警告
    agg = df.groupby("method").agg({"F1": "mean", "P_edge": "mean", "E_dist": "mean"}).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    x = list(range(len(agg)))
    w = 0.65
    # 三图颜色：0f2db5、de831b、b91212；三图柱样式不同（无/斜线/网格）
    colors = ["#0f2db5", "#de831b", "#b91212"]
    hatches = ["", "///", "xxx"]
    axes[0].bar(x, agg["F1"], width=w, color=colors[0], align="center", hatch=hatches[0], edgecolor="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(agg["method"])
    axes[0].set_ylabel("F1", fontsize=14)
    axes[0].set_title("F1 ", fontsize=14)
    axes[0].tick_params(axis="both", which="major", direction="in", length=6, width=1.2, labelsize=12)
    axes[0].tick_params(top=True, right=True)

    axes[1].bar(x, agg["P_edge"], width=w, color=colors[1], align="center", hatch=hatches[1], edgecolor="white", linewidth=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(agg["method"])
    axes[1].set_ylabel(r"$P_{\mathrm{edge}}$", fontsize=14)
    axes[1].set_title(r"$P_{\mathrm{edge}}$", fontsize=14)
    axes[1].tick_params(axis="both", which="major", direction="in", length=6, width=1.2, labelsize=12)
    axes[1].tick_params(top=True, right=True)

    axes[2].bar(x, agg["E_dist"], width=w, color=colors[2], align="center", hatch=r"\\\\", edgecolor="white", linewidth=0.8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(agg["method"])
    axes[2].set_ylabel(r"$E_{\mathrm{dist}}$", fontsize=14)
    axes[2].set_title(r"$E_{\mathrm{dist}}$ ", fontsize=14)
    axes[2].tick_params(axis="both", which="major", direction="in", length=6, width=1.2, labelsize=12)
    axes[2].tick_params(top=True, right=True)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(FIG_DIR, f"precision_comparison.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print("已保存:", p)
    plt.close()


def plot_efficiency():
    df = load("efficiency_exp")
    if df is None or df.empty:
        print("跳过 efficiency_exp（无 CSV）")
        return
    color_map = {"DSR": "#2f48b6", "HOR": "#d69134", "HRCK": "#10691d", "HRDC": "#b61029", "SCR": "#7924a7"}
    agg = df.groupby(["N", "method"])["time_sec"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in agg["method"].unique():
        sub = agg[agg["method"] == method]
        c = color_map.get(method, "gray")
        ax.plot(sub["N"], sub["time_sec"], "o-", label=method, color=c, linewidth=2.5, markersize=6)
    ax.set_xlabel("节点数 N", fontsize=14)
    ax.set_ylabel("运行时间 (秒)", fontsize=14)
    ax.tick_params(axis="both", which="major", direction="in", length=8, width=1.5, labelsize=12)
    ax.tick_params(top=True, right=True)
    ax.legend(loc="upper left", prop={"family": "Times New Roman", "size": 13}, frameon=True)
    ax.set_yscale("log")
    plt.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(FIG_DIR, f"efficiency_running_time.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print("已保存:", p)
    plt.close()


def plot_robust():
    df = load("robust_exp")
    if df is None or df.empty:
        print("跳过 robust_exp（无 CSV）")
        return
    # 不全局设 TNR，避免中文“翻转比例”“F1 分数”缺字警告；图例为英文用 TNR 即可
    # 指定色 + 不同线型（无圆点）：DSR→HOR 顺序对应 d73b1e, 4441e9, 0c9d30, 771cb0, e79220
    style_map = {
        "DSR": {"color": "#d73b1e", "ls": ":"},
        "HOR": {"color": "#4441e9", "ls": "-."},
        "HRCK": {"color": "#0c9d30", "ls": "--"},
        "HRDC": {"color": "#771cb0", "ls": "-"},
        "SCR": {"color": "#e79220", "ls": (0, (3, 1, 1, 1))},
    }
    agg = df.groupby(["flip_ratio", "method"])["F1"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for method in agg["method"].unique():
        sub = agg[agg["method"] == method].sort_values("flip_ratio")
        s = style_map.get(method, {"color": "gray", "ls": "-"})
        ax.plot(
            sub["flip_ratio"] * 100,
            sub["F1"],
            color=s["color"],
            linestyle=s["ls"],
            linewidth=2.5,
            label=method,
        )
    ax.set_xlabel("翻转比例 (%)", fontsize=14)
    ax.set_ylabel("F1 ", fontsize=14)
    ax.tick_params(axis="both", which="major", direction="in", length=6, width=1.2, labelsize=12)
    ax.tick_params(top=True, right=True)
    ax.legend(
        loc="upper right",
        prop={"family": "Times New Roman", "size": 14},
        frameon=True,
        handlelength=3.5,
        handletextpad=1.2,
    )
    plt.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(FIG_DIR, f"robust_flip_f1.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print("已保存:", p)
    plt.close()


def plot_param_sensitive():
    """
    5.5 参数对重构性能的影响：η（损耗系数）与 θ_R（可及性阈值）共同调控 F1。
    一张图中同时展示两参数：横轴 θ_R，纵轴 F1，每条曲线对应一个 η。
    """
    df = load("param_sensitive")
    if df is None or df.empty:
        print("跳过 param_sensitive（无 CSV）")
        return
    agg = df.groupby(["eta", "theta_R"])["F1"].mean().reset_index()
    pivot = agg.pivot(index="eta", columns="theta_R", values="F1")
    pivot = pivot.sort_index(ascending=True)
    eta_vals = pivot.index.values
    theta_vals = pivot.columns.values
    fig, ax = plt.subplots(figsize=(8, 5))
    # 横轴 θ_R，纵轴 F1，每条线一个 η；颜色、线型、标记点形状均不同
    colors = ["#189862", "#1c30c2", "#ab7417", "#de203a", "#9517d9"]
    linestyles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]
    markers = ["o", "^", "s", "D", "v"]  # 圆、上三角、方、菱形、下三角
    for i, eta in enumerate(eta_vals):
        row = pivot.loc[eta].values
        c = colors[i % len(colors)]
        ls = linestyles[i % len(linestyles)]
        mk = markers[i % len(markers)]
        ax.plot(theta_vals, row, color=c, linestyle=ls, marker=mk, linewidth=2, markersize=6, label=rf"$\eta$={eta}")
    ax.set_title(r"损耗系数 $\eta$ 与可及性阈值 $\theta_R$ 对 F1 的影响", fontsize=14, fontweight="bold")
    ax.set_xlabel(r"$\theta_R$", fontsize=14)
    ax.set_ylabel("F1", fontsize=14)
    ax.set_ylim(0.6, 1.0)
    ax.tick_params(axis="both", which="major", direction="in", length=6, width=1.2, labelsize=11, pad=6)
    ax.tick_params(top=True, right=True)
    ax.legend(loc="best", fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(FIG_DIR, f"param_sensitive_heatmap.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print("已保存:", p)
    plt.close()


if __name__ == "__main__":
    print("仅绘图，读取 result/csv/，输出 result/fig/")
    plot_precision()
    plot_efficiency()
    plot_robust()
    plot_param_sensitive()
    print("完成。")
