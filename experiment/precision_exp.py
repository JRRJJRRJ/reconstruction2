"""
精度性能对比实验：F1、E_dist、P_edge。
运行后写入 result/csv/precision_*.csv，并可直接调用绘图。
"""

import sys
import os
import numpy as np
import time
import csv

# 项目根目录
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import config
from experiment.metrics import tensor_to_hyperedge_set, f1_precision_recall, e_dist, p_edge
from experiment.data_helper import generate_synthetic_hypergraph, get_coords


def run_one(X, coords, A_true, T_true_bin, triangles_true, method_name, D=3):
    """跑单方法，返回 (A_hat, T_bin, time_sec)。"""
    from model import run_hrdc, run_hrck, run_hor, run_dsr, run_scr
    runners = {
        "HRDC": lambda: run_hrdc(X, coords=coords, D=D),
        "HRCK": lambda: run_hrck(X, D=D),
        "HOR": lambda: run_hor(X, D=D),
        "DSR": lambda: run_dsr(X, D=D),
        "SCR": lambda: run_scr(X, D=D),
    }
    if method_name not in runners:
        return None, None, np.nan
    t0 = time.perf_counter()
    out = runners[method_name]()
    elapsed = time.perf_counter() - t0
    if method_name == "HRDC":
        A_hat, T_bin, _ = out
    else:
        A_hat, T_bin = out
    return A_hat, T_bin, elapsed


def main(
    N=40,
    T_len=400,
    n_repeat=2,
    methods=None,
    save_csv=True,
    do_plot=True,
):
    config.ensure_dirs()
    methods = methods or config.METHOD_NAMES
    truth_edges = None
    T_true_bin = None
    all_candidates = None
    results = []  # list of dict

    for rep in range(n_repeat):
        X, A_true, T_true_bin, triangles_true = generate_synthetic_hypergraph(N, T_len, rng=np.random.default_rng(rep))
        coords = get_coords(N, rng=np.random.default_rng(rep + 100))
        truth_edges = set(frozenset(t) for t in triangles_true)
        from itertools import combinations
        all_candidates = set(frozenset(c) for c in combinations(range(N), 3))

        for method_name in methods:
            try:
                A_hat, T_bin, time_sec = run_one(X, coords, A_true, T_true_bin, triangles_true, method_name)
                if T_bin is None:
                    continue
                pred_edges = tensor_to_hyperedge_set(T_bin, order=3)
                f1, p, r = f1_precision_recall(truth_edges, pred_edges)
                pedge = p_edge(truth_edges, pred_edges, all_candidates)
                # E_dist: 仅在真实超边位置比较（T_true 0/1，T_bin 0/1）
                ed = e_dist(T_bin, T_true_bin)
                results.append({
                    "repeat": rep,
                    "method": method_name,
                    "N": N,
                    "T": T_len,
                    "F1": f1,
                    "Precision": p,
                    "Recall": r,
                    "P_edge": pedge,
                    "E_dist": ed,
                    "time_sec": time_sec,
                })
            except Exception as e:
                results.append({
                    "repeat": rep,
                    "method": method_name,
                    "N": N,
                    "T": T_len,
                    "F1": np.nan,
                    "Precision": np.nan,
                    "Recall": np.nan,
                    "P_edge": np.nan,
                    "E_dist": np.nan,
                    "time_sec": np.nan,
                    "error": str(e),
                })

    if save_csv and results:
        path = os.path.join(config.CSV_DIR, "precision_exp.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)

    if do_plot and results:
        _plot_precision(results)
    return results


def _plot_precision(results):
    """绘制精度对比图并保存到 result/fig/。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    config.ensure_dirs()
    df = pd.DataFrame(results)
    if df.empty or "method" not in df.columns:
        return
    agg = df.groupby("method").agg({"F1": "mean", "P_edge": "mean", "E_dist": "mean"}).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    x = range(len(agg))
    axes[0].bar([i - 0.2 for i in x], agg["F1"], width=0.4, label="F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(agg["method"])
    axes[0].set_ylabel("F1")
    axes[0].set_title("F1 分数对比")
    axes[0].legend()

    axes[1].bar([i - 0.2 for i in x], agg["P_edge"], width=0.4, color="orange")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(agg["method"])
    axes[1].set_ylabel("P_edge")
    axes[1].set_title("P_edge 对比")

    axes[2].bar([i - 0.2 for i in x], agg["E_dist"], width=0.4, color="green")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(agg["method"])
    axes[2].set_ylabel("E_dist")
    axes[2].set_title("E_dist 对比")
    plt.tight_layout()
    out = os.path.join(config.FIG_DIR, "precision_comparison.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    main(n_repeat=2, do_plot=True)
