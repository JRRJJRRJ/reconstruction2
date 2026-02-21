"""
鲁棒性实验：对节点状态施加随机翻转（5%~30%），观察 F1 衰减。
写入 result/csv/robust_exp.csv，并直接绘图。
"""

import sys
import os
import numpy as np
import time
import csv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import config
from experiment.metrics import tensor_to_hyperedge_set, f1_precision_recall
from experiment.data_helper import generate_synthetic_hypergraph, get_coords


def flip_states(X: np.ndarray, ratio: float, rng: np.random.Generator, flip_infected_only=False):
    """按比例随机翻转节点状态。X 为 (T, N)。若为 ±1 则翻转符号，否则 0/1 翻转。"""
    X = np.asarray(X).copy()
    T, N = X.shape
    n_flip = int(T * N * ratio)
    if n_flip <= 0:
        return X
    if flip_infected_only and np.amin(X) >= 0:
        idx_inf = np.where(X.ravel() == 1)[0]
        if len(idx_inf) > 0:
            choice = rng.choice(idx_inf, size=min(n_flip, len(idx_inf)), replace=False)
        else:
            choice = rng.choice(T * N, size=min(n_flip, T * N), replace=False)
    else:
        choice = rng.choice(T * N, size=min(n_flip, T * N), replace=False)
    flat = X.ravel()
    for i in choice:
        if np.amin(X) < 0:
            flat[i] = -flat[i]
        else:
            flat[i] = 1 - flat[i]
    return X


def main(
    N=35,
    T_len=400,
    flip_ratios=None,
    n_repeat=1,
    methods=None,
    save_csv=True,
    do_plot=True,
):
    config.ensure_dirs()
    flip_ratios = flip_ratios or config.EXP_DEFAULT["flip_ratios"]
    methods = methods or config.METHOD_NAMES
    results = []

    for rep in range(n_repeat):
        X, A_true, T_true_bin, triangles_true = generate_synthetic_hypergraph(N, T_len, rng=np.random.default_rng(rep))
        coords = get_coords(N, rng=np.random.default_rng(rep + 100))
        truth_edges = set(frozenset(t) for t in triangles_true)

        for ratio in flip_ratios:
            X_noisy = flip_states(X, ratio, np.random.default_rng(rep + int(ratio * 100)))
            for method_name in methods:
                try:
                    from model import run_hrdc, run_hrck, run_hor, run_dsr, run_scr
                    runners = {
                        "HRDC": lambda: run_hrdc(X_noisy, coords=coords, D=3),
                        "HRCK": lambda: run_hrck(X_noisy, D=3),
                        "HOR": lambda: run_hor(X_noisy, D=3),
                        "DSR": lambda: run_dsr(X_noisy, D=3),
                        "SCR": lambda: run_scr(X_noisy, D=3),
                    }
                    if method_name not in runners:
                        continue
                    out = runners[method_name]()
                    if method_name == "HRDC":
                        A_hat, T_bin, _ = out
                    else:
                        A_hat, T_bin = out
                    pred_edges = tensor_to_hyperedge_set(T_bin, order=3)
                    f1, _, _ = f1_precision_recall(truth_edges, pred_edges)
                    results.append({
                        "repeat": rep,
                        "flip_ratio": ratio,
                        "method": method_name,
                        "F1": f1,
                        "N": N,
                        "T": T_len,
                    })
                except Exception as e:
                    results.append({
                        "repeat": rep,
                        "flip_ratio": ratio,
                        "method": method_name,
                        "F1": np.nan,
                        "N": N,
                        "T": T_len,
                        "error": str(e),
                    })

    if save_csv and results:
        path = os.path.join(config.CSV_DIR, "robust_exp.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)

    if do_plot and results:
        _plot_robust(results)
    return results


def _plot_robust(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    config.ensure_dirs()
    df = pd.DataFrame(results)
    if df.empty:
        return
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
    out = os.path.join(config.FIG_DIR, "robust_flip_f1.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    main(flip_ratios=[0.05, 0.10, 0.20, 0.30], n_repeat=1, do_plot=True)
