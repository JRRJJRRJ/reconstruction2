"""
参数敏感性分析：损耗系数 eta、可及性阈值 theta_R 等对 HRDC F1 的影响。
写入 result/csv/param_sensitive.csv，并直接绘图（热力图/折线）。
"""

import sys
import os
import numpy as np
import csv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import config
from experiment.metrics import tensor_to_hyperedge_set, f1_precision_recall
from experiment.data_helper import generate_synthetic_hypergraph, get_coords


def main(
    N=35,
    T_len=400,
    param_eta=None,
    param_theta_R=None,
    n_repeat=1,
    save_csv=True,
    do_plot=True,
):
    config.ensure_dirs()
    param_eta = param_eta or config.EXP_DEFAULT["param_eta"]
    param_theta_R = param_theta_R or config.EXP_DEFAULT["param_theta_R"]
    results = []

    for rep in range(n_repeat):
        X, A_true, T_true_bin, triangles_true = generate_synthetic_hypergraph(N, T_len, rng=np.random.default_rng(rep))
        coords = get_coords(N, rng=np.random.default_rng(rep + 100))
        truth_edges = set(frozenset(t) for t in triangles_true)

        for eta in param_eta:
            for theta_R in param_theta_R:
                try:
                    from model import run_hrdc
                    A_hat, T_bin, _ = run_hrdc(
                        X, coords=coords, D=3,
                        eta=eta, theta_R=theta_R,
                        lambda_pairwise=config.HRDC_DEFAULT["lambda_pairwise"],
                        lambda1=config.HRDC_DEFAULT["lambda1"],
                        lambda2=config.HRDC_DEFAULT["lambda2"],
                    )
                    pred_edges = tensor_to_hyperedge_set(T_bin, order=3)
                    f1, p, r = f1_precision_recall(truth_edges, pred_edges)
                    results.append({
                        "repeat": rep,
                        "eta": eta,
                        "theta_R": theta_R,
                        "F1": f1,
                        "Precision": p,
                        "Recall": r,
                        "N": N,
                        "T": T_len,
                    })
                except Exception as e:
                    results.append({
                        "repeat": rep,
                        "eta": eta,
                        "theta_R": theta_R,
                        "F1": np.nan,
                        "Precision": np.nan,
                        "Recall": np.nan,
                        "N": N,
                        "T": T_len,
                        "error": str(e),
                    })

    if save_csv and results:
        path = os.path.join(config.CSV_DIR, "param_sensitive.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)

    if do_plot and results:
        _plot_param_sensitive(results)
    return results


def _plot_param_sensitive(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    config.ensure_dirs()
    df = pd.DataFrame(results)
    if df.empty:
        return
    agg = df.groupby(["eta", "theta_R"])["F1"].mean().reset_index()
    # 热力图
    pivot = agg.pivot(index="eta", columns="theta_R", values="F1")
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{x:.2f}" for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{y:.2f}" for y in pivot.index])
    ax.set_xlabel("theta_R")
    ax.set_ylabel("eta")
    ax.set_title("参数敏感性 (F1)")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    out = os.path.join(config.FIG_DIR, "param_sensitive_heatmap.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    main(
        param_eta=[0.01, 0.02, 0.03, 0.04],
        param_theta_R=[0.3, 0.5, 0.7],
        n_repeat=1,
        do_plot=True,
    )
