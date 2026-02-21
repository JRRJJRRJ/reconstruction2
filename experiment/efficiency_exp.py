"""
效率对比实验：不同网络规模 N 下的运行时间。
写入 result/csv/efficiency_exp.csv，并直接绘图。
"""

import sys
import os
import numpy as np
import time
import csv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import config
from experiment.data_helper import generate_synthetic_hypergraph, get_coords


def main(
    N_list=None,
    T_len=400,
    n_repeat=1,
    methods=None,
    save_csv=True,
    do_plot=True,
):
    config.ensure_dirs()
    N_list = N_list or config.EXP_DEFAULT["N_list"]
    methods = methods or config.METHOD_NAMES
    results = []

    for N in N_list:
        for rep in range(n_repeat):
            X, A_true, T_true, triangles = generate_synthetic_hypergraph(N, T_len, rng=np.random.default_rng(rep))
            coords = get_coords(N, rng=np.random.default_rng(rep + 100))
            for method_name in methods:
                try:
                    from model import run_hrdc, run_hrck, run_hor, run_dsr, run_scr
                    runners = {
                        "HRDC": lambda: run_hrdc(X, coords=coords, D=3),
                        "HRCK": lambda: run_hrck(X, D=3),
                        "HOR": lambda: run_hor(X, D=3),
                        "DSR": lambda: run_dsr(X, D=3),
                        "SCR": lambda: run_scr(X, D=3),
                    }
                    if method_name not in runners:
                        continue
                    t0 = time.perf_counter()
                    runners[method_name]()
                    elapsed = time.perf_counter() - t0
                    results.append({"N": N, "method": method_name, "time_sec": elapsed, "repeat": rep})
                except Exception as e:
                    results.append({"N": N, "method": method_name, "time_sec": np.nan, "repeat": rep, "error": str(e)})

    if save_csv and results:
        path = os.path.join(config.CSV_DIR, "efficiency_exp.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)

    if do_plot and results:
        _plot_efficiency(results)
    return results


def _plot_efficiency(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    config.ensure_dirs()
    df = pd.DataFrame(results)
    if df.empty:
        return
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
    out = os.path.join(config.FIG_DIR, "efficiency_running_time.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print("Saved", out)


if __name__ == "__main__":
    main(N_list=[20, 30, 40], n_repeat=1, do_plot=True)
