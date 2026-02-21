"""
实验主入口：一键运行指定实验并绘图。
用法：
  python main.py                    # 运行全部实验并绘图
  python main.py precision          # 仅精度实验
  python main.py efficiency         # 仅效率实验
  python main.py robust             # 仅鲁棒性实验
  python main.py param              # 仅参数敏感性实验
  python main.py plot               # 仅根据已有 CSV 绘图（不跑实验）
"""

import sys
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

import config


def run_precision():
    from experiment.precision_exp import main
    return main(n_repeat=config.EXP_DEFAULT["n_repeat"], save_csv=True, do_plot=True)


def run_efficiency():
    from experiment.efficiency_exp import main
    return main(
        N_list=config.EXP_DEFAULT["N_list"],
        n_repeat=1,
        save_csv=True,
        do_plot=True,
    )


def run_robust():
    from experiment.robust_exp import main
    return main(
        flip_ratios=config.EXP_DEFAULT["flip_ratios"],
        n_repeat=1,
        save_csv=True,
        do_plot=True,
    )


def run_param():
    from experiment.param_sensitive import main
    return main(n_repeat=1, save_csv=True, do_plot=True)


def run_plot_only():
    from result.visualize import plot_all
    config.ensure_dirs()
    plot_all()


if __name__ == "__main__":
    config.ensure_dirs()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "precision":
        run_precision()
    elif cmd == "efficiency":
        run_efficiency()
    elif cmd == "robust":
        run_robust()
    elif cmd == "param":
        run_param()
    elif cmd == "plot":
        run_plot_only()
    elif cmd == "all":
        run_precision()
        run_efficiency()
        run_robust()
        run_param()
        run_plot_only()
    else:
        print("用法: python main.py [precision|efficiency|robust|param|plot|all]")
        sys.exit(1)
