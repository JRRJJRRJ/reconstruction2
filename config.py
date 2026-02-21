# 全局配置：路径、默认参数、实验设置

import os

# 项目根目录
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 结果目录
RESULT_DIR = os.path.join(ROOT_DIR, "result")
CSV_DIR = os.path.join(RESULT_DIR, "csv")
FIG_DIR = os.path.join(RESULT_DIR, "fig")
LOG_DIR = os.path.join(RESULT_DIR, "log")

# 数据目录（可选）
DATA_DIR = os.path.join(ROOT_DIR, "data")
SYNTHETIC_DIR = os.path.join(DATA_DIR, "synthetic")
REAL_DIR = os.path.join(DATA_DIR, "real")

# 方法名称（用于图例与 CSV 表头）
METHOD_NAMES = ["HRDC", "HRCK", "HOR", "DSR", "SCR"]

# HRDC 默认参数（与论文实验设置一致）
HRDC_DEFAULT = {
    "eta": 0.03,
    "theta_R": 0.5,
    "lambda_pairwise": 0.01,
    "lambda1": 0.01,
    "lambda2": 0.1,
    "admm_max_iter": 500,
    "admm_tol": 1e-6,
    "D": 3,
}

# 基线默认参数
HRCK_DEFAULT = {"lambda_pairwise": 0.01, "lambda1": 0.01, "lambda2": 0.1, "k_ratio": 0.1, "community_max_iter": 70}
HOR_DEFAULT = {"rank": 15, "lambda1": 0.01}
DSR_DEFAULT = {"alpha": 0.01, "max_iter": 500}
SCR_DEFAULT = {"lambda_pairwise": 0.01, "em_iter": 100}

# 实验默认：时间序列长度、节点规模、重复次数
EXP_DEFAULT = {
    "T_len": 500,
    "N_list": [20, 30, 40, 50],  # 效率实验节点数列表
    "n_repeat": 2,  # 每组重复次数（正式实验可改为 10）
    "flip_ratios": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],  # 鲁棒性实验翻转比例
    "param_eta": [0.01, 0.02, 0.03, 0.04, 0.05],
    "param_theta_R": [0.3, 0.4, 0.5, 0.6, 0.7],
}


def ensure_dirs():
    """确保 result 下 csv/fig/log 目录存在。"""
    for d in (CSV_DIR, FIG_DIR, LOG_DIR):
        os.makedirs(d, exist_ok=True)
