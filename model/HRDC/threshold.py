"""
动态阈值与二值化：基于 BIC 的自适应阈值选择。
论文：θ* = argmin_θ [-2 log L(θ) + log(T)·df(θ)]，二值化 T̃ = 1 if T̂ > θ* else 0。
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Union


def _log_likelihood_gaussian(residuals: np.ndarray, sigma2: float) -> float:
    """高斯噪声下观测的 log 似然（常数项可省略，仅用于 BIC 比较）。"""
    n = len(residuals)
    if sigma2 <= 0:
        return -np.inf
    return -0.5 * n * np.log(2 * np.pi * sigma2) - 0.5 * np.sum(residuals ** 2) / sigma2


def bic_criterion(
    log_lik: float,
    n_params: int,
    n_samples: int,
) -> float:
    """BIC = -2*log L + log(n)*df。"""
    return -2.0 * log_lik + np.log(n_samples) * n_params


def bic_threshold_binarize(
    T_hat_values: np.ndarray,
    n_samples: int,
    theta_candidates: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """
    基于 BIC 选择最优二值化阈值 θ*，并返回二值化后的 0/1 向量。
    T_hat_values: 重构得到的交互强度一维数组（如候选超边上的 a_star）。
    n_samples: 用于 BIC 的样本量（如时间步 T 或 NT）。
    返回 (theta_star, binary_labels)，binary_labels[i]=1 当 T_hat_values[i]>theta_star。
    """
    T_hat_values = np.asarray(T_hat_values).ravel()
    if theta_candidates is None:
        vals = np.sort(T_hat_values)
        # 在值域上取若干分位数作为候选阈值
        theta_candidates = np.unique(
            np.percentile(vals, np.linspace(5, 95, 30))
        )
        if len(theta_candidates) == 0:
            theta_candidates = np.array([0.0, np.median(vals), np.max(vals) + 1e-6])
    best_bic = np.inf
    best_theta = 0.0
    for theta in theta_candidates:
        binary = (T_hat_values > theta).astype(float)
        df = int(np.sum(binary))  # 非零超边数
        # 简化似然：把二值化后的结构视为模型，用残差方差估计
        # L(θ) 可设为：给定 θ 下“选中的边”的拟合优度。这里用选中数量与强度分布的似然近似
        # 若采用“选中的边数”为自由度，似然用 T_hat 与阈值化后的拟合
        pred = np.where(T_hat_values > theta, T_hat_values, 0.0)
        residual = T_hat_values - pred  # 或 T_hat - (T_hat > theta) * T_hat
        sigma2 = np.var(residual) + 1e-12
        log_lik = _log_likelihood_gaussian(residual, sigma2)
        bic = bic_criterion(log_lik, df, n_samples)
        if bic < best_bic:
            best_bic = bic
            best_theta = theta
    binary_labels = (T_hat_values > best_theta).astype(np.float64)
    return float(best_theta), binary_labels


def binarize_tensor_from_edges(
    candidate_edges: List[Tuple[int, ...]],
    a_star: np.ndarray,
    theta: float,
    N: int,
    order: int = 3,
) -> np.ndarray:
    """
    根据候选边、强度向量 a_star 与阈值 θ 得到 D 阶二值张量 T_bin。
    T_bin[i1,...,iD] = 1 当且仅当对应超边在候选集中且 a_star > θ。
    """
    shape = (N,) * order
    T_bin = np.zeros(shape)
    for k, edge in enumerate(candidate_edges):
        if k >= len(a_star):
            break
        if a_star[k] <= theta:
            continue
        from itertools import permutations
        for perm in set(permutations(edge)):
            T_bin[perm] = 1
    return T_bin
