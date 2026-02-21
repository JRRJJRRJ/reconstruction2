"""
成对网络重构：基于压缩感知的 LASSO 稀疏回归。
论文：Y_i = Φ_i a_i + ε_i，min ||Y_i - Φ_i a_i||_2^2 + λ||a_i||_1；
耦合函数 g(x_j, x_i) = x_j - x_i。
"""

import numpy as np
from typing import Optional

# 优先使用 sklearn 的 Lasso（坐标下降），若无则用 scipy 最小二乘 + 软阈值迭代
try:
    from sklearn.linear_model import Lasso
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def state_derivative_central(X: np.ndarray) -> np.ndarray:
    """
    用中心差分近似节点状态导数 dX/dt。
    X: (T, N) 或 (N, T)。返回与 X 同形的 dX。
    """
    X = np.asarray(X)
    if X.shape[0] < X.shape[1]:
        X = X.T  # (T, N)
    T, N = X.shape
    dX = np.zeros_like(X)
    dX[0] = X[1] - X[0]
    dX[-1] = X[-1] - X[-2]
    for t in range(1, T - 1):
        dX[t] = (X[t + 1] - X[t - 1]) / 2.0
    return dX


def coupling_g_linear(x_i: np.ndarray, x_j: np.ndarray) -> np.ndarray:
    """线性差分耦合 g(x_j, x_i) = x_j - x_i。"""
    return x_j - x_i


def build_Phi_i(X: np.ndarray, i: int) -> np.ndarray:
    """
    对节点 i 构造设计矩阵 Φ_i ∈ R^{T × N}：
    第 j 列为 g(x_j, x_i) = x_j - x_i（时间序列）；j=i 时可用 0 或省略（论文中 j≠i）。
    这里保留所有 j，第 i 列置 0，便于 a_i 与节点下标一一对应。
    """
    if X.shape[0] < X.shape[1]:
        X = X.T
    T, N = X.shape
    Phi = np.zeros((T, N))
    x_i = X[:, i]
    for j in range(N):
        if j == i:
            Phi[:, j] = 0.0
        else:
            Phi[:, j] = coupling_g_linear(x_i, X[:, j])
    return Phi


def build_Y_i(X: np.ndarray, dX: Optional[np.ndarray] = None) -> np.ndarray:
    """构造所有节点的观测导数向量。返回 (N, T) 每行即 Y_i。"""
    if dX is None:
        if X.shape[0] < X.shape[1]:
            X = X.T
        dX = state_derivative_central(X)
    if dX.shape[0] < dX.shape[1]:
        dX = dX.T
    return dX  # (T, N) -> 每列为一个 Y_i


def solve_lasso_node(Y_i: np.ndarray, Phi_i: np.ndarray, lam: float) -> np.ndarray:
    """对单节点 i 求解 LASSO：min ||Y_i - Phi_i a_i||_2^2 + lam ||a_i||_1。"""
    if HAS_SKLEARN:
        model = Lasso(alpha=lam, fit_intercept=False, max_iter=10000)
        model.fit(Phi_i, Y_i)
        return model.coef_
    # 简单 ISTA/FISTA 软阈值迭代
    a = np.zeros(Phi_i.shape[1])
    L = np.linalg.norm(Phi_i, 2) ** 2 + 1e-8
    for _ in range(2000):
        grad = Phi_i.T @ (Phi_i @ a - Y_i)
        a = a - grad / L
        # 软阈值
        a = np.sign(a) * np.maximum(np.abs(a) - lam / L, 0)
    return a


def pairwise_reconstruct(
    X: np.ndarray,
    lambda_l1: float = 0.01,
    dX: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    从节点状态时间序列 X 重构成对邻接矩阵 A。
    X: (T, N) 或 (N, T)，T 为时间步数，N 为节点数。
    lambda_l1: LASSO 正则化系数 λ。
    返回 A_hat (N, N)，二值化：A_ij=1 当且仅当 a_i[j] 或 a_j[i] 非零。
    """
    X = np.asarray(X)
    if X.shape[0] < X.shape[1]:
        X = X.T
    T, N = X.shape
    if dX is None:
        dX = state_derivative_central(X)
    A_hat = np.zeros((N, N))
    for i in range(N):
        Y_i = dX[:, i]
        Phi_i = build_Phi_i(X, i)
        a_i = solve_lasso_node(Y_i, Phi_i, lambda_l1)
        for j in range(N):
            if j != i and (np.abs(a_i[j]) > 1e-6):
                A_hat[i, j] = 1
    # 对称化：若 a_i[j] 或 a_j[i] 非零则置 1
    A_hat = np.maximum(A_hat, A_hat.T)
    return A_hat
