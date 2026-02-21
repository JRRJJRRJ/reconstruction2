"""
基线方法：DSR — 动力系统反演重构。
参考：Monti et al. 2024，从时间序列建立状态导数与拓扑的非线性关系，稀疏张量恢复。
"""

import numpy as np
from typing import List, Tuple, Optional


def _state_derivative(X: np.ndarray) -> np.ndarray:
    if X.shape[0] < X.shape[1]:
        X = X.T
    T, N = X.shape
    dX = np.zeros_like(X)
    dX[0] = X[1] - X[0]
    dX[-1] = X[-1] - X[-2]
    for t in range(1, T - 1):
        dX[t] = (X[t + 1] - X[t - 1]) / 2.0
    return dX


def run_dsr(
    X: np.ndarray,
    D: int = 3,
    alpha: float = 0.01,
    max_iter: int = 500,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    DSR：动力系统反演。将重构写为 min ||dX - F(X, T)||^2 + 稀疏正则，迭代拟合 T。
    此处简化为：全候选设计矩阵 + 梯度下降/近端梯度求稀疏 T，再二值化。
    """
    if X.shape[0] < X.shape[1]:
        X = X.T
    T_len, N = X.shape
    from itertools import combinations
    candidates = list(combinations(range(N), D))
    if len(candidates) > 4000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(candidates), 4000, replace=False)
        candidates = [candidates[i] for i in idx]
    candidates = [tuple(sorted(c)) for c in candidates]
    dX = _state_derivative(X)
    Y = dX.ravel(order="F")
    rows = N * T_len
    K = len(candidates)
    Phi = np.zeros((rows, K), dtype=np.float64)
    for k, edge in enumerate(candidates):
        nodes = list(edge)
        prod = np.ones(T_len, dtype=np.float64)
        for idx in nodes:
            prod *= X[:, idx]
        for i in nodes:
            Phi[i * T_len : (i + 1) * T_len, k] = prod
    # 列归一化，避免 Phi @ a 溢出
    col_norm = np.linalg.norm(Phi, axis=0)
    col_norm[col_norm < 1e-12] = 1.0
    Phi = Phi / col_norm
    # 梯度下降 + L1 近端（限制 a 与梯度规模，防止溢出/NaN）
    a = np.zeros(K, dtype=np.float64)
    for step in range(max_iter):
        Phi_a = np.clip(Phi @ a, -1e10, 1e10)
        residual = Y - Phi_a
        residual = np.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0)
        grad = -Phi.T @ residual
        grad = np.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        grad = np.clip(grad, -1e6, 1e6)
        a = a - alpha * grad
        a = np.sign(a) * np.maximum(np.abs(a) - alpha * 0.1, 0)
        a = np.clip(a, -1e4, 1e4)
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    theta = np.percentile(a[a > 0], 75) if np.any(a > 0) else 0.0
    T_bin = np.zeros((N,) * D)
    for k, e in enumerate(candidates):
        if a[k] > theta:
            from itertools import permutations
            for perm in set(permutations(e)):
                T_bin[perm] = 1
    # 成对矩阵：从含 i,j 的高阶边强度聚合
    A = np.zeros((N, N))
    for k, edge in enumerate(candidates):
        for i in edge:
            for j in edge:
                if i != j and a[k] > 0:
                    A[i, j] += np.abs(a[k])
    if np.any(A > 0):
        th = np.percentile(A[A > 0], 90)
        A = (A >= th).astype(float)
    np.fill_diagonal(A, 0)
    return A, T_bin
