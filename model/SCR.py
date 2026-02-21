"""
基线方法：SCR — 单纯复形重构（张海峰团队思路）。
基于单纯复形的子集闭合性，从低阶结构推断高阶单纯形，结合 EM/似然估计。
"""

import numpy as np
from typing import List, Tuple, Optional, Set


def _infer_pairwise_from_timeseries(X: np.ndarray, lambda_l1: float = 0.01) -> np.ndarray:
    """从时间序列用简单回归得到成对连接。"""
    if X.shape[0] < X.shape[1]:
        X = X.T
    T, N = X.shape
    dX = np.zeros_like(X)
    dX[0] = X[1] - X[0]
    dX[-1] = X[-1] - X[-2]
    for t in range(1, T - 1):
        dX[t] = (X[t + 1] - X[t - 1]) / 2.0
    A = np.zeros((N, N))
    try:
        from sklearn.linear_model import Lasso
        for i in range(N):
            Phi = np.column_stack([X[:, j] - X[:, i] for j in range(N) if j != i])
            if Phi.size == 0:
                continue
            y = dX[:, i]
            model = Lasso(alpha=lambda_l1, fit_intercept=False, max_iter=3000)
            model.fit(Phi, y)
            idx = 0
            for j in range(N):
                if j == i:
                    continue
                if np.abs(model.coef_[idx]) > 1e-5:
                    A[i, j] = 1
                idx += 1
        A = np.maximum(A, A.T)
    except Exception:
        # 相关性作为后备
        C = np.corrcoef(X.T)
        A = (np.abs(C) > np.percentile(np.abs(C), 95)).astype(float)
        np.fill_diagonal(A, 0)
    return A


def _simplicial_closure_edges(A: np.ndarray, D: int = 3) -> List[Tuple[int, ...]]:
    """单纯复形：D 阶单纯形当且仅当其所有 2 子集均为边（三角形即三条边都在）。"""
    from itertools import combinations
    N = A.shape[0]
    candidates = []
    for c in combinations(range(N), D):
        c = tuple(sorted(c))
        if D == 3:
            i, j, k = c
            if A[i, j] and A[i, k] and A[j, k]:
                candidates.append(c)
        else:
            if all(A[u][v] for u, v in combinations(c, 2)):
                candidates.append(c)
    return candidates


def run_scr(
    X: np.ndarray,
    D: int = 3,
    lambda_pairwise: float = 0.01,
    em_iter: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    SCR：先成对重构，再在单纯复形闭合条件下生成 D 阶候选，用似然/EM 估计强度并二值化。
    """
    if X.shape[0] < X.shape[1]:
        X = X.T
    T, N = X.shape
    A = _infer_pairwise_from_timeseries(X, lambda_l1=lambda_pairwise)
    candidates = _simplicial_closure_edges(A, D=D)
    if len(candidates) == 0:
        T_bin = np.zeros((N,) * D)
        return A, T_bin
    # 权重估计（用 _em_like_weights 中相同构造，此处直接写）
    dX = np.zeros_like(X)
    dX[0] = X[1] - X[0]
    dX[-1] = X[-1] - X[-2]
    for t in range(1, T - 1):
        dX[t] = (X[t + 1] - X[t - 1]) / 2.0
    Y = dX.ravel(order="F")
    rows = N * T
    K = len(candidates)
    Phi = np.zeros((rows, K))
    for k, edge in enumerate(candidates):
        nodes = list(edge)
        prod = np.ones(T)
        for idx in nodes:
            prod *= X[:, idx]
        for i in nodes:
            Phi[i * T : (i + 1) * T, k] = prod
    try:
        a = np.linalg.lstsq(Phi, Y, rcond=None)[0]
    except Exception:
        a = np.zeros(K)
    theta = np.median(a[a > 0]) if np.any(a > 0) else 0.0
    if theta <= 0:
        theta = np.percentile(a, 80)
    T_bin = np.zeros((N,) * D)
    for k, e in enumerate(candidates):
        if a[k] > theta:
            from itertools import permutations
            for perm in set(permutations(e)):
                T_bin[perm] = 1
    return A, T_bin
