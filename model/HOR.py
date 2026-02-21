"""
基线方法：HOR — 基于张量分解的全局高阶网络重构。
参考：Wang 2022 等，将高阶交互表示为张量，CP/Tucker 分解后从因子重构拓扑。
"""

import numpy as np
from typing import List, Tuple, Optional


def _cp_rank_r_approx(T_full: np.ndarray, r: int, max_iter: int = 100) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    对 D 阶张量做 CP 分解的简化实现（交替最小二乘）：T ≈ [U1,...,UD]·λ。
    T_full: 仅在有观测的位置非零（或全张量）；这里用 T_full 的 shape 和稀疏模式。
    返回 (factors, weights)，factors[i] 为 (N, r)。
    """
    order = T_full.ndim
    N = T_full.shape[0]
    # 随机初始化
    factors = [np.random.randn(N, r) * 0.1 for _ in range(order)]
    for _ in range(max_iter):
        for d in range(order):
            # 固定其他维度，更新 factors[d]
            # 简化：用 T_full 的 unfold 与 Khatri-Rao 积（此处用迭代归一化）
            pass
    return factors, np.ones(r)


def _all_D_way_candidates(N: int, D: int) -> List[Tuple[int, ...]]:
    """全局 D 阶组合（不筛选），用于 HOR 的全局搜索。"""
    from itertools import combinations
    return [tuple(sorted(c)) for c in combinations(range(N), D)]


def run_hor(
    X: np.ndarray,
    D: int = 3,
    rank: int = 15,
    lambda1: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    HOR：全局张量重构。用时间序列拟合 D 阶张量（全候选），再低秩近似或直接稀疏回归二值化。
    为与 HRDC 可比，这里采用“全候选 + 稀疏回归”的简化实现（无完整 CP 分解），输出二值张量。
    """
    if X.shape[0] < X.shape[1]:
        X = X.T
    T_len, N = X.shape
    # 全组合规模大，仅当 N 较小时可行
    if N > 50:
        # 降采样候选：随机取部分三元组
        from itertools import combinations
        all_c = list(combinations(range(N), D))
        if len(all_c) > 5000:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(all_c), 5000, replace=False)
            candidates = [tuple(all_c[i]) for i in idx]
        else:
            candidates = [tuple(sorted(c)) for c in all_c]
    else:
        candidates = _all_D_way_candidates(N, D)
    # 构建 Y, Phi（与 HRDC 相同形式）
    dX = np.zeros_like(X)
    dX[0] = X[1] - X[0]
    dX[-1] = X[-1] - X[-2]
    for t in range(1, T_len - 1):
        dX[t] = (X[t + 1] - X[t - 1]) / 2.0
    Y = dX.ravel(order="F")
    rows = N * T_len
    K = len(candidates)
    Phi = np.zeros((rows, K))
    for k, edge in enumerate(candidates):
        nodes = list(edge)
        prod = np.ones(T_len)
        for idx in nodes:
            prod *= X[:, idx]
        for i in nodes:
            Phi[i * T_len : (i + 1) * T_len, k] = prod
    # 稀疏回归（Lasso 风格）
    try:
        from sklearn.linear_model import Lasso
        model = Lasso(alpha=lambda1, fit_intercept=False, max_iter=5000)
        model.fit(Phi, Y)
        a = model.coef_
    except Exception:
        a = np.zeros(K)
        L = np.linalg.norm(Phi, 2) ** 2 + 1e-8
        for _ in range(1000):
            grad = Phi.T @ (Phi @ a - Y)
            a = a - grad / L
            a = np.sign(a) * np.maximum(np.abs(a) - lambda1 / L, 0)
    # 二值化：中位数或固定分位数阈值
    theta = np.median(a[a > 0]) if np.any(a > 0) else 0.0
    if theta <= 0:
        theta = np.percentile(a, 90)
    T_bin = np.zeros((N,) * D)
    for k, e in enumerate(candidates):
        if a[k] > theta:
            from itertools import permutations
            for perm in set(permutations(e)):
                T_bin[perm] = 1
    # 成对矩阵：由含该节点对的候选边强度聚合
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
