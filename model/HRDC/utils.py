"""
HRDC 工具函数：有效距离计算、互信息、衰减模型。
对应论文：有效距离 d_ij^eff = d_ij^phy / (ψ(I_ij) + ε)，可及性 R_ij = exp(-η·d_ij^eff)。
"""

import numpy as np
from typing import Optional, Callable


def physical_distance(
    coords: np.ndarray,
    i: int,
    j: int,
) -> float:
    """
    节点 i 与 j 的物理欧氏距离。
    coords: shape (N, dim)，每行为节点坐标（如二维 [x,y] 或经纬度）。
    """
    return float(np.linalg.norm(coords[i] - coords[j]))


def pairwise_physical_distances(coords: np.ndarray) -> np.ndarray:
    """
    计算所有节点对的物理距离矩阵 D_phy[i,j] = ||coords[i]-coords[j]||。
    coords: (N, dim)。无坐标时可用拓扑距离或全 1 的占位。
    """
    N = coords.shape[0]
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            d = np.linalg.norm(coords[i] - coords[j])
            D[i, j] = D[j, i] = d
    return D


def discretize_for_mi(x: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """将连续序列离散化为 bin 索引，用于互信息估计。"""
    x = np.asarray(x).ravel()
    if n_bins >= len(np.unique(x)):
        n_bins = max(2, len(np.unique(x)))
    bins = np.percentile(x, np.linspace(0, 100, n_bins + 1)[1:-1])
    if np.any(np.diff(bins) == 0):
        return np.clip(np.digitize(x, np.unique(x)) - 1, 0, n_bins - 1).astype(int)
    return np.digitize(x, bins).clip(0, n_bins - 1).astype(int)


def mutual_information(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """
    估计两段序列 x, y 的互信息 I(X;Y)。
    使用等频分箱后基于直方图估计联合分布与边缘分布。
    """
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    assert len(x) == len(y)
    n_bins = min(n_bins, max(2, len(np.unique(x)), len(np.unique(y))))
    dx = discretize_for_mi(x, n_bins)
    dy = discretize_for_mi(y, n_bins)
    # 联合与边缘直方图
    p_xy, _, _ = np.histogram2d(dx, dy, bins=n_bins, range=[[0, n_bins], [0, n_bins]])
    p_xy = p_xy / p_xy.sum()
    p_x = p_xy.sum(axis=1)
    p_y = p_xy.sum(axis=0)
    # I = sum p_xy * log(p_xy / (p_x * p_y))，避免 log0
    eps = 1e-12
    p_xy = np.maximum(p_xy, eps)
    p_x = np.maximum(p_x, eps)
    p_y = np.maximum(p_y, eps)
    mi = 0.0
    for i in range(n_bins):
        for j in range(n_bins):
            if p_xy[i, j] > 0:
                mi += p_xy[i, j] * (np.log(p_xy[i, j] + eps) - np.log(p_x[i] * p_y[j] + eps))
    return max(0.0, mi)


def _entropy(p: np.ndarray) -> float:
    """离散分布的熵 H = -sum p*log(p)。"""
    p = np.asarray(p).ravel()
    p = p[p > 0]
    return float(-np.sum(p * np.log(p + 1e-12)))


def normalized_mutual_information(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """
    归一化互信息，取值 [0,1]。I_norm = I(X;Y) / min(H(X), H(Y))。
    """
    mi = mutual_information(x, y, n_bins)
    dx = discretize_for_mi(x, n_bins)
    dy = discretize_for_mi(y, n_bins)
    _, px = np.unique(dx, return_counts=True)
    _, py = np.unique(dy, return_counts=True)
    px = px / px.sum()
    py = py / py.sum()
    hx = _entropy(px)
    hy = _entropy(py)
    denom = min(hx, hy)
    if denom <= 0:
        return 0.0
    return float(np.clip(mi / denom, 0.0, 1.0))


def psi_func(x: float) -> float:
    """论文中 ψ(x)=1+x，将功能关联转化为对距离的补偿因子。"""
    return 1.0 + x


def effective_distance(
    d_phy: float,
    I_ij: float,
    psi: Optional[Callable[[float], float]] = None,
    eps: float = 1e-8,
) -> float:
    """
    有效距离：d_ij^eff = d_ij^phy / (ψ(I_ij) + ε)。
    物理距离越大、功能关联 I_ij 越小，有效距离越大。
    """
    if psi is None:
        psi = psi_func
    return d_phy / (psi(I_ij) + eps)


def reachability(d_eff: float, eta: float) -> float:
    """
    交互可及性 R_ij = exp(-η · d_ij^eff)。
    表征在有效距离 d_eff 下信息能够成功传递的“概率”式度量。
    """
    return float(np.exp(-eta * d_eff))


def effective_distance_matrix(
    X: np.ndarray,
    A: np.ndarray,
    coords: Optional[np.ndarray] = None,
    psi: Optional[Callable[[float], float]] = None,
    eps: float = 1e-8,
    n_bins: int = 10,
) -> np.ndarray:
    """
    对邻接矩阵 A 中为 1 的边 (i,j)，计算有效距离矩阵 D_eff。
    X: 节点状态时间序列 (T, N) 或 (N, T)。
    A: 成对邻接矩阵 (N, N)，仅 A[i,j]=1 的节点对参与计算。
    coords: (N, dim) 节点物理坐标；若为 None，用 d_phy=1 占位（或可改为拓扑距离）。
    返回 (N, N)，未连接的节点对 D_eff 设为 np.inf 或 0（后续只用 A>0 的边）。
    """
    if X.shape[0] != X.shape[1]:
        T, N = X.shape[0], X.shape[1]
        if X.shape[1] < X.shape[0]:
            X = X.T
            T, N = N, T
    else:
        N = X.shape[0]
        T = X.shape[1]
    if coords is None:
        coords = np.ones((N, 1))
    psi = psi or psi_func
    D_eff = np.zeros((N, N))
    # 只对 A 中存在的边计算
    for i in range(N):
        for j in range(i + 1, N):
            if A[i, j] <= 0:
                D_eff[i, j] = D_eff[j, i] = np.inf
                continue
            d_phy = physical_distance(coords, i, j)
            if d_phy < 1e-12:
                d_phy = 1e-12
            I_ij = normalized_mutual_information(X[i, :], X[j, :], n_bins=n_bins)
            d_eff = effective_distance(d_phy, I_ij, psi=psi, eps=eps)
            D_eff[i, j] = D_eff[j, i] = d_eff
    return D_eff


def decay_weight_hyperedge(
    edge: tuple,
    D_eff: np.ndarray,
    eta: float,
) -> float:
    """
    候选超边 e_k 的距离惩罚权重：ω_k = exp(η · d_max(e_k))，
    d_max(e_k) = max_{u,v ∈ e_k} d_uv^eff。
    edge: 节点元组 (i1, i2, ...)，D_eff: 有效距离矩阵。
    """
    nodes = list(edge)
    d_max = 0.0
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            d = D_eff[nodes[i], nodes[j]]
            if np.isfinite(d):
                d_max = max(d_max, d)
    return float(np.exp(eta * d_max))
