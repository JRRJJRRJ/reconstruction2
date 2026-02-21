"""
有效交互邻域筛选：有效距离、可及性判定、有效邻域 N_i^eff、D 阶候选超边集 C^(D)。
论文：R_ij = exp(-η·d_ij^eff)，N_i^eff = {j | Â_ij=1 且 R_ij ≥ θ_R}，
C^(D) = {e ⊆ V : |e|=D, ∀u,v∈e, v∈N_u^eff 且 u∈N_v^eff}。
"""

import numpy as np
from typing import List, Set, Tuple, Optional, Dict

from . import utils as hrdc_utils


def build_effective_neighborhoods(
    A: np.ndarray,
    X: np.ndarray,
    coords: Optional[np.ndarray] = None,
    eta: float = 0.03,
    theta_R: float = 0.5,
    eps: float = 1e-8,
    n_bins: int = 10,
) -> Tuple[Dict[int, Set[int]], np.ndarray, np.ndarray]:
    """
    根据成对邻接矩阵 A 与状态序列 X 计算有效距离与可及性，得到各节点的有效交互邻域。
    返回：
      - N_eff: dict, N_eff[i] = 节点 i 的有效邻域（节点索引集合）
      - D_eff: (N,N) 有效距离矩阵，无边处为 np.inf
      - R: (N,N) 可及性矩阵 R_ij
    """
    N = A.shape[0]
    if coords is None:
        coords = np.ones((N, 1))
    if X.shape[0] != N and X.shape[1] != N:
        raise ValueError("X 维度需与节点数 N 一致")
    if X.shape[0] == N and X.shape[1] != N:
        X = X.T  # (T, N)
    D_eff = hrdc_utils.effective_distance_matrix(X, A, coords=coords, eps=eps, n_bins=n_bins)
    R = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j:
                R[i, j] = 1.0
            elif np.isfinite(D_eff[i, j]):
                R[i, j] = hrdc_utils.reachability(D_eff[i, j], eta)
            else:
                R[i, j] = 0.0
    N_eff = {}
    for i in range(N):
        N_eff[i] = set()
        for j in range(N):
            if A[i, j] > 0 and R[i, j] >= theta_R:
                N_eff[i].add(j)
    return N_eff, D_eff, R


def _is_valid_hyperedge(
    edge: Tuple[int, ...],
    N_eff: Dict[int, Set[int]],
) -> bool:
    """检查 D 阶超边 e 是否满足：任意两点 u,v 均在对方有效邻域内。"""
    nodes = list(edge)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u, v = nodes[i], nodes[j]
            if v not in N_eff[u] or u not in N_eff[v]:
                return False
    return True


def build_candidate_hyperedges(
    N_eff: Dict[int, Set[int]],
    D: int = 3,
    N: Optional[int] = None,
) -> List[Tuple[int, ...]]:
    """
    生成 D 阶候选超边集合 C^(D)。
    仅保留满足 ∀u,v∈e: v∈N_u^eff 且 u∈N_v^eff 的 e（|e|=D）。
    实现：从每个节点 i 出发，在 N_i^eff 中取 D-1 个不同节点与 i 组成候选（避免重复集合）。
    """
    if N is None:
        N = len(N_eff)
    candidates: List[Tuple[int, ...]] = []
    seen: Set[Tuple[int, ...]] = set()
    for i in range(N):
        neighbors = sorted(N_eff.get(i, set()))
        if len(neighbors) < D - 1:
            continue
        from itertools import combinations
        for sub in combinations(neighbors, D - 1):
            edge = tuple(sorted((i,) + sub))
            if edge in seen:
                continue
            if _is_valid_hyperedge(edge, N_eff):
                seen.add(edge)
                candidates.append(edge)
    return sorted(candidates)


def build_candidate_hyperedges_from_A(
    A: np.ndarray,
    X: np.ndarray,
    coords: Optional[np.ndarray] = None,
    D: int = 3,
    eta: float = 0.03,
    theta_R: float = 0.5,
) -> Tuple[List[Tuple[int, ...]], Dict[int, Set[int]], np.ndarray]:
    """
    一站式：从 A、X 得到有效邻域后再生成 D 阶候选集。
    返回 (C_D, N_eff, D_eff)。
    """
    N_eff, D_eff, _ = build_effective_neighborhoods(
        A, X, coords=coords, eta=eta, theta_R=theta_R
    )
    C_D = build_candidate_hyperedges(N_eff, D=D, N=A.shape[0])
    return C_D, N_eff, D_eff
