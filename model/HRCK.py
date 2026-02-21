"""
基线方法：HRCK — 基于社区划分和关键节点的高阶网络重构框架。
论文流程：成对重构 -> PCDMS 社区划分 -> 多维权值关键节点识别 -> 社区内局部重构 + 关键节点全局重构 -> 整合二值化。
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Set

# 依赖 HRDC 的成对重构与张量重构，其余为 HRCK 特有
from .HRDC.pairwise_recon import pairwise_reconstruct
from .HRDC.tensor_recon import build_global_Phi_Y, admm_solve, tensor_from_candidate_vector
from .HRDC.threshold import bic_threshold_binarize
from .HRDC import utils as hrdc_utils


def _label_propagation_communities(A: np.ndarray, max_iter: int = 50) -> np.ndarray:
    """
    简化的社区划分：基于标签传播（无 PCDMS 时替代）。
    返回每个节点的社区标签 label[i]。
    """
    N = A.shape[0]
    label = np.arange(N)
    for _ in range(max_iter):
        new_label = label.copy()
        for i in range(N):
            neighbors = np.where(A[i] > 0)[0]
            if len(neighbors) == 0:
                continue
            counts: Dict[int, int] = {}
            for j in neighbors:
                l = int(label[j])
                counts[l] = counts.get(l, 0) + 1
            new_label[i] = max(counts, key=counts.get)
        if np.all(new_label == label):
            break
        label = new_label
    return label


def _critical_nodes_multidim(
    X: np.ndarray,
    A: np.ndarray,
    labels: np.ndarray,
    k_ratio: float = 0.1,
) -> Set[int]:
    """
    多维权值函数识别关键节点：拓扑连接(PC)、动力学活跃度(AC)、模体参与性(MPS)。
    取综合权重最高的前 k_ratio 比例节点为关键节点。
    """
    N = A.shape[0]
    # PC: 度 + 跨社区边数
    degree = A.sum(axis=1)
    n_communities = len(np.unique(labels))
    cross_edges = np.zeros(N)
    for i in range(N):
        for j in np.where(A[i] > 0)[0]:
            if labels[i] != labels[j]:
                cross_edges[i] += 1
    pc = degree + 2.0 * cross_edges
    # AC: 状态方差（活跃度）
    if X.shape[0] == N:
        X = X.T
    ac = np.var(X, axis=1)
    # MPS: 参与三角形数量近似（含节点 i 的边数）
    mps = degree * (degree - 1) / 2  # 近似
    # 归一化后加权
    pc = (pc - pc.min()) / (pc.max() - pc.min() + 1e-12)
    ac = (ac - ac.min()) / (ac.max() - ac.min() + 1e-12)
    mps = (mps - mps.min()) / (mps.max() - mps.min() + 1e-12)
    w = pc + ac + mps
    k = max(1, int(N * k_ratio))
    top_k = np.argsort(w)[-k:]
    return set(int(i) for i in top_k)


def _community_candidate_edges(
    labels: np.ndarray,
    A: np.ndarray,
    D: int = 3,
    cid: Optional[int] = None,
) -> List[Tuple[int, ...]]:
    """某社区内或全局的 D 阶候选超边（三角形）：基于成对边生成。"""
    from itertools import combinations
    N = A.shape[0]
    nodes_in_c = np.where(labels == cid)[0] if cid is not None else np.arange(N)
    candidates = []
    for triple in combinations(nodes_in_c, D):
        if D == 3:
            i, j, k = triple
            if A[i, j] and A[i, k] and A[j, k]:
                candidates.append(tuple(sorted(triple)))
    return candidates


def run_hrck(
    X: np.ndarray,
    D: int = 3,
    lambda_pairwise: float = 0.01,
    lambda1: float = 0.01,
    lambda2: float = 0.1,
    k_ratio: float = 0.1,
    community_max_iter: int = 70,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    HRCK 主流程：成对重构 -> 社区划分 -> 关键节点 -> 社区内局部重构 + 关键节点全局补充 -> 整合二值化。
    返回 (A_pairwise, T_binary)：成对邻接矩阵与 D 阶二值张量（仅上三角/候选位置有效）。
    """
    if X.shape[0] < X.shape[1]:
        X = X.T
    T_len, N = X.shape
    A = pairwise_reconstruct(X, lambda_l1=lambda_pairwise)
    labels = _label_propagation_communities(A, max_iter=community_max_iter)
    critical = _critical_nodes_multidim(X, A, labels, k_ratio=k_ratio)
    # 社区内局部重构：每个社区内做小规模张量恢复
    omega_default = np.ones(1)
    all_edges: Dict[Tuple[int, ...], float] = {}
    for cid in np.unique(labels):
        edges_c = _community_candidate_edges(labels, A, D=D, cid=int(cid))
        if len(edges_c) == 0:
            continue
        Phi, Y = build_global_Phi_Y(X, edges_c, order=D)
        omega = np.ones(len(edges_c))
        a = admm_solve(Phi, Y, omega, lambda1, lambda2, max_iter=200)
        for k, e in enumerate(edges_c):
            if e not in all_edges or np.abs(a[k]) > np.abs(all_edges.get(e, 0)):
                all_edges[e] = float(a[k])
    # 关键节点全局补充：仅含关键节点的超边
    from itertools import combinations
    global_edges = []
    for triple in combinations(range(N), D):
        if not any(i in critical for i in triple):
            continue
        i, j, k = triple if D == 3 else (triple[0], triple[1], triple[2])
        if A[i, j] and A[i, k] and A[j, k]:
            global_edges.append(tuple(sorted(triple)))
    if global_edges:
        Phi_g, Y_g = build_global_Phi_Y(X, global_edges, order=D)
        omega_g = np.ones(len(global_edges))
        a_g = admm_solve(Phi_g, Y_g, omega_g, lambda1, lambda2, max_iter=200)
        for k, e in enumerate(global_edges):
            all_edges[e] = float(a_g[k])
    if not all_edges:
        T_bin = np.zeros((N,) * D)
        return A, T_bin
    edges_list = list(all_edges.keys())
    a_final = np.array([all_edges[e] for e in edges_list])
    theta, binary = bic_threshold_binarize(a_final, n_samples=T_len)
    T_bin = np.zeros((N,) * D)
    for k, e in enumerate(edges_list):
        if binary[k] > 0.5:
            from itertools import permutations
            for perm in set(permutations(e)):
                T_bin[perm] = 1
    return A, T_bin
