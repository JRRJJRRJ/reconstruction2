"""
评价指标：F1、E_dist、P_edge（论文定义）。
"""

import numpy as np
from typing import Set, Tuple, List, Optional


def tensor_to_hyperedge_set(T: np.ndarray, order: int = 3) -> Set[frozenset]:
    """从 D 阶二值张量提取超边集合（去重，每条超边为 frozenset）。"""
    T = np.asarray(T)
    N = T.shape[0]
    edges = set()
    from itertools import combinations
    for c in combinations(range(N), order):
        c = tuple(sorted(c))
        if T[c] > 0.5:
            edges.add(frozenset(c))
    return edges


def hyperedge_set_from_triangles(N: int, edge_list: List[Tuple[int, ...]]) -> Set[frozenset]:
    """从超边列表得到 frozenset 集合。"""
    return set(frozenset(e) for e in edge_list)


def f1_precision_recall(
    truth_edges: Set[frozenset],
    pred_edges: Set[frozenset],
) -> Tuple[float, float, float]:
    """F1、精确率 P、召回率 R。"""
    tp = len(truth_edges & pred_edges)
    fp = len(pred_edges - truth_edges)
    fn = len(truth_edges - pred_edges)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return f1, p, r


def e_dist(T_hat: np.ndarray, T_true: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """
    拟合误差 E_dist = (1/M) * sum_e (T_hat_e - T_true_e)^2。
    T_hat, T_true 为同形状张量或同长度向量；mask 为参与计算的索引（可选）。
    """
    T_hat = np.asarray(T_hat).ravel()
    T_true = np.asarray(T_true).ravel()
    if mask is not None:
        mask = np.asarray(mask).ravel().astype(bool)
        T_hat = T_hat[mask]
        T_true = T_true[mask]
    if len(T_hat) == 0:
        return 0.0
    return float(np.mean((T_hat - T_true) ** 2))


def p_edge(
    truth_edges: Set[frozenset],
    pred_edges: Set[frozenset],
    all_candidates: Optional[Set[frozenset]] = None,
) -> float:
    """
    边缘/边界精度 P_edge = (TP_edge + TN_edge) / (TP+TN+FP+FN)。
    若未提供 all_candidates，则用 truth ∪ pred 的并集作为“候选”，未出现的视为 TN。
    """
    if all_candidates is None:
        all_candidates = truth_edges | pred_edges
    tp = len(truth_edges & pred_edges)
    tn = len(all_candidates - truth_edges - pred_edges)
    fp = len(pred_edges - truth_edges)
    fn = len(truth_edges - pred_edges)
    total = tp + tn + fp + fn
    if total == 0:
        return 0.0
    return (tp + tn) / total


