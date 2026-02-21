# HRDC: 距离衰减约束的高阶网络重构框架

from .pairwise_recon import pairwise_reconstruct
from .effective_neighbor import (
    build_effective_neighborhoods,
    build_candidate_hyperedges,
    build_candidate_hyperedges_from_A,
)
from .tensor_recon import tensor_reconstruct_admm, tensor_from_candidate_vector
from .threshold import bic_threshold_binarize, binarize_tensor_from_edges
from . import utils


def run_hrdc(
    X,
    coords=None,
    D=3,
    eta=0.03,
    theta_R=0.5,
    lambda_pairwise=0.01,
    lambda1=0.01,
    lambda2=0.1,
    admm_max_iter=500,
    admm_tol=1e-6,
):
    """
    HRDC 一键流程：成对重构 -> 有效邻域与候选集 -> 带距离惩罚 ADMM 张量重构 -> BIC 二值化。
    X: (T, N) 或 (N, T)；coords: (N, dim) 或 None。
    返回 (A_hat, T_bin, info)：成对邻接、D 阶二值张量、以及包含候选边与阈值的 info 字典。
    """
    import numpy as np
    from .pairwise_recon import pairwise_reconstruct
    from .effective_neighbor import build_candidate_hyperedges_from_A
    from .tensor_recon import tensor_reconstruct_admm
    from .threshold import bic_threshold_binarize, binarize_tensor_from_edges

    X = np.asarray(X)
    if X.shape[0] < X.shape[1]:
        X = X.T
    T_len, N = X.shape
    if coords is None:
        coords = np.ones((N, 1))

    A_hat = pairwise_reconstruct(X, lambda_l1=lambda_pairwise)
    candidate_edges, N_eff, D_eff = build_candidate_hyperedges_from_A(
        A_hat, X, coords=coords, D=D, eta=eta, theta_R=theta_R
    )
    if len(candidate_edges) == 0:
        T_bin = np.zeros((N,) * D)
        return A_hat, T_bin, {"candidates": [], "theta": 0.0}

    a_star, T_hat_dict = tensor_reconstruct_admm(
        X, candidate_edges, D_eff,
        eta=eta, lambda1=lambda1, lambda2=lambda2,
        max_iter=admm_max_iter, tol=admm_tol,
    )
    a_arr = np.array([T_hat_dict[e] for e in candidate_edges])
    theta, binary = bic_threshold_binarize(a_arr, n_samples=T_len)
    T_bin = binarize_tensor_from_edges(candidate_edges, a_star, theta, N, order=D)
    info = {"candidates": candidate_edges, "theta": theta, "a_star": a_star}
    return A_hat, T_bin, info


__all__ = [
    "pairwise_reconstruct",
    "build_effective_neighborhoods",
    "build_candidate_hyperedges",
    "build_candidate_hyperedges_from_A",
    "tensor_reconstruct_admm",
    "tensor_from_candidate_vector",
    "bic_threshold_binarize",
    "binarize_tensor_from_edges",
    "run_hrdc",
    "utils",
]
