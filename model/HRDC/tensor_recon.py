"""
带距离惩罚的高阶张量重构：ADMM 求解
min (1/2)||Y - Φa||_2^2 + λ_1||a||_1 + λ_2 Σ_k ω_k a_k^2, s.t. a=z。
论文式(15)-(18)：a 更新闭式解，z 软阈值，λ 乘子更新。
"""

import numpy as np
from typing import List, Tuple, Optional

from . import utils as hrdc_utils


def soft_threshold(x: np.ndarray, kappa: float) -> np.ndarray:
    """S_κ(x) = sign(x) * max(|x| - κ, 0)。"""
    return np.sign(x) * np.maximum(np.abs(x) - kappa, 0.0)


def build_global_Phi_Y(
    X: np.ndarray,
    candidate_edges: List[Tuple[int, ...]],
    order: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构造全局观测向量 Y ∈ R^{NT} 与设计矩阵 Φ ∈ R^{NT × K}。
    X: (T, N)；candidate_edges: 候选超边列表，每条 e 对应 a 的一维。
    三阶耦合 g^(3)(x_i,x_j,x_k) = x_i * x_j * x_k（论文 Ising 型）；二阶 g^(2)=x_j-x_i。
    对节点 i 的动力学贡献：对包含 i 的候选超边 e，贡献 T_{e} * g^(|e|)(...)。
    """
    if X.shape[0] < X.shape[1]:
        X = X.T
    T_len, N = X.shape
    K = len(candidate_edges)
    # 每个节点一行方程：y_i = [dx_i(t_1), ..., dx_i(t_T)]
    dX = np.zeros_like(X)
    dX[0] = X[1] - X[0]
    dX[-1] = X[-1] - X[-2]
    for t in range(1, T_len - 1):
        dX[t] = (X[t + 1] - X[t - 1]) / 2.0
    Y = dX.ravel(order="F")  # 按列拉成 (N*T,)，即 [y_1; y_2; ...; y_N]
    # Φ: 第 k 列对应候选超边 e_k。行对应 (t, i)，即 (i*T + t)。
    # 当 i ∈ e_k 时，该列在 (i*T : (i+1)*T) 行上为 g^(d)(x_i, x_j, ...) 在 t 的取值
    rows = N * T_len
    Phi = np.zeros((rows, K))
    for k, edge in enumerate(candidate_edges):
        nodes = list(edge)
        d = len(nodes)
        # 三阶乘积 g^(3) = x_i * x_j * x_k（标量时间序列逐点乘）
        if d == 3:
            prod = np.ones(T_len)
            for idx in nodes:
                prod *= X[:, idx]
        elif d == 2:
            i, j = nodes[0], nodes[1]
            prod = X[:, j] - X[:, i]
        else:
            prod = np.ones(T_len)
            for idx in nodes:
                prod *= X[:, idx]
        for i in nodes:
            Phi[i * T_len : (i + 1) * T_len, k] = prod
    return Phi, Y


def admm_solve(
    Phi: np.ndarray,
    Y: np.ndarray,
    omega: np.ndarray,
    lambda1: float,
    lambda2: float,
    rho: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    ADMM 求解：
    min (1/2)||Y - Φa||_2^2 + λ_1||z||_1 + λ_2 a'Ωa, s.t. a = z.
    Ω = diag(ω_1,...,ω_K)。
    a 更新：a = (Φ'Φ + 2λ_2 Ω + ρI)^{-1} (Φ'Y + ρ(z - u))
    z 更新：z = S_{λ_1/ρ}(a + u)
    u 更新：u := u + a - z
    """
    K = Phi.shape[1]
    Omega = np.diag(omega)
    # 预计算
    PhiTPhi = Phi.T @ Phi
    PhiTY = Phi.T @ Y
    z = np.zeros(K)
    u = np.zeros(K)
    L = PhiTPhi + 2 * lambda2 * Omega + rho * np.eye(K)
    try:
        L_inv = np.linalg.inv(L)
    except np.linalg.LinAlgError:
        L_inv = np.linalg.pinv(L)
    for _ in range(max_iter):
        a = L_inv @ (PhiTY + rho * (z - u))
        z = soft_threshold(a + u, lambda1 / rho)
        u = u + a - z
        if np.linalg.norm(a - z) < tol:
            break
    return a


def tensor_reconstruct_admm(
    X: np.ndarray,
    candidate_edges: List[Tuple[int, ...]],
    D_eff: np.ndarray,
    eta: float = 0.03,
    lambda1: float = 0.01,
    lambda2: float = 0.1,
    rho: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    带距离惩罚的高阶张量重构（ADMM）。
    X: (T, N)；candidate_edges: 候选超边；D_eff: 有效距离矩阵。
    返回 (a_star, T_hat_dict)：a_star 为候选边上的强度向量，T_hat_dict 为超边->强度的映射（便于写回张量）。
    """
    Phi, Y = build_global_Phi_Y(X, candidate_edges, order=len(candidate_edges[0]) if candidate_edges else 3)
    K = len(candidate_edges)
    omega = np.array([
        hrdc_utils.decay_weight_hyperedge(e, D_eff, eta) for e in candidate_edges
    ])
    a_star = admm_solve(Phi, Y, omega, lambda1, lambda2, rho=rho, max_iter=max_iter, tol=tol)
    T_hat_dict = {candidate_edges[k]: float(a_star[k]) for k in range(K)}
    return a_star, T_hat_dict


def tensor_from_candidate_vector(
    N: int,
    order: int,
    candidate_edges: List[Tuple[int, ...]],
    a: np.ndarray,
) -> np.ndarray:
    """
    将候选集上的强度向量 a 写回 D 阶对称张量 T (N×N×...×N)。
    仅候选超边位置非零，其余为 0。
    """
    shape = (N,) * order
    T = np.zeros(shape)
    for k, edge in enumerate(candidate_edges):
        if k >= len(a):
            break
        # 对称：所有排列位置都写入同一值
        from itertools import permutations
        for perm in set(permutations(edge)):
            T[perm] = a[k]
    return T
