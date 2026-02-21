"""
实验数据辅助：合成数据生成（无 data/ 时可直接跑实验）、真实数据加载接口。
"""

import numpy as np
import os
from typing import Tuple, List, Optional

# 项目根目录
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def generate_synthetic_hypergraph(
    N: int,
    T_len: int = 500,
    p_edge: float = 0.15,
    q_triangle: float = 0.08,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int]]]:
    """
    生成 ERSC 风格合成数据：先随机二元图，再在边上以概率 q 生成三角形。
    返回 (X, A_true, T_true_bin, triangle_list)。
    X: (T_len, N) 由简单动力学生成的时间序列；A_true: 邻接矩阵；T_true_bin: 3 阶张量；triangle_list: 真实超边列表。
    """
    rng = rng or np.random.default_rng(42)
    # 随机图
    A = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            if rng.random() < p_edge:
                A[i, j] = A[j, i] = 1
    # 三角形
    triangles = []
    T_bin = np.zeros((N, N, N))
    for i in range(N):
        for j in range(i + 1, N):
            if A[i, j] == 0:
                continue
            for k in range(j + 1, N):
                if A[i, k] and A[j, k] and rng.random() < q_triangle:
                    triangles.append((i, j, k))
                    T_bin[i, j, k] = T_bin[i, k, j] = T_bin[j, i, k] = T_bin[j, k, i] = T_bin[k, i, j] = T_bin[k, j, i] = 1
    # 简单 Ising 风格动力学生成 X
    X = np.zeros((T_len, N))
    X[0] = rng.choice([-1, 1], size=N)
    for t in range(1, T_len):
        for i in range(N):
            field = 0.0
            for j in range(N):
                if A[i, j]:
                    field += X[t - 1, j]
            for (a, b, c) in triangles:
                if i in (a, b, c):
                    j, k = [x for x in (a, b, c) if x != i]
                    field += 0.3 * X[t - 1, j] * X[t - 1, k]
            p_flip = 1 / (1 + np.exp(-field / 2))
            if rng.random() < p_flip:
                X[t, i] = -X[t - 1, i]
            else:
                X[t, i] = X[t - 1, i]
    return X, A, T_bin, triangles


def get_coords(N: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """合成节点坐标 [0,100]^2。"""
    rng = rng or np.random.default_rng(42)
    return rng.uniform(0, 100, (N, 2))


def load_real_dataset(name: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List]]:
    """
    从 data/real/ 加载数据集。若文件不存在则返回 None。
    name: 如 'Hypertext2009', 'Thiers12' 等。
    返回 (X, coords, A_true, triangle_list) 或 None。
    """
    import glob
    real_dir = os.path.join(ROOT_DIR, "data", "real")
    if not os.path.isdir(real_dir):
        return None
    # 查找 name 相关 npz/csv
    pattern = os.path.join(real_dir, "**", f"*{name}*.npz")
    files = glob.glob(pattern)
    if not files:
        return None
    data = np.load(files[0], allow_pickle=True)
    X = data.get("X")
    coords = data.get("coords")
    A = data.get("A")
    triangles = data.get("triangles", [])
    if triangles is np.ndarray:
        triangles = triangles.tolist()
    if coords is None and X is not None:
        coords = np.ones((X.shape[1], 1))
    return (X, coords, A, triangles)
