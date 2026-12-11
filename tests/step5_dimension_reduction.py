"""
第五步：降维投影 —— 高维向量变成二维散点坐标。

承接前几步：库里是 ``(N, D)`` 的高维向量。这一步看可视化是怎么来的：

    ``(N, D)`` 高维矩阵  ──降维──►  ``(N, 2)`` 二维点坐标
    每行一条高维向量              每行一个二维点 (x, y)

本脚本用纯 numpy 手写一个迷你 PCA 演示最小原理：
中心化 → 协方差矩阵 → 取前 2 个主成分 → 投影到二维。

对应 FiftyOne：

- PCA 后端：``sklearn.decomposition.PCA``（线性降维，本脚本对应这一支）；
- UMAP / t-SNE：流形/非线性方法，原理不同，但输出同样是 ``(N, 2)`` 坐标；
- 降维后“相近的向量投影到相近的位置”，所以同类样本在散点图上聚在一起。

运行：

    python tests/step5_dimension_reduction.py
    pytest tests/step5_dimension_reduction.py -v
"""

import numpy as np


# 两簇 6 维向量：A 簇中心在前三维，B 簇中心在后三维
_A_CENTER = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
_B_CENTER = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
_DIM = 6


def build_high_dim_batch(n_per_cluster=5, seed=0):
    """构造 ``(N, D)`` 高维矩阵 + 样本 ID 列表。"""
    rng = np.random.default_rng(seed)
    ids = ["A%d" % i for i in range(n_per_cluster)] + [
        "B%d" % i for i in range(n_per_cluster)
    ]

    vectors = []
    for center in (_A_CENTER, _B_CENTER):
        for _ in range(n_per_cluster):
            noise = 0.05 * rng.standard_normal(_DIM)
            vectors.append(np.array(center) + noise)

    embeddings = np.array(vectors)
    return embeddings, ids


def pca_reduce(X, n_components=2):
    """迷你 PCA：把 ``(N, D)`` 降到 ``(N, n_components)``。

    Returns:
        (points, components, mean)
        - points: ``(N, n_components)`` 投影坐标
        - components: ``(k, D)`` 投影基
        - mean: 训练集均值，用于还原/新样本投影
    """
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    Xc = X - mean  # 中心化

    # 协方差矩阵 (D, D)
    cov = np.cov(Xc, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)

    # eigh 特征值升序排列，取最大的 n_components 个方向
    top = eigvals.argsort()[::-1][:n_components]
    components = eigvecs[:, top].T  # (k, D)

    points = Xc @ components.T
    return points, components, mean


def demo():
    embeddings, ids = build_high_dim_batch()
    points, _, _ = pca_reduce(embeddings, n_components=2)

    print("高维矩阵 shape:", embeddings.shape)
    print("二维点坐标 shape:", points.shape)

    for _id, point in zip(ids, points):
        print("  %s → (x=%.3f, y=%.3f)" % (_id, point[0], point[1]))

    return embeddings, ids, points


# ----------------------------- pytest 断言 -----------------------------


def test_output_is_two_dimensional_points():
    embeddings, ids = build_high_dim_batch()
    points, _, _ = pca_reduce(embeddings, n_components=2)

    assert points.ndim == 2
    assert points.shape == (len(ids), 2)


def test_points_align_with_ids():
    embeddings, ids = build_high_dim_batch()
    points, _, _ = pca_reduce(embeddings, n_components=2)

    # 第 i 行二维点对应第 i 个样本 ID
    assert len(points) == len(ids)
    assert ids[0] == "A0" and ids[5] == "B0"


def test_same_cluster_stays_close():
    embeddings, ids = build_high_dim_batch()
    points, _, _ = pca_reduce(embeddings, n_components=2)

    a_idx = [i for i, _id in enumerate(ids) if _id.startswith("A")]
    b_idx = [i for i, _id in enumerate(ids) if _id.startswith("B")]

    def avg_pairwise(indexes):
        dists = [
            np.linalg.norm(points[i] - points[j])
            for x, i in enumerate(indexes)
            for j in indexes[x + 1:]
        ]
        return float(np.mean(dists))

    def avg_cross():
        dists = [
            np.linalg.norm(points[i] - points[j])
            for i in a_idx
            for j in b_idx
        ]
        return float(np.mean(dists))

    within_a = avg_pairwise(a_idx)
    cross = avg_cross()

    # 降维后同簇点仍比跨簇点更靠近
    assert within_a < cross


if __name__ == "__main__":
    demo()
