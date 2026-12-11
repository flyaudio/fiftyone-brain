"""
第四步：相似度索引最小原理 —— 拿查询向量和库里每条向量比距离，排序取 Top-K。

承接第三步：向量已经按样本存好。这一步看“找最像的样本”是怎么算的：

    1. 一条查询向量；
    2. 遍历库里每条向量，算距离；
    3. 距离从小到大排序，取前 K 个。

对应 FiftyOne：

- sklearn 后端：在内存矩阵上直接算近邻（本脚本演示的就是这个）；
- Milvus 后端：向量放进外部向量库，做近似最近邻检索（ANN）。

运行：

    python tests/step4_nearest_neighbors.py
    pytest tests/step4_nearest_neighbors.py -v
"""

import numpy as np


# 两簇二维点：A 簇在左边靠近原点，B 簇在右边远处
A_VECTORS = {
    "A0": [0.0, 0.0],
    "A1": [0.2, 0.1],
    "A2": [0.1, 0.2],
}
B_VECTORS = {
    "B0": [3.0, 3.0],
    "B1": [3.1, 2.9],
    "B2": [2.9, 3.1],
}

_ALL_VECTORS = {**A_VECTORS, **B_VECTORS}


def build_index():
    """构造内存索引：(嵌入矩阵, 样本 ID 列表)，结构同第二步。"""
    sample_ids = list(A_VECTORS) + list(B_VECTORS)
    embeddings = np.array([_ALL_VECTORS[_id] for _id in sample_ids], dtype=float)
    return embeddings, sample_ids


def euclidean_distance(a, b):
    """欧氏距离：两条向量在向量空间里的直线距离。"""
    return float(np.linalg.norm(a - b))


def search(query, embeddings, sample_ids, k=3):
    """返回 Top-K 近邻。

    Returns:
        列表 ``[(sample_id, distance, vector), ...]``，按距离升序
    """
    scored = []
    for i, _id in enumerate(sample_ids):
        d = euclidean_distance(query, embeddings[i])
        scored.append((_id, d, embeddings[i]))

    scored.sort(key=lambda item: item[1])
    return scored[:k]


def demo():
    embeddings, sample_ids = build_index()

    # 用 A0 自己当查询：最近邻理应是它自己（距离 0）
    query = np.array(A_VECTORS["A0"])
    results = search(query, embeddings, sample_ids, k=3)

    print("查询向量:", query)
    print("Top-3 近邻:")
    for _id, d, vector in results:
        print("  %s  距离=%.3f  向量=%s" % (_id, d, np.round(vector, 2)))

    # 一个靠近 A 簇的外部查询点（不在库里）
    query2 = np.array([0.05, 0.05])
    results2 = search(query2, embeddings, sample_ids, k=3)
    print("\n外部查询:", query2)
    print("Top-3:", [(_id, round(d, 3)) for _id, d, _ in results2])

    return embeddings, sample_ids


# ----------------------------- pytest 断言 -----------------------------


def test_self_query_ranks_first():
    embeddings, sample_ids = build_index()
    query = np.array(A_VECTORS["A1"])
    results = search(query, embeddings, sample_ids, k=3)

    assert results[0][0] == "A1"
    assert results[0][1] == 0.0


def test_nearest_neighbors_same_cluster():
    embeddings, sample_ids = build_index()
    query = np.array(A_VECTORS["A0"])
    results = search(query, embeddings, sample_ids, k=3)

    nearest_ids = [r[0] for r in results]
    # 自己排第一，另外两个最近邻是同簇的 A1、A2
    assert nearest_ids[0] == "A0"
    assert set(nearest_ids[1:]) == {"A1", "A2"}


def test_results_sorted_by_distance():
    embeddings, sample_ids = build_index()
    query = np.array([0.05, 0.05])
    results = search(query, embeddings, sample_ids, k=6)

    distances = [r[1] for r in results]
    assert distances == sorted(distances)


if __name__ == "__main__":
    demo()
