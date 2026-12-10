"""
第二步：多张图 → 一个二维矩阵 + 每行对应的样本 ID。

承接第一步：单张图出一条 ``(D,)`` 向量。
这一步看批量形态：

    N 张图 → N 条 ``(D,)`` 向量 → ``np.stack`` 叠成 ``(N, D)`` 二维矩阵
                                  并给每一行配一个样本 ID（sample_id）

对应 FiftyOne ``get_embeddings()`` 返回的三元组：

    embeddings, sample_ids, label_ids
    embeddings : ``(N, D)`` 矩阵
    sample_ids : ``(N,)`` 每行对应的样本 ID
    label_ids  : 补丁模式下的框 ID；整图模式为 None

运行：

    python tests/step2_batch_matrix_and_ids.py
    pytest tests/step2_batch_matrix_and_ids.py -v
"""

import numpy as np

# 复用第一步的假图片生成和假模型
from step1_image_to_embedding import make_image, fake_embed


def build_batch(n=4, dim=8):
    """模拟 N 张图，返回 (嵌入矩阵, 样本 ID 列表)。

    Args:
        n: 图片张数
        dim: 向量维度

    Returns:
        (embeddings, sample_ids)
        - embeddings: ``(n, dim)`` 的二维 ndarray，第 i 行是第 i 张图的向量
        - sample_ids: 长度 n 的 ID 列表，与矩阵行号一一对应
    """
    # 模拟每张图的业务 ID（真实场景里 ID 由数据集自动生成）
    sample_ids = ["img-%03d" % i for i in range(n)]

    vectors = []
    for i in range(n):
        image = make_image(seed=i)
        vectors.append(fake_embed(image, dim=dim, seed=0))

    # 上下叠成 (N, D) 矩阵：第 i 行就是第 i 张图的向量
    embeddings = np.stack(vectors)
    return embeddings, sample_ids


def get_embeddings():
    """对应 FiftyOne get_embeddings() 返回的三元组"""
    embeddings, sample_ids = build_batch(n=4, dim=8)

    print("矩阵 shape:", embeddings.shape)  # (4, 8)
    print("样本 IDs:", sample_ids)

    # 行号 ↔ ID 对齐关系：embeddings[i] 对应 sample_ids[i]
    for i, _id in enumerate(sample_ids):
        print(
            "  行 %d ↔ %s  向量前 3 维: %s"
            % (i, _id, np.round(embeddings[i, :3], 3))
        )

    # 按 ID 取回它的向量：先建 ID → 行号映射
    id_to_row = {_id: i for i, _id in enumerate(sample_ids)}
    target = sample_ids[2]
    row = embeddings[id_to_row[target]]
    print("按 ID %s 取回的向量前 3 维:" % target, np.round(row[:3], 4))

    label_ids = None  # 整图模式下没有框 ID
    return embeddings, sample_ids, label_ids


# ----------------------------- pytest 断言 -----------------------------
def test_matrix_shape_and_alignment():
    embeddings, sample_ids = build_batch(n=4, dim=8)

    assert embeddings.ndim == 2
    assert embeddings.shape == (4, 8)
    assert len(sample_ids) == 4
    # 矩阵行数必须等于 ID 个数，保证一行对应一个 ID
    assert embeddings.shape[0] == len(sample_ids)


def test_row_matches_its_vector():
    embeddings, sample_ids = build_batch(n=4, dim=8)

    # 独立复算第 2 张图的向量，应当与矩阵第 2 行完全一致
    expected = fake_embed(make_image(seed=2), dim=8, seed=0)
    assert np.array_equal(embeddings[2], expected)


def test_lookup_vector_by_id():
    embeddings, sample_ids = build_batch(n=4, dim=8)

    id_to_row = {_id: i for i, _id in enumerate(sample_ids)}
    target = sample_ids[1]
    row = embeddings[id_to_row[target]]

    assert row.shape == (8,)
    assert np.array_equal(row, embeddings[1])


if __name__ == "__main__":
    get_embeddings()
