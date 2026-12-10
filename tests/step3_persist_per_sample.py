"""
第三步：矩阵落库 —— 每条样本存自己那条 1D 向量（压缩序列化）。

承接第二步：内存里是 ``(N, D)`` 矩阵 + ``sample_ids``。
落库时**不把整个大矩阵存进去**，而是按行拆开：

    每条样本文档只存自己那一条 ``(D,)`` 向量，序列化成压缩 bytes/字符串。

对应 FiftyOne 源码：

- 数据集字段类型：``VectorField``（只允许 1D 向量）
- 写入（``to_mongo``）：``np.save`` + ``zlib`` 压缩（``serialize_numpy_array``）
- 读出（``to_python``）：解压 + ``np.load`` 还原成 ndarray（``deserialize_numpy_array``）

运行：

    python tests/step3_persist_per_sample.py
    pytest tests/step3_persist_per_sample.py -v
"""

import io
import zlib
import base64

import numpy as np

# 复用第二步的批量矩阵 + ID
from step2_batch_matrix_and_ids import build_batch


def serialize_vector(vector, ascii=True):
    """把一条 1D 向量序列化成压缩 bytes（对齐 ``serialize_numpy_array``）。

    Args:
        vector: 1D ndarray
        ascii: True 返回 base64 字符串；False 返回原始压缩 bytes

    Returns:
        压缩后的 bytes 或 base64 字符串
    """
    with io.BytesIO() as f:
        np.save(f, np.asarray(vector), allow_pickle=False)
        raw = zlib.compress(f.getvalue())

    if ascii:
        return base64.b64encode(raw).decode("ascii")
    return raw


def deserialize_vector(data, ascii=True):
    """从压缩 bytes/字符串还原成 ndarray（对齐 ``deserialize_numpy_array``）。"""
    if ascii:
        data = base64.b64decode(data.encode("ascii"))

    with io.BytesIO(zlib.decompress(data)) as f:
        return np.load(f)


def save_to_store(embeddings, sample_ids):
    """模拟落库：``{sample_id: {"filepath": ..., "embedding": 序列化字符串}}``。

    每行一条记录，记录里只存该样本自己的向量。
    """
    store = {}
    for i, _id in enumerate(sample_ids):
        store[_id] = {
            "filepath": "/tmp/%s.png" % _id,
            "embedding": serialize_vector(embeddings[i]),
        }
    return store


def load_from_store(store, sample_id):
    """按 ID 从库里读出记录，并把向量还原成 ndarray。"""
    record = store[sample_id]
    return deserialize_vector(record["embedding"])


def demo():
    embeddings, sample_ids = build_batch(n=4, dim=8)
    store = save_to_store(embeddings, sample_ids)

    print("内存矩阵 shape:", embeddings.shape)
    print("库里记录条数:", len(store))

    sample_id = sample_ids[0]
    raw_record = store[sample_id]
    preview = raw_record["embedding"][:40] + "..."
    print("一条记录示例:", {"filepath": raw_record["filepath"], "embedding": preview})

    restored = load_from_store(store, sample_id)
    print("还原向量 shape:", restored.shape)
    print("与原矩阵第 0 行一致:", np.allclose(restored, embeddings[0]))

    for _id in sample_ids:
        v = load_from_store(store, _id)
        print("  %s 还原 shape=%s" % (_id, v.shape))

    return embeddings, sample_ids, store


# ----------------------------- pytest 断言 -----------------------------


def test_store_has_one_record_per_sample():
    embeddings, sample_ids = build_batch(n=4, dim=8)
    store = save_to_store(embeddings, sample_ids)

    assert len(store) == 4
    for _id in sample_ids:
        # 存进库里的是序列化后的字符串，不是 ndarray 本身
        assert isinstance(store[_id]["embedding"], str)


def test_roundtrip_matches_matrix_row():
    embeddings, sample_ids = build_batch(n=4, dim=8)
    store = save_to_store(embeddings, sample_ids)

    for i, _id in enumerate(sample_ids):
        restored = load_from_store(store, _id)
        assert restored.shape == (8,)
        assert np.allclose(restored, embeddings[i])


def test_store_holds_only_one_d_vectors():
    # 库里每条记录还原后都是 1D 向量，不存在 (N, D) 二维矩阵
    embeddings, sample_ids = build_batch(n=4, dim=8)
    store = save_to_store(embeddings, sample_ids)

    for record in store.values():
        restored = deserialize_vector(record["embedding"])
        assert restored.ndim == 1


if __name__ == "__main__":
    demo()
