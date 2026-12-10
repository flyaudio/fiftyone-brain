"""
Milvus 向量库入门演示测试（对照 ``fiftyone/brain/internal/core/milvus.py``）。

本文件面向「没有 Milvus 背景」的读者，分两层讲清 milvus.py 在做什么：

  第一节：原生 pymilvus 基本用法
      连接 -> 定义集合(schema) -> 插入向量 -> 按主键查询 -> 向量 Top-K 检索
      -> 条件过滤 -> 删除 -> 删除集合。
      每一步都标注它对应 milvus.py 里的哪个方法。

  第二节：FiftyOne 适配层业务用法
      通过 ``fob.compute_similarity(backend="milvus")`` 把上面这些能力
      包成和 sklearn 后端一致的相似度索引接口。

------------------------------------------------------------------------
前置条件（先准备好 Milvus 服务和依赖）::

    # 0) 先装好 Docker Engine 和 Docker Compose V2
    # 1) 启动 Milvus standalone（Docker，单机版；版本与 pymilvus 2.x 对齐）
    wget https://github.com/milvus-io/milvus/releases/download/v2.6.26/milvus-standalone-docker-compose.yml -O docker-compose.yml
    docker compose up -d

    # 2) 安装依赖（建议 Python 3.10~3.12 虚拟环境）
    pip install pymilvus fiftyone fiftyone-brain numpy pytest

运行（默认连本机 19530，可用环境变量改地址）::

    MILVUS_URI=http://localhost:19530 pytest tests/test_milvus_walkthrough.py -v -s

说明：
- 连不上 Milvus 时，本文件所有用例会自动 skip，而不是报错。
- 向量是手工构造的 2 维合成数据，不下载模型。
- 本文件只演示整图模式（每个样本一条向量），补丁模式原理相同。

===================== Milvus 概念对照表 =====================
| Milvus 概念      | 通俗理解                         | milvus.py 里的对应物              |
|------------------|----------------------------------|-----------------------------------|
| Collection 集合  | 一张存向量的「表」               | config.collection_name            |
| Schema 表结构    | 表里有哪些字段、各是什么类型      | _create_collection()              |
| pk 主键字段      | 每条向量的唯一 ID                 | 整图=sample_id，补丁=label_id     |
| vector 向量字段  | 存嵌入向量的列                    | FieldSchema("vector", FLOAT_VECTOR) |
| 标量字段         | 向量附带的业务属性（如所属样本）  | FieldSchema("sample_id", VARCHAR) |
| Index 索引       | 加速 ANN 检索的 HNSW 结构         | config.index_params               |
| load()           | 把集合加载到内存供检索            | collection.load()                 |
| insert           | 写入一批向量                      | add_to_index()                    |
| search           | 向量近邻检索（ANN Top-K）         | _kneighbors()                     |
| query            | 按主键/标量条件精确查表           | _get_embeddings()                 |
| expr 过滤表达式  | search/query 的 where 条件        | "pk in [...]"                     |
| delete           | 按条件删除记录                    | remove_from_index()               |
| drop_collection  | 整张表删掉                        | cleanup()                         |
"""

import os
from uuid import uuid4

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# 合成数据：两簇 2 维向量（与 sklearn 演示一致，便于对照）
#   簇 A 方向 ≈ x 轴，簇 B 方向 ≈ y 轴
# ---------------------------------------------------------------------------
VECTORS = {
    "A0": [1.00, 0.00],
    "A1": [1.00, 0.05],
    "A2": [0.98, 0.04],
    "B0": [0.00, 1.00],
    "B1": [0.05, 1.00],
    "B2": [0.04, 0.98],
}
LABELS = list(VECTORS.keys())
EMBEDDINGS = np.array([VECTORS[label] for label in LABELS])

# Milvus 度量名映射（与 milvus.py 的 _SUPPORTED_METRICS 一致）
_METRIC_MAP = {"cosine": "COSINE", "dotproduct": "IP", "euclidean": "L2"}


# ===========================================================================
# 公共 fixture：探测 Milvus 连接；不可达则整个文件 skip
# ===========================================================================
@pytest.fixture(scope="module")
def milvus():
    pymilvus = pytest.importorskip("pymilvus", reason="未安装 pymilvus")

    uri = os.environ.get("MILVUS_URI", "http://localhost:19530")
    alias = "wt_milvus_walkthrough"

    try:
        # 建立一条命名连接；后续所有操作都用 using=alias 复用它
        pymilvus.connections.connect(alias=alias, uri=uri, timeout=5)
    except Exception as e:  # 服务没起 / 地址不对 / 鉴权失败
        pytest.skip("Milvus 不可达 (%s): %s" % (uri, e))

    yield pymilvus, alias, uri

    # 模块结束：兜底删掉本演示创建的所有 wt_ 前缀集合
    try:
        for name in pymilvus.utility.list_collections(using=alias):
            if name.startswith("wt_"):
                pymilvus.utility.drop_collection(name, using=alias)
    except Exception:
        pass


# ===========================================================================
# 第一节：原生 pymilvus 基本用法
# ===========================================================================
def test_native_milvus_basics(milvus):
    """按真实使用顺序，分步演示 Milvus 的建表 -> 写入 -> 查表 -> 检索 -> 删除。"""
    pymilvus, alias, _uri = milvus
    DataType = pymilvus.DataType

    # 集合名只能含数字、字母、下划线；用随机后缀避免冲突
    collection_name = "wt_native_" + uuid4().hex[:12]

    # ---- 1. 定义 Schema（对应 milvus.py::_create_collection）-------------
    # 一张集合就是一张表，三个字段：
    #   pk        主键：向量的唯一 ID（这里用业务标签 A0/A1/... 代替真实 sample_id）
    #   vector    向量列：FLOAT_VECTOR，维度 = 嵌入维度
    #   sample_id 标量列：冗余存所属样本，补丁模式反查用；整图模式与 pk 相同
    schema = pymilvus.CollectionSchema(
        [
            pymilvus.FieldSchema(
                "pk", DataType.VARCHAR, is_primary=True, auto_id=False, max_length=64
            ),
            pymilvus.FieldSchema("vector", DataType.FLOAT_VECTOR, dim=2),
            pymilvus.FieldSchema("sample_id", DataType.VARCHAR, max_length=64),
        ]
    )

    # ---- 2. 创建集合 -------------------------------------------------------
    collection = pymilvus.Collection(
        collection_name,
        schema,
        consistency_level="Session",
        using=alias,
    )

    # ---- 3. 在向量列上建 HNSW 索引（对应 config.index_params）-------------
    # HNSW 是 Milvus 默认的 ANN 索引类型；M / efConstruction 控制建表时的图结构。
    index_params = {
        "index_type": "HNSW",
        "metric_type": _METRIC_MAP["cosine"],
        "params": {"M": 8, "efConstruction": 64},
    }
    collection.create_index("vector", index_params=index_params)

    # load() 把集合载入内存，之后才能 search（对应 milvus.py 里的 collection.load()）
    collection.load()

    # ---- 4. 批量插入（对应 add_to_index）----------------------------------
    # insert 接收「按字段对齐的列数据」：第 1 列 pk、第 2 列 vector、第 3 列 sample_id
    pk_list = LABELS
    vector_list = [v.tolist() for v in EMBEDDINGS]
    sample_id_list = LABELS
    collection.insert([pk_list, vector_list, sample_id_list])
    collection.flush()  # 强制把已写入数据落盘可见

    # num_entities：集合里当前记录数（对应 total_index_size）
    assert collection.num_entities == len(LABELS)

    # ---- 5. 按主键精确查表（对应 _get_embeddings / get_embeddings）--------
    # 用表达式 expr 做 where 条件：pk in ["A0", "A1"]
    expr = 'pk in ["A0", "A1"]'
    rows = collection.query(expr, output_fields=["pk", "sample_id", "vector"])
    found_pks = sorted(r["pk"] for r in rows)
    assert found_pks == ["A0", "A1"]
    # 取回的 vector 是 list，转回 numpy 后与原始向量逐分量一致
    returned = {r["pk"]: np.array(r["vector"]) for r in rows}
    assert np.allclose(returned["A0"], EMBEDDINGS[0])

    # ---- 6. 向量 Top-K 检索（对应 _kneighbors）---------------------------
    # 拿一个靠近簇 A 的新向量去找最像的 3 条；search 返回的是近似最近邻(ANN)。
    query_vector = [1.0, 0.03]
    search_params = {
        "metric_type": _METRIC_MAP["cosine"],
        "params": {"ef": 10},
    }
    results = collection.search(
        data=[query_vector],          # 查询向量列表（可批量）
        anns_field="vector",          # 在哪个向量列上检索
        param=search_params,
        limit=3,                      # Top-K
        output_fields=["sample_id"],  # 想一并带回的标量字段
    )

    hits = results[0]  # 第一个查询向量的命中列表
    hit_pks = [hit.id for hit in hits]
    # 新向量落在 A 簇附近，前 3 名应全部来自 A 簇
    assert set(hit_pks) == {"A0", "A1", "A2"}
    # hit.score 是距离/相似度得分；hit.entity.get("sample_id") 取标量字段
    assert hits[0].entity.get("sample_id") == hit_pks[0]

    # ---- 7. 带条件过滤的检索（对应 use_view 时的 expr 过滤）---------------
    # 先把候选限制在 B 簇，再在其中检索；expr 相当于 SQL 的 where。
    filter_expr = 'pk in ["B0", "B1", "B2"]'
    results_b = collection.search(
        data=[query_vector],
        anns_field="vector",
        param=search_params,
        limit=3,
        expr=filter_expr,
    )
    b_hit_pks = [hit.id for hit in results_b[0]]
    assert set(b_hit_pks) <= {"B0", "B1", "B2"}

    # ---- 8. 按条件删除（对应 remove_from_index / _delete_ids）-------------
    collection.delete('pk in ["A2"]')
    collection.flush()
    remaining = collection.query("pk in [\"A2\"]", output_fields=["pk"])
    assert len(remaining) == 0


# ===========================================================================
# 第二节：FiftyOne 适配层业务用法（对应 milvus.py 的 MilvusSimilarityIndex）
# ===========================================================================
def _make_dataset():
    """构造 6 个样本的合成数据集，返回 (dataset, embeddings, label_to_id)。"""
    import fiftyone as fo
    import fiftyone.brain as fob  # noqa: F401  (确保后端已注册)

    dataset = fo.Dataset()
    dataset.add_samples(
        [fo.Sample(filepath="/tmp/%s.png" % label) for label in LABELS]
    )
    ids = dataset.values("id")
    label_to_id = dict(zip(LABELS, ids))
    return dataset, EMBEDDINGS, label_to_id


def test_fiftyone_compute_similarity_milvus(milvus):
    """业务：把样本特征写入 Milvus 索引，并按相似度检索。"""
    fob = pytest.importorskip("fiftyone.brain")
    fo = pytest.importorskip("fiftyone")

    _, _alias, uri = milvus
    collection_name = "wt_fiftyone_" + uuid4().hex[:12]
    dataset, embeddings, label_to_id = _make_dataset()

    try:
        # 与 sklearn 后端同一套接口，只是 backend 换成 "milvus"，
        # 连接信息（uri）和集合名通过 kwargs 透传给 MilvusSimilarityConfig。
        index = fob.compute_similarity(
            dataset,
            embeddings=embeddings,
            brain_key="mil_walkthrough",
            backend="milvus",
            uri=uri,
            collection_name=collection_name,
            metric="cosine",
        )

        # 索引规模 = 样本数；向量实际存在 Milvus 服务端
        assert index.total_index_size == len(LABELS)

        # 按样本 ID 找最相似的 3 个（对应 _kneighbors 的 ID 查询分支）
        view = index.sort_by_similarity(label_to_id["A0"], k=3)
        result_ids = view.values("id")
        result_labels = {
            label for label, _id in label_to_id.items() if _id in result_ids
        }
        assert result_labels == {"A0", "A1", "A2"}

        # 按 ID 取回向量（注意：Milvus 不支持无参取回全部向量）
        query_id = label_to_id["B0"]
        got_emb, got_sample_ids, _ = index.get_embeddings(sample_ids=[query_id])
        assert got_emb.shape == (1, 2)
        assert str(got_sample_ids[0]) == str(query_id)

        # 删除指定样本（对应 remove_from_index）
        index.remove_from_index(sample_ids=[label_to_id["A2"]])

        # 清理：删除 Milvus 里的整个集合（对应 cleanup）
        index.cleanup()
        dataset.delete_brain_run("mil_walkthrough")
    finally:
        dataset.delete()


if __name__ == "__main__":
    test_native_milvus_basics()

# ===========================================================================
# Milvus 后端的能力边界（源码里明确拒绝，这里用注释说明，不实际触发）
# ===========================================================================
# 对照 milvus.py::_kneighbors 的前置校验，以下用法在 Milvus 后端会直接抛错：
#
# 1) 全库邻居：query=None，为每个点找邻居
#        index._kneighbors(query=None)
#        -> ValueError: "Milvus does not support full index neighbors"
#
# 2) 最不相似排序：reverse=True
#        index.sort_by_similarity(q, reverse=True)
#        -> ValueError: "Milvus does not support least similarity queries"
#
# 3) 多查询聚合：除 "mean" 外的聚合方式
#        index.sort_by_similarity([id1, id2], aggregation="post-min")
#        -> ValueError: "Unsupported aggregation 'post-min'"
#
# 4) 无参取回全部向量：get_embeddings() 不传 ID
#        index.get_embeddings()
#        -> ValueError: "Milvus does not support retrieving all vectors..."
#
# 5) k 上限：单次检索 k <= 16384（config.max_k）
#
# 这些限制的根源：Milvus 是面向「给定查询向量做 ANN 召回」的外部服务，
# 不擅长遍历全库、反向排序，也不把全量向量留在本地内存里。
