"""
``compute_visualization`` 业务场景演示（纯内存、合成向量、不下载模型）。

| # | 业务场景                                  | 被测 API                                                                 |
|---|-------------------------------------------|--------------------------------------------------------------------------|
| 1 | PCA 把高维特征压到二维散点，核对点数/维度/ID | ``fob.compute_visualization(method="pca", embeddings=<ndarray>)``       |
| 2 | 低维坐标已经由外部算好，直接作为散点图    | ``fob.compute_visualization(points=<ndarray>)``（method="manual"）      |
| 3 | UMAP 流形投影（默认方法之一）             | ``fob.compute_visualization(method="umap", ...)``                        |
| 4 | 只在某个视图子集上看图，不改动全量结果    | ``results.use_view(view)`` / 上下文管理器 / ``clear_view()``            |
| 5 | 数据集新增样本后，用旧 reducer 增量投影   | ``results.add_samples(view, embeddings=<ndarray>)``（PCA 演示）         |

被测模块：``fiftyone.brain.visualization``
结果类型：``fiftyone.brain.visualization.VisualizationResults``

------------------------------------------------------------------------
运行前提（本机当前未安装 fiftyone，需先在目标环境准备好）::

    pip install fiftyone fiftyone-brain scikit-learn numpy pytest
    # 用例 3 需要可选依赖；未安装时该用例自动 skip
    pip install umap-learn>=0.5

运行方式（在 fiftyone-brain 仓库根目录）::

    pytest tests/test_visualization_walkthrough.py -v

说明：
- 所有特征都是手工构造的确定性合成数据（两簇高斯向量），不触发 Model Zoo 下载。
- 整图模式：每个样本 1 条嵌入、图上 1 个点；``label_ids`` 为 None。
- 用例 5 的增量投影用 **PCA** 演示：PCA 的 reducer 支持 ``transform()``，
  且不依赖嵌入字段即可把新样本投影到旧坐标系。UMAP 虽然也支持增量，
  但要求原始嵌入落库到 ``embeddings_field`` 以便重载时水合 reducer
  （见 visualization.py ``_prepare_reducer`` / ``_hydrate_umap_reducer``），
  本演示为保持纯内存、不写嵌入字段，故不演示 UMAP 的 ``add_samples``。
- 每个用例自建数据集并在 ``finally`` 中 ``delete()``，互不污染。
"""

import numpy as np
import pytest

import fiftyone as fo
import fiftyone.brain as fob


# ---------------------------------------------------------------------------
# 合成数据：8 维嵌入，两簇高斯
#   簇 0：中心 ≈ [1,1,1,1,0,0,0,0]（模拟一类缺陷）
#   簇 1：中心 ≈ [0,0,0,0,1,1,1,1]（模拟另一类缺陷）
# 加固定小噪声，保证每次运行结果确定。
# ---------------------------------------------------------------------------
_DIM = 8
_CENTERS = np.array(
    [
        [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
    ]
)


def _make_dataset(n=12, seed=0):
    """构造整图模式数据集 + 与样本顺序对齐的合成嵌入。

    Args:
        n: 样本数（偶数）
        seed: 随机种子

    Returns:
        (dataset, embeddings)
        - dataset: ``fo.Dataset``，``n`` 个样本
        - embeddings: ``n x _DIM`` 的 ndarray，第 i 行对应第 i 个样本
    """
    rng = np.random.default_rng(seed)
    dataset = fo.Dataset()
    dataset.add_samples(
        [
            fo.Sample(filepath="/tmp/viz_%03d.png" % i, cluster=str(i % 2))
            for i in range(n)
        ]
    )

    centers = np.tile(_CENTERS, (n // 2, 1))[:n]
    embeddings = centers + 0.05 * rng.standard_normal((n, _DIM))
    return dataset, embeddings


def _make_embeddings(n, seed):
    """单独生成 ``n x _DIM`` 的新样本嵌入（供增量更新用）。"""
    rng = np.random.default_rng(seed)
    centers = np.tile(_CENTERS, (n // 2 + 1, 1))[:n]
    return centers + 0.05 * rng.standard_normal((n, _DIM))


# ---------------------------------------------------------------------------
# 用例 1：PCA 首次降维
# ---------------------------------------------------------------------------
def test_01_pca_fit():
    """业务：把 8 维特征用 PCA 压到二维，生成可交互散点图。"""
    dataset, embeddings = _make_dataset(n=12, seed=10)
    try:
        results = fob.compute_visualization(
            dataset,
            embeddings=embeddings,
            method="pca",
            brain_key="viz_pca",
            num_dims=2,
        )

        # 方法标记为 pca；输出 12 个二维点
        assert results.config.method == "pca"
        assert results.points.shape == (12, 2)
        assert results.total_index_size == 12
        assert results.index_size == 12

        # 点与样本 ID 按行对齐；整图模式没有 label_ids
        assert list(results.sample_ids) == dataset.values("id")
        assert results.label_ids is None

        # PCA 拟合后的 reducer 被保留，可用于后续 transform 新样本
        assert results._reducer is not None
    finally:
        dataset.delete()


# ---------------------------------------------------------------------------
# 用例 2：Manual —— 坐标由外部直接给定
# ---------------------------------------------------------------------------
def test_02_manual_points():
    """业务：低维坐标已经算好（例如来自其它可视化工具），直接落图。"""
    dataset, _ = _make_dataset(n=10, seed=20)
    try:
        # 直接给二维点：第 i 行对应第 i 个样本
        points = np.stack(
            [np.arange(10, dtype=float), -np.arange(10, dtype=float)], axis=1
        )

        results = fob.compute_visualization(
            dataset,
            points=points,
            brain_key="viz_manual",
        )

        # 传了 points 后，方法被强制为 manual，不再跑任何降维模型
        assert results.config.method == "manual"
        assert results.points.shape == (10, 2)
        # 坐标原样保留，不做改动
        assert np.allclose(results.points, points)
        assert list(results.sample_ids) == dataset.values("id")
    finally:
        dataset.delete()


# ---------------------------------------------------------------------------
# 用例 3：UMAP 流形投影（可选依赖，未装 umap-learn 自动 skip）
# ---------------------------------------------------------------------------
def test_03_umap_fit():
    """业务：用 UMAP 保留局部流形结构，把样本投到二维展示聚类。"""
    pytest.importorskip("umap", reason="未安装 umap-learn，跳过 UMAP 用例")

    dataset, embeddings = _make_dataset(n=30, seed=30)
    try:
        results = fob.compute_visualization(
            dataset,
            embeddings=embeddings,
            method="umap",
            num_neighbors=5,  # 样本量小，邻居数相应调小
            brain_key="viz_umap",
            num_dims=2,
        )

        assert results.config.method == "umap"
        assert results.points.shape == (30, 2)
        assert results.total_index_size == 30
    finally:
        dataset.delete()


# ---------------------------------------------------------------------------
# 用例 4：use_view 裁剪 —— 只在子集视图上看图
# ---------------------------------------------------------------------------
def test_04_use_view_clipping():
    """业务：散点图默认展示全量；临时只看某个筛选子集，看完还原。"""
    dataset, embeddings = _make_dataset(n=12, seed=40)
    try:
        results = fob.compute_visualization(
            dataset,
            embeddings=embeddings,
            method="pca",
            brain_key="viz_view",
        )
        assert results.index_size == 12

        # 取 5 个样本构成视图
        view = dataset.take(5, seed=51)

        # 上下文管理器：进入后裁剪到视图，退出自动还原全量
        with results.use_view(view):
            assert results.index_size == 5
            # total_index_size 仍是全量，不受视图裁剪影响
            assert results.total_index_size == 12
            assert results.current_points.shape == (5, 2)
            assert set(results.current_sample_ids) == set(view.values("id"))

        # 退出 with 后自动还原到全量索引
        assert results.index_size == 12
        assert len(results.current_sample_ids) == 12

        # 等价写法：手动 use_view + clear_view
        results.use_view(dataset.take(5, seed=1))
        assert results.index_size == 5
        results.clear_view()
        assert results.index_size == 12
    finally:
        dataset.delete()


# ---------------------------------------------------------------------------
# 用例 5：add_samples 增量投影（PCA）
# ---------------------------------------------------------------------------
def test_05_add_samples_incremental():
    """业务：数据集后来补录了几张图，不重跑整个降维，用旧 PCA 把新特征
    投影到同一坐标系，追加进散点图。"""
    dataset, embeddings = _make_dataset(n=10, seed=50)
    try:
        results = fob.compute_visualization(
            dataset,
            embeddings=embeddings,
            method="pca",
            brain_key="viz_inc",
        )
        assert results.total_index_size == 10
        old_ids = set(dataset.values("id"))

        # 1) 往同一数据集追加 4 个新样本
        new_samples = [
            fo.Sample(filepath="/tmp/new_%d.png" % i) for i in range(4)
        ]
        dataset.add_samples(new_samples)
        all_ids = dataset.values("id")
        new_ids = [_id for _id in all_ids if _id not in old_ids]
        assert len(new_ids) == 4

        # 2) 新样本的合成嵌入（维度必须与训练 reducer 一致：8 维）
        new_embeddings = _make_embeddings(n=4, seed=51)
        new_view = dataset.select(new_ids)

        # 3) 增量投影：旧 reducer.transform 新嵌入，追加进索引
        results.add_samples(new_view, embeddings=new_embeddings)

        # 全量点数由 10 增长到 14；新 ID 已进入索引
        assert results.total_index_size == 14
        assert results.index_size == 14
        current_ids = list(results.sample_ids)
        for _id in new_ids:
            assert _id in current_ids

        # 新追加的 4 个二维坐标已写入 points
        assert results.points.shape == (14, 2)
        new_point_rows = [
            current_ids.index(_id) for _id in new_ids
        ]
        assert not np.any(np.isnan(results.points[new_point_rows]))

        # 已存在的旧样本不会被重复加入
        results.add_samples(new_view, embeddings=new_embeddings)
        assert results.total_index_size == 14
    finally:
        dataset.delete()
