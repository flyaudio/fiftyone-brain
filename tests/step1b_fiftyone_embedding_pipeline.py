"""
第一步（FiftyOne 真实实现版）：图片 → embedding 在 FiftyOne 里是怎么跑的。

对照源码（主仓库 D:\\files\\github\\fiftyone）：

  collections.py:4088  SampleCollection.compute_embeddings(model)   集合级入口
  models.py:1023       fomo.compute_embeddings  校验模型 / 图片视频分流
  models.py:1335      _compute_image_embeddings_single  单图路径
  models.py:2570      EmbeddingsMixin.embed = predict + get_embeddings
  torch.py:379        get_embeddings: 被保存层 tensor → detach.cpu.numpy
  torch.py:1261       SaveLayerTensor: forward hook 保存指定层输出

真实调用形态（需要下载模型，这里只做说明）：

    import fiftyone as fo
    import fiftyone.zoo as foz
    model = foz.load_zoo_model("mobilenet-v2-imagenet-torch")
    embeddings = dataset.compute_embeddings(model)   # 返回 (N, D) 矩阵

本脚本不下载任何模型，用“假网络 + 固定投影矩阵”复刻上面的方法骨架，
看清每个环节在真实代码里对应什么。

运行：

    python tests/step1b_fiftyone_embedding_pipeline.py
    pytest tests/step1b_fiftyone_embedding_pipeline.py -v
"""

import numpy as np


# ---------- 1. 读图（对照 foui.read(sample.filepath)） ----------


def _make_image(height=28, width=28, seed=0):
    """造一张 H×W×3 的 uint8 模拟图片，等价于真实读入的图片数组。"""
    rng = np.random.default_rng(seed)
    return rng.integers(
        0, 256, size=(height, width, 3), dtype=np.uint8
    )


# ---------- 2. 特征层（对照 torch.py:1261 SaveLayerTensor） ----------


class FeatureLayer:
    """保存模型最近一次前向时、指定层输出的张量。

    真实 Torch 模型用 ``layer.register_forward_hook`` 把钩子挂到网络某一层，
    前向结束后该层输出自动存进来；这里用一个变量等价表示。
    """

    def __init__(self):
        self._tensor = None

    def save(self, tensor):
        self._tensor = tensor

    @property
    def tensor(self):
        return self._tensor


# ---------- 3. 模型封装(对照 utils/torch.py 的 TorchModel + EmbeddingsMixin) ----------


class FakeTorchModel:
    """假图像模型：复刻真实模型的方法骨架。

    真实 TorchImageModel 内部：
      - 预处理：resize / 归一化 / 转 tensor
      - 前向：网络 forward，指定层输出被 hook 保存
      - get_embeddings: 被保存 tensor.detach().cpu().numpy()

    这里用固定随机投影矩阵充当“网络权重”，不下载任何模型。
    """

    def __init__(self, dim=8, seed=0, image_size=4):
        self.dim = dim
        self.image_size = image_size
        self._layer = FeatureLayer()
        rng = np.random.default_rng(seed)
        # 假网络最后一层权重：(输入特征数 × dim)
        self._proj = rng.normal(
            size=(3 * image_size * image_size, dim)
        ).astype(np.float32)

    # 预处理：缩到固定尺寸 + 归一化（对照真实 transforms / to-tensor）
    def _preprocess(self, image):
        h, w = image.shape[:2]
        size = self.image_size
        # 均值池化下采样到固定尺寸（模拟 resize）
        ys = np.linspace(0, h - 1, size).astype(int)
        xs = np.linspace(0, w - 1, size).astype(int)
        patch = image[ys][:, xs]
        patch = patch.astype(np.float32) / 255.0  # 归一化到 [0, 1]
        return patch.reshape(-1)

    # 前向（对照子类 _predict_all / predict）
    def predict(self, image):
        feat = self._preprocess(image)
        out = feat @ self._proj  # 假前向：线性投影
        self._layer.save(out)    # 保存“特征层”输出
        return out

    # 取 embedding（对照 torch.py:379 get_embeddings）
    def get_embeddings(self):
        tensor = self._layer.tensor
        # 真实：tensor.detach().cpu().numpy()；这里已是 numpy 向量
        return np.asarray(tensor, dtype=float)

    # 单图 embedding（对照 models.py:2584 EmbeddingsMixin.embed 默认实现）
    def embed(self, image):
        self.predict(image)
        return self.get_embeddings()

    # 批量 embedding（对照 models.py:2600 embed_all）
    def embed_all(self, images):
        return np.stack([self.embed(image) for image in images])


# ---------- 4. 集合级入口（对照 models.py:1335 _compute_image_embeddings_single） ----------


def compute_embeddings(images, model):
    """逐条读图 → 模型 embed → 收集后 stack 成 (N, D)。

    真实单图路径：

        for sample in samples:
            img = foui.read(sample.filepath)
            embedding = model.embed(img)
        embeddings = np.stack(embeddings)
    """
    embeddings = []
    for image in images:
        embeddings.append(model.embed(image))
    return np.stack(embeddings)


# ----------------------------- pytest 断言 -----------------------------


def demo():
    images = [_make_image(seed=i) for i in range(3)]
    model = FakeTorchModel(dim=8)
    embeddings = compute_embeddings(images, model)

    print("图片数:", len(images), " 批量矩阵 shape:", embeddings.shape)
    for i, v in enumerate(embeddings):
        print("  图%d embedding: shape=%s 前4值=%s" % (i, v.shape, np.round(v[:4], 3)))

    return embeddings


def test_single_embed_is_one_dimensional():
    """单图 embed 返回一条一维向量。"""
    model = FakeTorchModel(dim=8)
    v = model.embed(_make_image())

    assert v.ndim == 1
    assert v.shape == (8,)


def test_compute_embeddings_returns_matrix_aligned():
    """集合级入口返回 (N, D) 矩阵，且第 i 行对应第 i 张图。"""
    images = [_make_image(seed=i) for i in range(4)]
    model = FakeTorchModel(dim=8)
    emb = compute_embeddings(images, model)

    assert emb.shape == (4, 8)
    for i, img in enumerate(images):
        assert np.allclose(emb[i], model.embed(img))


def test_embed_all_matches_loop():
    """批量接口与逐条循环结果一致。"""
    images = [_make_image(seed=i) for i in range(3)]
    model = FakeTorchModel(dim=8)

    batched = model.embed_all(images)
    looped = np.stack([model.embed(x) for x in images])
    assert np.allclose(batched, looped)


def test_deterministic_same_image_same_vector():
    """同一张图重复推理，结果一致（确定性）。"""
    model = FakeTorchModel(dim=8)
    img = _make_image(seed=2)
    assert np.allclose(model.embed(img), model.embed(img))


if __name__ == "__main__":
    demo()
