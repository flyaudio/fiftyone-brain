"""
第一步：一张图片 → 一条 embedding 向量（最小演示，纯 numpy，不下载模型）。

只看最前面的一小步：

    图片 (H×W×3)  →  模型前向  →  一条定长浮点向量 shape (D,)

本脚本用一个“假模型”模拟前向过程，重点看清三件事：
  1. 输入图片长什么样：H×W×3 的像素数组；
  2. 输出 embedding 长什么样：一条 D 维浮点向量；
  3. 这条向量的 shape、dtype、数值。

真实使用时，把 ``fake_embed`` 换成 FiftyOne 的 zoo 模型即可，
输出的数据形态完全一样（都是一条 ``(D,)`` 的 float 向量）。

运行：

    python tests/step1_image_to_embedding.py
    pytest tests/step1_image_to_embedding.py -v
"""

import numpy as np


def make_image(height=28, width=28, seed=0):
    """造一张模拟图片：H×W×3 的 uint8 数组，像素取值 0~255。"""
    rng = np.random.default_rng(seed)
    return rng.integers(
        0, 256, size=(height, width, 3), dtype=np.uint8
    )


def fake_embed(image, dim=8, seed=0):
    """假特征提取器：模拟“图片 → 一条向量”的模型前向。

    真实模型这里会做：缩放/归一化 → 转 tensor → 神经网络前向 → 取特征层。
    这里用一个固定随机矩阵做线性投影，把图片压成 dim 维向量，
    只为看清输出结构，不代表真实语义特征。

    Args:
        image: H×W×3 的图片数组
        dim: 输出向量长度（ embedding 维度 ）
        seed: 投影矩阵随机种子，保证结果确定

    Returns:
        np.ndarray，shape ``(dim,)``，dtype float32
    """
    rng = np.random.default_rng(seed)

    # 1. 图片展平成一维像素向量
    pixels = image.astype(np.float32).reshape(-1)

    # 2. 固定投影矩阵：(像素数 × dim)
    proj = rng.normal(size=(pixels.size, dim)).astype(np.float32)

    # 3. 投影得到 dim 维向量
    vector = pixels @ proj

    return vector.astype(np.float32)


def demo():
    # ---- 输入：一张模拟图片 ----
    image = make_image()
    print("输入图片 shape:", image.shape, "dtype:", image.dtype)

    # ---- 输出：一条 embedding 向量 ----
    vector = fake_embed(image, dim=8)
    print("输出 embedding shape:", vector.shape)
    print("输出 embedding dtype:", vector.dtype)
    print("输出 embedding 前 8 个值:", np.round(vector, 4))

    # 预告下一步：再来一张图，两条向量叠起来就是批量矩阵的雏形
    image2 = make_image(seed=1)
    vector2 = fake_embed(image2, dim=8, seed=0)
    batch = np.stack([vector, vector2])
    print("两张图拼成的批量矩阵 shape:", batch.shape)

    return vector, batch


# ----------------------------- pytest 断言 -----------------------------


def test_single_image_vector():
    """一张图的 embedding 是一条一维向量。"""
    image = make_image()
    vector = fake_embed(image, dim=8)

    assert vector.ndim == 1          # 一条向量是一维的
    assert vector.shape == (8,)      # 长度 = 维度 dim
    assert vector.dtype == np.float32
    assert not np.any(np.isnan(vector))


def test_batch_stacks_rows():
    """两条向量上下叠起来，就是 (张数, 维度) 的二维矩阵。"""
    v1 = fake_embed(make_image(seed=0), dim=8)
    v2 = fake_embed(make_image(seed=1), dim=8)
    batch = np.stack([v1, v2])

    assert batch.shape == (2, 8)     # 两行，每行一张图的向量
    assert np.array_equal(batch[0], v1)
    assert np.array_equal(batch[1], v2)


if __name__ == "__main__":
    demo()
