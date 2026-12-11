"""
第六步：Sample 数据结构，以及字段（field）如何体现。

对照源码（主仓库 D:\\files\\github\\fiftyone）：

  odm/sample.py:82-92   内置字段在 DatasetSampleDocument 上用 Field 声明
  odm/document.py:311    get_field / set_field / field_names 取值与存值
  sample.py:146         Sample 委托给 self._doc（真正承载字段值的文档）
  fields.py:1448        VectorField：1D 向量，压缩成二进制落库
  fields.py:1788        EmbeddedDocumentField：嵌套标签对象
  dataset.py:2451       add_sample_field：向数据集 schema 注册新字段

一句话结构：

    一个 Sample = 字段声明(schema) + 一份字段值字典(_data)
    落库后，字段名就是 MongoDB 文档的键。

本脚本不依赖 fiftyone，用轻量复刻把这个结构跑出来，看清：
  - 内置字段有哪些；
  - 自定义字段（标签、embedding）如何动态挂上去；
  - 三种访问写法（点属性 / 键名 / get_field）；
  - 落库后的 dict 长什么样。

运行：

    python tests/step6_sample_field_structure.py
    pytest tests/step6_sample_field_structure.py -v
"""

import numpy as np


# ---------------- 1. 字段类型声明（对应 fiftyone/core/fields.py） ----------------


class Field:
    """字段基类：只记录字段类型名和内嵌类型。"""

    ftype = "Field"

    def __init__(self, subfield=None, embedded_doc_type=None):
        self.subfield = subfield
        self.embedded_doc_type = embedded_doc_type


class StringField(Field):
    ftype = "StringField"


class ListField(Field):
    ftype = "ListField"


class VectorField(Field):
    ftype = "VectorField"


class EmbeddedDocumentField(Field):
    ftype = "EmbeddedDocumentField"


# ---------------- 2. 嵌套标签对象（对应 fiftyone/core/labels.py Detection） ----------------


class Detection:
    """一个检测框：label + 相对坐标 + confidence。

    真实数据集里 ``ground_truth`` 字段通常是 ``Detections``（框列表），
    列表里每个元素才是一个 Detection。
    """

    def __init__(self, label, bounding_box, confidence=None):
        self.label = label
        self.bounding_box = bounding_box
        self.confidence = confidence

    def get_field(self, name):
        return getattr(self, name)

    def set_field(self, name, value):
        setattr(self, name, value)

    def to_mongo(self):
        return {
            "label": self.label,
            "bounding_box": self.bounding_box,
            "confidence": self.confidence,
        }


# ---------------- 3. 文档骨架（对应 odm Document） ----------------


class Document:
    """复刻 odm Document：schema(_fields) + 取值字典(_data)。"""

    def __init__(self, **kwargs):
        self._fields = {}  # 字段名 -> Field 声明
        self._data = {}     # 字段名 -> 值
        for name, value in kwargs.items():
            self.set_field(name, value)

    def add_field(self, name, field):
        """向 schema 注册一个字段类型（对应 add_sample_field）。"""
        self._fields[name] = field

    def get_field(self, name):
        """按字段名取值；支持点号路径，如 ``ground_truth.label``。"""
        chunks = name.split(".", 1)
        if len(chunks) > 1:
            root = self.get_field(chunks[0])
            return root.get_field(chunks[1])
        return self._data[name]

    def set_field(self, name, value, create=True):
        chunks = name.split(".", maxsplit=1)
        if len(chunks) > 1:
            root = self.get_field(chunks[0])
            root.set_field(chunks[1], value)
            return
        self._data[name] = value

    @property
    def field_names(self):
        """对外可见的字段名（下划线开头的私有字段不计入）。"""
        return tuple(k for k in self._data if not k.startswith("_"))

    def has_field(self, name):
        return name in self._data

    def to_mongo(self):
        """落库形态：普通 dict，键即字段名。"""
        return dict(self._data)


# ---------------- 4. Sample 包装（对应 fiftyone/core/sample.py Sample） ----------------


class Sample(Document):
    """对外暴露三种访问写法：``sample.x`` / ``sample["x"]`` / ``sample.get_field("x")``。"""

    def __getitem__(self, name):
        return self.get_field(name)

    def __setitem__(self, name, value):
        self.set_field(name, value)

    def __getattr__(self, name):
        try:
            return self.__dict__["_data"][name]
        except KeyError:
            raise AttributeError(name)


# ---------------- 演示与断言 ----------------


def demo():
    # 内置字段：对应 DatasetSampleDocument 上固定声明的字段
    sample = Sample(
        id="65f0a1b2c3d4e5f60718293a",
        filepath="/data/images/0001.jpg",
        tags=["train"],
    )
    # print("内置字段 field_names:", sample.field_names)
    # print(sample.id, sample.filepath, sample.tags)

    # 动态注册字段类型（真实场景由 dataset.add_sample_field 完成）
    sample.add_field("ground_truth", EmbeddedDocumentField(Detection))
    sample.add_field("embeddings", VectorField())

    # 动态写入字段值
    sample.set_field(
        "ground_truth",
        Detection("cat", [0.10, 0.20, 0.30, 0.40], confidence=0.92),
    )
    # sample.set_field("embeddings", np.array([0.1, -0.2, 0.3], dtype=float))

    # print("字段名 field_names:", sample.field_names)
    # print("filepath（点属性）:", sample.filepath)
    # print("ground_truth.label（点号路径）:", sample.get_field("ground_truth.label"))
    # print("落库 dict:")
    # for key, value in sample.to_mongo().items():
    #     print("  %s = %s" % (key, value))

    # return sample


def test_builtin_fields_exist():
    sample = Sample(id="x", filepath="/a.jpg", tags=["train"])

    assert sample.has_field("id")
    assert sample.has_field("filepath")
    assert sample.has_field("tags")
    assert sample.filepath == "/a.jpg"
    assert sample["tags"] == ["train"]


def test_custom_fields_are_dynamic():
    sample = Sample(id="x", filepath="/a.jpg")
    sample.set_field("ground_truth", Detection("cat", [0.1, 0.2, 0.3, 0.4]))
    sample.set_field("embeddings", np.array([0.1, 0.2, 0.3]))

    assert "ground_truth" in sample.field_names
    assert "embeddings" in sample.field_names


def test_dot_path_reads_nested_label():
    sample = Sample(id="x", filepath="/a.jpg")
    sample.set_field("ground_truth", Detection("dog", [0.2, 0.3, 0.4, 0.5], 0.88))

    # 三种写法都能取到同一个值
    assert sample.get_field("ground_truth.label") == "dog"
    assert sample["ground_truth"].label == "dog"
    assert sample.ground_truth.confidence == 0.88


def test_to_mongo_is_dict_keyed_by_field_name():
    sample = Sample(id="x", filepath="/a.jpg", tags=["train"])
    sample.set_field("embeddings", np.array([0.1, 0.2, 0.3]))

    mongo = sample.to_mongo()
    assert isinstance(mongo, dict)
    assert set(mongo.keys()) == {"id", "filepath", "tags", "embeddings"}


def test_vector_field_holds_one_dimensional_array():
    sample = Sample(id="x", filepath="/a.jpg")
    sample.set_field("embeddings", np.array([0.1, -0.2, 0.3], dtype=float))

    vec = sample.get_field("embeddings")
    assert isinstance(vec, np.ndarray)
    assert vec.ndim == 1
    assert vec.shape == (3,)


if __name__ == "__main__":
    demo()
