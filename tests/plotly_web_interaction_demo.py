"""
Plotly 与 Web 交互机制演示（独立脚本，不依赖 FiftyOne / 数据集 / 模型）。

对应前面讲解的四层机制：

1. Python 层（plotly.py）只把图描述成 figure dict / JSON，不负责渲染；
2. 浏览器层（plotly.js）读这份 JSON 渲染 SVG 画布；悬停、缩放、平移、
   图例显隐等纯前端交互全程不回后端；
3. 点上挂载的 ``customdata``（这里是模拟样本 ID）是“选中后回传后端”的
   业务载体；浏览器 ``selectedData / clickData`` 事件里带的就是它；
4. Dash 提供 Python ↔ Web 双向回调：浏览器选中事件触发 Python 函数，再把
   结果推回页面（可选；未安装 dash 时自动跳过）。

------------------------------------------------------------------------
依赖::

    pip install plotly numpy
    # 可选：跑步骤 4 的双向回调示例
    pip install dash

运行（直接当脚本跑，会依次演示步骤 1~3，并尝试启动步骤 4）::

    python tests/plotly_web_interaction_demo.py

也可以用 pytest 跑其中的结构断言::

    pytest tests/plotly_web_interaction_demo.py -v
"""

import os

import numpy as np
import plotly.graph_objects as go


# ---------------------------------------------------------------------------
# 合成数据：两簇二维点，模拟散点图上的一批样本
# ---------------------------------------------------------------------------
def _make_points():
    rng = np.random.default_rng(0)
    cluster_a = rng.normal([0.0, 0.0], 0.3, size=(20, 2))
    cluster_b = rng.normal([3.0, 3.0], 0.3, size=(20, 2))
    coords = np.vstack([cluster_a, cluster_b])
    ids = ["img_%03d" % i for i in range(len(coords))]
    colors = ["A"] * 20 + ["B"] * 20
    return coords, ids, colors


def build_figure():
    """构造 Plotly figure。返回 (figure, 全部样本 ID)。"""
    coords, ids, colors = _make_points()
    colors = np.array(colors)

    fig = go.Figure()
    for cluster, color in [("A", "red"), ("B", "blue")]:
        mask = colors == cluster
        fig.add_trace(
            go.Scatter(
                x=coords[mask, 0],
                y=coords[mask, 1],
                mode="markers",
                name="簇" + cluster,
                marker=dict(size=10, color=color),
                # customdata：挂在每个点上的业务 ID，选中回传时用
                customdata=list(np.array(ids)[mask]),
                text=list(np.array(ids)[mask]),
            )
        )

    fig.update_layout(
        title="Plotly Web 交互演示",
        xaxis_title="x",
        yaxis_title="y",
    )
    return fig, ids


# ---------------------------------------------------------------------------
# 步骤 1：Python 层只生成“图的描述”（dict / JSON）
# ---------------------------------------------------------------------------
def demo_figure_is_description():
    fig, ids = build_figure()
    fig_dict = fig.to_dict()
    fig_json = fig.to_json()

    print("== 步骤 1：Python 层只生成图的描述 ==")
    print("trace 数量:", len(fig_dict["data"]))
    print("第一条 trace 的字段:", sorted(fig_dict["data"][0].keys()))
    print("to_json() 返回:", type(fig_json).__name__, "长度:", len(fig_json))

    # customdata 与点一一对应，是以后回传后端的业务 ID
    customdata = fig_dict["data"][0]["customdata"]
    assert len(customdata) == 20
    assert customdata[0] == ids[0]
    return fig


# ---------------------------------------------------------------------------
# 步骤 2：导出自包含 HTML —— 浏览器里的 plotly.js 负责渲染和本地交互
# ---------------------------------------------------------------------------
def demo_export_html(html_path):
    fig, _ = build_figure()

    # include_plotlyjs=True：把 plotly.js 一起内嵌，HTML 可离线打开
    fig.write_html(html_path, include_plotlyjs=True)

    with open(html_path, encoding="utf-8") as f:
        text = f.read()

    print("\n== 步骤 2：导出自包含 HTML，浏览器用 plotly.js 渲染 ==")
    print("HTML 文件:", html_path)
    print("文件大小(字节):", len(text))

    assert "plotly" in text.lower()
    assert "img_000" in text  # 样本 ID 随 figure JSON 内嵌进页面
    return html_path


# ---------------------------------------------------------------------------
# 步骤 3：选中事件通过 customdata 回传业务 ID（后端回调骨架）
# ---------------------------------------------------------------------------
def on_select(selected_points):
    """模拟后端回调：浏览器把选中点回传后，按 customdata 取业务 ID。

    Args:
        selected_points: plotly 事件 ``selectedData["points"]`` /
            ``clickData["points"]`` 的结构，每个点含 ``customdata``。

    Returns:
        选中的样本 ID 列表
    """
    selected_ids = [p["customdata"] for p in selected_points]
    print("后端收到选中样本:", selected_ids)
    return selected_ids


def demo_event_callback():
    _, ids = build_figure()

    # 模拟浏览器 plotly_selected 事件回传的 points 结构：
    # 真实环境由 plotly.js 在用户框选/点击后填充，这里手工构造两条
    simulated_selected = [
        {"curveNumber": 0, "pointIndex": 0, "customdata": ids[0]},
        {"curveNumber": 1, "pointIndex": 3, "customdata": ids[23]},
    ]

    print("\n== 步骤 3：选中事件通过 customdata 回传业务 ID ==")
    selected = on_select(simulated_selected)
    assert selected == [ids[0], ids[23]]
    return selected


# ---------------------------------------------------------------------------
# 步骤 4（可选）：Dash 双向交互 —— 浏览器选中触发 Python 回调，再推回页面
# ---------------------------------------------------------------------------
def build_dash_app():
    try:
        from dash import Dash, dcc, html, Input, Output
    except ImportError:
        print("\n== 步骤 4：未安装 dash，跳过双向回调演示（pip install dash） ==")
        return None

    fig, _ = build_figure()
    app = Dash(__name__)

    app.layout = html.Div(
        [
            html.H4("在图上框选/点击点，下方显示回传的样本 ID"),
            dcc.Graph(id="demo-graph", figure=fig),
            html.Div(id="selected-output"),
        ]
    )

    @app.callback(
        Output("selected-output", "children"),
        Input("demo-graph", "selectedData"),
    )
    def show_selected(selectedData):
        # selectedData 为 None 表示还没有选中任何点
        if not selectedData or not selectedData["points"]:
            return "尚未选中任何点"
        selected_ids = [p["customdata"] for p in selectedData["points"]]
        return "选中样本：%s" % ", ".join(selected_ids)

    return app


# ---------------------------------------------------------------------------
# pytest 结构断言（直接跑脚本时不经过这里）
# ---------------------------------------------------------------------------
def test_figure_is_json_serializable_description():
    demo_figure_is_description()


def test_export_self_contained_html(tmp_path):
    demo_export_html(str(tmp_path / "plotly_demo.html"))


def test_event_callback_roundtrip():
    demo_event_callback()


def main():
    demo_figure_is_description()

    html_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "plotly_demo.html"
    )
    demo_export_html(html_path)
    demo_event_callback()

    app = build_dash_app()
    if app is not None:
        print("\n启动 Dash 双向交互示例： http://127.0.0.1:8050")
        print("（按 Ctrl+C 退出）")
        app.run(debug=True)


if __name__ == "__main__":
    main()
