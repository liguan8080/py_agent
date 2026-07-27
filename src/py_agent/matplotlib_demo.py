"""Matplotlib 核心用法 Demo（结合 Pandas / NumPy）。

说明：
- Matplotlib 负责「画图」；数据常用 NumPy 数组或 Pandas Series/DataFrame。
- Pandas 也提供 df.plot()，底层就是 Matplotlib。
- 本脚本使用非交互后端 Agg，把图保存成 PNG，方便在无 GUI 环境运行。
"""

from __future__ import annotations

from pathlib import Path

# 必须在 import pyplot 之前设置后端（无窗口环境也能画）
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 中文字体：Windows 常见「微软雅黑」；找不到时 Matplotlib 会回退，可能缺字
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False  # 负号用 ASCII，避免中文字体缺减号

OUT_DIR = Path(__file__).resolve().parents[2] / "output" / "matplotlib_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save(fig: plt.Figure, name: str) -> Path:
    """保存图片到 output/matplotlib_demo/，并关闭 figure 释放内存。"""
    path = OUT_DIR / name
    # dpi：清晰度；bbox_inches='tight'：裁掉多余白边
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")
    return path


def make_sample_df(n: int = 500) -> pd.DataFrame:
    """用 Pandas 造一份演示数据：城市销量 + 时间序列。"""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "city": rng.choice(["北京", "上海", "广州", "深圳"], size=n),
            "sales": rng.integers(50, 200, size=n),
            "price": rng.normal(100, 15, size=n).clip(40, 200),
            "qty": rng.integers(1, 20, size=n),
        }
    )


def demo_line_with_pandas(df: pd.DataFrame) -> None:
    """折线图：看趋势。Pandas 按日期汇总后交给 Matplotlib。"""
    # groupby + sum：按天汇总销量
    daily = df.groupby("date", as_index=False)["sales"].sum()

    # plt.subplots：同时得到 Figure（画布）和 Axes（坐标系）
    fig, ax = plt.subplots(figsize=(9, 4))

    # ax.plot(x, y)：折线；marker 可选点样式
    ax.plot(daily["date"], daily["sales"], color="#1f77b4", linewidth=1.5, label="日销量")

    # 标题/坐标轴/图例
    ax.set_title("折线图：每日销量趋势")
    ax.set_xlabel("日期")
    ax.set_ylabel("销量")
    ax.legend()
    ax.grid(True, alpha=0.3)  # 网格线，alpha 透明度

    # 自动倾斜日期刻度，避免挤在一起
    fig.autofmt_xdate()
    save(fig, "01_line.png")


def demo_pandas_plot_api(df: pd.DataFrame) -> None:
    """Pandas 自带绘图 API：df.plot()，底层仍是 Matplotlib。"""
    city_sales = df.groupby("city")["sales"].sum().sort_values(ascending=False)

    # kind='bar'：柱状图；返回的是 Axes
    ax = city_sales.plot(kind="bar", figsize=(7, 4), color="#ff7f0e", rot=0)
    ax.set_title("Pandas.plot：各城市销量合计")
    ax.set_xlabel("城市")
    ax.set_ylabel("销量合计")
    ax.grid(True, axis="y", alpha=0.3)

    fig = ax.get_figure()
    save(fig, "02_pandas_bar.png")


def demo_scatter(df: pd.DataFrame) -> None:
    """散点图：看两个数值变量的关系（例如价格 vs 销量）。"""
    fig, ax = plt.subplots(figsize=(6, 5))

    # scatter(x, y, c=颜色映射的值, s=点大小, alpha=透明度, cmap=色图)
    sc = ax.scatter(
        df["price"],
        df["sales"],
        c=df["qty"],
        s=20,
        alpha=0.6,
        cmap="viridis",
    )

    # colorbar：说明颜色深浅代表什么
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("数量 qty")

    ax.set_title("散点图：价格 vs 销量（颜色=数量）")
    ax.set_xlabel("价格")
    ax.set_ylabel("销量")
    save(fig, "03_scatter.png")


def demo_hist_box(df: pd.DataFrame) -> None:
    """直方图 + 箱线图：看分布。"""
    # 一行两列子图
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # hist：直方图，bins 是柱子个数；density=False 表示频数
    axes[0].hist(df["price"], bins=30, color="#2ca02c", edgecolor="white", alpha=0.9)
    axes[0].set_title("直方图：价格分布")
    axes[0].set_xlabel("价格")
    axes[0].set_ylabel("频数")

    # boxplot：箱线（中位数、四分位、异常值）
    # 按城市分组取出 price 列表
    data = [g["price"].to_numpy() for _, g in df.groupby("city")]
    labels = [str(k) for k, _ in df.groupby("city")]
    axes[1].boxplot(data, tick_labels=labels, showmeans=True)
    axes[1].set_title("箱线图：各城市价格分布")
    axes[1].set_ylabel("价格")

    fig.tight_layout()  # 自动调整子图间距，减少重叠
    save(fig, "04_hist_box.png")


def demo_pie(df: pd.DataFrame) -> None:
    """饼图：看占比（类别不宜太多）。"""
    share = df.groupby("city")["sales"].sum()

    fig, ax = plt.subplots(figsize=(5, 5))
    # autopct：扇区上显示百分比；startangle：旋转起始角度
    ax.pie(
        share.values,
        labels=share.index.astype(str),
        autopct="%1.1f%%",
        startangle=90,
        counterclock=False,
    )
    ax.set_title("饼图：城市销量占比")
    save(fig, "05_pie.png")


def demo_subplots_mix(df: pd.DataFrame) -> None:
    """多子图混排：一张画布上放多种图。"""
    daily = df.groupby("date", as_index=False).agg(sales=("sales", "sum"), price=("price", "mean"))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    # 左上：折线
    axes[0, 0].plot(daily["date"], daily["sales"], color="#1f77b4")
    axes[0, 0].set_title("日销量")
    axes[0, 0].tick_params(axis="x", labelrotation=30)

    # 右上：面积图（fill_between）
    axes[0, 1].fill_between(daily["date"], daily["price"], color="#17becf", alpha=0.5)
    axes[0, 1].plot(daily["date"], daily["price"], color="#117a8b", linewidth=1)
    axes[0, 1].set_title("日均价（面积图）")
    axes[0, 1].tick_params(axis="x", labelrotation=30)

    # 左下：水平条形图 barh
    city = df.groupby("city")["sales"].mean().sort_values()
    axes[1, 0].barh(city.index.astype(str), city.values, color="#9467bd")
    axes[1, 0].set_title("城市日均销量")

    # 右下：堆叠柱（Pandas pivot 后 plot）
    top = (
        df.assign(month=df["date"].dt.to_period("M").astype(str))
        .groupby(["month", "city"])["sales"]
        .sum()
        .unstack(fill_value=0)
        .iloc[:6]  # 前 6 个月，避免太挤
    )
    top.plot(kind="bar", stacked=True, ax=axes[1, 1], rot=30)
    axes[1, 1].set_title("月销量堆叠柱")
    axes[1, 1].set_xlabel("月份")

    fig.suptitle("subplots：多图组合", fontsize=14)
    fig.tight_layout()
    save(fig, "06_subplots.png")


def demo_twin_axis(df: pd.DataFrame) -> None:
    """双 y 轴：两个量纲不同的指标画在同一张图。"""
    daily = df.groupby("date", as_index=False).agg(sales=("sales", "sum"), price=("price", "mean")).iloc[:90]

    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(daily["date"], daily["sales"], color="#1f77b4", label="销量")
    ax1.set_ylabel("销量", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    # twinx：共享 x 轴，右侧再建一个 y 轴
    ax2 = ax1.twinx()
    ax2.plot(daily["date"], daily["price"], color="#d62728", linestyle="--", label="均价")
    ax2.set_ylabel("均价", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")

    ax1.set_title("双轴图：销量 + 均价")
    fig.autofmt_xdate()
    # 合并两个轴的图例
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper left")
    save(fig, "07_twinx.png")


def demo_heatmap_imshow() -> None:
    """热力图（用 imshow）：矩阵值用颜色深浅表示。"""
    # 用 Pandas 相关矩阵当数据
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("ABCD"))
    corr = frame.corr()  # 相关系数矩阵 -1~1

    fig, ax = plt.subplots(figsize=(5, 4))
    # imshow：把二维数组画成像素图；vmin/vmax 固定色标范围
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns)
    ax.set_yticklabels(corr.columns)
    ax.set_title("热力图：相关系数矩阵")

    # 在格子上写数值
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, "08_heatmap.png")


def demo_annotation_style(df: pd.DataFrame) -> None:
    """样式、标注 annotate、参考线。"""
    # 使用内置样式（可选：ggplot / seaborn-v0_8 / fivethirtyeight 等）
    with plt.style.context("ggplot"):
        daily = df.groupby("date")["sales"].sum().iloc[:60]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(daily.index, daily.values, marker="o", markersize=3)

        # 找到最大值点并标注
        imax = int(daily.values.argmax())
        xmax, ymax = daily.index[imax], float(daily.values[imax])
        ax.annotate(
            f"峰值 {ymax:.0f}",
            xy=(xmax, ymax),
            xytext=(10, 15),
            textcoords="offset points",
            arrowprops={"arrowstyle": "->", "color": "black"},
        )

        # axhline：水平参考线（例如均值）
        ax.axhline(daily.mean(), color="gray", linestyle=":", label=f"均值 {daily.mean():.1f}")
        ax.set_title("样式 + 标注 + 参考线")
        ax.legend()
        fig.autofmt_xdate()
        save(fig, "09_annotate_style.png")


def demo_numpy_curve() -> None:
    """纯 NumPy 数据画数学曲线（不经过 Pandas 也可以）。"""
    x = np.linspace(0, 2 * np.pi, 400)
    y1 = np.sin(x)
    y2 = np.cos(x)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, y1, label="sin")
    ax.plot(x, y2, label="cos")
    ax.set_title("NumPy + Matplotlib：三角函数")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "10_numpy_sin_cos.png")


def main() -> None:
    print(f"Matplotlib version: {matplotlib.__version__}")
    print(f"输出目录: {OUT_DIR}")

    df = make_sample_df(500)

    demo_line_with_pandas(df)
    demo_pandas_plot_api(df)
    demo_scatter(df)
    demo_hist_box(df)
    demo_pie(df)
    demo_subplots_mix(df)
    demo_twin_axis(df)
    demo_heatmap_imshow()
    demo_annotation_style(df)
    demo_numpy_curve()

    print("\n全部完成。用图片查看器打开 output/matplotlib_demo/ 下的 PNG 即可。")


if __name__ == "__main__":
    main()
