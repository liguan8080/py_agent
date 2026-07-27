"""机器学习 KNN 算法 Demo：鸢尾花（Iris）分类 + 特征相关性散点图。

数据集说明
----------
经典 Fisher Iris 数据集，共 150 条样本、3 类花：
  - setosa（山鸢尾）
  - versicolor（变色鸢尾）
  - virginica（维吉尼亚鸢尾）

每条样本 4 个特征（单位 cm）：
  1. sepal length  花萼长
  2. sepal width   花萼宽
  3. petal length  花瓣长
  4. petal width   花瓣宽

公开来源（同一套数据）：
  - UCI Machine Learning Repository（加州大学欧文分校 UC Irvine，常被误记成加拿大某校）
    https://archive.ics.uci.edu/dataset/53/iris
  - scikit-learn 内置：sklearn.datasets.load_iris（本 demo 使用，免下载）

KNN 直觉
--------
K-Nearest Neighbors：看未知点周围最近的 K 个训练样本，多数表决决定类别。
距离常用欧氏距离；特征量纲接近时效果较好（Iris 单位都是 cm，可直接用）。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parents[2] / "output" / "knn_iris"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_iris_dataframe() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """加载 Iris，整理成带中英文列名的 DataFrame。"""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    # sklearn 默认列名偏英文；增加中文别名方便阅读
    rename = {
        "sepal length (cm)": "花萼长",
        "sepal width (cm)": "花萼宽",
        "petal length (cm)": "花瓣长",
        "petal width (cm)": "花瓣宽",
        "target": "label",
    }
    df = df.rename(columns=rename)
    df["品种"] = df["label"].map(dict(enumerate(iris.target_names)))

    feature_cols = ["花萼长", "花萼宽", "花瓣长", "花瓣宽"]
    print("=== Iris 特征预览 ===")
    print(df[feature_cols + ["品种"]].head())
    print("\n样本量:", len(df), "  类别:", list(iris.target_names))
    print("\n特征描述统计:")
    print(df[feature_cols].describe().round(3))
    return df, iris.target_names, feature_cols


def plot_feature_scatter(df: pd.DataFrame) -> None:
    """输出两张相关性散点图（按品种着色）。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # ----- 图1：花瓣长 vs 花萼宽 -----
    for name, group in df.groupby("品种"):
        axes[0].scatter(
            group["花瓣长"],
            group["花萼宽"],
            label=name,
            alpha=0.8,
            s=36,
        )
    axes[0].set_xlabel("花瓣长 petal length (cm)")
    axes[0].set_ylabel("花萼宽 sepal width (cm)")
    axes[0].set_title("相关性散点图：花瓣长 vs 花萼宽")
    # 皮尔逊相关系数（整体，不区分类别）
    corr1 = df["花瓣长"].corr(df["花萼宽"])
    axes[0].text(
        0.05,
        0.95,
        f"Pearson r = {corr1:.3f}",
        transform=axes[0].transAxes,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )
    axes[0].legend(title="品种")
    axes[0].grid(True, alpha=0.3)

    # ----- 图2：花瓣长 vs 花瓣宽 -----
    for name, group in df.groupby("品种"):
        axes[1].scatter(
            group["花瓣长"],
            group["花瓣宽"],
            label=name,
            alpha=0.8,
            s=36,
        )
    axes[1].set_xlabel("花瓣长 petal length (cm)")
    axes[1].set_ylabel("花瓣宽 petal width (cm)")
    axes[1].set_title("相关性散点图：花瓣长 vs 花瓣宽")
    corr2 = df["花瓣长"].corr(df["花瓣宽"])
    axes[1].text(
        0.05,
        0.95,
        f"Pearson r = {corr2:.3f}",
        transform=axes[1].transAxes,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )
    axes[1].legend(title="品种")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    path = OUT_DIR / "iris_feature_scatter.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n散点图已保存: {path}")
    print(f"花瓣长 vs 花萼宽 相关系数 r = {corr1:.3f}")
    print(f"花瓣长 vs 花瓣宽 相关系数 r = {corr2:.3f}")


def train_knn(df: pd.DataFrame, feature_cols: list[str], target_names: np.ndarray) -> None:
    """用全部 4 个特征训练 KNN，并打印评估结果。"""
    x = df[feature_cols].to_numpy()
    y = df["label"].to_numpy()

    # 划分训练集 / 测试集：70% 训练，30% 测试；stratify 保持类别比例
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y,
    )

    # 标准化：让各特征均值约 0、方差约 1，避免某维数值大就主导距离
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_test_s = scaler.transform(x_test)

    # n_neighbors=K：看最近的 K 个邻居；weights='distance' 时近的权重大
    knn = KNeighborsClassifier(n_neighbors=5, weights="distance", metric="euclidean")
    knn.fit(x_train_s, y_train)

    y_pred = knn.predict(x_test_s)
    acc = accuracy_score(y_test, y_pred)

    print("\n=== KNN 分类结果 ===")
    print(f"K = 5, 距离 = 欧氏距离, 测试集准确率 = {acc:.3f}")
    print("\n混淆矩阵 (行=真实, 列=预测):")
    print(confusion_matrix(y_test, y_pred))
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # 随便取测试集第一条，展示「预测过程」输出
    sample = x_test_s[0:1]
    pred = knn.predict(sample)[0]
    proba = knn.predict_proba(sample)[0]
    print("示例预测（测试集第 1 条）:")
    print("  真实类别:", target_names[y_test[0]])
    print("  预测类别:", target_names[pred])
    print("  各类概率:", dict(zip(target_names, proba.round(3), strict=True)))


def main() -> None:
    df, target_names, feature_cols = load_iris_dataframe()
    plot_feature_scatter(df)
    train_knn(df, feature_cols, target_names)


if __name__ == "__main__":
    main()
