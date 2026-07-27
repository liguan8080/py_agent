"""K-Means 聚类算法 Demo。

直觉
----
K-Means 把样本分成 K 个簇：
1. 随机（或改进策略）选 K 个中心
2. 每个点归到最近的中心
3. 用簇内点的均值更新中心
4. 重复 2~3，直到中心几乎不动

特点：无监督（不用标签）；要事先指定 K；对尺度敏感，通常先标准化。

本 demo：
- 用 sklearn 生成团状数据 make_blobs（聚类边界清晰，适合入门）
- 训练 KMeans，看簇划分与中心
- 用「肘部法则 Elbow」辅助选 K
- 输出散点图到 output/kmeans_demo/
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parents[2] / "output" / "kmeans_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_data(n_samples: int = 500, true_k: int = 4, seed: int = 42):
    """生成二维团状数据，真实簇数 true_k（仅用于对照，训练时假装不知道）。"""
    x, y_true = make_blobs(
        n_samples=n_samples,
        centers=true_k,
        cluster_std=1.1,
        random_state=seed,
    )
    # 两列起个名字，方便当「特征」理解
    df = pd.DataFrame(x, columns=["特征x", "特征y"])
    df["真实簇"] = y_true
    return df, x


def elbow_and_silhouette(x_scaled: np.ndarray, k_min: int = 2, k_max: int = 8) -> pd.DataFrame:
    """尝试多个 K：记录惯性 inertia（簇内平方和）和轮廓系数。"""
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(x_scaled)
        rows.append(
            {
                "K": k,
                "inertia": model.inertia_,  # 越小簇越紧；下降变缓处常是「肘点」
                "silhouette": silhouette_score(x_scaled, labels),  # 越接近 1 越好
            }
        )
    return pd.DataFrame(rows)


def train_kmeans(x_scaled: np.ndarray, k: int = 4) -> KMeans:
    """训练最终 KMeans。"""
    # n_init：用不同初始中心多跑几次，取最好结果，减少「坏初始化」
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    model.fit(x_scaled)
    return model


def plot_all(
    x: np.ndarray,
    y_true: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    elbow_df: pd.DataFrame,
    k: int,
) -> None:
    """画：真实簇 / KMeans 结果 / 肘部曲线 / 轮廓系数。"""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # 1) 真实标签（仅演示对照；真实业务聚类时通常没有）
    axes[0, 0].scatter(x[:, 0], x[:, 1], c=y_true, cmap="tab10", s=18, alpha=0.85)
    axes[0, 0].set_title("参考：真实簇（make_blobs 生成）")
    axes[0, 0].set_xlabel("特征x")
    axes[0, 0].set_ylabel("特征y")

    # 2) KMeans 预测簇 + 中心
    axes[0, 1].scatter(x[:, 0], x[:, 1], c=labels, cmap="tab10", s=18, alpha=0.85)
    axes[0, 1].scatter(
        centers[:, 0],
        centers[:, 1],
        c="red",
        marker="X",
        s=160,
        edgecolors="black",
        label="簇中心",
    )
    axes[0, 1].set_title(f"K-Means 结果 (K={k})")
    axes[0, 1].set_xlabel("特征x")
    axes[0, 1].set_ylabel("特征y")
    axes[0, 1].legend(loc="best")

    # 3) 肘部法则：inertia 随 K 变化
    axes[1, 0].plot(elbow_df["K"], elbow_df["inertia"], "o-", color="#1f77b4")
    axes[1, 0].axvline(k, color="red", linestyle="--", label=f"选用 K={k}")
    axes[1, 0].set_title("肘部法则：inertia (越小越好，找拐点)")
    axes[1, 0].set_xlabel("K")
    axes[1, 0].set_ylabel("inertia 簇内平方和")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 4) 轮廓系数：越大越好
    axes[1, 1].plot(elbow_df["K"], elbow_df["silhouette"], "o-", color="#ff7f0e")
    axes[1, 1].axvline(k, color="red", linestyle="--", label=f"选用 K={k}")
    axes[1, 1].set_title("轮廓系数 silhouette (越接近1越好)")
    axes[1, 1].set_xlabel("K")
    axes[1, 1].set_ylabel("silhouette")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle("K-Means 聚类 Demo", fontsize=14)
    fig.tight_layout()
    path = OUT_DIR / "kmeans_clusters.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"图已保存: {path}")


def main() -> None:
    true_k = 4
    df, x = make_data(n_samples=500, true_k=true_k)

    print("=== 数据预览 ===")
    print(df.head())
    print(f"样本数: {len(df)}, 真实簇数(仅参考): {true_k}")

    # 标准化：让两个特征尺度一致，距离更公平
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    elbow_df = elbow_and_silhouette(x_scaled, k_min=2, k_max=8)
    print("\n=== 不同 K 的评估 ===")
    print(elbow_df.round(3).to_string(index=False))

    # 本例已知团状约 4 簇；实战里结合肘部拐点 + 轮廓系数最大来选
    k = 4
    model = train_kmeans(x_scaled, k=k)
    labels = model.labels_

    # 中心要变回原始尺度，才能画在原始散点图上
    centers = scaler.inverse_transform(model.cluster_centers_)

    print(f"\n=== 最终模型 K={k} ===")
    print(f"inertia = {model.inertia_:.2f}")
    print(f"silhouette = {silhouette_score(x_scaled, labels):.3f}")
    print("各簇样本量:")
    print(pd.Series(labels).value_counts().sort_index().rename_axis("簇").reset_index(name="数量"))

    # 看每个簇在原始特征上的均值
    summary = df.copy()
    summary["预测簇"] = labels
    print("\n各预测簇的特征均值:")
    print(summary.groupby("预测簇")[["特征x", "特征y"]].mean().round(2))

    plot_all(x, df["真实簇"].to_numpy(), labels, centers, elbow_df, k=k)

    # 预测一个新点属于哪一簇
    new_point = np.array([[0.0, 2.0]])
    new_scaled = scaler.transform(new_point)
    pred = model.predict(new_scaled)[0]
    print(f"\n新样本 {new_point.tolist()} -> 预测簇 {pred}")


if __name__ == "__main__":
    main()
