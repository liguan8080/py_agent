"""DBSCAN 密度聚类 Demo。

直觉
----
DBSCAN (Density-Based Spatial Clustering of Applications with Noise)：
- 不需要事先指定簇个数 K
- 按「密度」连成簇：邻域半径 eps 内至少有 min_samples 个点，就形成核心点
- 核心点互相密度可达则并入同一簇
- 不够密的点标为噪声（label = -1）

超参数：
- eps：邻域半径（太大→簇糊成一团；太小→大量噪声）
- min_samples：成为核心点的最少邻居数（含自身）

对比 K-Means：
- K-Means：球状簇、要指定 K、无噪声概念
- DBSCAN：任意形状、自动发现簇数、能标噪声；对 eps 敏感，通常要标准化

本 demo：
1) 月牙形 make_moons（K-Means 不好分，DBSCAN 擅长）
2) 调不同 eps，看簇数与噪声变化
3) 输出对比图到 output/dbscan_demo/
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parents[2] / "output" / "dbscan_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_data(n_samples: int = 600, seed: int = 42):
    """生成月牙形两类数据，并加一点噪声点。"""
    x, y_true = make_moons(n_samples=n_samples, noise=0.08, random_state=seed)

    # 额外撒一些离群点，方便观察 DBSCAN 的噪声标记
    rng = np.random.default_rng(seed)
    outliers = rng.uniform(low=-1.5, high=2.5, size=(40, 2))
    x = np.vstack([x, outliers])
    y_true = np.concatenate([y_true, np.full(len(outliers), -1)])  # -1 表示人造离群

    df = pd.DataFrame(x, columns=["特征x", "特征y"])
    df["参考标签"] = y_true
    return df, x


def k_distance_hint(x_scaled: np.ndarray, k: int = 5) -> np.ndarray:
    """计算每个点到第 k 个近邻的距离，用于辅助选 eps。

    把距离从小到大排序画图，曲线「肘部」附近常可作为 eps 候选。
    """
    nn = NearestNeighbors(n_neighbors=k)
    nn.fit(x_scaled)
    distances, _ = nn.kneighbors(x_scaled)
    # distances[:, -1]：到第 k 个邻居的距离
    k_dist = np.sort(distances[:, -1])
    return k_dist


def run_dbscan(x_scaled: np.ndarray, eps: float, min_samples: int = 5) -> DBSCAN:
    """训练 DBSCAN。"""
    model = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean")
    model.fit(x_scaled)
    return model


def summarize_labels(labels: np.ndarray, name: str) -> None:
    """打印簇分布（-1 为噪声）。"""
    series = pd.Series(labels)
    n_clusters = len(set(labels) - {-1})
    n_noise = int((labels == -1).sum())
    print(f"\n=== {name} ===")
    print(f"发现簇数: {n_clusters}, 噪声点数: {n_noise}")
    print(series.value_counts().sort_index().rename_axis("簇").reset_index(name="数量"))


def plot_all(
    x: np.ndarray,
    y_ref: np.ndarray,
    labels_db: np.ndarray,
    labels_km: np.ndarray,
    k_dist: np.ndarray,
    eps: float,
    min_samples: int,
    eps_grid: list[float],
    noise_counts: list[int],
    cluster_counts: list[int],
) -> None:
    """画：参考 / DBSCAN / KMeans 对比 / k-distance 与 eps 扫描。"""
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    # 1) 参考（月牙 + 离群）
    axes[0, 0].scatter(x[:, 0], x[:, 1], c=y_ref, cmap="tab10", s=12, alpha=0.85)
    axes[0, 0].set_title("参考：月牙结构 + 离群点")
    axes[0, 0].set_xlabel("特征x")
    axes[0, 0].set_ylabel("特征y")

    # 2) DBSCAN（噪声用灰色叉）
    mask_noise = labels_db == -1
    axes[0, 1].scatter(
        x[~mask_noise, 0],
        x[~mask_noise, 1],
        c=labels_db[~mask_noise],
        cmap="tab10",
        s=12,
        alpha=0.85,
    )
    axes[0, 1].scatter(
        x[mask_noise, 0],
        x[mask_noise, 1],
        c="lightgray",
        marker="x",
        s=20,
        label="噪声(-1)",
    )
    axes[0, 1].set_title(f"DBSCAN (eps={eps}, min_samples={min_samples})")
    axes[0, 1].legend(loc="best", fontsize=8)

    # 3) KMeans(K=2) 对照：难分弯曲月牙，也无噪声概念
    axes[0, 2].scatter(x[:, 0], x[:, 1], c=labels_km, cmap="tab10", s=12, alpha=0.85)
    axes[0, 2].set_title("对照：K-Means (K=2)")

    # 4) k-distance 曲线，辅助选 eps
    axes[1, 0].plot(k_dist, color="#1f77b4")
    axes[1, 0].axhline(eps, color="red", linestyle="--", label=f"选用 eps={eps}")
    axes[1, 0].set_title(f"k-distance 曲线 (k={min_samples})")
    axes[1, 0].set_xlabel("样本（按第k近邻距离排序）")
    axes[1, 0].set_ylabel("到第k近邻的距离")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 5) 不同 eps -> 簇数
    axes[1, 1].plot(eps_grid, cluster_counts, "o-", color="#ff7f0e")
    axes[1, 1].axvline(eps, color="red", linestyle="--")
    axes[1, 1].set_title("扫描 eps：发现的簇数")
    axes[1, 1].set_xlabel("eps")
    axes[1, 1].set_ylabel("簇数")
    axes[1, 1].grid(True, alpha=0.3)

    # 6) 不同 eps -> 噪声点数
    axes[1, 2].plot(eps_grid, noise_counts, "o-", color="#2ca02c")
    axes[1, 2].axvline(eps, color="red", linestyle="--")
    axes[1, 2].set_title("扫描 eps：噪声点数")
    axes[1, 2].set_xlabel("eps")
    axes[1, 2].set_ylabel("噪声数")
    axes[1, 2].grid(True, alpha=0.3)

    fig.suptitle("DBSCAN 密度聚类 Demo", fontsize=14)
    fig.tight_layout()
    path = OUT_DIR / "dbscan_clusters.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图已保存: {path}")


def main() -> None:
    df, x = make_data()
    print("=== 数据预览 ===")
    print(df.head())
    print(f"样本数: {len(df)} (含额外离群点)")

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    min_samples = 5
    k_dist = k_distance_hint(x_scaled, k=min_samples)

    # 在标准化空间里，月牙数据常用 eps 大约在 0.15~0.3；这里取一个较稳的值
    eps = 0.2
    model = run_dbscan(x_scaled, eps=eps, min_samples=min_samples)
    labels = model.labels_
    summarize_labels(labels, f"DBSCAN eps={eps}, min_samples={min_samples}")

    # 轮廓系数：只在「非噪声点」上算（噪声点没有簇归属）
    mask = labels != -1
    if len(set(labels[mask])) >= 2:
        sil = silhouette_score(x_scaled[mask], labels[mask])
        print(f"非噪声点轮廓系数 silhouette = {sil:.3f}")
    else:
        print("簇数不足，跳过 silhouette")

    # 对照 KMeans
    km = KMeans(n_clusters=2, n_init=10, random_state=42)
    labels_km = km.fit_predict(x_scaled)

    # 扫描不同 eps，观察簇数/噪声变化
    eps_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
    cluster_counts = []
    noise_counts = []
    print("\n=== 扫描 eps ===")
    print(f"{'eps':>6}  {'簇数':>6}  {'噪声':>6}")
    for e in eps_grid:
        lab = run_dbscan(x_scaled, eps=e, min_samples=min_samples).labels_
        n_clusters = len(set(lab) - {-1})
        n_noise = int((lab == -1).sum())
        cluster_counts.append(n_clusters)
        noise_counts.append(n_noise)
        print(f"{e:6.2f}  {n_clusters:6d}  {n_noise:6d}")

    plot_all(
        x,
        df["参考标签"].to_numpy(),
        labels,
        labels_km,
        k_dist,
        eps,
        min_samples,
        eps_grid,
        noise_counts,
        cluster_counts,
    )

    # 预测新点：DBSCAN 的 sklearn 实现 fit 后可对训练点看 labels_
    # 对新点更常见做法是：看它落在哪个核心点的 eps 邻域（这里演示训练点归属统计）
    print("\n说明: sklearn.DBSCAN 主要产出训练样本的 labels_；")
    print("新样本归属可用 NearestNeighbors 判断是否落入某核心点的 eps 邻域。")


if __name__ == "__main__":
    main()
