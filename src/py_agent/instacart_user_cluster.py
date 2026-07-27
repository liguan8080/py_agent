"""完整实战：超市用户品类偏好聚类分析（K-Means）

场景
----
根据用户购买商品品类，对用户分群，识别不同消费偏好。

数据集
----
原题推荐：Kaggle Instacart Market Basket Analysis
  https://www.kaggle.com/c/instacart-market-basket-analysis/data

本机若未配置 Kaggle，将自动生成「同结构」的模拟订单数据，保证流程可跑通。
若你已下载真实数据，把下列文件放到项目 data/instacart/ 即可自动切换真实数据：
  - orders.csv
  - order_products__prior.csv
  - products.csv
  - aisles.csv
  - departments.csv

流程
----
1. 读取订单与商品品类
2. 统计「用户 × 部门(department)」购买次数，转成偏好占比特征
3. 标准化 + K-Means 分群
4. 输出各群画像与可视化
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "instacart"
OUT_DIR = ROOT / "output" / "instacart_user_cluster"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Instacart 常见部门（真实数据里也有类似 department）
DEPARTMENTS = [
    "produce",  # 生鲜果蔬
    "dairy eggs",  # 乳品蛋类
    "snacks",  # 零食
    "beverages",  # 饮料
    "frozen",  # 冷冻
    "pantry",  # 粮油调味
    "bakery",  # 烘焙
    "canned goods",  # 罐头
    "deli",  # 熟食
    "meat seafood",  # 肉禽海鲜
]


def has_real_instacart() -> bool:
    needed = [
        "orders.csv",
        "order_products__prior.csv",
        "products.csv",
        "departments.csv",
    ]
    return all((DATA_DIR / name).exists() for name in needed)


def generate_synthetic_instacart(seed: int = 42) -> dict[str, pd.DataFrame]:
    """生成贴近 Instacart 结构的模拟数据（用户有不同品类偏好原型）。"""
    rng = np.random.default_rng(seed)

    departments = pd.DataFrame(
        {"department_id": np.arange(1, len(DEPARTMENTS) + 1), "department": DEPARTMENTS}
    )

    # 每部门若干商品
    products = []
    pid = 1
    for _, row in departments.iterrows():
        for i in range(20):
            products.append(
                {
                    "product_id": pid,
                    "product_name": f"{row['department']}_item_{i}",
                    "department_id": int(row["department_id"]),
                }
            )
            pid += 1
    products = pd.DataFrame(products)

    # 定义 4 类用户原型的品类偏好权重
    profiles = {
        "生鲜健康型": {"produce": 0.40, "dairy eggs": 0.20, "meat seafood": 0.15, "beverages": 0.10},
        "零食饮料型": {"snacks": 0.35, "beverages": 0.30, "frozen": 0.15, "bakery": 0.10},
        "家庭囤货型": {"pantry": 0.30, "canned goods": 0.25, "frozen": 0.20, "dairy eggs": 0.10},
        "均衡消费型": {d: 1 / len(DEPARTMENTS) for d in DEPARTMENTS},
    }

    n_users = 800
    user_ids = np.arange(1, n_users + 1)
    user_profile = rng.choice(list(profiles.keys()), size=n_users, p=[0.25, 0.25, 0.25, 0.25])

    orders = []
    order_products = []
    order_id = 1
    for uid, pname in zip(user_ids, user_profile, strict=True):
        weights = np.array([profiles[pname].get(d, 0.02) for d in DEPARTMENTS], dtype=float)
        weights = weights / weights.sum()

        n_orders = int(rng.integers(5, 16))
        for _ in range(n_orders):
            orders.append({"order_id": order_id, "user_id": int(uid)})
            n_items = int(rng.integers(3, 12))
            # 先按偏好抽部门，再在该部门商品中抽具体商品
            chosen_deps = rng.choice(DEPARTMENTS, size=n_items, p=weights)
            for dep in chosen_deps:
                dep_id = int(departments.loc[departments["department"] == dep, "department_id"].iloc[0])
                cand = products.loc[products["department_id"] == dep_id, "product_id"].to_numpy()
                order_products.append(
                    {
                        "order_id": order_id,
                        "product_id": int(rng.choice(cand)),
                    }
                )
            order_id += 1

    return {
        "orders": pd.DataFrame(orders),
        "order_products": pd.DataFrame(order_products),
        "products": products,
        "departments": departments,
        "user_profile_true": pd.DataFrame({"user_id": user_ids, "真实偏好原型": user_profile}),
    }


def load_real_instacart() -> dict[str, pd.DataFrame]:
    """读取本地真实 Instacart CSV（若存在）。为加速只抽样部分用户。"""
    orders = pd.read_csv(DATA_DIR / "orders.csv", usecols=["order_id", "user_id", "eval_set"])
    # 优先用 prior
    orders = orders[orders["eval_set"] == "prior"][["order_id", "user_id"]]

    # 抽样用户，避免整表过大
    sample_users = orders["user_id"].drop_duplicates().sample(n=min(2000, orders["user_id"].nunique()), random_state=42)
    orders = orders[orders["user_id"].isin(sample_users)]

    order_products = pd.read_csv(
        DATA_DIR / "order_products__prior.csv",
        usecols=["order_id", "product_id"],
    )
    order_products = order_products[order_products["order_id"].isin(orders["order_id"])]

    products = pd.read_csv(DATA_DIR / "products.csv", usecols=["product_id", "product_name", "department_id"])
    departments = pd.read_csv(DATA_DIR / "departments.csv")

    return {
        "orders": orders,
        "order_products": order_products,
        "products": products,
        "departments": departments,
        "user_profile_true": None,
    }


def build_user_department_features(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """构建用户-部门购买偏好矩阵（行=用户，列=各部门占比）。"""
    orders = data["orders"]
    order_products = data["order_products"]
    products = data["products"]
    departments = data["departments"]

    # 订单明细 -> 用户 + 部门
    detail = (
        order_products.merge(orders, on="order_id", how="inner")
        .merge(products[["product_id", "department_id"]], on="product_id", how="left")
        .merge(departments, on="department_id", how="left")
    )

    # 用户在各部门的购买次数
    counts = detail.groupby(["user_id", "department"]).size().rename("cnt").reset_index()
    pivot = counts.pivot_table(index="user_id", columns="department", values="cnt", fill_value=0)

    # 转成偏好占比（每行和为 1），比绝对次数更适合比「偏好结构」
    pref = pivot.div(pivot.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    pref.columns = [f"偏好_{c}" for c in pref.columns]
    return pref.reset_index()


def choose_k_and_cluster(
    feat: pd.DataFrame, k: int | None = None
) -> tuple[KMeans, pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """标准化后做肘部评估，并训练 KMeans。"""
    user_ids = feat["user_id"]
    x = feat.drop(columns=["user_id"]).to_numpy()
    feature_names = feat.drop(columns=["user_id"]).columns.tolist()

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    rows = []
    for kk in range(2, 9):
        km = KMeans(n_clusters=kk, n_init=10, random_state=42)
        labels = km.fit_predict(x_scaled)
        rows.append(
            {
                "K": kk,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(x_scaled, labels),
            }
        )
    elbow = pd.DataFrame(rows)
    print("\n=== 不同 K 评估 ===")
    print(elbow.round(3).to_string(index=False))

    if k is None:
        # 自动选轮廓系数最高的 K（实战也可结合业务解释选）
        k = int(elbow.loc[elbow["silhouette"].idxmax(), "K"])
    print(f"\n选用 K = {k}")

    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(x_scaled)

    labeled = feat.copy()
    labeled["簇"] = labels

    # 簇中心还原到「标准化前」的偏好均值，便于解释
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=feature_names)
    centers.insert(0, "簇", np.arange(k))

    print(f"silhouette = {silhouette_score(x_scaled, labels):.3f}")
    print("\n各簇人数:")
    print(labeled["簇"].value_counts().sort_index())

    return model, labeled, centers, elbow, x_scaled, labels


def interpret_clusters(centers: pd.DataFrame) -> None:
    """打印每簇 Top 品类偏好，并给一个可读标签建议。"""
    print("\n=== 各簇品类偏好画像 (Top3) ===")
    pref_cols = [c for c in centers.columns if c.startswith("偏好_")]
    for _, row in centers.iterrows():
        cid = int(row["簇"])
        top = row[pref_cols].sort_values(ascending=False).head(3)
        top_str = ", ".join(f"{idx.replace('偏好_', '')}={val:.2%}" for idx, val in top.items())
        print(f"簇 {cid}: {top_str}")


def plot_results(
    labeled: pd.DataFrame,
    centers: pd.DataFrame,
    elbow: pd.DataFrame,
    x_scaled: np.ndarray,
    labels: np.ndarray,
) -> None:
    """肘部曲线 + PCA 二维投影 + 各簇 Top 品类条形图。"""
    fig = plt.figure(figsize=(14, 8))

    # 1) 肘部
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(elbow["K"], elbow["inertia"], "o-", color="#1f77b4")
    ax1.set_title("肘部法则 inertia")
    ax1.set_xlabel("K")
    ax1.set_ylabel("inertia")
    ax1.grid(True, alpha=0.3)

    # 2) 轮廓系数
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(elbow["K"], elbow["silhouette"], "o-", color="#ff7f0e")
    ax2.set_title("轮廓系数 silhouette")
    ax2.set_xlabel("K")
    ax2.set_ylabel("silhouette")
    ax2.grid(True, alpha=0.3)

    # 3) PCA 把高维偏好压到 2D 看分群
    ax3 = fig.add_subplot(2, 2, 3)
    pca = PCA(n_components=2, random_state=42)
    xy = pca.fit_transform(x_scaled)
    sc = ax3.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab10", s=12, alpha=0.75)
    ax3.set_title(f"PCA 投影看分群 (解释方差={pca.explained_variance_ratio_.sum():.2%})")
    ax3.set_xlabel("PC1")
    ax3.set_ylabel("PC2")
    fig.colorbar(sc, ax=ax3, fraction=0.046, pad=0.04, label="簇")

    # 4) 每簇最强偏好品类
    ax4 = fig.add_subplot(2, 2, 4)
    pref_cols = [c for c in centers.columns if c.startswith("偏好_")]
    top_labels = []
    top_vals = []
    for _, row in centers.iterrows():
        top = row[pref_cols].sort_values(ascending=False).head(1)
        top_labels.append(f"簇{int(row['簇'])}:{top.index[0].replace('偏好_', '')}")
        top_vals.append(float(top.iloc[0]))
    ax4.barh(top_labels[::-1], top_vals[::-1], color="#2ca02c")
    ax4.set_title("各簇第一偏好品类占比")
    ax4.set_xlabel("偏好占比")

    fig.suptitle("超市用户品类偏好聚类分析", fontsize=14)
    fig.tight_layout()
    path = OUT_DIR / "user_category_clusters.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图已保存: {path}")

    # 额外：簇中心热力图
    heat = centers.set_index("簇")[pref_cols]
    heat.columns = [c.replace("偏好_", "") for c in heat.columns]
    fig2, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(heat.to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(heat.columns)))
    ax.set_xticklabels(heat.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels([f"簇{i}" for i in heat.index])
    ax.set_title("簇中心品类偏好热力图")
    fig2.colorbar(im, ax=ax, fraction=0.025, pad=0.04)
    fig2.tight_layout()
    path2 = OUT_DIR / "cluster_preference_heatmap.png"
    fig2.savefig(path2, dpi=130, bbox_inches="tight")
    plt.close(fig2)
    print(f"热力图已保存: {path2}")


def main() -> None:
    if has_real_instacart():
        print(f"检测到真实 Instacart 数据: {DATA_DIR}")
        data = load_real_instacart()
        source = "Kaggle Instacart (local)"
    else:
        print("未找到 data/instacart/*.csv，使用模拟 Instacart 结构数据。")
        print("下载真实数据后放到该目录可自动切换。")
        data = generate_synthetic_instacart()
        source = "synthetic Instacart-like"

    print(f"数据来源: {source}")
    print(f"订单数: {len(data['orders'])}, 明细行: {len(data['order_products'])}, 用户数: {data['orders']['user_id'].nunique()}")

    feat = build_user_department_features(data)
    print("\n=== 用户品类偏好特征 (前5行) ===")
    print(feat.head().round(3))

    model, labeled, centers, elbow, x_scaled, labels = choose_k_and_cluster(feat)
    interpret_clusters(centers)

    # 若是模拟数据，可对照「真实偏好原型」看聚类是否大致可分
    if data.get("user_profile_true") is not None:
        check = labeled.merge(data["user_profile_true"], on="user_id", how="left")
        print("\n=== 簇 vs 真实偏好原型 (交叉表) ===")
        print(pd.crosstab(check["簇"], check["真实偏好原型"]))

    plot_results(labeled, centers, elbow, x_scaled, labels)

    # 导出分群结果，方便后续运营使用
    out_csv = OUT_DIR / "user_clusters.csv"
    labeled[["user_id", "簇"]].to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"用户分群结果已导出: {out_csv}")


if __name__ == "__main__":
    main()
