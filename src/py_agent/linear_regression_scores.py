"""线性回归 Demo：用「平时成绩 + 学期成绩」预测「最终成绩」。

模型形式（多元线性回归）：
    最终成绩 ≈ w1 * 平时成绩 + w2 * 学期成绩 + b

直觉：
- 平时、学期考越高，最终成绩通常也越高
- 线性回归学习每个特征的权重 w，以及截距 b
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parents[2] / "output" / "linear_regression_scores"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_score_dataset(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """构造一份「学生学习成绩」模拟数据。

    假设真实关系大致为：
        最终成绩 = 0.3 * 平时 + 0.7 * 学期 + 噪声
    并裁剪到 [0, 100]，更像百分制分数。
    """
    rng = np.random.default_rng(seed)

    # 平时成绩、学期成绩：大致在 40~100
    usual = rng.uniform(40, 100, size=n)  # 平时成绩
    semester = rng.uniform(40, 100, size=n)  # 学期成绩

    noise = rng.normal(0, 4, size=n)  # 考试发挥等随机因素
    final = 0.3 * usual + 0.7 * semester + noise
    final = np.clip(final, 0, 100)

    df = pd.DataFrame(
        {
            "平时成绩": usual.round(1),
            "学期成绩": semester.round(1),
            "最终成绩": final.round(1),
        }
    )
    return df


def train_and_evaluate(df: pd.DataFrame) -> tuple[LinearRegression, pd.DataFrame]:
    """训练线性回归并打印指标、权重。"""
    feature_cols = ["平时成绩", "学期成绩"]
    x = df[feature_cols]
    y = df["最终成绩"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42
    )

    # fit_intercept=True：自动学习截距 b
    model = LinearRegression(fit_intercept=True)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("=== 数据预览 ===")
    print(df.head())
    print("\n=== 描述统计 ===")
    print(df.describe().round(2))

    print("\n=== 线性回归结果 ===")
    print("模型：最终成绩 = w1*平时成绩 + w2*学期成绩 + b")
    print(f"  w1(平时成绩) = {model.coef_[0]:.4f}")
    print(f"  w2(学期成绩) = {model.coef_[1]:.4f}")
    print(f"  b (截距)     = {model.intercept_:.4f}")
    print(
        f"\n公式 ≈ 最终成绩 = {model.coef_[0]:.3f}*平时成绩 "
        f"+ {model.coef_[1]:.3f}*学期成绩 + {model.intercept_:.3f}"
    )

    print("\n=== 测试集评估 ===")
    print(f"MAE  (平均绝对误差) = {mae:.3f} 分")
    print(f"RMSE (均方根误差)   = {rmse:.3f} 分")
    print(f"R2   (拟合优度)     = {r2:.3f}  (越接近 1 越好)")

    # 几个手工预测例子
    examples = pd.DataFrame(
        {
            "平时成绩": [60, 80, 95],
            "学期成绩": [70, 85, 90],
        }
    )
    examples["预测最终成绩"] = model.predict(examples).round(1)
    print("\n=== 示例预测 ===")
    print(examples.to_string(index=False))

    result = x_test.copy()
    result["真实最终成绩"] = y_test.to_numpy()
    result["预测最终成绩"] = y_pred
    result["误差"] = result["预测最终成绩"] - result["真实最终成绩"]
    return model, result


def plot_results(df: pd.DataFrame, result: pd.DataFrame) -> None:
    """画：特征关系散点 + 真实值 vs 预测值。"""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # 1) 平时成绩 vs 最终成绩
    axes[0].scatter(df["平时成绩"], df["最终成绩"], alpha=0.65, s=28, c="#1f77b4")
    axes[0].set_xlabel("平时成绩")
    axes[0].set_ylabel("最终成绩")
    axes[0].set_title("平时成绩 vs 最终成绩")
    axes[0].grid(True, alpha=0.3)

    # 2) 学期成绩 vs 最终成绩
    axes[1].scatter(df["学期成绩"], df["最终成绩"], alpha=0.65, s=28, c="#ff7f0e")
    axes[1].set_xlabel("学期成绩")
    axes[1].set_ylabel("最终成绩")
    axes[1].set_title("学期成绩 vs 最终成绩")
    axes[1].grid(True, alpha=0.3)

    # 3) 真实 vs 预测（越靠近对角线越好）
    axes[2].scatter(
        result["真实最终成绩"],
        result["预测最终成绩"],
        alpha=0.75,
        s=32,
        c="#2ca02c",
        label="测试样本",
    )
    lo = min(result["真实最终成绩"].min(), result["预测最终成绩"].min())
    hi = max(result["真实最终成绩"].max(), result["预测最终成绩"].max())
    axes[2].plot([lo, hi], [lo, hi], "r--", linewidth=1.2, label="理想线 y=x")
    axes[2].set_xlabel("真实最终成绩")
    axes[2].set_ylabel("预测最终成绩")
    axes[2].set_title("真实值 vs 预测值")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("线性回归：学习成绩预测", fontsize=13)
    fig.tight_layout()
    path = OUT_DIR / "score_regression.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图已保存: {path}")


def main() -> None:
    df = make_score_dataset(n=200)
    model, result = train_and_evaluate(df)
    plot_results(df, result)

    # 也可自己改这两个数试预测
    demo = pd.DataFrame({"平时成绩": [88.0], "学期成绩": [92.0]})
    pred = model.predict(demo)[0]
    print(f"\n自定义输入 平时=88, 学期=92 -> 预测最终成绩 {pred:.1f}")


if __name__ == "__main__":
    main()
