"""糖尿病分类模型评估 Demo。

数据
----
Pima Indians Diabetes（OpenML / 源自 UCI）：
  - 768 条样本，二分类：是否患糖尿病
  - 特征：怀孕次数、血糖、血压、皮脂、胰岛素、BMI、家族遗传系数、年龄 等

本 demo 重点：分类算法的常用评估指标怎么看、怎么算。
模型仅作载体（逻辑回归），你可换成 KNN / 随机森林等，指标用法相同。

评估指标速查
------------
混淆矩阵 Confusion Matrix：
                预测负例(0)   预测正例(1)
  真实负例(0)      TN           FP
  真实正例(1)      FN           TP

- Accuracy  准确率 = (TP+TN) / 全部
  样本不均衡时可能虚高（本数据约 65% 阴性）。

- Precision 精确率 = TP / (TP+FP)
  「预测为患病」里有多少真的患病（少误报）。

- Recall    召回率 = TP / (TP+FN)  也叫灵敏度
  「真实患病」里找出了多少（少漏诊；医疗场景常更看重）。

- F1        = 2 * P * R / (P+R)
  精确率与召回率的调和平均。

- Specificity 特异度 = TN / (TN+FP)
  健康人被正确判为健康的比例。

- ROC-AUC   ROC 曲线下面积，越接近 1 越好；对阈值排序能力友好。

- PR-AUC    Precision-Recall 曲线下面积；类别不平衡时往往比 ROC 更有参考价值。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = Path(__file__).resolve().parents[2] / "output" / "diabetes_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# OpenML 原始列名 -> 中文含义
FEATURE_MAP = {
    "preg": "怀孕次数",
    "plas": "血糖浓度",
    "pres": "舒张压",
    "skin": "皮脂厚度",
    "insu": "血清胰岛素",
    "mass": "BMI",
    "pedi": "糖尿病血统系数",
    "age": "年龄",
}


def load_diabetes_clf() -> tuple[pd.DataFrame, pd.Series]:
    """加载糖尿病二分类数据，返回特征 X、标签 y(0/1)。"""
    bunch = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    df = bunch.frame.copy()

    # class: tested_negative / tested_positive -> 0 / 1
    y = (df["class"].astype(str) == "tested_positive").astype(int)
    x = df.drop(columns=["class"]).rename(columns=FEATURE_MAP)

    print("=== 糖尿病数据集 ===")
    print(f"样本数: {len(df)}, 特征数: {x.shape[1]}")
    print("标签分布 (0=未患病, 1=患病):")
    print(y.value_counts().rename({0: "未患病", 1: "患病"}))
    print("\n特征预览:")
    print(x.head())
    return x, y


def train_model(x: pd.DataFrame, y: pd.Series):
    """标准化 + 逻辑回归，返回模型与划分后的数据。"""
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,  # 保持训练/测试中患病比例接近
    )

    # Pipeline：先标准化，再分类（避免人工泄漏测试集统计量）
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",  # 缓解正负样本不均衡
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model, x_train, x_test, y_train, y_test


def print_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """打印分类评估指标，并返回数值字典。"""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    roc_auc = roc_auc_score(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)

    print("\n=== 混淆矩阵 (行=真实, 列=预测) ===")
    print("             预测未患病  预测患病")
    print(f"真实未患病      {tn:5d}     {fp:5d}")
    print(f"真实患病        {fn:5d}     {tp:5d}")

    print("\n=== 核心指标 ===")
    print(f"Accuracy    准确率   = {acc:.3f}")
    print(f"Precision   精确率   = {precision:.3f}   # 预测患病中真正患病比例")
    print(f"Recall      召回率   = {recall:.3f}   # 真实患病中被找出的比例 (少漏诊)")
    print(f"F1-score             = {f1:.3f}")
    print(f"Specificity 特异度   = {specificity:.3f}   # 健康人判对的比例")
    print(f"ROC-AUC              = {roc_auc:.3f}")
    print(f"PR-AUC               = {pr_auc:.3f}   # 不平衡时更有参考价值")

    print("\n=== classification_report ===")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=["未患病(0)", "患病(1)"],
            digits=3,
        )
    )

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }


def plot_evaluation(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray, metrics: dict) -> None:
    """画出混淆矩阵、ROC、PR 曲线。"""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # 1) 混淆矩阵热力图
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=["未患病", "患病"],
        cmap="Blues",
        ax=axes[0],
        colorbar=False,
    )
    axes[0].set_title("混淆矩阵")

    # 2) ROC 曲线
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    axes[1].plot(fpr, tpr, color="#1f77b4", lw=2, label=f"AUC={metrics['roc_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="随机猜测")
    axes[1].set_xlabel("FPR 假阳性率")
    axes[1].set_ylabel("TPR 真阳性率 (召回率)")
    axes[1].set_title("ROC 曲线")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, alpha=0.3)

    # 3) Precision-Recall 曲线
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_proba)
    axes[2].plot(
        recall_curve,
        precision_curve,
        color="#ff7f0e",
        lw=2,
        label=f"AP={metrics['pr_auc']:.3f}",
    )
    baseline = y_true.mean()  # 正例占比，作为 PR 基线
    axes[2].hlines(baseline, 0, 1, colors="gray", linestyles="--", label=f"基线={baseline:.3f}")
    axes[2].set_xlabel("Recall 召回率")
    axes[2].set_ylabel("Precision 精确率")
    axes[2].set_title("PR 曲线")
    axes[2].legend(loc="lower left")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("糖尿病分类模型评估", fontsize=13)
    fig.tight_layout()
    path = OUT_DIR / "diabetes_classification_metrics.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"\n评估图已保存: {path}")


def threshold_demo(y_true: pd.Series, y_proba: np.ndarray) -> None:
    """演示：改分类阈值会怎样影响 Precision / Recall。

    predict() 默认阈值 0.5；医疗上若更怕漏诊，可降低阈值提高召回率。
    """
    print("\n=== 不同概率阈值下的 Precision / Recall ===")
    print(f"{'阈值':>6}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}")
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
        pred = (y_proba >= thr).astype(int)
        p = precision_score(y_true, pred, zero_division=0)
        r = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        print(f"{thr:6.1f}  {p:10.3f}  {r:8.3f}  {f1:8.3f}")


def main() -> None:
    x, y = load_diabetes_clf()
    model, _, x_test, _, y_test = train_model(x, y)

    # predict：类别；predict_proba：属于正类(患病)的概率
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]

    metrics = print_metrics(y_test, y_pred, y_proba)
    threshold_demo(y_test, y_proba)
    plot_evaluation(y_test, y_pred, y_proba, metrics)


if __name__ == "__main__":
    main()
