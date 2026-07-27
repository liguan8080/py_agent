"""Pandas 核心方法性能测试 Demo。

风格对齐 numpy_bench.py：测常用 API 耗时，并写清每个方法在做什么。
Pandas 建立在 NumPy 之上，核心对象是 Series（一列）和 DataFrame（表格）。
适合做表格数据的筛选、分组、合并、统计；纯数值大矩阵更适合 NumPy。
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd


def bench(name: str, fn: Callable[[], object], repeat: int = 5) -> float:
    """重复执行取平均耗时（秒），返回均值。先预热一次减少干扰。"""
    fn()
    costs: list[float] = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        costs.append(time.perf_counter() - start)
    avg = sum(costs) / len(costs)
    print(f"{name:<42} {avg * 1000:10.3f} ms")
    return avg


def main() -> None:
    print(f"Pandas version: {pd.__version__}")
    print(f"NumPy version:  {np.__version__}")

    n = 500_000  # 行数：50 万（DataFrame 比纯 ndarray 重，规模略小于 numpy demo）
    print(f"\n数据规模: DataFrame 行数 n={n:,}\n")
    print(f"{'操作':<42} {'平均耗时':>12}")
    print("-" * 56)

    rng = np.random.default_rng(42)

    # ======================================================================
    # 一、创建：Series / DataFrame
    # ======================================================================
    # pd.Series：带索引的一维数组（值 + index）
    bench("pd.Series(range)", lambda: pd.Series(np.arange(n)))

    # pd.DataFrame：二维表，每列可以不同类型；最常用的 Pandas 对象
    def make_df() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "id": np.arange(n),
                "city": rng.choice(["北京", "上海", "广州", "深圳"], size=n),
                "score": rng.random(n) * 100,
                "amount": rng.integers(1, 1000, size=n),
                "flag": rng.choice([True, False], size=n),
            }
        )

    bench("pd.DataFrame(...)", make_df)

    df = make_df()
    s = df["score"]

    # ======================================================================
    # 二、查看 / 基本信息（通常很快，但很常用）
    # ======================================================================
    # head(k)：看前 k 行，快速预览
    bench("df.head(10)", lambda: df.head(10))

    # describe()：数值列的 count/mean/std/min/分位数/max
    bench("df.describe()", lambda: df.describe())

    # info 会打印到 stdout，这里只测 dtypes / shape 这类轻量信息
    bench("df.dtypes / shape", lambda: (df.dtypes, df.shape))

    # ======================================================================
    # 三、索引与选取
    # ======================================================================
    # [] 列选取：取出一列，得到 Series
    bench("df['score']", lambda: df["score"])

    # loc：按标签（label）选取；这里行标签是默认 RangeIndex
    # df.loc[行, 列]
    bench("df.loc[0:1000, cols]", lambda: df.loc[0:1000, ["city", "score"]])

    # iloc：按位置（整数下标）选取，类似 NumPy 切片
    bench("df.iloc[0:1000, 0:3]", lambda: df.iloc[0:1000, 0:3])

    # at / iat：取单个标量，比 loc/iloc 取单格更快
    bench("df.at[100, 'score']", lambda: df.at[100, "score"])
    bench("df.iat[100, 2]", lambda: df.iat[100, 2])

    # ======================================================================
    # 四、筛选 / 条件过滤（布尔索引，和 NumPy 掩码类似）
    # ======================================================================
    # df[条件]：只保留条件为 True 的行
    bench("filter score>50", lambda: df[df["score"] > 50])

    # 多条件要用 & | ~，并且每个条件加括号
    bench("filter city&score", lambda: df[(df["city"] == "北京") & (df["score"] > 80)])

    # query：用字符串表达式过滤，复杂条件有时更可读
    bench("df.query(...)", lambda: df.query("city == '北京' and score > 80"))

    # isin：某列值是否在给定列表中
    bench("df['city'].isin([...])", lambda: df[df["city"].isin(["北京", "上海"])])

    # ======================================================================
    # 五、逐列运算 / 赋值（向量化，底层常走 NumPy）
    # ======================================================================
    # Series 加减乘除：按 index 对齐后逐元素计算
    bench("s * 1.1 + 3", lambda: s * 1.1 + 3)

    # assign：返回带新列的新 DataFrame（不改原 df）
    bench("df.assign(level=...)", lambda: df.assign(level=pd.cut(df["score"], bins=4)))

    # cut：把连续数值切成区间分类（分箱）
    bench("pd.cut(score)", lambda: pd.cut(s, bins=[0, 60, 80, 90, 100], labels=["D", "C", "B", "A"]))

    # where：不满足条件的位置填 NaN（或 other）
    bench("s.where(s>50)", lambda: s.where(s > 50))

    # ======================================================================
    # 六、缺失值处理
    # ======================================================================
    # 造一份带缺失的数据
    s_na = s.copy()
    s_na.iloc[::17] = np.nan

    # isna：哪些是缺失值（True/False）
    bench("s.isna()", lambda: s_na.isna())

    # fillna：用指定值（或前向/后向）填充缺失
    bench("s.fillna(0)", lambda: s_na.fillna(0))

    # dropna：删除含缺失的行/元素
    bench("s.dropna()", lambda: s_na.dropna())

    # ======================================================================
    # 七、排序 / 去重 / 计数
    # ======================================================================
    # sort_values：按某列排序；ascending=False 为降序
    bench("df.sort_values(score)", lambda: df.sort_values("score", ascending=False))

    # sort_index：按行索引排序
    bench("df.sort_index()", lambda: df.sample(frac=1.0, random_state=0).sort_index())

    # drop_duplicates：按指定列去重，默认保留第一次出现
    bench("df.drop_duplicates(city)", lambda: df.drop_duplicates(subset=["city"]))

    # value_counts：统计每个取值出现次数（默认降序）
    bench("city.value_counts()", lambda: df["city"].value_counts())

    # ======================================================================
    # 八、分组聚合 groupby（Pandas 最核心能力之一）
    # split-apply-combine：按键拆分 -> 每组计算 -> 合并结果
    # ======================================================================
    # groupby(...).mean()：按城市分组，对数值列求均值
    bench("groupby(city).mean()", lambda: df.groupby("city", observed=True).mean(numeric_only=True))

    # agg：同一分组一次算多个统计量
    bench(
        "groupby.agg({...})",
        lambda: df.groupby("city", observed=True).agg(
            score_mean=("score", "mean"),
            score_max=("score", "max"),
            amount_sum=("amount", "sum"),
            cnt=("id", "count"),
        ),
    )

    # transform：结果索引与原表对齐（常用于“组内标准化”）
    bench(
        "groupby.transform(mean)",
        lambda: df.groupby("city", observed=True)["score"].transform("mean"),
    )

    # ======================================================================
    # 九、合并 / 连接（类似 SQL JOIN）
    # ======================================================================
    left = df[["id", "city", "score"]].iloc[:200_000]
    right = (
        pd.DataFrame({"city": ["北京", "上海", "广州", "深圳"], "tier": [1, 1, 2, 2]})
    )

    # merge：按公共列（或指定 on）连接两张表；how='left' 左连接
    bench("pd.merge(left,right)", lambda: pd.merge(left, right, on="city", how="left"))

    # concat：沿轴拼接；axis=0 上下堆叠，axis=1 左右并排
    bench("pd.concat([df1,df2])", lambda: pd.concat([df.iloc[:1000], df.iloc[1000:2000]], axis=0))

    # join：按 index 对齐连接（这里先把 right 设为 city 索引演示）
    right_idx = right.set_index("city")
    bench(
        "df.join(...)",
        lambda: df[["city", "score"]].join(right_idx, on="city"),
    )

    # ======================================================================
    # 十、透视 / 重塑
    # ======================================================================
    # pivot_table：透视表，指定行/列/值/聚合函数（类似 Excel 数据透视）
    small = df.iloc[:50_000]
    bench(
        "pivot_table",
        lambda: pd.pivot_table(
            small,
            index="city",
            columns="flag",
            values="score",
            aggfunc="mean",
        ),
    )

    # melt：宽表转长表（把多列收成 variable/value）
    wide = small[["id", "score", "amount"]].iloc[:5000]
    bench("pd.melt(...)", lambda: pd.melt(wide, id_vars=["id"], value_vars=["score", "amount"]))

    # ======================================================================
    # 十一、字符串 / 时间（accessor：.str / .dt）
    # ======================================================================
    # .str：对字符串列做向量化字符操作
    bench("city.str.contains", lambda: df["city"].str.contains("京|海", regex=True))
    bench("city.str.upper", lambda: df["city"].str.upper())  # 中文上用有限，演示 API

    # 生成时间序列列再测 .dt
    ts = pd.Series(pd.date_range("2024-01-01", periods=100_000, freq="min"))
    # .dt：取出年/月/日/星期等时间部件
    bench("ts.dt.hour", lambda: ts.dt.hour)
    bench("ts.dt.floor('h')", lambda: ts.dt.floor("h"))

    # ======================================================================
    # 十二、apply vs 向量化（性能对比重点）
    # apply 灵活但偏慢；能向量化就别逐行 apply
    # ======================================================================
    sample = df.iloc[:50_000]

    t_apply = bench(
        "apply(row) 逐行",
        lambda: sample.apply(lambda r: r["score"] * 0.01 + r["amount"], axis=1),
        repeat=3,
    )
    t_vec = bench(
        "向量化: score*0.01+amount",
        lambda: sample["score"] * 0.01 + sample["amount"],
        repeat=3,
    )
    print(f"\napply 相对向量化慢约: {t_apply / t_vec:.1f}x")

    # ======================================================================
    # 十三、读写（CSV）；真实项目还常用 parquet/feather 更快
    # ======================================================================
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "demo.csv"
        part = df.iloc[:100_000]

        # to_csv：把表写到 CSV 文件
        bench("to_csv(100k)", lambda: part.to_csv(path, index=False), repeat=3)

        # read_csv：从 CSV 读回 DataFrame
        bench("read_csv(100k)", lambda: pd.read_csv(path), repeat=3)

    # ======================================================================
    # 十四、和纯 Python 字典列表对比（说明为何用 Pandas）
    # ======================================================================
    print("\n--- 纯 Python list[dict] 求和 vs Pandas（50,000 行）---")
    k = 50_000
    records = sample.iloc[:k][["score", "amount"]].to_dict("records")

    t_py = bench(
        "Python: sum(d['score'] ...)",
        lambda: sum(d["score"] for d in records),
        repeat=3,
    )
    t_pd = bench("Pandas: score.sum()", lambda: float(sample.iloc[:k]["score"].sum()), repeat=3)
    print(f"\n加速比约: {t_py / t_pd:.1f}x  (Python / Pandas)")


if __name__ == "__main__":
    main()
