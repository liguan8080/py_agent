"""NumPy 核心方法性能测试 Demo。

对比：纯 Python 循环 vs NumPy 向量化，并测常用核心 API 耗时。
NumPy 的核心思想：把大量数值放进连续内存的 ndarray，用 C/向量化一次算完，
避免 Python for 循环的逐个对象开销。
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np


def bench(name: str, fn: Callable[[], object], repeat: int = 5) -> float:
    """重复执行取平均耗时（秒），返回均值。

    先预热一次：第一次常会多花时间做内存分配/缓存填充，不计入统计。
    """
    fn()
    costs: list[float] = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        costs.append(time.perf_counter() - start)
    avg = sum(costs) / len(costs)
    print(f"{name:<36} {avg * 1000:10.3f} ms")
    return avg


def main() -> None:
    print(f"NumPy version: {np.__version__}")
    # np.show_config() 可打印底层 BLAS/LAPACK 等信息（矩阵运算性能与此相关）
    print(f"BLAS / config tip: {np.show_config.__name__} (省略详细打印)")

    n = 2_000_000  # 一维向量长度：200 万个 float
    m = 800  # 方阵边长：800x800，用于线性代数测试
    print(f"\n数据规模: 向量 n={n:,}, 方阵 m={m}x{m}\n")
    print(f"{'操作':<36} {'平均耗时':>12}")
    print("-" * 50)

    # ======================================================================
    # 一、数组创建：生成 ndarray（NumPy 最基本的数据结构）
    # ======================================================================
    # np.zeros(shape)：创建指定形状的数组，元素全是 0
    bench("np.zeros", lambda: np.zeros(n, dtype=np.float64))

    # np.ones(shape)：创建指定形状的数组，元素全是 1
    bench("np.ones", lambda: np.ones(n, dtype=np.float64))

    # np.arange(stop)：类似 range，生成 [0, 1, 2, ..., stop-1] 的数组
    # 也可用 np.arange(start, stop, step)
    bench("np.arange", lambda: np.arange(n, dtype=np.float64))

    # np.linspace(start, stop, num)：在 start~stop 之间等间隔取 num 个数
    # 例如 linspace(0, 1, 5) -> [0, 0.25, 0.5, 0.75, 1]
    bench("np.linspace", lambda: np.linspace(0, 1, n, dtype=np.float64))

    # np.random.rand(*shape)：生成 [0, 1) 均匀分布的随机浮点数数组
    bench("np.random.rand", lambda: np.random.rand(n))

    # 后面运算复用这两条随机向量，避免每次重新生成干扰计时
    a = np.random.rand(n)
    b = np.random.rand(n)

    # ======================================================================
    # 二、逐元素运算（向量化 / ufunc）
    # 不用写 for：a+b 表示每个对应位置相加，底层用 SIMD/循环在 C 里完成
    # ======================================================================
    # + ：对应位置相加，结果长度与 a、b 相同
    bench("a + b", lambda: a + b)

    # * ：对应位置相乘（Hadamard 积），不是矩阵乘法
    bench("a * b", lambda: a * b)

    # np.sqrt：每个元素开平方根
    bench("np.sqrt(a)", lambda: np.sqrt(a))

    # np.exp：每个元素做 e^x；相对更耗 CPU，所以只测前 10 万个
    bench("np.exp(a[:100000])", lambda: np.exp(a[:100_000]))

    # np.sin：每个元素取正弦（弧度制）
    bench("np.sin(a)", lambda: np.sin(a))

    # ======================================================================
    # 三、聚合 / 统计：把一整条数组“汇总”成标量（或更小结果）
    # ======================================================================
    # np.sum：所有元素求和
    bench("np.sum(a)", lambda: np.sum(a))

    # np.mean：算术平均值 = sum / 个数
    bench("np.mean(a)", lambda: np.mean(a))

    # np.std：标准差，衡量数据离散程度
    bench("np.std(a)", lambda: np.std(a))

    # np.min / np.max：最小值、最大值
    bench("np.min / np.max", lambda: (np.min(a), np.max(a)))

    # np.dot：一维时是点积（内积）= sum(a[i]*b[i])；二维时是矩阵乘
    bench("np.dot(a, b)", lambda: np.dot(a, b))

    # ======================================================================
    # 四、索引 / 切片 / 布尔掩码：按条件或下标“取出”一部分数据
    # ======================================================================
    # 下标数组：0,10,20,... 每隔 10 取一个位置
    idx = np.arange(0, n, 10)

    # 花式索引 fancy indexing：用整数数组当索引，一次取出多个指定位置
    # a[idx] 得到 a[0], a[10], a[20], ...
    bench("fancy index a[idx]", lambda: a[idx])

    # 布尔掩码：a > 0.5 得到 True/False 数组，再用它过滤
    # a[a > 0.5] 只保留大于 0.5 的元素
    bench("boolean mask a[a>0.5]", lambda: a[a > 0.5])

    # np.where(条件, 真值, 假值)：条件成立取真值，否则取假值
    # 这里：大于 0.5 记为 1.0，否则记为 0.0（类似二值化）
    bench("np.where", lambda: np.where(a > 0.5, 1.0, 0.0))

    # ======================================================================
    # 五、变形 / 拼接：改形状或把多个数组合到一起（通常不改“数值本身”）
    # ======================================================================
    # reshape：把一维 m*m 个数重新看成 m 行 m 列的二维矩阵
    # 注意：元素总数必须不变；默认尽量共享内存（视图），不一定拷贝
    mat = a[: m * m].reshape(m, m)
    bench("reshape", lambda: a[: m * m].reshape(m, m))

    # 转置 mat.T：行列互换；.copy() 强制拷贝一份，便于单独测转置+拷贝成本
    bench("np.transpose", lambda: mat.T.copy())

    # np.concatenate：沿已有轴拼接，一维时就是首尾相接成长数组
    # [a0..a999, b0..b999]
    bench("np.concatenate", lambda: np.concatenate([a[:1000], b[:1000]]))

    # np.stack：沿新轴堆叠；axis=0 时 shape 从 (1000,)x2 变成 (2, 1000)
    bench("np.stack", lambda: np.stack([a[:1000], b[:1000]], axis=0))

    # ======================================================================
    # 六、线性代数核心（通常走 BLAS/LAPACK，矩阵越大越能体现加速）
    # ======================================================================
    x = np.random.rand(m, m)
    y = np.random.rand(m, m)

    # @ 或 np.matmul：矩阵乘法（线性代数意义的乘），不是对应元素相乘
    # (m,m) @ (m,m) -> (m,m)
    bench("matmul @ (800x800)", lambda: x @ y)

    # np.eye(m)：单位矩阵 I；x+I 提高可逆概率，避免奇异矩阵报错
    # np.linalg.inv：求逆矩阵 A^{-1}，满足 A @ A^{-1} ≈ I
    bench("np.linalg.inv", lambda: np.linalg.inv(x + np.eye(m)))

    # np.linalg.eigvals：只算特征值（不算特征向量），用于分析矩阵性质
    bench("np.linalg.eigvals", lambda: np.linalg.eigvals(x))

    # np.linalg.svd：奇异值分解 A = U @ S @ Vh
    # full_matrices=False 为经济型 SVD，结果更小、通常更快
    bench("np.linalg.svd (economy)", lambda: np.linalg.svd(x, full_matrices=False))

    # ======================================================================
    # 七、排序 / 唯一值
    # ======================================================================
    # np.sort：返回排好序的新数组（默认升序），不修改原数组
    bench("np.sort", lambda: np.sort(a[:200_000]))

    # np.argsort：不返回排序后的值，而返回“排序后的下标”
    # 例如可用 a[np.argsort(a)] 得到与 np.sort(a) 相同结果
    bench("np.argsort", lambda: np.argsort(a[:200_000]))

    # np.unique：去重后的有序唯一值；这里先把浮点放大取整，方便出现重复
    bench("np.unique", lambda: np.unique((a[:50_000] * 100).astype(int)))

    # ======================================================================
    # 八、对比：纯 Python 循环 vs NumPy 向量化
    # 同样做点积，Python 要解释执行 20 万次循环；NumPy 一次底层算完
    # ======================================================================
    print("\n--- 纯 Python list 循环 vs NumPy（长度 200,000）---")
    k = 200_000
    # tolist()：ndarray -> Python list，后面用纯 Python 算
    py_a = a[:k].tolist()
    py_b = b[:k].tolist()
    np_a = a[:k]
    np_b = b[:k]

    # 纯 Python：zip 配对后逐个相乘再 sum
    t_py = bench(
        "Python: sum(x*y for ...)",
        lambda: sum(x * y for x, y in zip(py_a, py_b, strict=True)),
        repeat=3,
    )
    # NumPy：点积，语义相同但快很多
    t_np = bench("NumPy: np.dot / (a*b).sum", lambda: float(np.dot(np_a, np_b)), repeat=3)
    print(f"\n加速比约: {t_py / t_np:.1f}x  (Python / NumPy)")


if __name__ == "__main__":
    main()
