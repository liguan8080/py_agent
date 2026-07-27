import functools
import time


class Calculator:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def add(self):
        return self.a + self.b


# 只有直接运行本文件时才执行，被其他文件 import 时不会跑
if __name__ == "__main__":
    p = Calculator(2, 2)
    print(p)
    print(p.add())
