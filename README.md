# py_agent

基于 Python 3.12 的本地开发项目。

## 环境

虚拟环境已创建：`.venv`（Python 3.12.3）

```bat
REM 激活（PowerShell）
.\.venv\Scripts\Activate.ps1

REM 或 CMD
.\.venv\Scripts\activate.bat
```

## 结构

```
py_agent/
  src/py_agent/     # 业务代码
  tests/            # 测试
  .venv/            # 虚拟环境（勿提交）
  pyproject.toml
```

## 快速开始

```bat
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m py_agent
```
