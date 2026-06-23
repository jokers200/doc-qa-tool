# Python 项目打包入门

Python 项目打包有多种工具,2024 年后推荐 uv + pyproject.toml。

## pyproject.toml 是什么

PEP 518/621 定义的标准元数据文件,替代旧的 setup.py。
描述项目名、版本、依赖等。

## uv 是什么

Astral 出品的 Python 包管理器(Rust 写的),替代 pip + venv + pip-tools。
特点:快(比 pip 快 10-100 倍)、自动管理虚拟环境、锁文件机制完善。

## 典型工作流

- `uv init` 初始化项目
- `uv add streamlit` 加依赖
- `uv add --dev pytest` 加开发依赖
- `uv sync` 安装所有依赖(类似 npm install)
- `uv run python xxx.py` 在虚拟环境里跑脚本
- `uv lock` 更新锁文件

## 对比 pip

| 维度 | pip + venv | uv |
|---|---|---|
| 速度 | 慢 | 快(并行下载 + 解析) |
| 虚拟环境 | 手动 | 自动 |
| 锁文件 | 需要 pip-tools | 内置 uv.lock |
| 依赖组 | 没有 | 内置 dev/extras |
