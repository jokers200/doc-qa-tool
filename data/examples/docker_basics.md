# Docker 基础

Docker 是一种容器化工具,用于把应用与其依赖打包成可移植的镜像。

## 核心概念

- **镜像(image)**: 只读模板,包含应用 + 运行时 + 依赖
- **容器(container)**: 镜像运行起来的实例
- **Dockerfile**: 描述如何构建镜像的脚本
- **Registry**: 镜像仓库(如 Docker Hub)

## 常用命令

- `docker build -t name:tag .` 构建镜像
- `docker run -p 8501:8501 name:tag` 启动容器,端口映射
- `docker ps` 看运行中的容器
- `docker logs <container>` 看日志
- `docker stop <container>` 停容器

## Dockerfile 基本结构

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["streamlit", "run", "app.py"]
```

## 部署到内网

把镜像 `docker save` 成 tar 文件,拷到内网机器 `docker load`,再 run。
