FROM python:3.11-slim

WORKDIR /app

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

# 先装 CPU-only torch,避免拉 multi-GB CUDA wheels
RUN pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu

# 装其他依赖(过滤掉 nvidia-* 与 torch== 行,避免覆盖 CPU 版)
COPY requirements.txt .
RUN grep -vE "^(nvidia-|torch==)" requirements.txt > requirements-docker.txt && \
    pip install --no-cache-dir -r requirements-docker.txt

# 默认 CPU 推理(容器无 GPU);提前 set 让 bge 预下载与 runtime 一致
ENV EMBED_DEVICE=cpu

# 预下载 bge embedding 模型(避免首次启动慢);网络超时时跳过,首次运行时再下载
RUN python - <<'EOF' || true
try:
    from sentence_transformers import SentenceTransformer
    SentenceTransformer('BAAI/bge-small-zh-v1.5')
    print('bge model downloaded OK')
except Exception as e:
    print(f'bge pre-download skipped: {e}')
EOF

# 源码
COPY app.py ./
COPY core/ ./core/
COPY data/examples/ ./data/examples/
COPY .streamlit/ ./.streamlit/

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
