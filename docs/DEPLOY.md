# 部署手册

> 给运维 / IT 继任者的部署 + 维护说明。

## 依赖

- Python 3.11+(本地启动)
- Docker(容器部署)
- 智谱 AI API Key — https://open.bigmodel.cn/ 免费申请,GLM-4-Flash 永久免费
- bge-small-zh-v1.5 模型 ~100 MB(首次启动自动下载或 Docker 预装)

## 本地启动(开发场景)

```bash
cd doc-qa-tool
cp .env.example .env
# 编辑 .env,填入 ZHIPUAI_API_KEY

uv sync
uv run streamlit run app.py
```

浏览器打开 `http://localhost:8501`。

## Docker 部署(生产 / 内网场景)

### 构建镜像

```bash
docker build -t doc-qa-tool:1.0.0 .
```

### 运行容器

```bash
docker run -d \
  --name doc-qa \
  -p 8501:8501 \
  -e ZHIPUAI_API_KEY="<your_key>" \
  -v $(pwd)/data/chroma_db:/app/data/chroma_db \
  doc-qa-tool:1.0.0
```

挂载 `data/chroma_db` 是为了向量库**持久化**(容器重启不丢)。

> 注意:首次 docker run 可能需要等待 ~30-60 秒下载 bge-small-zh 模型(~100MB),若首次启动在容器构建时失败。

### 看日志

```bash
docker logs -f doc-qa
```

## 内网部署

如果生产环境无外网:

1. **镜像离线分发**
   ```bash
   docker save doc-qa-tool:1.0.0 | gzip > doc-qa-tool.tar.gz
   # 拷贝到内网机器
   gunzip -c doc-qa-tool.tar.gz | docker load
   ```

2. **智谱 API 走代理**
   智谱 API 走 https,如果内网走代理,容器加:
   ```
   -e HTTPS_PROXY=http://your.proxy:port
   ```

3. **bge 模型预装(看构建机网络情况)**:
   - 构建机有外网且 HuggingFace 通畅 → 镜像内已预下载,内网首次启动无网络需求。
   - 构建日志出现 `bge pre-download skipped` → 模型未进镜像。内网启动前需:
     - **方式 A**:在有网机器拉镜像后启动一次让它下载,`docker commit` 成新镜像再分发。
     - **方式 B**:外网机器导出 `~/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/`,
       改 Dockerfile 加一行 `COPY ./bge-cache /root/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5/` 重新构建。

## 切换 LLM

修改 `core/qa.py` 中 `_default_llm()`:

```python
# 例子 1: 改用 GLM-4-Plus(质量更高,收费)
ChatZhipuAI(model="glm-4-plus", ...)

# 例子 2: 改用本地 Ollama
from langchain_community.chat_models import ChatOllama
ChatOllama(model="qwen2.5:7b", base_url="http://ollama:11434")
```

## 切换 Embedding

修改 `core/indexer.py` 中 `EMBED_MODEL`:

```python
EMBED_MODEL = "BAAI/bge-m3"  # 多语言,1.3GB,精度更高
```

注意:更换后需要 **删除 chroma_db 重建索引**(向量维度不同)。

## 监控与维护

- **检查容器**: `docker ps`,看 doc-qa 是否 RESTARTING
- **检查日志**: `docker logs --tail 100 doc-qa`
- **看向量库大小**: `du -sh data/chroma_db`
- **看 API 调用量**: 智谱开放平台后台 → 用量统计

## 已知限制

- 单机工具,**不支持多用户隔离**。若多人共用,文档库混在一起。
- 不带身份认证,**部署到外网必须加反向代理(如 Nginx + basic auth)**。
- 单文件上传上限 10 MB(`.streamlit/config.toml` 可调)。

## 升级到 v2

见 README "未来增强"。每项升级建议先在 dev 分支验证再合并。
