# doc-qa-tool

> 面向研究员的本地化中文文档问答工具。上传 PDF/TXT/MD/DOCX,自动建索引,自然语言提问,答案带文档名 + 段落引用。

<!-- ![demo screenshot](docs/screenshot.png) -->

## 特点

- **国产化栈**:智谱 GLM-4-Flash + bge-small-zh,中文场景表现稳
- **本地优先**:embedding 与向量库全本地化,科研院所内网友好
- **零配置**:启动即用,带 3 份示例文档
- **流式输出**:打字机式答案显示
- **可部署**:单 Dockerfile 一键容器化

## 快速启动

### 本地(uv)

```bash
cp .env.example .env  # 填入 ZHIPUAI_API_KEY
uv sync
uv run streamlit run app.py
```

### Docker

```bash
docker build -t doc-qa-tool .
docker run -p 8501:8501 -e ZHIPUAI_API_KEY=xxx doc-qa-tool
```

浏览器打开 http://localhost:8501

## 技术栈

| 层 | 选型 | 说明 |
|---|---|---|
| LLM | 智谱 GLM-4-Flash | 国产 + 免费 |
| Embedding | BAAI/bge-small-zh-v1.5 | 100MB 本地推理 |
| 向量库 | Chroma | 本地持久化 |
| 编排 | LangChain LCEL | 流式原生支持 |
| 前端 | Streamlit | 单文件 UI |
| 部署 | Docker | 单容器 |

## 文档

- [USER_GUIDE](docs/USER_GUIDE.md) — 给研究员使用者
- [DEPLOY](docs/DEPLOY.md) — 给运维 / IT 继任者

## 未来增强(v2 候选)

- 多轮对话支持(保留 chat history + query 改写)
- BGE-reranker-v2-m3 二级精排(需配评估集量化收益)
- 多知识库切换 / 用户隔离
- LangGraph Agent 化(支持多步推理)
- BM25 + 向量混合检索

## 许可

MIT
