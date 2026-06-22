# doc-qa-tool 设计文档

> 编写日期:2026-06-23
> 目标:为中科院天津工业生物技术研究所"大模型应用 IT 支撑岗"准备的 demo 项目设计文档。

---

## 1. 项目定位

**一句话:** doc-qa-tool 是一个面向研究员的本地化中文文档问答工具。研究员上传 PDF / TXT / Markdown / DOCX 文档,系统自动建索引,用户用自然语言提问,答案带文档名 + 段落引用。

**支撑岗对位:**
- JD(1) "应用服务系统开发" — 单页 Streamlit + Dockerfile 即"应用服务"
- JD(1) "开发部署和管理维护" — 配套 DEPLOY.md 部署手册
- JD(2) "门户网站后台支撑" — 工具可作为科研门户的"知识库问答"组件
- JD(1) "协助科研软件开发 / 材料整理" — 配套 USER_GUIDE.md 给研究员看的操作手册

**反向定位(不做什么):**
- 不是研究产物,不强调算法创新
- 不是 ChatGPT 风格的多轮对话(单问单答)
- 不是多用户 SaaS(单机工具,信任使用者)

---

## 2. 目标与非目标

### 目标
- 给研究员可独立运行的本地化文档问答工具
- 支撑岗能力可视化:**代码能跑 + 文档可读 + Docker 可部署 + 操作易上手**
- 演示 5 天内完成,叙事克制(看起来是"近一年学 LLM 的人独立做出的")

### 非目标(明确排除)
- ❌ 多轮对话 / 上下文记忆
- ❌ 多知识库切换 / 用户隔离
- ❌ 流式之外的实时特性(如增量 embedding 更新)
- ❌ 检索精度调优(BGE-reranker、BM25 混合、HyDE 等)
- ❌ 离线评估框架
- ❌ GraphRAG / 实体抽取 / 双源检索

---

## 3. 技术栈

| 层 | 选型 | 理由(一句话) |
|---|---|---|
| LLM | 智谱 GLM-4-Flash | 国产 + 永久免费 + 中文优化 |
| Embedding | BAAI/bge-small-zh-v1.5 | 中文 SOTA + 100MB 轻量 + 本地推理 |
| 向量库 | Chroma | 本地持久化 + 纯 Python + 零运维 |
| 编排 | LangChain LCEL | 业界标准 + 链路可读 + 流式原生支持 |
| 前端 | Streamlit | 单文件 Python 写出可用 UI |
| 文档加载 | pypdf / python-docx / 内置文本 | 覆盖 PDF / DOCX / TXT / MD |
| 部署 | Dockerfile(单容器) | `docker build` + `docker run` 一键启动 |
| 依赖管理 | uv(开发) + requirements.txt(Docker) | uv 快,pip 兼容性好 |

---

## 4. 目录结构

```
doc-qa-tool/
├── app.py              # Streamlit 主入口(< 200 行)
├── core/
│   ├── __init__.py
│   ├── loader.py       # 文档加载 (PDF/TXT/MD/DOCX → Document)
│   ├── indexer.py      # 切分 + embedding + 入 Chroma + 删除
│   └── qa.py           # 检索 + LLM 流式问答 chain
├── data/
│   ├── examples/       # 默认示例文档(2-3 份公开中文技术文档)
│   └── chroma_db/      # 向量库持久化(.gitignore)
├── docs/
│   ├── USER_GUIDE.md   # 一页 A4,给研究员使用者
│   └── DEPLOY.md       # 一页 A4,给运维 / IT 继任者
├── .env.example        # ZHIPUAI_API_KEY 示例
├── .gitignore          # 含 chroma_db/, .env, __pycache__/, .venv/
├── Dockerfile          # 单阶段,Python 3.11-slim
├── pyproject.toml      # uv 依赖
├── requirements.txt    # Docker / 不会 uv 的人用
└── README.md           # 项目简介 + 截图 + 快速启动
```

**特点:**
- 代码主体 4 个 Python 文件,每个 < 200 行,模块边界清晰
- 不做 config 中心化 / 自定义 logger / eval 目录 — 体量克制
- 3 份文档(README + USER_GUIDE + DEPLOY)是支撑岗核心展示

---

## 5. 核心功能清单

| 编号 | 功能 | 范围 |
|---|---|---|
| F1 | 文档上传(PDF / TXT / MD / DOCX) | 必做 |
| F2 | 自动切分 + 向量化 + 入库 | 必做 |
| F3 | 已入库文档列表展示(含 chunk 数) | 必做 |
| F4 | 删除单份文档(按 metadata 过滤删 chunk) | 必做 |
| F5 | 重建索引(清空 + 重新跑 examples/) | 必做 |
| F6 | 自然语言提问 + 流式答案输出 | 必做 |
| F7 | 答案引用源(文档名 + 段落片段) | 必做 |
| F8 | 启动自动加载默认示例文档(空库时) | 必做 |

---

## 6. UI 布局

Streamlit 单页面,左 sidebar 管理 + 右主区问答:

```
┌─────────────────────────────────────────────────────────────────┐
│  doc-qa-tool · 本地化中文文档问答工具                              │
├──────────────────┬──────────────────────────────────────────────┤
│  文档库 (sidebar) │  主问答区                                     │
│                  │                                               │
│  [📁 上传文档]    │  提问: ___________________________________   │
│                  │                                  [提问]       │
│  已索引文档:      │                                               │
│  ▸ A.pdf  [删除]  │  答案:(流式打字机输出)                         │
│  ▸ B.md   [删除]  │   xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx            │
│  ▸ C.docx [删除]  │                                               │
│                  │  引用来源:                                     │
│  ──────────      │   1. A.pdf · 第 3 段                          │
│  [🔄 重建索引]    │      "...原文片段..."                          │
│                  │   2. B.md · 第 7 段                           │
│  状态:           │      "...原文片段..."                          │
│  • 3 份文档       │                                               │
│  • 142 个 chunk   │                                               │
└──────────────────┴──────────────────────────────────────────────┘
```

---

## 7. 数据流

### 7.1 启动
```
app.py 启动
  ├─ 检查 data/chroma_db/ 是否存在
  │   ├─ 存在 → 直接加载 retriever
  │   └─ 不存在 → 调 indexer 跑 data/examples/ 自动建库
  └─ Streamlit UI ready
```

### 7.2 上传文档
```
用户上传 X.pdf
  → Streamlit 接收 file,临时存到 /tmp
  → loader.load(path) 解析成 list[Document] (metadata 含 doc_name)
  → indexer.add_documents(docs)
       ├─ RecursiveCharacterTextSplitter 切 chunk (chunk_size=800, overlap=100)
       ├─ bge-small-zh 向量化(normalize_embeddings=True)
       └─ Chroma.add (metadata 含 doc_name, chunk_idx, source_path)
  → sidebar 刷新列表
```

### 7.3 提问(流式)
```
用户提问 Q
  → qa.answer_stream(Q)
       ├─ retriever.invoke(Q) → Top-3 chunk(同步,先拿到 sources)
       ├─ sources = [_format_source(d) for d in docs]
       └─ chain.stream({"context": ..., "question": Q}) → generator
  → Streamlit:
       ├─ st.write_stream(generator) 打字机式输出
       └─ render sources 列表(可展开看原文片段)
```

### 7.4 删除文档
```
用户点 [删除] X.pdf
  → Chroma.delete(where={"doc_name": "X.pdf"})
  → sidebar 刷新
```

### 7.5 重建索引
```
用户点 [重建索引]
  → 确认对话框
  → shutil.rmtree(data/chroma_db/)
  → indexer 重跑 data/examples/
  → sidebar 刷新
```

---

## 8. 模块边界

| 文件 | 输入 | 输出 | 依赖 | 行数预算 |
|---|---|---|---|---|
| `core/loader.py` | 文件路径 | `list[Document]` | pypdf / python-docx | < 100 |
| `core/indexer.py` | `list[Document]` / 操作命令 | 副作用(写 Chroma) | langchain_chroma / langchain_huggingface | < 150 |
| `core/qa.py` | str(question) | (generator, sources) | langchain LCEL / langchain_community(ChatZhipuAI) | < 100 |
| `app.py` | (用户操作) | Streamlit UI | streamlit + 上面 3 个模块 | < 200 |

**单一职责:** loader 只解析、indexer 只入库与删除、qa 只检索与生成、app 只 UI 编排。

---

## 9. 关键技术参数

| 项 | 取值 | 理由 |
|---|---|---|
| chunk_size | 800 字符 | 中文段落 200-400 字,800 ≈ 1-3 段,保住语义边界 |
| chunk_overlap | 100 字符 | 避免句子被切断 |
| 检索 k | 3 | Top-3 平衡召回与噪音 |
| 切分器 | RecursiveCharacterTextSplitter | 段落 → 句子 → 词逐级 |
| temperature | 0.1 | 事实问答要确定性 |
| max_tokens | 600 | 中文 4-6 句答案够用 |
| embedding device | mps(Mac)/ cpu(Docker) | 环境变量 `EMBED_DEVICE` 覆盖 |
| embedding normalize | True | bge 训练时归一化,推理保持一致 |
| 流式输出 | LCEL `.stream()` + `st.write_stream()` | 一行改写 |
| 单文件大小上限 | 10 MB | Streamlit `server.maxUploadSize=10`,超出自动拒绝 |
| 支持格式 | `.pdf .txt .md .docx` | 白名单校验 |

---

## 10. Prompt 设计

```
你是文档问答助手。请基于下面的文档片段,用中文回答用户问题。

要求:
1. 简洁(3-5 句话),不要瞎编
2. 末尾按编号列引用来源
3. 如果文档里没有答案,直接说"未在已索引文档中找到相关内容"

---
文档片段:
{context}
---

问题: {question}

答案:
```

**克制原则:**
- 不做两步式 anti-hallucination 守卫
- 不做实体抽取 / few-shot 学习
- 不写"绝对禁止"等严格约束语言
- 朴素 prompt,够用即可

---

## 11. 错误处理

| 场景 | 处理 |
|---|---|
| 文件解析失败(坏 PDF / 编码错) | try/except → `st.error("解析失败: <msg>")` |
| 单文件 > 10 MB | Streamlit 配置 `server.maxUploadSize=10` 自动拒绝 |
| 不支持的格式 | 上传时白名单校验 → `st.error` 友好提示 |
| Chroma 写入失败 | catch → `st.error("索引失败,请重建")` + 保留临时文件 |
| LLM API key 错 / 网络断 | catch → `st.error("LLM 调用失败,检查 .env / 网络")` |
| 检索返回空结果 | prompt 内固定回复"未在已索引文档中找到相关内容" |
| 启动时 examples/ 为空 | 跳过自动建库,UI 显示"请上传文档" |
| 删除文档时正在问答 | 单用户工具,不做并发控制,spinner 顶住 |

**统一原则:** 所有异常都转成 `st.error()` 显示,**绝不让 Python traceback 直接抛到 UI**。

---

## 12. 安全与输入边界

**做:**
- 文件大小 10 MB 上限
- 格式白名单 `.pdf / .txt / .md / .docx`
- 文件名 `werkzeug.utils.secure_filename` 清洗,防路径注入
- `ZHIPUAI_API_KEY` 走 `.env`,`.env` 进 `.gitignore`,仓库只提供 `.env.example`

**不做(明确克制):**
- ❌ 用户输入 sanitize(单机工具,信任用户)
- ❌ rate limit / 验证码
- ❌ prompt injection 防御
- ❌ 多用户隔离 / 登录
- ❌ 复杂日志/审计

---

## 13. 配套交付物(3 份文档)

| 文档 | 读者 | 内容 | 长度 | 隐含意图 |
|---|---|---|---|---|
| `README.md` | 任何看到 repo 的人 | 1 句介绍 + 截图 + 快速启动(uv / docker) + 技术栈表 + 未来增强 | ≤ 1 页 | 工程基本盘 |
| `docs/USER_GUIDE.md` | 研究员使用者 | 怎么上传 / 怎么提问 / 怎么管理文档库 / 常见 Q&A | ≤ 1 页 | JD"协助科研软件开发 / 材料整理"对位 |
| `docs/DEPLOY.md` | 运维 / IT 继任者 | 依赖说明 / 本地启动 / Docker 启动 / 内网部署 / 切换 LLM | ≤ 1 页 | JD"开发部署和管理维护"对位 |

**README "未来增强" 一节内容示例(知道边界 ≠ 实装):**
- 多轮对话支持(保留 chat history + query 改写)
- BGE-reranker-v2-m3 二级精排(需配评估集量化收益)
- 多知识库切换 / 用户隔离
- LangGraph Agent 化(支持多步推理)
- BM25 + 向量混合检索

---

## 14. 工程量分解

| Day | 产出 | 验收 |
|---|---|---|
| **Day 1** | 项目脚手架(uv init + 目录) + `loader.py`(4 种格式解析) + `indexer.py`(chunk + embed + Chroma) | 命令行测试能入库能检索 |
| **Day 2** | `qa.py`(同步版本)+ `app.py` 单页面(上传 + 列表 + 提问 + 答案 + 引用展示) | Streamlit UI 跑通,能问能答 |
| **Day 3** | 流式输出改造 + 文档删除 + 重建索引按钮 + 状态显示 | F1-F8 全部跑通 |
| **Day 4** | 找/写 2-3 份默认示例文档 + 启动自动建库 + 错误处理 8 条 + Dockerfile + requirements.txt | `docker run` 一键启动可跑 |
| **Day 5** | README + USER_GUIDE + DEPLOY + 演示截图 + 推 GitHub public | 可投递状态 |

**关键节奏:** Day 5 整天写文档不可砍。这是支撑岗 demo 的核心展示位。

---

## 15. 验收标准

| # | 标准 |
|---|---|
| 1 | 启动后 5 秒内 Streamlit UI 就绪 |
| 2 | 上传 < 10 页 PDF 在 30 秒内入库 |
| 3 | 提问后 5 秒内开始打字机式流式输出 |
| 4 | 每个答案带至少 1 个引用源 |
| 5 | 删除文档后再问相关问题,确实不再返回该文档内容 |
| 6 | `docker build` + `docker run` 一键启动可跑 |
| 7 | 三份文档(README/USER_GUIDE/DEPLOY)齐全且 ≤ 1 页 A4 |
| 8 | 错误场景 11 节 8 条全部有友好 UI 提示,无 traceback 直抛 |

---

## 16. 风险点与应对

| 风险 | 概率 | 应对 |
|---|---|---|
| 找不到合适中文示例文档 | 中 | 优先用 LangChain 中文文档 + Docker 中文教程(公开);备选自写"内部 SOP 示例" |
| bge 首次加载慢(100 MB 模型下载) | 高 | Dockerfile 里预下载;启动 spinner 顶住 |
| `st.write_stream` 与 LCEL 兼容问题 | 低 | Day 3 第一件事跑最小流式 PoC;备选 `st.empty()` + 手动累加 |
| Chroma 按 metadata 删除 API 不直观 | 低 | Day 1 入库就规划 `doc_name` metadata;实在不行 collection 重建 |
| 演示时 GLM API 偶发延迟 | 中 | UI 加 spinner;演示前预热一次问答 |
| 5 天工期被打断 | 中 | 砍头不砍尾:Day 5 文档不可砍,Day 1-3 任何一环可往后挤 |

---

## 17. 与旧 demo(zkbio-rag-demo)的关系

- 旧 demo **保留**,本地与 GitHub 均不动
- 投递时主推 doc-qa-tool(新 demo),旧 demo 作为"学习 RAG 基础"的存档
- 面试若被问起旧 demo,口径:**"那是我刚学 RAG 时的练手项目,这个 doc-qa-tool 是给研究员真正能用的工具"**
- 旧 demo 中的 GraphRAG / KEGG / Anti-hallucination 守卫等元素**不带入新 demo**

---

## 18. 后续步骤

设计文档审核通过后:
1. 转 writing-plans skill,生成 5 天逐日实施计划
2. 按计划逐步实施
3. 实施完成后,同步更新简历 RESUME.md 的项目经历段落

---

## 附录:决策追溯(brainstorming 阶段四个轴的收敛)

| 决策点 | 选择 | 备选 |
|---|---|---|
| 核心能力定位 | 应用服务型工具(搭工具给研究员用) | 智能员工 / 数据 pipeline / 培训物料 |
| 默认示例文档 | 通用中文技术文档 | 生物 SOP / 两份混合 |
| 工程范围 | B 中等(3-5 天) | A 最小 / C 较大 |
| 与旧 demo 关系 | 旧 demo 保留作存档 | 设 private / 彻底删除 |
| 多轮对话 | 不做(只加流式) | 简化多轮 / 标准多轮 / 折中(UI 多轮逻辑单轮) |
| BGE-reranker | 不实装,写进 README 未来增强 | 实装 / 完全不提 |
