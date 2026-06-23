# doc-qa-tool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 5 天内交付一个面向研究员的本地化中文文档问答工具(doc-qa-tool),对位中科院工生所大模型支撑岗。

**Architecture:** Streamlit 单页面 + LangChain LCEL 编排 + GLM-4-Flash + bge-small-zh + Chroma 本地向量库。4 个核心 Python 文件(loader / indexer / qa / app),代码主体 < 600 行;3 份配套文档(README + USER_GUIDE + DEPLOY)是支撑岗核心展示。

**Tech Stack:**
- Python 3.11+
- Streamlit(UI)
- LangChain LCEL(orchestration)
- ChatZhipuAI / GLM-4-Flash(LLM)
- HuggingFace bge-small-zh-v1.5(embedding)
- Chroma(vector store)
- pypdf / python-docx(loaders)
- pytest(testing)
- uv(开发) + pip + Docker(部署)

## Global Constraints

- Python 3.11+
- 每个核心 Python 文件 < 200 行
- 不引入 BGE-reranker / 多轮对话 / eval 框架 / GraphRAG
- 错误必须转 `st.error`,绝不直接抛 Python traceback 到 UI
- 单文件上传 ≤ 10 MB
- 支持格式白名单:`.pdf .txt .md .docx`
- LLM `temperature=0.1`, `max_tokens=600`
- Chunking:`chunk_size=800`, `chunk_overlap=100`, `retrieval_k=3`
- Embedding:`normalize_embeddings=True`,设备 `mps`(Mac)/`cpu`(Docker)
- 工作目录:`/Users/gangliu/work/job-search/doc-qa-tool/`(已 git init)

---

## Phase 1: Day 1 — 项目脚手架 + 数据接入

### Task 1: 项目脚手架与依赖配置

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `core/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/fixtures/sample.txt`
- Create: `tests/fixtures/sample.md`
- Modify: `.gitignore`(已存在,需补 fixtures 保留)

**Interfaces:**
- Consumes: 无
- Produces: 项目可用 `uv sync` 安装依赖,`uv run pytest` 可跑测试

- [ ] **Step 1: 写 pyproject.toml**

Create `/Users/gangliu/work/job-search/doc-qa-tool/pyproject.toml`:

```toml
[project]
name = "doc-qa-tool"
version = "0.1.0"
description = "Local Chinese document QA tool for researchers"
requires-python = ">=3.11"
dependencies = [
    "streamlit>=1.30.0",
    "langchain>=0.3.0",
    "langchain-community>=0.3.0",
    "langchain-chroma>=0.1.0",
    "langchain-huggingface>=0.1.0",
    "langchain-text-splitters>=0.3.0",
    "chromadb>=0.5.0",
    "sentence-transformers>=3.0.0",
    "pypdf>=4.0.0",
    "python-docx>=1.1.0",
    "python-dotenv>=1.0.0",
    "werkzeug>=3.0.0",
    "zhipuai>=2.1.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0.0",
    "pytest-mock>=3.12.0",
]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

- [ ] **Step 2: 写 .env.example**

Create `/Users/gangliu/work/job-search/doc-qa-tool/.env.example`:

```bash
# 智谱 AI API Key (https://open.bigmodel.cn/)
ZHIPUAI_API_KEY=your_api_key_here

# embedding 设备: mps (Mac M 系列) / cuda / cpu
EMBED_DEVICE=mps
```

- [ ] **Step 3: 创建 core 与 tests 目录骨架**

Create `/Users/gangliu/work/job-search/doc-qa-tool/core/__init__.py`(空文件)

Create `/Users/gangliu/work/job-search/doc-qa-tool/tests/__init__.py`(空文件)

- [ ] **Step 4: 准备测试 fixture 文档**

Create `/Users/gangliu/work/job-search/doc-qa-tool/tests/fixtures/sample.txt`:

```
这是一份用于测试的纯文本文档。
LangChain 是一个用于构建 LLM 应用的框架。
它支持 RAG 模式:检索增强生成。
通过向量检索,可以让 LLM 基于真实文档回答问题。
```

Create `/Users/gangliu/work/job-search/doc-qa-tool/tests/fixtures/sample.md`:

```markdown
# 测试 Markdown 文档

## 简介

这是一份 Markdown 格式的测试文档。

## RAG 简介

RAG (Retrieval-Augmented Generation) 是一种结合检索与生成的技术。

- 第一步: 文档切分
- 第二步: 向量化
- 第三步: 检索
- 第四步: 生成答案
```

- [ ] **Step 5: 确认 .gitignore 已包含必要项**

读 `.gitignore`,确认含 `__pycache__/`、`.env`、`data/chroma_db/`、`.venv/`。已在 spec 阶段建好,无需修改。

- [ ] **Step 6: uv sync 验证依赖可装**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv sync
```
Expected: 退出码 0,生成 `uv.lock` 与 `.venv/`。

- [ ] **Step 7: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add pyproject.toml uv.lock .env.example core/__init__.py tests/__init__.py tests/fixtures/
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "scaffold: 项目骨架与依赖配置"
```

---

### Task 2: loader.py — 4 种格式文档加载

**Files:**
- Create: `core/loader.py`
- Create: `tests/test_loader.py`
- Create: `tests/fixtures/sample.pdf`(用 pypdf 生成,见 Step 3)
- Create: `tests/fixtures/sample.docx`(用 python-docx 生成,见 Step 3)

**Interfaces:**
- Consumes: 无
- Produces:
  - `load_document(path: str | Path) -> list[Document]` —— 唯一对外函数
  - `SUPPORTED_EXTENSIONS: set[str]` —— `{".pdf", ".txt", ".md", ".docx"}`
  - 每个返回 Document 的 metadata 至少含 `doc_name`(文件名,不含路径)

- [ ] **Step 1: 写失败测试**

Create `/Users/gangliu/work/job-search/doc-qa-tool/tests/test_loader.py`:

```python
"""loader.py 单元测试"""
from pathlib import Path

import pytest
from langchain_core.documents import Document

from core.loader import load_document, SUPPORTED_EXTENSIONS

FIXTURES = Path(__file__).parent / "fixtures"


def test_supported_extensions():
    assert SUPPORTED_EXTENSIONS == {".pdf", ".txt", ".md", ".docx"}


def test_load_txt():
    docs = load_document(FIXTURES / "sample.txt")
    assert len(docs) >= 1
    assert all(isinstance(d, Document) for d in docs)
    assert any("LangChain" in d.page_content for d in docs)
    assert all(d.metadata["doc_name"] == "sample.txt" for d in docs)


def test_load_md():
    docs = load_document(FIXTURES / "sample.md")
    assert len(docs) >= 1
    assert any("RAG" in d.page_content for d in docs)
    assert all(d.metadata["doc_name"] == "sample.md" for d in docs)


def test_load_pdf():
    docs = load_document(FIXTURES / "sample.pdf")
    assert len(docs) >= 1
    assert any("PDF" in d.page_content for d in docs)
    assert all(d.metadata["doc_name"] == "sample.pdf" for d in docs)


def test_load_docx():
    docs = load_document(FIXTURES / "sample.docx")
    assert len(docs) >= 1
    assert any("Word" in d.page_content for d in docs)
    assert all(d.metadata["doc_name"] == "sample.docx" for d in docs)


def test_load_unsupported_raises():
    with pytest.raises(ValueError, match="不支持的文件格式"):
        load_document(FIXTURES / "sample.unknown")


def test_load_missing_raises():
    with pytest.raises(FileNotFoundError):
        load_document(FIXTURES / "does_not_exist.txt")
```

- [ ] **Step 2: 运行测试验证失败**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run pytest tests/test_loader.py -v
```
Expected: 所有用例 FAIL(`ModuleNotFoundError: No module named 'core.loader'`)。

- [ ] **Step 3: 生成 PDF 与 DOCX 测试 fixture**

写一次性脚本生成 fixture(只跑一次,fixture 提交进仓):

Create `/Users/gangliu/work/job-search/doc-qa-tool/tests/fixtures/_make_fixtures.py`:

```python
"""一次性脚本:生成 sample.pdf 与 sample.docx。跑一次后可删."""
from pathlib import Path

from pypdf import PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from docx import Document as DocxDocument

HERE = Path(__file__).parent


def make_pdf():
    path = HERE / "sample.pdf"
    c = canvas.Canvas(str(path), pagesize=letter)
    c.drawString(100, 750, "Sample PDF Document")
    c.drawString(100, 730, "This PDF tests pypdf loader.")
    c.drawString(100, 710, "It contains multiple lines for chunking.")
    c.save()
    print(f"created {path}")


def make_docx():
    path = HERE / "sample.docx"
    doc = DocxDocument()
    doc.add_heading("Sample Word Document", 0)
    doc.add_paragraph("This Word docx tests python-docx loader.")
    doc.add_paragraph("第二段中文内容,用于测试中文处理。")
    doc.save(str(path))
    print(f"created {path}")


if __name__ == "__main__":
    make_pdf()
    make_docx()
```

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv add --dev reportlab
uv run python tests/fixtures/_make_fixtures.py
```

Expected: 输出 `created .../sample.pdf` 与 `created .../sample.docx`。

- [ ] **Step 4: 写 loader.py 实现**

Create `/Users/gangliu/work/job-search/doc-qa-tool/core/loader.py`:

```python
"""文档加载:把 PDF / TXT / MD / DOCX 解析成 LangChain Document 列表。

每个返回 Document 的 metadata 至少含 doc_name(文件名,不含路径),
便于后续在 Chroma 里按文件名过滤删除。
"""
from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".txt", ".md", ".docx"}


def load_document(path: str | Path) -> list[Document]:
    """解析单个文件成 Document 列表。

    Args:
        path: 文件路径

    Returns:
        Document 列表(短文件可能只有 1 个)

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 不支持的扩展名
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"不支持的文件格式: {ext}。支持: {SUPPORTED_EXTENSIONS}")

    if ext in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8")
    elif ext == ".pdf":
        text = _load_pdf(path)
    elif ext == ".docx":
        text = _load_docx(path)
    else:
        raise ValueError(f"未处理的扩展名: {ext}")

    return [Document(page_content=text, metadata={"doc_name": path.name})]


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _load_docx(path: Path) -> str:
    from docx import Document as DocxDocument

    doc = DocxDocument(str(path))
    return "\n\n".join(p.text for p in doc.paragraphs if p.text)
```

- [ ] **Step 5: 运行测试验证通过**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run pytest tests/test_loader.py -v
```
Expected: 7 个测试全部 PASS。

- [ ] **Step 6: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add core/loader.py tests/test_loader.py tests/fixtures/sample.pdf tests/fixtures/sample.docx tests/fixtures/_make_fixtures.py pyproject.toml uv.lock
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "feat(loader): PDF/TXT/MD/DOCX 四种格式加载"
```

---

### Task 3: indexer.py — 切分 / 向量化 / Chroma 入库

**Files:**
- Create: `core/indexer.py`
- Create: `tests/test_indexer.py`

**Interfaces:**
- Consumes: `core.loader.load_document`
- Produces:
  - `class Indexer` —— 主类,持有 Chroma vectorstore
  - `Indexer(persist_dir: str | Path, device: str = "mps")` —— 构造
  - `Indexer.add_documents(docs: list[Document]) -> int` —— 入库,返回新增 chunk 数
  - `Indexer.delete_by_doc_name(doc_name: str) -> int` —— 按 metadata 删除,返回删除 chunk 数
  - `Indexer.list_docs() -> dict[str, int]` —— `{doc_name: chunk_count}`
  - `Indexer.total_chunks() -> int`
  - `Indexer.get_retriever(k: int = 3)` —— 返回 LangChain retriever
  - `CHUNK_SIZE = 800`, `CHUNK_OVERLAP = 100`(模块常量,可被 spec 覆盖)

- [ ] **Step 1: 写失败测试**

Create `/Users/gangliu/work/job-search/doc-qa-tool/tests/test_indexer.py`:

```python
"""indexer.py 单元测试。用 tmp_path 隔离 Chroma 目录。"""
from pathlib import Path

import pytest

from core.indexer import Indexer
from core.loader import load_document

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def indexer(tmp_path):
    return Indexer(persist_dir=tmp_path / "chroma", device="cpu")


def test_add_documents_returns_chunk_count(indexer):
    docs = load_document(FIXTURES / "sample.md")
    added = indexer.add_documents(docs)
    assert added >= 1
    assert indexer.total_chunks() == added


def test_list_docs_after_add(indexer):
    indexer.add_documents(load_document(FIXTURES / "sample.txt"))
    indexer.add_documents(load_document(FIXTURES / "sample.md"))
    docs = indexer.list_docs()
    assert set(docs.keys()) == {"sample.txt", "sample.md"}
    assert all(count >= 1 for count in docs.values())


def test_delete_by_doc_name(indexer):
    indexer.add_documents(load_document(FIXTURES / "sample.txt"))
    indexer.add_documents(load_document(FIXTURES / "sample.md"))
    total_before = indexer.total_chunks()

    deleted = indexer.delete_by_doc_name("sample.txt")
    assert deleted >= 1
    assert indexer.total_chunks() == total_before - deleted
    assert "sample.txt" not in indexer.list_docs()


def test_delete_nonexistent_returns_zero(indexer):
    indexer.add_documents(load_document(FIXTURES / "sample.md"))
    assert indexer.delete_by_doc_name("not_there.txt") == 0


def test_retriever_returns_relevant_chunks(indexer):
    indexer.add_documents(load_document(FIXTURES / "sample.md"))
    retriever = indexer.get_retriever(k=2)
    results = retriever.invoke("RAG 是什么")
    assert len(results) <= 2
    assert any("RAG" in r.page_content for r in results)


def test_persistence_across_instances(tmp_path):
    persist = tmp_path / "chroma"

    idx1 = Indexer(persist_dir=persist, device="cpu")
    idx1.add_documents(load_document(FIXTURES / "sample.txt"))
    n1 = idx1.total_chunks()

    idx2 = Indexer(persist_dir=persist, device="cpu")
    assert idx2.total_chunks() == n1
    assert "sample.txt" in idx2.list_docs()
```

- [ ] **Step 2: 运行测试验证失败**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run pytest tests/test_indexer.py -v
```
Expected: FAIL(`ModuleNotFoundError: No module named 'core.indexer'`)。

- [ ] **Step 3: 写 indexer.py 实现**

Create `/Users/gangliu/work/job-search/doc-qa-tool/core/indexer.py`:

```python
"""向量索引:切分 → embedding → Chroma 入库 / 删除 / 列表 / 检索。

Chroma 目录持久化,跨进程读取一致。
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"


class Indexer:
    """轻量包装 Chroma + bge-small-zh embedding + 文档级管理。"""

    def __init__(self, persist_dir: str | Path, device: str = "mps") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._embedding = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
        self._vstore = Chroma(
            persist_directory=str(self.persist_dir),
            embedding_function=self._embedding,
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", ". ", " ", ""],
        )

    def add_documents(self, docs: list[Document]) -> int:
        """切分后入库,返回新增 chunk 数。chunk metadata 含 doc_name + chunk_idx。"""
        chunks = self._splitter.split_documents(docs)
        for i, c in enumerate(chunks):
            c.metadata.setdefault("doc_name", "unknown")
            c.metadata["chunk_idx"] = i
        if not chunks:
            return 0
        self._vstore.add_documents(chunks)
        return len(chunks)

    def delete_by_doc_name(self, doc_name: str) -> int:
        """删除某文档的所有 chunk,返回删除数。"""
        col = self._vstore.get(where={"doc_name": doc_name})
        ids = col.get("ids", [])
        if not ids:
            return 0
        self._vstore.delete(ids=ids)
        return len(ids)

    def list_docs(self) -> dict[str, int]:
        """{doc_name: chunk_count}"""
        col = self._vstore.get()
        names = [m.get("doc_name", "unknown") for m in col.get("metadatas", [])]
        return dict(Counter(names))

    def total_chunks(self) -> int:
        return len(self._vstore.get().get("ids", []))

    def get_retriever(self, k: int = 3):
        return self._vstore.as_retriever(search_kwargs={"k": k})
```

- [ ] **Step 4: 运行测试验证通过**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run pytest tests/test_indexer.py -v
```
Expected: 6 个测试全部 PASS(首次跑会下载 bge 模型 ~100 MB,可能耗时 30-60 秒)。

- [ ] **Step 5: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add core/indexer.py tests/test_indexer.py
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "feat(indexer): 切分 + bge embedding + Chroma 入库/删除/检索"
```

---

## Phase 2: Day 2 — 问答 chain + Streamlit UI(同步版)

### Task 4: qa.py — 同步问答 chain

**Files:**
- Create: `core/qa.py`
- Create: `tests/test_qa.py`

**Interfaces:**
- Consumes:
  - `Indexer.get_retriever(k)` from Task 3
  - `ChatZhipuAI` from `langchain_community.chat_models`
- Produces:
  - `class QAEngine`
  - `QAEngine(retriever, llm=None)` —— llm 默认用 GLM-4-Flash
  - `QAEngine.answer(question: str) -> dict` —— 返回 `{"answer": str, "sources": list[dict]}`
  - `sources` 元素 schema:`{"doc_name": str, "chunk_idx": int, "snippet": str}`(snippet 截断到 200 字符)
  - `PROMPT_TEMPLATE: str` —— 模块常量,供测试与调试用

- [ ] **Step 1: 写失败测试**

Create `/Users/gangliu/work/job-search/doc-qa-tool/tests/test_qa.py`:

```python
"""qa.py 单元测试。LLM 用 FakeListLLM 避免真实调用。"""
from pathlib import Path

import pytest
from langchain_community.llms.fake import FakeListLLM

from core.indexer import Indexer
from core.loader import load_document
from core.qa import QAEngine, PROMPT_TEMPLATE

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def populated_indexer(tmp_path):
    idx = Indexer(persist_dir=tmp_path / "chroma", device="cpu")
    idx.add_documents(load_document(FIXTURES / "sample.md"))
    return idx


@pytest.fixture
def fake_llm():
    return FakeListLLM(responses=["RAG 是检索增强生成。"])


def test_prompt_template_has_required_placeholders():
    assert "{context}" in PROMPT_TEMPLATE
    assert "{question}" in PROMPT_TEMPLATE


def test_answer_returns_dict_with_answer_and_sources(populated_indexer, fake_llm):
    qa = QAEngine(retriever=populated_indexer.get_retriever(k=2), llm=fake_llm)
    result = qa.answer("RAG 是什么")
    assert isinstance(result, dict)
    assert "answer" in result
    assert "sources" in result
    assert result["answer"] == "RAG 是检索增强生成。"


def test_sources_schema(populated_indexer, fake_llm):
    qa = QAEngine(retriever=populated_indexer.get_retriever(k=2), llm=fake_llm)
    result = qa.answer("RAG 是什么")
    assert len(result["sources"]) >= 1
    for s in result["sources"]:
        assert "doc_name" in s
        assert "chunk_idx" in s
        assert "snippet" in s
        assert len(s["snippet"]) <= 200


def test_no_sources_when_retriever_empty(tmp_path, fake_llm):
    empty_idx = Indexer(persist_dir=tmp_path / "chroma_empty", device="cpu")
    qa = QAEngine(retriever=empty_idx.get_retriever(k=3), llm=fake_llm)
    result = qa.answer("anything")
    assert result["sources"] == []
```

- [ ] **Step 2: 运行测试验证失败**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run pytest tests/test_qa.py -v
```
Expected: FAIL(`ModuleNotFoundError: No module named 'core.qa'`)。

- [ ] **Step 3: 写 qa.py 实现**

Create `/Users/gangliu/work/job-search/doc-qa-tool/core/qa.py`:

```python
"""问答 chain:检索 → 拼 context → LLM 生成 → 返回 {answer, sources}。

LLM 默认用智谱 GLM-4-Flash;测试时可注入 FakeListLLM。
"""
from __future__ import annotations

import os

from langchain_core.documents import Document
from langchain_core.language_models import BaseLanguageModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

PROMPT_TEMPLATE = """你是文档问答助手。请基于下面的文档片段,用中文回答用户问题。

要求:
1. 简洁(3-5 句话),不要瞎编
2. 末尾按编号列引用来源
3. 如果文档里没有答案,直接说"未在已索引文档中找到相关内容"

---
文档片段:
{context}
---

问题: {question}

答案:"""


def _default_llm() -> BaseLanguageModel:
    from langchain_community.chat_models import ChatZhipuAI

    return ChatZhipuAI(
        model="glm-4-flash",
        temperature=0.1,
        max_tokens=600,
        api_key=os.getenv("ZHIPUAI_API_KEY"),
    )


def _format_context(docs: list[Document]) -> str:
    if not docs:
        return "(无相关文档片段)"
    return "\n\n---\n\n".join(
        f"[来源 {i + 1}: {d.metadata.get('doc_name', 'unknown')} · "
        f"chunk {d.metadata.get('chunk_idx', '?')}]\n{d.page_content}"
        for i, d in enumerate(docs)
    )


def _format_source(d: Document) -> dict:
    snippet = d.page_content.replace("\n", " ")[:200]
    return {
        "doc_name": d.metadata.get("doc_name", "unknown"),
        "chunk_idx": d.metadata.get("chunk_idx", -1),
        "snippet": snippet,
    }


class QAEngine:
    """文档问答 engine。retriever + llm 注入,便于测试。"""

    def __init__(self, retriever, llm: BaseLanguageModel | None = None) -> None:
        self._retriever = retriever
        self._llm = llm or _default_llm()
        self._prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    def answer(self, question: str) -> dict:
        docs: list[Document] = self._retriever.invoke(question)
        sources = [_format_source(d) for d in docs]
        chain: Runnable = self._prompt | self._llm | StrOutputParser()
        answer_text = chain.invoke(
            {"context": _format_context(docs), "question": question}
        )
        return {"answer": answer_text, "sources": sources}
```

- [ ] **Step 4: 运行测试验证通过**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run pytest tests/test_qa.py -v
```
Expected: 4 个测试全部 PASS。

- [ ] **Step 5: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add core/qa.py tests/test_qa.py
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "feat(qa): 同步问答 chain,返回 answer + sources"
```

---

### Task 5: app.py — 基础 Streamlit UI(同步版)

**Files:**
- Create: `app.py`
- Create: `data/examples/.gitkeep`(占位,Task 8 才填示例文档)

**Interfaces:**
- Consumes: `core.loader.load_document`, `core.indexer.Indexer`, `core.qa.QAEngine`
- Produces: 可运行的 Streamlit 应用,布局对应 spec §6

> 说明:Streamlit 部分不写单元测试(框架特性使然),用手测 + Task 14 截图当验收依据。

- [ ] **Step 1: 写 app.py 基础结构**

Create `/Users/gangliu/work/job-search/doc-qa-tool/app.py`:

```python
"""doc-qa-tool Streamlit 主入口(同步版,Day 2)。

Day 3 加流式输出 + 删除 + 重建索引。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from werkzeug.utils import secure_filename

from core.indexer import Indexer
from core.loader import SUPPORTED_EXTENSIONS, load_document
from core.qa import QAEngine

load_dotenv()

PERSIST_DIR = Path(__file__).parent / "data" / "chroma_db"
EXAMPLES_DIR = Path(__file__).parent / "data" / "examples"
DEVICE = os.getenv("EMBED_DEVICE", "mps")


@st.cache_resource
def get_indexer() -> Indexer:
    return Indexer(persist_dir=PERSIST_DIR, device=DEVICE)


@st.cache_resource
def get_qa(_indexer: Indexer) -> QAEngine:
    return QAEngine(retriever=_indexer.get_retriever(k=3))


def render_sidebar(indexer: Indexer) -> None:
    st.sidebar.header("文档库")

    uploaded = st.sidebar.file_uploader(
        "上传文档",
        type=[ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS],
        accept_multiple_files=False,
    )
    if uploaded is not None:
        _handle_upload(uploaded, indexer)

    st.sidebar.divider()
    docs = indexer.list_docs()
    if not docs:
        st.sidebar.info("当前未索引任何文档,请上传或查看 data/examples/。")
    else:
        st.sidebar.write("已索引文档:")
        for name, count in docs.items():
            st.sidebar.write(f"▸ {name}({count} chunk)")

    st.sidebar.divider()
    st.sidebar.write(f"状态: {len(docs)} 份文档 / {indexer.total_chunks()} 个 chunk")


def _handle_upload(uploaded, indexer: Indexer) -> None:
    safe_name = secure_filename(uploaded.name)
    with tempfile.NamedTemporaryFile(
        suffix=Path(safe_name).suffix, delete=False
    ) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = Path(tmp.name)
    try:
        docs = load_document(tmp_path)
        for d in docs:
            d.metadata["doc_name"] = safe_name
        added = indexer.add_documents(docs)
        st.sidebar.success(f"已入库 {safe_name}:{added} 个 chunk")
    finally:
        tmp_path.unlink(missing_ok=True)


def render_main(qa: QAEngine) -> None:
    st.title("doc-qa-tool · 本地化中文文档问答工具")

    question = st.text_input("提问", placeholder="例如:RAG 是什么?")
    if st.button("提问", type="primary") and question.strip():
        with st.spinner("思考中..."):
            result = qa.answer(question)
        st.subheader("答案")
        st.write(result["answer"])

        if result["sources"]:
            st.subheader("引用来源")
            for i, s in enumerate(result["sources"], 1):
                with st.expander(f"{i}. {s['doc_name']} · 第 {s['chunk_idx']} 段"):
                    st.text(s["snippet"])


def main() -> None:
    st.set_page_config(page_title="doc-qa-tool", layout="wide")
    indexer = get_indexer()
    qa = get_qa(indexer)
    render_sidebar(indexer)
    render_main(qa)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 创建 examples 占位**

Run:
```bash
mkdir -p /Users/gangliu/work/job-search/doc-qa-tool/data/examples
touch /Users/gangliu/work/job-search/doc-qa-tool/data/examples/.gitkeep
```

- [ ] **Step 3: 手动启动验证**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
cp .env.example .env  # 填入 ZHIPUAI_API_KEY
uv run streamlit run app.py
```

Expected:
- 浏览器自动打开 `http://localhost:8501`
- 侧栏显示"当前未索引任何文档"
- 上传 `tests/fixtures/sample.md` → sidebar 出现"sample.md(1 chunk)"
- 输入"RAG 是什么" → 主区域出现答案 + 引用展开框

按 Ctrl+C 停服务。

- [ ] **Step 4: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add app.py data/examples/.gitkeep
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "feat(app): Streamlit 基础 UI(同步版上传+问答+引用)"
```

---

## Phase 3: Day 3 — 流式输出 + 文档管理

### Task 6: qa.py 流式输出 + app.py 接入

**Files:**
- Modify: `core/qa.py`(加 `answer_stream`)
- Modify: `tests/test_qa.py`(加 stream 测试)
- Modify: `app.py:74-92`(`render_main`,改用 `st.write_stream`)

**Interfaces:**
- Produces:
  - `QAEngine.answer_stream(question: str) -> tuple[Iterator[str], list[dict]]`
  - 先同步检索拿 sources,再返回 stream generator

- [ ] **Step 1: 写失败测试**

Append to `/Users/gangliu/work/job-search/doc-qa-tool/tests/test_qa.py`:

```python
def test_answer_stream_yields_strings(populated_indexer, fake_llm):
    qa = QAEngine(retriever=populated_indexer.get_retriever(k=2), llm=fake_llm)
    stream, sources = qa.answer_stream("RAG 是什么")
    chunks = list(stream)
    assert len(chunks) >= 1
    assert "".join(chunks) == "RAG 是检索增强生成。"
    assert len(sources) >= 1
    assert "doc_name" in sources[0]
```

- [ ] **Step 2: 运行测试验证失败**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run pytest tests/test_qa.py::test_answer_stream_yields_strings -v
```
Expected: FAIL(`AttributeError: 'QAEngine' object has no attribute 'answer_stream'`)。

- [ ] **Step 3: 在 qa.py 加 answer_stream**

Append to `/Users/gangliu/work/job-search/doc-qa-tool/core/qa.py`(在 `QAEngine` 类内):

```python
    def answer_stream(self, question: str):
        """流式版本。先同步拿 sources,再返回 LCEL stream generator + sources。"""
        from typing import Iterator

        docs: list[Document] = self._retriever.invoke(question)
        sources = [_format_source(d) for d in docs]
        chain: Runnable = self._prompt | self._llm | StrOutputParser()
        stream: Iterator[str] = chain.stream(
            {"context": _format_context(docs), "question": question}
        )
        return stream, sources
```

- [ ] **Step 4: 运行测试验证通过**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run pytest tests/test_qa.py -v
```
Expected: 5 个测试全部 PASS。

- [ ] **Step 5: 改 app.py 用流式输出**

Modify `/Users/gangliu/work/job-search/doc-qa-tool/app.py` 的 `render_main` 函数:

把:
```python
    if st.button("提问", type="primary") and question.strip():
        with st.spinner("思考中..."):
            result = qa.answer(question)
        st.subheader("答案")
        st.write(result["answer"])

        if result["sources"]:
            st.subheader("引用来源")
            for i, s in enumerate(result["sources"], 1):
                with st.expander(f"{i}. {s['doc_name']} · 第 {s['chunk_idx']} 段"):
                    st.text(s["snippet"])
```

改成:
```python
    if st.button("提问", type="primary") and question.strip():
        with st.spinner("检索中..."):
            stream, sources = qa.answer_stream(question)

        st.subheader("答案")
        st.write_stream(stream)

        if sources:
            st.subheader("引用来源")
            for i, s in enumerate(sources, 1):
                with st.expander(f"{i}. {s['doc_name']} · 第 {s['chunk_idx']} 段"):
                    st.text(s["snippet"])
```

- [ ] **Step 6: 手动验证流式效果**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run streamlit run app.py
```

Expected: 提问后,答案逐字打出(打字机效果);引用紧随其后。

- [ ] **Step 7: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add core/qa.py tests/test_qa.py app.py
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "feat(stream): qa 加 answer_stream + app 用 st.write_stream"
```

---

### Task 7: 文档删除 + 重建索引

**Files:**
- Modify: `app.py`(`render_sidebar` 加删除按钮 + 重建按钮)

**Interfaces:**
- Consumes:
  - `Indexer.delete_by_doc_name`(Task 3 已建)
  - `Indexer.list_docs`(Task 3 已建)
- Produces: 无新接口

> 说明:`indexer` 的删除能力 Task 3 已单测,本任务只是 UI 接入,主要靠手测。

- [ ] **Step 1: 改 render_sidebar 加删除按钮**

Modify `/Users/gangliu/work/job-search/doc-qa-tool/app.py` 的 `render_sidebar` 函数。

把:
```python
    else:
        st.sidebar.write("已索引文档:")
        for name, count in docs.items():
            st.sidebar.write(f"▸ {name}({count} chunk)")
```

改成:
```python
    else:
        st.sidebar.write("已索引文档:")
        for name, count in docs.items():
            col1, col2 = st.sidebar.columns([3, 1])
            col1.write(f"▸ {name}({count})")
            if col2.button("删除", key=f"del_{name}"):
                deleted = indexer.delete_by_doc_name(name)
                st.sidebar.success(f"已删除 {name}({deleted} chunk)")
                st.rerun()
```

- [ ] **Step 2: 加重建索引按钮**

在 `render_sidebar` 函数末尾(状态显示之前)插入:

```python
    st.sidebar.divider()
    if st.sidebar.button("🔄 重建索引(清空所有)"):
        _rebuild_index(indexer)
```

并在 `app.py` 顶层定义 `_rebuild_index`:

```python
import shutil

def _rebuild_index(indexer: Indexer) -> None:
    """清空 Chroma 目录,重新从 examples/ 建库。"""
    # 1. 清空向量库
    for name in list(indexer.list_docs().keys()):
        indexer.delete_by_doc_name(name)
    # 2. 重新加载 examples
    if EXAMPLES_DIR.exists():
        count = 0
        for ex in sorted(EXAMPLES_DIR.iterdir()):
            if ex.is_file() and ex.suffix.lower() in SUPPORTED_EXTENSIONS:
                docs = load_document(ex)
                count += indexer.add_documents(docs)
        st.sidebar.success(f"重建完成:{count} 个 chunk")
    else:
        st.sidebar.info("examples/ 不存在,已清空")
    st.rerun()
```

- [ ] **Step 3: 手动验证**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run streamlit run app.py
```

测试流程:
1. 上传 sample.md + sample.txt
2. 点 sample.md 旁的"删除" → 只剩 sample.txt
3. 点"重建索引" → 全清空(或加载 examples/)
4. 状态显示正确

- [ ] **Step 4: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add app.py
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "feat(app): 文档删除按钮 + 重建索引按钮"
```

---

## Phase 4: Day 4 — 默认示例 + 错误处理 + Dockerfile

### Task 8: 默认示例文档 + 启动自动建库

**Files:**
- Create: `data/examples/langchain_intro.md`(自写,~500 字)
- Create: `data/examples/docker_basics.md`(自写,~500 字)
- Create: `data/examples/python_packaging.md`(自写,~500 字)
- Modify: `app.py`(`get_indexer` 加首次启动自动建库)

**Interfaces:**
- Produces: 启动空库时自动加载 examples/

- [ ] **Step 1: 写 3 份示例文档**

Create `/Users/gangliu/work/job-search/doc-qa-tool/data/examples/langchain_intro.md`:

```markdown
# LangChain 简介

LangChain 是一个用于构建大语言模型(LLM)应用的开源框架。
它的核心抽象是 Runnable,通过 LCEL(LangChain Expression Language)
用管道符 `|` 把组件串成链。

## 核心组件

- LLM / ChatModel: 大语言模型抽象
- PromptTemplate: 模板化提示词
- Retriever: 文档检索器
- OutputParser: 输出解析器
- VectorStore: 向量数据库抽象(Chroma, FAISS, Milvus...)

## 典型 RAG 流程

1. 加载文档(loader)
2. 切分成 chunk(text splitter)
3. 向量化(embedding model)
4. 存入向量库(vector store)
5. 检索 + 拼 prompt + 调 LLM(LCEL chain)

## 为什么用 LCEL

- 链路可读,组件可替换
- 原生支持流式(stream)、批处理(batch)、异步(async)
- 与 LangSmith 集成,自带追踪与调试
```

Create `/Users/gangliu/work/job-search/doc-qa-tool/data/examples/docker_basics.md`:

````markdown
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
````

Create `/Users/gangliu/work/job-search/doc-qa-tool/data/examples/python_packaging.md`:

```markdown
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
```

- [ ] **Step 2: 改 app.py 启动自动建库**

Modify `/Users/gangliu/work/job-search/doc-qa-tool/app.py` 的 `get_indexer` 函数:

把:
```python
@st.cache_resource
def get_indexer() -> Indexer:
    return Indexer(persist_dir=PERSIST_DIR, device=DEVICE)
```

改成:
```python
@st.cache_resource
def get_indexer() -> Indexer:
    idx = Indexer(persist_dir=PERSIST_DIR, device=DEVICE)
    # 首次启动:空库 + examples 有内容 → 自动建库
    if idx.total_chunks() == 0 and EXAMPLES_DIR.exists():
        for ex in sorted(EXAMPLES_DIR.iterdir()):
            if ex.is_file() and ex.suffix.lower() in SUPPORTED_EXTENSIONS:
                docs = load_document(ex)
                idx.add_documents(docs)
    return idx
```

- [ ] **Step 3: 删旧 Chroma 重新启动验证**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
rm -rf data/chroma_db
uv run streamlit run app.py
```

Expected:
- 启动后 sidebar 直接显示 3 个示例文档已索引
- 提问"什么是 uv?" → 答案引用 python_packaging.md
- 提问"Docker 怎么部署?" → 答案引用 docker_basics.md

- [ ] **Step 4: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add data/examples/ app.py
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "feat: 默认示例文档(3 份)+ 启动自动建库"
```

---

### Task 9: 错误处理 8 条边界

**Files:**
- Modify: `app.py`(`_handle_upload` + `render_main` + 全局异常包裹)
- Modify: `.streamlit/config.toml`(Create,设置 maxUploadSize)

**Interfaces:** 无新接口,加 try/except 保证 UI 不直接抛 traceback

- [ ] **Step 1: 创建 Streamlit 配置**

Create `/Users/gangliu/work/job-search/doc-qa-tool/.streamlit/config.toml`:

```toml
[server]
maxUploadSize = 10

[browser]
gatherUsageStats = false
```

- [ ] **Step 2: 强化 _handle_upload 错误处理**

Modify `/Users/gangliu/work/job-search/doc-qa-tool/app.py` 的 `_handle_upload` 函数:

把整个函数改成:
```python
def _handle_upload(uploaded, indexer: Indexer) -> None:
    safe_name = secure_filename(uploaded.name)
    if not safe_name:
        st.sidebar.error("文件名无效")
        return

    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        st.sidebar.error(
            f"不支持的格式: {ext}。仅支持 {sorted(SUPPORTED_EXTENSIONS)}"
        )
        return

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = Path(tmp.name)
    try:
        docs = load_document(tmp_path)
        for d in docs:
            d.metadata["doc_name"] = safe_name
        added = indexer.add_documents(docs)
        st.sidebar.success(f"已入库 {safe_name}:{added} 个 chunk")
    except Exception as exc:
        st.sidebar.error(f"解析或入库失败: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)
```

- [ ] **Step 3: 强化 render_main 错误处理**

Modify `render_main` 函数,把 `if st.button(...)` 整个块包成 try:

```python
    if st.button("提问", type="primary") and question.strip():
        try:
            with st.spinner("检索中..."):
                stream, sources = qa.answer_stream(question)

            st.subheader("答案")
            st.write_stream(stream)

            if sources:
                st.subheader("引用来源")
                for i, s in enumerate(sources, 1):
                    with st.expander(f"{i}. {s['doc_name']} · 第 {s['chunk_idx']} 段"):
                        st.text(s["snippet"])
            else:
                st.info("未检索到相关文档片段。")
        except Exception as exc:
            st.error(f"问答失败: {exc}。请检查 .env 中的 ZHIPUAI_API_KEY 或网络。")
```

- [ ] **Step 4: 改 main 加全局兜底**

Modify `main` 函数:

```python
def main() -> None:
    st.set_page_config(page_title="doc-qa-tool", layout="wide")
    try:
        indexer = get_indexer()
        qa = get_qa(indexer)
        render_sidebar(indexer)
        render_main(qa)
    except Exception as exc:
        st.error(f"启动失败: {exc}。请检查依赖与 .env。")
```

- [ ] **Step 5: 手动验证 8 条边界**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run streamlit run app.py
```

逐一测试:
1. 上传 .exe / .json → 友好 error "不支持的格式"
2. 上传 > 10MB 文件 → Streamlit 自带提示拒绝
3. 清空 .env 的 ZHIPUAI_API_KEY → 提问后红条 "LLM 调用失败"
4. 上传一个空 .txt → 入库 0 chunk,不崩
5. 上传中文文件名 PDF → 入库成功(secure_filename 留汉字)
6. 删除文档时点多次按钮 → 不崩
7. 空库时提问 → "未检索到相关文档片段"
8. 重建索引按钮多点几次 → 不崩

- [ ] **Step 6: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add app.py .streamlit/config.toml
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "feat: 错误处理 8 条 + Streamlit upload 10MB 限制"
```

---

### Task 10: Dockerfile + requirements.txt

**Files:**
- Create: `Dockerfile`
- Create: `requirements.txt`
- Create: `.dockerignore`

**Interfaces:** 产出可 `docker build` + `docker run` 的镜像

- [ ] **Step 1: 生成 requirements.txt**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv export --no-dev --no-emit-project --no-hashes -o requirements.txt
```

Expected: 生成 `requirements.txt`,不含 dev 依赖、不含本项目。

- [ ] **Step 2: 写 Dockerfile**

Create `/Users/gangliu/work/job-search/doc-qa-tool/Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# 系统依赖(中文字体 + 编译工具,bge sentence-transformers 需要)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖清单并预装,利用 Docker 层缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 预下载 bge embedding 模型(避免首次启动慢)
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('BAAI/bge-small-zh-v1.5')"

# 复制源码
COPY app.py ./
COPY core/ ./core/
COPY data/examples/ ./data/examples/
COPY .streamlit/ ./.streamlit/

# 默认 cpu 推理
ENV EMBED_DEVICE=cpu

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
```

- [ ] **Step 3: 写 .dockerignore**

Create `/Users/gangliu/work/job-search/doc-qa-tool/.dockerignore`:

```
.git/
.venv/
__pycache__/
*.pyc
tests/
docs/
data/chroma_db/
.env
.env.local
.DS_Store
```

- [ ] **Step 4: 本地构建并验证**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
docker build -t doc-qa-tool:dev .
```

Expected: 构建成功,镜像大小 < 4GB。

Run:
```bash
docker run --rm -p 8501:8501 \
  -e ZHIPUAI_API_KEY="<your_key>" \
  doc-qa-tool:dev
```

Expected:
- 浏览器打开 `http://localhost:8501`
- sidebar 显示 3 个示例文档已索引
- 提问可正常流式响应

按 Ctrl+C 停容器。

- [ ] **Step 5: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add Dockerfile .dockerignore requirements.txt
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "feat: Dockerfile 单容器,预下载 bge 模型,一键 docker run"
```

---

## Phase 5: Day 5 — 配套文档 + 演示与 GitHub

### Task 11: README.md

**Files:** Create `README.md`(< 1 页 A4)

**Interfaces:** 无

- [ ] **Step 1: 写 README**

Create `/Users/gangliu/work/job-search/doc-qa-tool/README.md`:

````markdown
# doc-qa-tool

> 面向研究员的本地化中文文档问答工具。上传 PDF/TXT/MD/DOCX,自动建索引,自然语言提问,答案带文档名 + 段落引用。

![demo screenshot](docs/screenshot.png)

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
````

- [ ] **Step 2: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add README.md
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "docs: README 项目简介 + 快速启动 + 未来增强"
```

---

### Task 12: USER_GUIDE.md(给研究员)

**Files:** Create `docs/USER_GUIDE.md`(< 1 页 A4)

- [ ] **Step 1: 写 USER_GUIDE**

Create `/Users/gangliu/work/job-search/doc-qa-tool/docs/USER_GUIDE.md`:

````markdown
# 使用手册

> 给研究员的操作手册:5 分钟上手 doc-qa-tool。

## 启动后看到什么

打开浏览器 `http://localhost:8501`,会看到:

- **左侧栏**:文档库管理(上传、列表、删除、重建)
- **主区域**:问答输入框 + 答案输出 + 引用展示

第一次启动会自动加载 3 份示例文档(LangChain / Docker / Python 打包),
直接就能提问试用。

## 怎么上传文档

1. 点左侧栏"上传文档"按钮
2. 选择文件(支持 `.pdf` `.txt` `.md` `.docx`,单文件 ≤ 10 MB)
3. 等待"已入库 xxx:N 个 chunk"提示
4. 文档自动出现在"已索引文档"列表里

## 怎么提问

1. 在主区域输入框写问题(支持中英文,推荐中文)
2. 点"提问"
3. 答案会**逐字流式输出**(打字机效果)
4. 下方"引用来源"可展开看原文片段

## 怎么管理文档

- **删除单份**:点文档旁的"删除"按钮
- **清空 + 重建示例**:点"🔄 重建索引"(会清空所有,重新加载 examples/)

## 常见问题

**Q: 答得不准怎么办?**
A: 试试用更具体的关键词重新提问。当前版本是单轮 QA,不支持"再具体一点"这种追问。

**Q: 上传后提示"解析失败"?**
A: 文档可能是扫描版 PDF(图片)或编码异常。可以先转成 TXT 再上传。

**Q: 提示"LLM 调用失败"?**
A: 检查 `.env` 里的 `ZHIPUAI_API_KEY` 是否正确,或网络是否通。

**Q: 想换 LLM?**
A: 见 [DEPLOY.md](DEPLOY.md) "切换 LLM" 一节。

**Q: 想加新功能(多轮对话 / 用户隔离 / 更准的检索)?**
A: 见 README 的"未来增强"一节,这些是 v2 的事。
````

- [ ] **Step 2: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add docs/USER_GUIDE.md
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "docs: USER_GUIDE 给研究员的 5 分钟上手手册"
```

---

### Task 13: DEPLOY.md(给运维)

**Files:** Create `docs/DEPLOY.md`(< 1 页 A4)

- [ ] **Step 1: 写 DEPLOY**

Create `/Users/gangliu/work/job-search/doc-qa-tool/docs/DEPLOY.md`:

````markdown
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

3. **bge 模型已预装在镜像里**(见 Dockerfile),无需联网。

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
````

- [ ] **Step 2: Commit**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add docs/DEPLOY.md
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "docs: DEPLOY 给运维的部署+维护手册"
```

---

### Task 14: 演示截图 + 推 GitHub

**Files:**
- Create: `docs/screenshot.png`(浏览器截图)
- 远程: GitHub 新建 public 仓 `jokers200/doc-qa-tool`

**Interfaces:** 无

- [ ] **Step 1: 启动 demo 截图**

Run:
```bash
cd /Users/gangliu/work/job-search/doc-qa-tool
uv run streamlit run app.py
```

操作:
1. 浏览器打开 `http://localhost:8501`
2. 提问"什么是 LCEL?",等流式输出完成
3. 展开 1-2 个引用源
4. 截图:`Cmd+Shift+4 + Space` → 选窗口
5. 保存为 `/Users/gangliu/work/job-search/doc-qa-tool/docs/screenshot.png`

按 Ctrl+C 停服务。

- [ ] **Step 2: GitHub 建 public 仓**

Run:
```bash
gh repo create jokers200/doc-qa-tool \
  --public \
  --description "Local Chinese document QA tool for researchers (GLM + bge + Chroma + Streamlit)" \
  --source=/Users/gangliu/work/job-search/doc-qa-tool \
  --remote=origin
```

Expected: 创建成功,远程 `origin` 已设置。

- [ ] **Step 3: 推代码**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool add docs/screenshot.png
git -C /Users/gangliu/work/job-search/doc-qa-tool commit -m "docs: 演示截图"
git -C /Users/gangliu/work/job-search/doc-qa-tool branch -M main
git -C /Users/gangliu/work/job-search/doc-qa-tool push -u origin main
```

Expected: 推送成功,GitHub 上可访问 `https://github.com/jokers200/doc-qa-tool`。

- [ ] **Step 4: 最终验收清单**

逐条勾选:
- [ ] 启动后 5 秒内 UI 就绪
- [ ] 上传 < 10 页 PDF 在 30 秒内入库
- [ ] 提问后 5 秒内开始流式输出
- [ ] 答案带至少 1 个引用源
- [ ] 删除文档后再问相关问题,不再返回该文档
- [ ] `docker build` + `docker run` 一键启动可跑
- [ ] README + USER_GUIDE + DEPLOY 三份齐全
- [ ] 错误场景 8 条全部有友好 UI 提示

- [ ] **Step 5: Commit + push 最终状态**

```bash
git -C /Users/gangliu/work/job-search/doc-qa-tool log --oneline
git -C /Users/gangliu/work/job-search/doc-qa-tool push
```

Expected: GitHub 主分支与本地同步。

---

## 完成后下一步

实施完成后:
1. 更新 RESUME.md 的"项目经历"段,把旧 demo 主推位换成 doc-qa-tool
2. 更新求职目标池表(TIANJIN_JOB_TARGETS.md),工生所岗位投递时 demo URL 用新地址
3. 不修改旧 demo(zkbio-rag-demo),作为存档保留
