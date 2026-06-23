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


def test_answer_stream_yields_strings(populated_indexer, fake_llm):
    qa = QAEngine(retriever=populated_indexer.get_retriever(k=2), llm=fake_llm)
    stream, sources = qa.answer_stream("RAG 是什么")
    chunks = list(stream)
    assert len(chunks) >= 1
    assert "".join(chunks) == "RAG 是检索增强生成。"
    assert len(sources) >= 1
    assert "doc_name" in sources[0]
