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
