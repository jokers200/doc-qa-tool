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
