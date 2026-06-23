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
    ext = path.suffix.lower()
    # Check extension first (fail-fast on format validation before disk I/O)
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"不支持的文件格式: {ext}。支持: {SUPPORTED_EXTENSIONS}")

    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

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
