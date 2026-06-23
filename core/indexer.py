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
