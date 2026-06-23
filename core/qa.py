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
