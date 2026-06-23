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
    idx = Indexer(persist_dir=PERSIST_DIR, device=DEVICE)
    # 首次启动:空库 + examples 有内容 → 自动建库
    if idx.total_chunks() == 0 and EXAMPLES_DIR.exists():
        for ex in sorted(EXAMPLES_DIR.iterdir()):
            if ex.is_file() and ex.suffix.lower() in SUPPORTED_EXTENSIONS:
                docs = load_document(ex)
                idx.add_documents(docs)
    return idx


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
        last_id = st.session_state.get("last_uploaded_id")
        if uploaded.file_id != last_id:
            _handle_upload(uploaded, indexer)
            st.session_state["last_uploaded_id"] = uploaded.file_id

    st.sidebar.divider()
    docs = indexer.list_docs()
    if not docs:
        st.sidebar.info("当前未索引任何文档,请上传或查看 data/examples/。")
    else:
        st.sidebar.write("已索引文档:")
        for name, count in docs.items():
            col1, col2 = st.sidebar.columns([3, 1])
            col1.write(f"▸ {name}({count})")
            if col2.button("删除", key=f"del_{name}"):
                deleted = indexer.delete_by_doc_name(name)
                st.sidebar.success(f"已删除 {name}({deleted} chunk)")
                st.rerun()

    st.sidebar.divider()
    if st.sidebar.button("🔄 重建索引(清空所有)", key="rebuild_index"):
        _rebuild_index(indexer)

    st.sidebar.write(f"状态: {len(docs)} 份文档 / {indexer.total_chunks()} 个 chunk")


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


def render_main(qa: QAEngine) -> None:
    st.title("doc-qa-tool · 本地化中文文档问答工具")

    question = st.text_input("提问", placeholder="例如:RAG 是什么?")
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


def main() -> None:
    st.set_page_config(page_title="doc-qa-tool", layout="wide")
    try:
        indexer = get_indexer()
        qa = get_qa(indexer)
        render_sidebar(indexer)
        render_main(qa)
    except Exception as exc:
        st.error(f"启动失败: {exc}。请检查依赖与 .env。")


if __name__ == "__main__":
    main()
