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
