"""LLM chain module using Groq as the provider.

Build a RAG chain via the pipe (``|``) operator::

    prompt | llm | output_parser

The chain is assembled in :func:`build_rag_chain` and returns a plain
``str`` answer given a *question*, a *context* string, and a *total_docs*
count (used by the structured CapEx extraction system prompt).

Usage example
-------------
>>> from retrieval_pipeline.config import PipelineConfig
>>> from retrieval_pipeline.llm.chain import build_rag_chain
>>> chain = build_rag_chain(PipelineConfig())
>>> result = chain.invoke({"question": "...", "context": "...", "total_docs": 2})
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from loguru import logger

from src.retrieval_pipeline.config import PipelineConfig
from src.retrieval_pipeline.llm.prompts import RAG_PROMPT


def format_docs(docs: list[Document], *, group_by_source: bool = False) -> str:
    """Concatenate document page content into a single context string.

    Parameters
    ----------
    docs : list[Document]
        Retrieved document chunks.
    group_by_source : bool
        When ``True``, chunks are grouped by ``source_file`` metadata and
        separated by document headers.  When ``False`` (default), chunks
        are joined with a horizontal rule.

    Returns
    -------
    str
        Formatted context string.
    """
    if not docs:
        logger.warning("format_docs | called with empty docs list — returning empty string")
        return ""

    if not group_by_source:
        return "\n\n---\n\n".join(d.page_content for d in docs)

    from collections import defaultdict

    by_doc: dict[str, list[Document]] = defaultdict(list)
    for doc in docs:
        key = doc.metadata.get("source_file", "unknown")
        by_doc[key].append(doc)

    parts: list[str] = []
    for source_file, chunks in by_doc.items():
        parts.append(f"=== Document: {source_file} ===")
        for chunk in chunks:
            chunk_type = chunk.metadata.get("chunk_type", "text").upper()
            page = chunk.metadata.get("page", "?")
            parts.append(f"[{chunk_type} | page {page}]\n{chunk.page_content}")

    return "\n\n".join(parts)


def build_rag_chain(config: PipelineConfig | None = None) -> Runnable:
    """Build and return the RAG chain using the pipe operator.

    Chain shape::

        ChatPromptTemplate | ChatGroq | StrOutputParser

    Parameters
    ----------
    config : PipelineConfig | None
        Pipeline configuration. If ``None``, a default instance is used.

    Returns
    -------
    Runnable
        A LangChain runnable that accepts:
        - ``"question"``: str
        - ``"context"``: str
        - ``"total_docs"``: int  (number of source documents in context)

    Raises
    ------
    ValueError
        If ``GROQ_API_KEY`` is not set.
    """
    cfg = config or PipelineConfig()

    if not cfg.groq_api_key:
        msg = (
            "GROQ_API_KEY is not set. "
            "Add it to your .env file or export it as an environment variable."
        )
        raise ValueError(msg)

    logger.debug(
        "build_rag_chain | model='{}' max_tokens={} temperature={}",
        cfg.groq_model,
        cfg.llm_max_tokens,
        cfg.llm_temperature,
    )

    llm = ChatGroq(
        model=cfg.groq_model,
        api_key=cfg.groq_api_key,
        max_tokens=cfg.llm_max_tokens,
        temperature=cfg.llm_temperature,
    )

    chain: Runnable = RAG_PROMPT | llm | StrOutputParser()

    logger.info(
        "RAG chain built | prompt | ChatGroq('{}') | StrOutputParser",
        cfg.groq_model,
    )
    return chain


def answer(
    question: str,
    docs: list[Document],
    chain: Runnable | None = None,
    config: PipelineConfig | None = None,
) -> str:
    """Return an LLM answer for *question* grounded in *docs*.

    Parameters
    ----------
    question : str
        The user's question.
    docs : list[Document]
        Pre-retrieved document chunks.
    chain : Runnable | None
        Pre-built RAG chain. When provided, ``config`` is ignored.
    config : PipelineConfig | None
        Optional config used to build a chain when *chain* is ``None``.

    Returns
    -------
    str
        The LLM-generated answer.
    """
    rag_chain = chain or build_rag_chain(config)
    context_str = format_docs(docs, group_by_source=True)

    from collections import defaultdict
    by_doc: dict = defaultdict(list)
    for doc in docs:
        by_doc[doc.metadata.get("source_file", "unknown")].append(doc)
    total_docs = len(by_doc)

    logger.debug(
        "answer | question='{}' | doc_count={} | sources={} | context_length={} chars",
        question,
        len(docs),
        total_docs,
        len(context_str),
    )

    if not docs:
        logger.warning(
            "answer | no docs provided — LLM will have no context for question='{}'",
            question,
        )

    result: str = rag_chain.invoke({
        "question": question,
        "context": context_str,
        "total_docs": total_docs,
    })
    logger.success("answer | answer generated | preview='{}'", result[:120])
    return result