"""Retrieval and reranking pipeline module.

Provides :class:`RetrievalPipeline` combining:

* Bi-encoder retrieval from Chroma.
* Cross-encoder reranking for precision.
* Multi-query fan-out with CapEx synonym coverage.
* Table-targeted retrieval augmentation.
* Heuristic boosting for mine+CapEx co-occurrence.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_chroma import Chroma
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from loguru import logger

from src.retrieval_pipeline.config import DEVICE, RERANKER_MODEL, TOP_K, TOP_N

_BASE_CAPEX_QUERIES: list[str] = [
    "capital expenditure mine annual report",
    "capex sustaining capital growth capital",
    "project cost mine development investment",
    "infrastructure equipment spending mining",
    "property plant equipment additions mine",
    "capex breakdown mine by operation",
    "capital investment guidance million billion",
]

_DOLLAR_PATTERN = re.compile(r"\$[\d,]+(\.\d+)?\s*(million|billion|m\b|bn\b)", re.IGNORECASE)
_CAPEX_PATTERN = re.compile(
    r"capital expenditure|capex|cap-ex|sustaining capital|growth capital|mine development|project cost|capital investment",
    re.IGNORECASE,
)
_MINE_PATTERN = re.compile(
    r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+){0,3})\s(?:mine|project|operation|pit|plant)\b",
    re.IGNORECASE,
)


def build_capex_queries() -> list[str]:
    """Build the base set of retrieval queries for CapEx extraction."""
    seen: set[str] = set()
    unique: list[str] = []
    for query in _BASE_CAPEX_QUERIES:
        if query not in seen:
            seen.add(query)
            unique.append(query)

    logger.debug("Built {} retrieval queries.", len(unique))
    return unique


def _boost_score(doc: Document) -> float:
    """Return an additive relevance boost for financially dense chunks."""
    text = doc.page_content
    boost = 0.0

    has_dollar = bool(_DOLLAR_PATTERN.search(text))
    has_capex_term = bool(_CAPEX_PATTERN.search(text))
    has_mine_pattern = bool(_MINE_PATTERN.search(text))
    is_table = doc.metadata.get("content_type") == "table" or doc.metadata.get("chunk_type") == "table"

    if has_dollar:
        boost += 0.30
    if has_capex_term:
        boost += 0.20
    if is_table:
        boost += 0.20
    if has_mine_pattern and has_dollar:
        boost += 0.20

    return min(boost, 1.0)


def _dedup_key(doc: Document) -> tuple[Any, Any, Any, str]:
    """Build a stable de-duplication key for merged retrieval results."""
    metadata = doc.metadata or {}
    return (
        metadata.get("doc_id"),
        metadata.get("page"),
        metadata.get("table_index"),
        doc.page_content[:280],
    )


class RetrievalPipeline:
    """Bi-encoder retriever combined with a cross-encoder reranker."""

    def __init__(
        self,
        vectorstore: Chroma,
        reranker_model: str = RERANKER_MODEL,
        top_k: int = TOP_K,
        top_n: int = TOP_N,
        device: str = DEVICE,
    ) -> None:
        """Build the retrieval pipeline from *vectorstore*."""
        logger.debug(
            "RetrievalPipeline init | reranker='{}' top_k={} top_n={} device='{}'",
            reranker_model,
            top_k,
            top_n,
            device,
        )

        self.vectorstore = vectorstore
        self.top_k = top_k
        self.top_n = top_n

        self.base_retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )
        logger.debug("Base retriever ready | search_type=similarity | k={}", top_k)

        try:
            self.cross_encoder = HuggingFaceCrossEncoder(
                model_name=reranker_model,
                model_kwargs={"device": device},
            )
            logger.info("Cross-encoder loaded | model='{}'", reranker_model)
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to load cross-encoder '{}': {}", reranker_model, exc)
            raise

        compressor = CrossEncoderReranker(model=self.cross_encoder, top_n=top_n)
        self.compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=self.base_retriever,
        )

        logger.success(
            "RetrievalPipeline ready | bi-encoder top-{} -> cross-encoder rerank -> top-{}",
            top_k,
            top_n,
        )

    def retrieve(self, query: str) -> list[Document]:
        """Run the retrieve-then-rerank pipeline for a single query."""
        logger.debug("RetrievalPipeline.retrieve | query='{}'", query)
        docs: list[Document] = self.compression_retriever.invoke(query)

        if not docs:
            logger.warning("No documents returned for query='{}'", query)
            return []

        docs.sort(key=_boost_score, reverse=True)
        logger.info("{} doc(s) returned for query='{}'", len(docs), query)
        return docs

    def retrieve_multi(
        self,
        queries: list[str],
        *,
        deduplicate: bool = True,
    ) -> list[Document]:
        """Run multiple queries and return boosted, deduplicated chunks.

        For each query, this method merges:
        * Cross-encoder reranked general retrieval.
        * Table-only similarity retrieval.
        """
        if not queries:
            return []

        logger.info("retrieve_multi | {} queries", len(queries))

        seen: set[tuple[Any, Any, Any, str]] = set()
        results: list[Document] = []

        for query in queries:
            query_docs: list[Document] = []

            try:
                query_docs.extend(self.compression_retriever.invoke(query))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Reranked retrieval failed for query '{}': {}.", query, exc)

            try:
                table_docs = self.vectorstore.similarity_search(
                    query,
                    k=max(self.top_n, 4),
                    filter={"content_type": "table"},
                )
                query_docs.extend(table_docs)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Table retrieval failed for query '{}': {}.", query, exc)

            for doc in query_docs:
                key = _dedup_key(doc)
                if deduplicate and key in seen:
                    continue
                seen.add(key)
                results.append(doc)

        results.sort(key=_boost_score, reverse=True)

        cap = self.top_n * 3
        if len(results) > cap:
            logger.debug("Capping results from {} to {}.", len(results), cap)
            results = results[:cap]

        logger.success(
            "retrieve_multi complete | {} unique chunk(s) returned across {} queries.",
            len(results),
            len(queries),
        )
        return results