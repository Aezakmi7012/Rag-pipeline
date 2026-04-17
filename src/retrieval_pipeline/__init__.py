"""Retrieval pipeline package.

Provides modular components for PDF loading, splitting,
vector storage, retrieval, reranking, and query routing.
"""

from __future__ import annotations

from src.retrieval_pipeline.agent.tools import get_retriever_tool
from src.retrieval_pipeline.cli.queries import AGENT_QUERIES, CHAIN_QUERIES, DISPLAY_QUERIES
from src.retrieval_pipeline.config import PipelineConfig
from src.retrieval_pipeline.data.loaders import DocumentLoader
from src.retrieval_pipeline.data.splitters import DocumentSplitter
from src.retrieval_pipeline.data.vectorstore import VectorStoreBuilder
from src.retrieval_pipeline.llm.chain import answer, build_rag_chain, format_docs
from src.retrieval_pipeline.llm.prompts import (
    AGENT_SYSTEM_PROMPT,
    RAG_PROMPT,
    RAG_SYSTEM_PROMPT,
)
from src.retrieval_pipeline.logging_config import setup_logging
from src.retrieval_pipeline.retrieval.display import ResultsDisplay
from src.retrieval_pipeline.retrieval.pipeline import RetrievalPipeline, build_capex_queries

__all__ = [
    "AGENT_QUERIES",
    "AGENT_SYSTEM_PROMPT",
    "CHAIN_QUERIES",
    "DISPLAY_QUERIES",
    "DocumentLoader",
    "DocumentSplitter",
    "PipelineConfig",
    "RAG_PROMPT",
    "RAG_SYSTEM_PROMPT",
    "ResultsDisplay",
    "RetrievalPipeline",
    "VectorStoreBuilder",
    "answer",
    "build_capex_queries",
    "build_rag_chain",
    "format_docs",
    "get_retriever_tool",
    "setup_logging",
]
