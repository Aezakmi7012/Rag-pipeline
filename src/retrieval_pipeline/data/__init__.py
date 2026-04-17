"""Data ingestion components for the retrieval pipeline.

Exposes the PDF directory loader, the dual-track document splitter,
and the Chroma vector store builder.
"""

from __future__ import annotations

from src.retrieval_pipeline.data.loaders import DocumentLoader
from src.retrieval_pipeline.data.splitters import DocumentSplitter
from src.retrieval_pipeline.data.vectorstore import VectorStoreBuilder

__all__ = [
    "DocumentLoader",
    "DocumentSplitter",
    "VectorStoreBuilder",
]