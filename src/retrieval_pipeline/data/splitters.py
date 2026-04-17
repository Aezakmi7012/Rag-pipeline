"""Document splitting and chunking module.

Implements a dual-track strategy:

* **Text chunks**: markdown-header-aware splitting plus recursive splitting
  with larger overlap to preserve mine-name/CapEx relationships.
* **Table chunks**: table documents are kept whole whenever possible and only
  split on row boundaries when they exceed size limits.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from loguru import logger

from src.retrieval_pipeline.config import CHUNK_OVERLAP, CHUNK_SIZE

_TABLE_CHUNK_SIZE_FLOOR = 2000
_TABLE_CHUNK_SIZE_MULTIPLIER = 2
_TABLE_OVERLAP_CAP = 200


class DocumentSplitter:
    """Split documents into retrieval-ready chunks.

    Parameters
    ----------
    chunk_size : int
        Maximum character count per text chunk.
    chunk_overlap : int
        Overlap in characters between consecutive text chunks.
    table_chunk_size : int | None
        Maximum table chunk size. Defaults to max(chunk_size * 2, 2000).
    table_chunk_overlap : int | None
        Overlap for large table splitting. Defaults to min(chunk_overlap, 200).
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
        table_chunk_size: int | None = None,
        table_chunk_overlap: int | None = None,
    ) -> None:
        """Initialise chunking parameters."""
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.table_chunk_size = table_chunk_size or max(
            chunk_size * _TABLE_CHUNK_SIZE_MULTIPLIER,
            _TABLE_CHUNK_SIZE_FLOOR,
        )
        self.table_chunk_overlap = table_chunk_overlap or min(chunk_overlap, _TABLE_OVERLAP_CAP)

        logger.debug(
            "DocumentSplitter init | text_size={} text_overlap={} table_size={} table_overlap={}",
            self.chunk_size,
            self.chunk_overlap,
            self.table_chunk_size,
            self.table_chunk_overlap,
        )

    def split(self, docs: list[Document]) -> list[Document]:
        """Split *docs* into retrieval-ready chunks.

        Parameters
        ----------
        docs : list[Document]
            Source documents with metadata from :class:`DocumentLoader`.

        Returns
        -------
        list[Document]
            Chunked documents with contextual source headers prepended.
        """
        if not docs:
            return []

        text_docs = [doc for doc in docs if self._content_type(doc) != "table"]
        table_docs = [doc for doc in docs if self._content_type(doc) == "table"]

        logger.debug(
            "Splitting {} doc(s): {} text + {} table.",
            len(docs),
            len(text_docs),
            len(table_docs),
        )

        text_chunks = self._split_text_docs(text_docs)
        table_chunks = self._split_table_docs(table_docs)

        combined = text_chunks + table_chunks
        final_chunks = [self._prepend_context_header(chunk) for chunk in combined if chunk.page_content.strip()]

        logger.info(
            "Splitting complete: {} chunk(s) total ({} text, {} table).",
            len(final_chunks),
            len(text_chunks),
            len(table_chunks),
        )
        return final_chunks

    def _split_text_docs(self, docs: list[Document]) -> list[Document]:
        """Split narrative text with markdown-aware section boundaries."""
        if not docs:
            return []

        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
            strip_headers=False,
        )
        recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        text_chunks: list[Document] = []
        for doc in docs:
            metadata = {
                **doc.metadata,
                "content_type": "text",
                "chunk_type": "text",
            }
            md_chunks = header_splitter.split_text(doc.page_content)
            for md_chunk in md_chunks:
                md_chunk.metadata = {**metadata, **md_chunk.metadata}

            text_chunks.extend(recursive_splitter.split_documents(md_chunks))

        return text_chunks

    def _split_table_docs(self, docs: list[Document]) -> list[Document]:
        """Keep table chunks intact unless they exceed the table chunk limit."""
        if not docs:
            return []

        table_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.table_chunk_size,
            chunk_overlap=self.table_chunk_overlap,
            separators=["\n\n", "\n", " | ", " "],
        )

        table_chunks: list[Document] = []
        for doc in docs:
            metadata = {
                **doc.metadata,
                "content_type": "table",
                "chunk_type": "table",
            }
            base_doc = Document(page_content=doc.page_content, metadata=metadata)

            if len(base_doc.page_content) <= self.table_chunk_size:
                table_chunks.append(base_doc)
                continue

            split_docs = table_splitter.split_documents([base_doc])
            for split_doc in split_docs:
                split_doc.metadata = metadata
            table_chunks.extend(split_docs)

        return table_chunks

    @staticmethod
    def _content_type(doc: Document) -> str:
        """Return a normalized content type for routing to split strategy."""
        content_type = doc.metadata.get("content_type")
        if isinstance(content_type, str) and content_type:
            return content_type.lower()

        chunk_type = doc.metadata.get("chunk_type")
        if isinstance(chunk_type, str) and chunk_type:
            return chunk_type.lower()

        return "text"

    @staticmethod
    def _prepend_context_header(doc: Document) -> Document:
        """Prefix chunk text with compact source/page/type context."""
        source = doc.metadata.get("source_file") or doc.metadata.get("source") or "unknown"
        page = doc.metadata.get("page", "?")
        content_type = doc.metadata.get("content_type", "text")

        header = f"[Source: {source} | Page: {page} | Type: {content_type}]\n"
        if doc.page_content.startswith("[Source: "):
            return doc

        return Document(page_content=header + doc.page_content, metadata=doc.metadata)