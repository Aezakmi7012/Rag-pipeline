"""Document loading module.

Loads PDF files from a directory using a hybrid parsing strategy tuned for
RAG on financial reports:

* **PyMuPDF4LLM** (primary) for markdown-preserving page text extraction.
* **PyPDFLoader** (fallback) when PyMuPDF4LLM is unavailable or fails.
* **pdfplumber** table pass to extract table chunks with row/column
  relationships preserved.

Each produced :class:`langchain_core.documents.Document` includes consistent
metadata used by downstream splitting and retrieval steps.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from loguru import logger


class DocumentLoader:
    """Load all PDF files from a directory using robust hybrid parsing."""

    def load_directory(self, directory: str) -> list[Document]:
        """Recursively load every PDF file found under *directory*.

        Parameters
        ----------
        directory : str
            Root directory to scan.

        Returns
        -------
        list[Document]
            All text and table documents produced from discovered PDFs.

        Raises
        ------
        FileNotFoundError
            If *directory* does not exist on disk.
        """
        root = Path(directory)
        if not root.exists():
            msg = f"Directory not found: {directory}"
            raise FileNotFoundError(msg)

        pdf_files = sorted(root.rglob("*.pdf"))
        if not pdf_files:
            logger.warning("No PDF files found under '{}'.", directory)
            return []

        logger.info("Found {} PDF file(s) under '{}'.", len(pdf_files), directory)

        all_docs: list[Document] = []
        for pdf_path in pdf_files:
            try:
                docs = self._load_pdf(pdf_path)
                text_count = sum(1 for d in docs if d.metadata.get("content_type") == "text")
                table_count = sum(1 for d in docs if d.metadata.get("content_type") == "table")
                all_docs.extend(docs)
                logger.success(
                    "[{}] {} doc(s) loaded ({} text, {} table).",
                    pdf_path.name,
                    len(docs),
                    text_count,
                    table_count,
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("[SKIP] {}: {}.", pdf_path.name, exc)

        logger.info(
            "Directory load complete: {} total doc(s) from {} PDF(s).",
            len(all_docs),
            len(pdf_files),
        )
        return all_docs

    def _load_pdf(self, path: Path) -> list[Document]:
        """Load one PDF into text and table documents with shared metadata."""
        identity = self._extract_doc_identity(path)
        text_docs = self._load_text(path, identity)
        table_docs = self._load_tables(path, identity)
        return text_docs + table_docs

    def _load_text(self, path: Path, identity: dict[str, str]) -> list[Document]:
        """Extract narrative text via PyMuPDF4LLM with a PyPDF fallback."""
        docs = self._load_text_with_pymupdf4llm(path)

        if not docs:
            docs = self._load_text_with_pypdf(path)

        normalised_docs: list[Document] = []
        for idx, doc in enumerate(docs, start=1):
            page_raw = doc.metadata.get("page", idx)
            page = self._normalise_page(page_raw, fallback=idx)
            metadata = {
                **doc.metadata,
                "source": str(path),
                "source_file": path.name,
                "doc_id": identity["doc_id"],
                "company": identity["company"],
                "report_year": identity["report_year"],
                "page": page,
                "chunk_type": "text",
                "content_type": "text",
                "detected_mines": "",
            }
            content = doc.page_content.strip()
            if content:
                normalised_docs.append(Document(page_content=content, metadata=metadata))

        return normalised_docs

    def _load_text_with_pymupdf4llm(self, path: Path) -> list[Document]:
        """Load markdown-like page chunks from PyMuPDF4LLM."""
        try:
            import pymupdf4llm
        except ImportError:
            logger.warning("pymupdf4llm not installed; text extraction fallback will be used.")
            return []

        try:
            parsed = self._call_pymupdf_to_markdown(pymupdf4llm, path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[{}] PyMuPDF4LLM failed: {}.", path.name, exc)
            return []

        docs: list[Document] = []
        if isinstance(parsed, str):
            text = parsed.strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": str(path), "page": 1}))
            logger.debug("[{}] PyMuPDF4LLM produced 1 merged markdown document.", path.name)
            return docs

        if isinstance(parsed, list):
            for idx, item in enumerate(parsed, start=1):
                text, page = self._extract_page_from_pymupdf_item(item, fallback_page=idx)
                if text.strip():
                    docs.append(Document(page_content=text.strip(), metadata={"source": str(path), "page": page}))

            logger.debug("[{}] PyMuPDF4LLM produced {} page chunk(s).", path.name, len(docs))
            return docs

        logger.warning(
            "[{}] Unexpected PyMuPDF4LLM output type '{}'; fallback loader will be used.",
            path.name,
            type(parsed).__name__,
        )
        return []

    @staticmethod
    def _call_pymupdf_to_markdown(module: Any, path: Path) -> Any:
        """Invoke PyMuPDF4LLM markdown conversion with compatibility fallbacks."""
        try:
            return module.to_markdown(str(path), page_chunks=True)
        except TypeError:
            return module.to_markdown(str(path))

    @staticmethod
    def _extract_page_from_pymupdf_item(item: Any, fallback_page: int) -> tuple[str, int]:
        """Extract text and page number from one PyMuPDF4LLM page item."""
        if isinstance(item, str):
            return item, fallback_page

        if not isinstance(item, dict):
            return "", fallback_page

        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}

        text_candidates = [
            item.get("text"),
            item.get("md"),
            item.get("markdown"),
            item.get("content"),
            item.get("page_content"),
            metadata.get("text"),
            metadata.get("md"),
        ]
        text = next((candidate for candidate in text_candidates if isinstance(candidate, str) and candidate.strip()), "")

        page_raw = (
            item.get("page")
            or item.get("page_number")
            or metadata.get("page")
            or metadata.get("page_number")
            or fallback_page
        )
        page = DocumentLoader._normalise_page(page_raw, fallback=fallback_page)
        return text, page

    @staticmethod
    def _normalise_page(value: Any, fallback: int) -> int:
        """Coerce page metadata to an integer page index."""
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, str) and value.strip().isdigit():
            parsed = int(value.strip())
            if parsed > 0:
                return parsed
        return fallback

    @staticmethod
    def _load_text_with_pypdf(path: Path) -> list[Document]:
        """Fallback text extraction through LangChain PyPDFLoader."""
        from langchain_community.document_loaders import PyPDFLoader

        docs = PyPDFLoader(str(path)).load()
        logger.debug("[{}] PyPDFLoader loaded {} page(s).", path.name, len(docs))
        return docs

    def _load_tables(self, path: Path, identity: dict[str, str]) -> list[Document]:
        """Extract table chunks with merged-cell recovery using pdfplumber."""
        try:
            import pdfplumber
        except ImportError:
            logger.warning("pdfplumber not installed; skipping table extraction for '{}'.", path.name)
            return []

        table_docs: list[Document] = []
        try:
            with pdfplumber.open(str(path)) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    tables = page.extract_tables() or []
                    for table_index, table in enumerate(tables):
                        doc = self._table_to_document(
                            table=table,
                            page_num=page_num,
                            table_index=table_index,
                            path=path,
                            identity=identity,
                        )
                        if doc is not None:
                            table_docs.append(doc)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[{}] pdfplumber table extraction failed: {}.", path.name, exc)

        logger.debug("[{}] {} table chunk(s) extracted.", path.name, len(table_docs))
        return table_docs

    @staticmethod
    def _table_to_document(
        table: list[list[Any]],
        page_num: int,
        table_index: int,
        path: Path,
        identity: dict[str, str],
    ) -> Document | None:
        """Convert one extracted table into a markdown+narrative table document."""
        if not table or len(table) < 2:  # noqa: PLR2004
            return None

        cleaned_rows = [[DocumentLoader._clean_cell(cell) for cell in row] for row in table]
        width = max((len(row) for row in cleaned_rows), default=0)
        if width == 0:
            return None

        padded_rows = [row + [""] * (width - len(row)) for row in cleaned_rows]
        headers = [cell if cell else f"col_{idx + 1}" for idx, cell in enumerate(padded_rows[0])]

        body_rows = padded_rows[1:]
        normalised_rows: list[list[str]] = []
        carry_first_col = ""
        for row in body_rows:
            row_values = list(row)
            if row_values and not row_values[0] and carry_first_col:
                row_values[0] = carry_first_col
            elif row_values and row_values[0]:
                carry_first_col = row_values[0]

            if any(value for value in row_values):
                normalised_rows.append(row_values)

        if not normalised_rows:
            return None

        markdown_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        markdown_lines.extend("| " + " | ".join(row) + " |" for row in normalised_rows)

        row_lines: list[str] = []
        for row in normalised_rows:
            parts = [f"{headers[idx]}: {value}" for idx, value in enumerate(row) if value]
            if parts:
                row_lines.append(" | ".join(parts))

        content = (
            f"[TABLE | doc={identity['doc_id']} page={page_num} table={table_index}]\n"
            + "\n".join(markdown_lines)
            + "\n\nRows:\n"
            + "\n".join(row_lines)
        )

        return Document(
            page_content=content,
            metadata={
                "source": str(path),
                "source_file": path.name,
                "doc_id": identity["doc_id"],
                "company": identity["company"],
                "report_year": identity["report_year"],
                "page": page_num,
                "chunk_type": "table",
                "content_type": "table",
                "table_index": table_index,
                "detected_mines": "",
            },
        )

    @staticmethod
    def _clean_cell(cell: Any) -> str:
        """Normalise table cell values for markdown-safe representation."""
        text = str(cell or "").replace("|", "\\|").strip()
        return re.sub(r"\s+", " ", text)

    def _extract_doc_identity(self, path: Path) -> dict[str, str]:
        """Heuristically extract document identity fields from first pages."""
        doc_id = path.stem
        fallback: dict[str, str] = {
            "doc_id": doc_id,
            "company": path.stem,
            "report_year": "unknown",
        }

        try:
            import pdfplumber

            combined = ""
            first_page_text = ""
            with pdfplumber.open(str(path)) as pdf:
                for page in pdf.pages[:2]:
                    combined += page.extract_text() or ""
                if pdf.pages:
                    first_page_text = pdf.pages[0].extract_text() or ""

            years = re.findall(r"\b(20\d{2})\b", combined)
            report_year = years[0] if years else "unknown"

            lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]
            company = lines[0] if lines else path.stem

            return {
                "doc_id": doc_id,
                "company": company,
                "report_year": report_year,
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("[{}] Identity extraction failed: {}.", path.name, exc)
            return fallback