"""Agent tools: Vectorstore RAG retriever."""

from __future__ import annotations

from typing import TYPE_CHECKING
from langchain_core.tools import tool

if TYPE_CHECKING:
    from src.retrieval_pipeline.retrieval.pipeline import RetrievalPipeline

MAX_TOOL_OUTPUT_CHARS = 6000

def get_retriever_tool(pipeline: RetrievalPipeline):
    """Create a retriever tool for the agent using the provided pipeline."""

    @tool
    def search_documents(query: str) -> str:
        """Search the internal document vector store.
        
        Use this tool to find information about mining companies, capital expenditure, 
        annual reports, financial data, and other specific factual topics within the documents.
        
        Args:
            query: The search query. Make it specific and targeted.
        """
        docs = pipeline.retrieve(query)
        if not docs:
            return f"No results found for: '{query}'."

        lines = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown Source")
            page = doc.metadata.get("page", "?")
            lines.append(f"[{i}] Source: {source} (Page {page})\n{doc.page_content}")

        output = "\n\n".join(lines)
        if len(output) > MAX_TOOL_OUTPUT_CHARS:
            output = output[:MAX_TOOL_OUTPUT_CHARS] + "\n\n[Truncated]"
        return output

    return search_documents
