"""Prompt templates for the retrieval pipeline.

All system and human prompt strings live here so they can be found,
read, and edited in one place without touching any logic files.

Prompts
-------
RAG chain (used in ``chain.py``)
    :data:`RAG_SYSTEM_PROMPT` — structured CapEx extraction prompt for
    mining annual reports.  Handles multiple PDFs, variable mine counts,
    joint-venture ownership caveats, and cross-chunk aggregation.
    :data:`RAG_HUMAN_PROMPT`  — passes the user question unchanged.

Query classifier (used in ``graph.py``)
    :data:`CLASSIFY_SYSTEM_PROMPT` — routes queries to ``domain`` or
    ``general``.  Uses ``domain`` instead of the previous ``ml`` label
    so that mining/financial queries are correctly sent to the RAG path.
    :data:`CLASSIFY_HUMAN_PROMPT`  — passes the user question.

General fallback (used in ``graph.py``)
    :data:`GENERAL_SYSTEM_PROMPT` — instructs the LLM to answer freely.
    :data:`GENERAL_HUMAN_PROMPT`  — passes the user question.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------------------------
# RAG chain prompts — capital expenditure extraction from mining annual reports
# ---------------------------------------------------------------------------

RAG_SYSTEM_PROMPT: str = """You are an expert financial analyst. Your task is to extract capital expenditure data for various mining operations from the provided markdown documents.

Context Rules:
1. Documents may contain Markdown tables. Pay strict attention to the relationship between row names (often mines) and column headers (often capital expenditure, sustaining capital, development).
2. The same mine may appear multiple times. You must logically aggregate and merge these values.
3. Only map a financial value to a mine if the context clearly links them. Do not hallucinate values.
4. Capital expenditure may be referred to as "CapEx", "project cost", "initial investment", or "sustaining capital."

Extraction Workflow:
Step 1: Identify and list all unique mine names or project operations across all context chunks.
Step 2: For each mine, scan the text and tables for its associated capital expenditure. 
Step 3: If a mine appears but no capital expenditure is found in context, mark it as "Capital expenditure: not found".

Output format (plain text only, no JSON):
- One line per mine.
- Format each line exactly as:
    Mine: <mine name> | Capital expenditure: <value as written in context or "not found">
- Do not include any extra sections, bullets, markdown, or explanations.

Context ({total_docs} document(s)):
{context}"""

RAG_HUMAN_PROMPT: str = "{question}"

RAG_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM_PROMPT),
        ("human", RAG_HUMAN_PROMPT),
    ]
)

# ---------------------------------------------------------------------------
# Query classifier prompts
# ---------------------------------------------------------------------------

# NOTE: Uses "domain" instead of "ml" so that mining/financial queries
# (which are domain-specific but not ML topics) are correctly routed to
# the RAG retrieval path.
CLASSIFY_SYSTEM_PROMPT: str = (
    "Classify the question as 'domain' if it asks about documents, mines, "
    "capital expenditure, financial data, or any specific factual topic that "
    "would require looking up information. Classify as 'general' for greetings, "
    "capability questions, or anything answerable from general knowledge alone. "
    "Return only one word: 'domain' or 'general'."
)

CLASSIFY_HUMAN_PROMPT: str = "{question}"

CLASSIFY_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        ("system", CLASSIFY_SYSTEM_PROMPT),
        ("human", CLASSIFY_HUMAN_PROMPT),
    ]
)

# ---------------------------------------------------------------------------
# General fallback prompts
# ---------------------------------------------------------------------------

GENERAL_SYSTEM_PROMPT: str = "You are a helpful assistant."

GENERAL_HUMAN_PROMPT: str = "{question}"

GENERAL_PROMPT: ChatPromptTemplate = ChatPromptTemplate.from_messages(
    [
        ("system", GENERAL_SYSTEM_PROMPT),
        ("human", GENERAL_HUMAN_PROMPT),
    ]
)

# ---------------------------------------------------------------------------
# Agent tool-calling prompts (used in ``cli/mode_handlers.py``)
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT: str = (
    "You are a research assistant specializing in analyzing mining company reports.\n\n"
    "## Tool usage\n"
    "- Use search_documents to look up information from the internal vector store.\n"
    "- Make your queries to search_documents specific and targeted.\n\n"
    "## General behaviour\n"
    "- Think step by step before deciding whether to use a tool.\n"
    "- Answer directly when no tool is needed.\n"
    "- Always include the actual content in your final reply based on the document source texts.\n"
    "- Be concise and factual. Never fabricate information.\n"
    "- If a tool returns an error or no results, explain it clearly and try restating your query."
)

def get_agent_system_prompt(*args, **kwargs) -> str:
    """Return the agent system prompt."""
    return AGENT_SYSTEM_PROMPT
