"""Default query sets for each CLI mode.

Edit this file to change what gets run when you launch the pipeline
from the command line. Each mode reads its queries from here.

All values are ``list[str]``. A single query is just a one-element list.

Modes
-----
DISPLAY_QUERIES  — used by ``retriever``, ``reranker``, and ``compare`` modes.
CHAIN_QUERIES    — used by ``chain`` mode (RAG answer via Groq).
AGENT_QUERIES    — used by ``agent`` mode (tool-calling agent).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Retriever / reranker / compare modes
# ---------------------------------------------------------------------------

DISPLAY_QUERIES: list[str] = [
    "capital expenditure mine 2022",
    "capex sustaining growth development spending",
]

# ---------------------------------------------------------------------------
# Chain mode (full RAG answer)
# ---------------------------------------------------------------------------

CHAIN_QUERIES: list[str] = [
    (
        "Identify the mines in the documents and store them as a list and map their "
        "capital expenditure to them later on and if possible and available map the "
        "capital expenditure breakdown."
    ),
]

# ---------------------------------------------------------------------------
# Agent mode (tool-calling agent)
# ---------------------------------------------------------------------------

AGENT_QUERIES: list[str] = [
    (
        "Identify the mines in the documents and store them as a list and map their "
        "capital expenditure to them later on and if possible and available map the "
        "capital expenditure breakdown."
    ),
]
