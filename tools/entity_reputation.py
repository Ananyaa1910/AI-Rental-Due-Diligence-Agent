# tools/entity_reputation.py — Tavily-backed reputation search
#
# Fires ONLY when pre-layer flags or an earlier tool result already suggest
# something is off. Must NOT fire automatically just because a name is
# present in the input (guardrail #1, §4 table).

from __future__ import annotations

from langchain_core.tools import tool
from tavily import TavilyClient

import config


@tool
def search_entity_reputation(name: str, entity_type: str) -> str:
    """Search for complaints, reviews, or red flags about a broker, landlord, or builder.

    IMPORTANT: Only call this when pre-layer flags or a previous tool result
    already suggest something is concerning. Do NOT call this just because a
    name is present in the input — the mere existence of a name is not a reason
    to investigate.

    Args:
        name: The name of the person or company to investigate.
        entity_type: One of "broker", "landlord", or "builder".
    """
    if entity_type not in ("broker", "landlord", "builder"):
        return f"Invalid entity_type '{entity_type}'. Must be one of: broker, landlord, builder."

    query = f'"{name}" {entity_type} reviews complaints fraud India'

    try:
        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        results = client.search(
            query=query,
            search_depth="basic",
            max_results=5,
            include_answer=True,
        )
    except Exception as e:
        return f"Reputation search failed: {e}. Proceed with available information and note this limitation."

    parts = []
    if results.get("answer"):
        parts.append(f"Summary: {results['answer']}")

    sources = results.get("results", [])
    if sources:
        parts.append(f"\nSources ({len(sources)}):")
        for i, src in enumerate(sources, 1):
            title = src.get("title", "Untitled")
            snippet = src.get("content", "")[:300]
            url = src.get("url", "")
            parts.append(f"  {i}. [{title}]({url})\n     {snippet}")

    if not parts:
        return (
            f"No reputation data found for {entity_type} '{name}'. "
            "This is inconclusive — absence of complaints does not confirm trustworthiness, "
            "and absence of presence does not confirm problems. Note this limitation."
        )

    return "\n".join(parts)
