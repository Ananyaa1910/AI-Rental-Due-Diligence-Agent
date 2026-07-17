# tools/rent_comparables.py — Tavily-backed rent comparison search
#
# Fires when a specific rent figure needs verification against current market
# rate. The model decides when — this is a tool, not a pre-layer function.

from __future__ import annotations

from langchain_core.tools import tool
from tavily import TavilyClient

import config


@tool
def search_rent_comparables(locality: str, city: str, bhk_type: str) -> str:
    """Search for current rental rates to verify whether a quoted rent is fair.

    Use this when a specific rent figure needs verification against the current
    market rate for a given locality, city, and BHK type. Near-mandatory once a
    rent figure exists in the query, but only call again with narrower parameters
    if the first result is noisy or inconclusive — do not repeat by default.

    Args:
        locality: The specific area/neighborhood (e.g. "Whitefield", "Bandra West").
        city: The city name (e.g. "Bangalore", "Mumbai").
        bhk_type: The apartment configuration (e.g. "2BHK", "3BHK").
    """
    query = f"current {bhk_type} rental rates in {locality} {city} 2024 2025"

    try:
        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        results = client.search(
            query=query,
            search_depth="basic",
            max_results=5,
            include_answer=True,
        )
    except Exception as e:
        return f"Search failed: {e}. Proceed with available information and note this limitation."

    # Build a structured summary from the results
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
        return "No comparable rental data found. The rent figure could not be verified against current market rates."

    return "\n".join(parts)
