# tools/locality_info.py — Tavily-backed locality search
#
# Fires when the model isn't confident it already knows the area's general
# reputation/connectivity. Model should skip this for well-documented localities.

from __future__ import annotations

from langchain_core.tools import tool
from tavily import TavilyClient

import config


@tool
def search_locality_info(locality: str, city: str) -> str:
    """Search for general information about a locality — reputation, connectivity, safety, livability.

    Use this when you are NOT confident you already know the area's general
    reputation and connectivity. Skip this for well-documented localities
    (e.g. major areas in metros) where you can answer from general knowledge,
    phrased as general convention.

    Args:
        locality: The specific area/neighborhood (e.g. "Electronic City", "Andheri East").
        city: The city name (e.g. "Bangalore", "Mumbai").
    """
    query = f"{locality} {city} area review connectivity safety livability"

    try:
        client = TavilyClient(api_key=config.TAVILY_API_KEY)
        results = client.search(
            query=query,
            search_depth="basic",
            max_results=5,
            include_answer=True,
        )
    except Exception as e:
        return f"Locality search failed: {e}. Proceed with general knowledge and note this limitation."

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
            f"No specific locality data found for {locality}, {city}. "
            "Use general knowledge about the area if available, and note this limitation."
        )

    return "\n".join(parts)
