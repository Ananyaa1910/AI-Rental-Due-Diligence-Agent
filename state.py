# state.py — Graph state definition (TypedDict)

from __future__ import annotations

import operator
from typing import Annotated, Any

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """
    Graph state for PakkaGhar.

    Inherits `messages: list` from MessagesState (with the built-in
    add-messages reducer so LangGraph appends rather than overwrites).

    Custom fields below are either set once (by pre_layer_node) or
    accumulated across iterations (tool_call_history).
    """

    # --- Set by pre_layer_node, read by agent_node / orchestrator_node ---
    query: str                                          # original user query, preserved verbatim
    extracted_fields: dict[str, Any]                    # output of extract_key_terms
    flags: Annotated[list[dict[str, Any]], operator.add]  # pre-layer + affordability flags; reducer = append

    # --- Accumulated across agent loop iterations ---
    tool_call_history: Annotated[list[dict[str, Any]], operator.add]  # structured trace for the UI panel
    iteration_count: int                                # incremented by agent_node, checked by conditional edge

    # --- Set by orchestrator_node ---
    final_verdict: str                                  # the stitched verdict rendered in the UI
