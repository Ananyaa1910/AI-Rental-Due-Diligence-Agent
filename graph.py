# graph.py — LangGraph StateGraph construction (§2)
#
# Nodes: pre_layer_node → agent_node ⇄ tool_node → orchestrator_node → END
# Conditional edges enforce the iteration cap as a HARD check (guardrail #8).
# SqliteSaver checkpointer for HITL interrupt survival.

from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

import config
from nodes.agent import agent_node
from nodes.orchestrator import orchestrator_node
from nodes.pre_layer import pre_layer_node
from state import AgentState
from tools import all_tools

# ToolNode handles execution of whichever tool the model selected
_tool_node = ToolNode(all_tools)


def _wrap_tool_node(state: AgentState) -> dict:
    """
    Wrapper around ToolNode that also captures the tool result summary
    into the last trace entry in tool_call_history.
    """
    result = _tool_node.invoke(state)

    # Update the last trace entry with the tool result summary
    tool_call_history = list(state.get("tool_call_history", []))
    if tool_call_history:
        last_entry = dict(tool_call_history[-1])  # copy to avoid mutation
        # Get the tool message content from the result
        new_messages = result.get("messages", [])
        if new_messages:
            last_msg = new_messages[-1]
            content = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
            last_entry["result_summary"] = content[:500]
        # We need to return a replacement — but tool_call_history uses operator.add,
        # so we can't replace in-place. We'll store the summary separately and
        # the UI can merge them. Actually, let's use a different approach:
        # return the updated entry as a new list item with a "replaces" marker.
        # Simpler: just return it as a new appended entry with type "tool_result".
        return {
            "messages": result.get("messages", []),
            "tool_call_history": [{
                "step": last_entry.get("step", "?"),
                "type": "tool_result",
                "tool_called": last_entry.get("tool_called"),
                "result_summary": last_entry.get("result_summary", ""),
            }],
        }

    return {"messages": result.get("messages", [])}


def _should_continue(state: AgentState) -> Literal["tool_node", "orchestrator_node"]:
    """
    Conditional edge after agent_node (§2 iteration cap enforcement).

    Routes to:
    - tool_node: if the model wants to call a tool AND iteration cap not reached
    - orchestrator_node: if no tool call, OR iteration cap reached
    """
    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None

    # Check if the model wants to call a tool
    has_tool_calls = (
        isinstance(last_message, AIMessage)
        and hasattr(last_message, "tool_calls")
        and last_message.tool_calls
    )

    if not has_tool_calls:
        # No tool call — model is done reasoning, go to orchestrator
        return "orchestrator_node"

    # Check iteration cap — HARD enforcement (guardrail #8)
    iteration_count = state.get("iteration_count", 0)
    if iteration_count >= config.MAX_ITERATIONS:
        # Cap reached — override the model's tool call desire
        # We don't actually call the tool; orchestrator will handle it
        return "orchestrator_node"

    return "tool_node"


def build_graph() -> StateGraph:
    """
    Build and return the compiled PakkaGhar graph.

    Call .compile(checkpointer=...) on the result to get a runnable.
    """
    graph = StateGraph(AgentState)

    # --- Add nodes ---
    graph.add_node("pre_layer_node", pre_layer_node)
    graph.add_node("agent_node", agent_node)
    graph.add_node("tool_node", _wrap_tool_node)
    graph.add_node("orchestrator_node", orchestrator_node)

    # --- Edges ---
    # Entry point → pre_layer (always runs first)
    graph.set_entry_point("pre_layer_node")

    # pre_layer → agent (always)
    graph.add_edge("pre_layer_node", "agent_node")

    # agent → conditional: tool_node or orchestrator_node
    graph.add_conditional_edges(
        "agent_node",
        _should_continue,
        {
            "tool_node": "tool_node",
            "orchestrator_node": "orchestrator_node",
        },
    )

    # tool_node → agent (loop back for next reasoning step)
    graph.add_edge("tool_node", "agent_node")

    # orchestrator → END
    graph.add_edge("orchestrator_node", END)

    return graph


def get_compiled_graph(checkpointer=None):
    """
    Build and compile the graph with an optional checkpointer.

    If no checkpointer is provided, creates a SqliteSaver using the
    configured path. The checkpointer is required for HITL interrupt
    survival across Streamlit reruns.
    """
    graph = build_graph()

    if checkpointer is None:
        from langgraph.checkpoint.sqlite import SqliteSaver
        import sqlite3
        conn = sqlite3.connect(config.CHECKPOINT_DB_PATH, check_same_thread=False)
        checkpointer = SqliteSaver(conn)

    return graph.compile(checkpointer=checkpointer)
