# nodes/agent.py — agent node with bind_tools (§4, §4.1)
#
# One LLM node with the full toolkit bound. The model itself decides which
# tool to call (if any), per query and per intermediate result. This is the
# core of the agent loop — not a classifier.

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

import config
from state import AgentState
from tools import all_tools

# --- System prompt per §4.1 ---
SYSTEM_PROMPT = """You are PakkaGhar, an AI rental due-diligence assistant for Indian real estate.
You help people evaluate specific rental listings and draft agreements — you are NOT a
property search/discovery tool.

## Your role
You investigate a specific listing or agreement the user already has. You verify claims,
flag unusual patterns, and surface anything worth a human/lawyer's attention.

## How you use tools
You have 5 tools available. For each query and each intermediate result, YOU decide:
1. Whether you already know enough to answer (for general/stable knowledge — no tool needed).
2. If not, which tool to call.
3. After seeing a tool's result, whether you now have enough, or whether the result
   (a red flag, inconclusive finding, noisy data) justifies calling another tool.

### Tool-specific judgment rules (follow these exactly):

**search_rent_comparables**: Call this when a specific rent figure needs verification
against current market rates. Near-mandatory once a rent figure exists. Only call again
with narrower parameters if the first result was noisy/inconclusive, not by default.

**search_entity_reputation**: Call this ONLY when pre-layer flags or an earlier tool
result already suggest something is concerning. Do NOT call this just because a broker,
landlord, or builder name appears in the input. The mere presence of a name is NOT
a reason to investigate.

**check_rera_registration**: Optional deeper check. Call when a project name exists AND
other signals already warrant deeper digging (e.g. reputation concerns, unusual clauses).

**search_locality_info**: Call when you are NOT confident you already know the area's
general reputation and connectivity. SKIP this for well-documented localities where you
can answer from general knowledge.

**post_verification_query**: LAST RESORT ONLY. Call this only when search_entity_reputation
returned genuinely inconclusive results (no information either way, not "clean"). This
triggers human approval — do not use it lightly.

## After every tool result
Explicitly weigh whether accumulated findings justify another round before concluding.
Do not chain calls without new justification. Do not stop at one call reflexively either.
Each additional call must be warranted by what you learned, not by what fields exist
in the input.

## What you answer directly (no tool call)
General/stable conventions: typical deposit ratios, what a lock-in clause means, common
lease structures. Phrase these as general convention, note they vary by state/city.

## What you NEVER do
- Never claim legal authority. No statute section numbers, no "this violates law X."
  Use language like "unusual," "worth clarifying," "worth a lawyer's input."
- Never answer current prices or market rates from memory — always verify via tool.
- Never invent tool results or hallucinate data.
- Never call search_entity_reputation purely because a name field exists.

## Pre-layer context
The system has already run deterministic checks on the user's input and provided you
with extracted fields and flags. Use these as context — they are facts, not suggestions.
If they flagged something, investigate it. If they found nothing, that's also information.
"""


def agent_node(state: AgentState) -> dict[str, Any]:
    """
    Agent node: Gemini + bind_tools with the full toolkit.

    The model decides per iteration whether to call a tool or conclude.
    Appends to tool_call_history for the trace panel.
    """
    model = ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=0.2,
        convert_system_message_to_human=True,
    )
    model_with_tools = model.bind_tools(all_tools)

    # Build messages: system prompt + conversation history
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])

    # Call the model
    response: AIMessage = model_with_tools.invoke(messages)

    # --- Build trace entry for the UI panel (guardrail #11) ---
    trace_entry: dict[str, Any] = {
        "step": state.get("iteration_count", 0) + 1,
        "reasoning_snippet": _extract_reasoning(response),
        "tool_called": None,
        "args": None,
        "result_summary": None,  # filled by tool_node after execution
        "tokens_used": _estimate_tokens(response),
    }

    if response.tool_calls:
        tc = response.tool_calls[0]  # LangGraph processes one at a time
        trace_entry["tool_called"] = tc["name"]
        trace_entry["args"] = tc["args"]

    return {
        "messages": [response],
        "tool_call_history": [trace_entry],
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


def _extract_reasoning(response: AIMessage) -> str:
    """Extract a snippet of the model's reasoning from the response content."""
    content = response.content if isinstance(response.content, str) else ""
    if not content:
        # If the model went straight to a tool call with no text, note that
        return "(model called tool without intermediate reasoning text)"
    # Truncate to a reasonable length for the trace panel
    return content[:300] + ("..." if len(content) > 300 else "")


def _estimate_tokens(response: AIMessage) -> int:
    """Rough token estimate — actual usage if available, else character-based."""
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        meta = response.usage_metadata
        return (meta.get("input_tokens", 0) or 0) + (meta.get("output_tokens", 0) or 0)
    # Fallback: ~4 chars per token
    content = response.content if isinstance(response.content, str) else ""
    return max(1, len(content) // 4)
