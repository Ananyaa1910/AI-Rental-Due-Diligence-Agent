# nodes/orchestrator.py — final verdict node (§6)
#
# One plain LLM call, NO tools bound. Always runs. Stitches flags + all tool
# results into one structured verdict. Handles the iteration-cap-reached case.

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

import config
from state import AgentState

ORCHESTRATOR_PROMPT = """You are the orchestrator for PakkaGhar, an AI rental due-diligence system.

Your job: synthesize ALL available information into ONE clear, structured verdict.

You receive:
1. The original user query
2. Pre-layer flags (automated deterministic checks — these are facts, not opinions)
3. Full tool-call history: each tool that was called, why it was called, and what it found

## Output format
Structure your response as a clear verdict with these sections:

### ✅ What looks fine
List aspects of the listing/agreement that check out, citing which tool result or
pre-layer check confirms each one.

### ⚠️ What's flagged
List concerns, ordered by severity. For each:
- What the issue is
- Which tool result or pre-layer flag surfaced it
- What the user should do (ask the landlord, consult a lawyer, negotiate, etc.)

### ❓ What remains unverified
List anything that could not be checked — tools that returned no data, aspects not
covered by the investigation. Be honest about limitations.

### 📋 Overall assessment
A 2-3 sentence summary: is this deal broadly reasonable, or are there enough flags
to warrant caution? Never give a binary "sign/don't sign" — frame it as "here's what
you should investigate further."

## Rules
- Cite which tool result supports each claim — don't make unsupported assertions.
- If the investigation hit the iteration depth limit, say so explicitly and note which
  checks were skipped because of it.
- Never claim legal authority. Use "unusual," "worth clarifying," "worth a lawyer's input."
- If no tools were called (pure knowledge question), give a direct answer without
  forcing the verdict structure — but still route through this node for output consistency.
- Keep language clear and accessible — the user may not be familiar with real estate jargon.
"""


def orchestrator_node(state: AgentState) -> dict[str, Any]:
    """
    Orchestrator: plain LLM call, no tools bound.

    Stitches original query + pre-layer flags + full tool-call history into
    one structured verdict. Always runs, regardless of tool-call count.
    """
    model = ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=0.3,
        convert_system_message_to_human=True,
    )

    # Build context for the orchestrator
    context = _build_orchestrator_context(state)

    messages = [
        SystemMessage(content=ORCHESTRATOR_PROMPT),
        *state["messages"],  # full conversation history including tool results
        SystemMessage(content=context),
    ]

    response: AIMessage = model.invoke(messages)

    return {
        "final_verdict": response.content,
        "messages": [response],
    }


def _build_orchestrator_context(state: AgentState) -> str:
    """Build additional context string for the orchestrator."""
    parts = []

    # Original query
    parts.append(f"Original query: {state.get('query', 'N/A')}")

    # Pre-layer flags
    flags = state.get("flags", [])
    if flags:
        parts.append(f"\nPre-layer flags ({len(flags)}):")
        for f in flags:
            parts.append(
                f"  • [{f.get('severity', 'unknown').upper()}] "
                f"{f.get('pattern_name', 'unknown')}: {f.get('explanation', '')}"
            )
    else:
        parts.append("\nPre-layer flags: None (no issues detected by automated checks)")

    # Extracted fields
    extracted = state.get("extracted_fields", {})
    present = {k: v for k, v in extracted.items() if v is not None}
    if present:
        parts.append(f"\nExtracted fields: {present}")

    # Tool call history
    history = state.get("tool_call_history", [])
    if history:
        parts.append(f"\nTool call history ({len(history)} iteration(s)):")
        for entry in history:
            tool_name = entry.get("tool_called", "none")
            args = entry.get("args", {})
            result = entry.get("result_summary")
            reasoning = entry.get("reasoning_snippet", "")
            parts.append(f"  Step {entry.get('step', '?')}: {tool_name}({args})")
            if reasoning:
                parts.append(f"    Reasoning: {reasoning[:200]}")
            if result:
                parts.append(f"    Result: {result[:300]}")
    else:
        parts.append("\nTool call history: No tools were called (direct-answer scenario)")

    # Iteration cap note
    iteration_count = state.get("iteration_count", 0)
    if iteration_count >= config.MAX_ITERATIONS:
        parts.append(
            f"\n⚠️ Investigation depth limit reached ({iteration_count}/{config.MAX_ITERATIONS}). "
            "Some checks may have been skipped. Note this in your verdict."
        )

    return "\n".join(parts)
