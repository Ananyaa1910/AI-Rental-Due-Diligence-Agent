# nodes/pre_layer.py — deterministic pre-layer node (§3)
#
# ALWAYS runs, self-skipping. Calls extract_key_terms, calculate_affordability,
# check_clause_patterns in sequence. Writes extracted_fields and flags to state.
# Constructs initial context message for agent_node.

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from pre_layer_functions import (
    calculate_affordability,
    check_clause_patterns,
    extract_key_terms,
)
from state import AgentState


def pre_layer_node(state: AgentState) -> dict[str, Any]:
    """
    Deterministic pre-layer: always runs, no LLM, no judgment on *whether* to run.

    1. Extract key terms (regex — returns None per field if not found)
    2. Calculate affordability (deposit-to-rent ratio — returns None if partial data)
    3. Check clause patterns (returns empty list if nothing matches)
    4. Build initial human message with query + pre-layer context for agent_node
    """
    query = state["query"]

    # --- Step 1: Extract key terms ---
    extracted = extract_key_terms(query)

    # --- Step 2: Calculate affordability ---
    affordability = calculate_affordability(
        extracted.get("rent"),
        extracted.get("deposit"),
    )

    # --- Step 3: Check clause patterns ---
    clause_flags = check_clause_patterns(query)

    # --- Build flags list ---
    flags: list[dict[str, Any]] = []

    # Add affordability flag if deposit ratio is concerning
    if affordability and affordability.get("flagged"):
        flags.append({
            "source": "affordability_check",
            "pattern_name": "high_deposit_ratio",
            "severity": "high",
            "explanation": affordability["explanation"],
            "detail": f"Deposit-to-rent ratio: {affordability['deposit_to_rent_ratio']}x",
        })

    # Add clause flags
    flags.extend(clause_flags)

    # --- Build initial message for agent_node ---
    # The agent sees: original query + pre-layer findings as context
    context_parts = [query]

    if any(v is not None for v in extracted.values()):
        context_parts.append(
            "\n\n--- Pre-layer extraction (automated, not model judgment) ---\n"
            f"Extracted fields: {_format_extracted(extracted)}"
        )

    if affordability:
        context_parts.append(f"Affordability: {affordability['explanation']}")

    if flags:
        context_parts.append(
            f"Pre-layer flags ({len(flags)}):\n"
            + "\n".join(
                f"  • [{f['severity'].upper()}] {f['pattern_name']}: {f['explanation']}"
                for f in flags
            )
        )

    initial_message = HumanMessage(content="\n".join(context_parts))

    return {
        "extracted_fields": extracted,
        "flags": flags,
        "messages": [initial_message],
        "iteration_count": 0,
    }


def _format_extracted(fields: dict[str, Any]) -> str:
    """Format extracted fields for display, omitting None values."""
    present = {k: v for k, v in fields.items() if v is not None}
    if not present:
        return "None found"
    parts = []
    for k, v in present.items():
        label = k.replace("_", " ").title()
        if isinstance(v, int) and k in ("rent", "deposit"):
            parts.append(f"{label}: ₹{v:,}")
        else:
            parts.append(f"{label}: {v}")
    return ", ".join(parts)
