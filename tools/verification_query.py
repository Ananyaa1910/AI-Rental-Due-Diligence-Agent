# tools/verification_query.py — HITL tool with interrupt() (§5)
#
# The only gated tool (guardrail #5). The interrupt sits INSIDE this function,
# not as a graph-level interrupt_before. Actual posting is MOCKED (guardrail #6).

from __future__ import annotations

import datetime

from langchain_core.tools import tool
from langgraph.types import interrupt


@tool
def post_verification_query(platform: str, locality: str, question: str) -> str:
    """Post a verification question to a community platform as a last resort.

    IMPORTANT: Only use this as an ESCALATION OF LAST RESORT — specifically
    when search_entity_reputation returned genuinely inconclusive results
    (no information either way, not "clean"). This triggers a human approval
    gate: the user must approve before the post is made.

    Args:
        platform: The platform to post on (e.g. "Reddit", "LocalCircles", "society forum").
        locality: The locality the question is about.
        question: The verification question to post.
    """
    # HITL gate — interrupt pauses the graph until the user approves/rejects
    decision = interrupt({
        "action": "post_public_query",
        "platform": platform,
        "locality": locality,
        "content": question,
        "reason": "Entity reputation search was inconclusive; requesting community input.",
    })

    if decision != "approved":
        return "User declined — proceed without community verification; note this in the final answer."

    return _mock_post(platform, question)


def _mock_post(platform: str, question: str) -> str:
    """
    MOCKED post — does not actually post to any platform (guardrail #6).

    Returns a plausible-sounding acknowledgment for demo purposes.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    return (
        f"[MOCK] Query posted to {platform} at {timestamp}.\n"
        f"Question: \"{question[:100]}...\"\n\n"
        f"Simulated community responses:\n"
        f"  • User1: \"I've dealt with them before — had a generally okay experience, "
        f"but they were slow on maintenance requests.\"\n"
        f"  • User2: \"Heard mixed reviews in the area. Would recommend checking "
        f"with the local RWA before committing.\"\n"
        f"  • User3: \"No major complaints that I know of, but always get everything in writing.\"\n\n"
        f"Note: These are simulated responses for demonstration purposes. In a production "
        f"system, this would surface real community feedback."
    )
