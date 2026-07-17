# tools/rera_check.py — local JSON lookup, no live API (guardrail #7)
#
# Reads from data/rera_registry.json. Fuzzy match on project name + state.

from __future__ import annotations

import json
import os
from difflib import SequenceMatcher

from langchain_core.tools import tool

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
_RERA_REGISTRY_PATH = os.path.join(_DATA_DIR, "rera_registry.json")


@tool
def check_rera_registration(project_name: str, state: str) -> str:
    """Check whether a real-estate project has a RERA registration on file.

    This is an optional deeper check — use it when a project name exists AND
    other signals already warrant deeper digging (e.g. reputation flags, unusual
    clauses, or other concerning findings from earlier tools).

    Note: This checks against a small local registry, not a live API. Absence
    from this registry does not prove a project is unregistered — it may simply
    not be in our limited dataset.

    Args:
        project_name: The name of the real-estate project/society.
        state: The Indian state where the project is located (e.g. "Karnataka", "Maharashtra").
    """
    registry = _load_registry()

    best_match = None
    best_score = 0.0

    for entry in registry:
        # Match on project name similarity + exact state match
        name_score = SequenceMatcher(
            None,
            project_name.lower(),
            entry["project_name"].lower(),
        ).ratio()

        state_match = state.lower() == entry["state"].lower()

        if state_match and name_score > best_score and name_score > 0.5:
            best_score = name_score
            best_match = entry

    if best_match is None:
        return (
            f"No RERA registration found for '{project_name}' in {state} in our records. "
            "Note: this is a limited local registry — absence here does not confirm the "
            "project is unregistered. For definitive verification, check the state RERA "
            "authority's website directly."
        )

    if best_match["status"] == "registered":
        return (
            f"RERA registration found:\n"
            f"  Project: {best_match['project_name']}\n"
            f"  State: {best_match['state']}\n"
            f"  RERA Number: {best_match['rera_number']}\n"
            f"  Developer: {best_match['developer']}\n"
            f"  Status: Registered\n"
            f"  (Match confidence: {best_score:.0%})"
        )

    return (
        f"Project '{best_match['project_name']}' in {best_match['state']} was found "
        f"in our records but is marked as: {best_match['status']}. "
        f"Developer: {best_match['developer']}. This is a potential red flag — "
        "verify directly with the state RERA authority."
    )


def _load_registry() -> list[dict]:
    """Load the RERA registry from the local JSON file."""
    with open(_RERA_REGISTRY_PATH, "r") as f:
        return json.load(f)
