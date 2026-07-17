# pre_layer_functions/clause_check.py — pattern matching against clause_patterns.json
#
# Returns an empty flags list if nothing matches or no agreement text is present.

from __future__ import annotations

import json
import os
import re
from typing import Any

import config

_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
_CLAUSE_PATTERNS_PATH = os.path.join(_DATA_DIR, "clause_patterns.json")


def check_clause_patterns(text: str) -> list[dict[str, Any]]:
    """
    Check text against clause_patterns.json.

    For patterns with a detection_hint (regex), flag if the pattern matches.
    For patterns with null detection_hint (absence patterns like 'missing_notice_period'),
    flag if the relevant concept is NOT mentioned in the text.

    Returns an empty list if nothing matches or text is empty/None.
    """
    if not text or not text.strip():
        return []

    patterns = _load_patterns()
    flags: list[dict[str, Any]] = []

    for pattern in patterns:
        hint = pattern.get("detection_hint")
        name = pattern["pattern_name"]

        if hint is not None:
            # Positive match — flag if the pattern IS found
            if re.search(hint, text, re.IGNORECASE):
                # Special handling for lock-in: only flag if it exceeds threshold
                if name == "unusually_long_lockin":
                    lockin_months = _extract_lockin_months(text, hint)
                    if lockin_months is not None and lockin_months > config.LOCKIN_MONTHS_FLAG_THRESHOLD:
                        flags.append(_make_flag(pattern, detail=f"Detected lock-in of {lockin_months} months"))
                else:
                    flags.append(_make_flag(pattern))
        else:
            # Absence match — flag if the concept is NOT mentioned
            if name == "missing_notice_period":
                if not re.search(r"notice\s+period", text, re.IGNORECASE):
                    flags.append(_make_flag(pattern))
            elif name == "no_deposit_refund_timeline":
                if not re.search(r"(refund|return).{0,40}(deposit|security)", text, re.IGNORECASE) and \
                   not re.search(r"(deposit|security).{0,40}(refund|return)", text, re.IGNORECASE):
                    flags.append(_make_flag(pattern))

    return flags


def _extract_lockin_months(text: str, hint_pattern: str) -> int | None:
    """Extract the lock-in period in months from the matched text."""
    m = re.search(hint_pattern, text, re.IGNORECASE)
    if not m:
        return None
    val = int(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("y"):
        return val * 12
    return val


def _make_flag(pattern: dict, detail: str | None = None) -> dict[str, Any]:
    """Create a flag dict from a matched pattern."""
    flag = {
        "source": "clause_check",
        "pattern_name": pattern["pattern_name"],
        "severity": pattern["severity"],
        "explanation": pattern["plain_language_explanation"],
    }
    if detail:
        flag["detail"] = detail
    return flag


def _load_patterns() -> list[dict[str, Any]]:
    """Load clause patterns from JSON file."""
    with open(_CLAUSE_PATTERNS_PATH, "r") as f:
        return json.load(f)
