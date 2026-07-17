# pre_layer_functions/affordability.py — deterministic deposit-to-rent ratio
#
# Returns None if either rent or deposit is missing (do not attempt
# affordability calc on partial data). No LLM involved, ever.

from __future__ import annotations

from typing import Any

import config


def calculate_affordability(rent: int | None, deposit: int | None) -> dict[str, Any] | None:
    """
    Calculate deposit-to-rent ratio and flag if it exceeds the threshold.

    Returns None if rent or deposit is missing — partial data is not actionable.
    Returns a dict with ratio and whether it's flagged.
    """
    if rent is None or deposit is None:
        return None

    if rent <= 0:
        return None

    ratio = round(deposit / rent, 2)
    flagged = ratio > config.DEPOSIT_RATIO_FLAG_THRESHOLD

    return {
        "deposit_to_rent_ratio": ratio,
        "flagged": flagged,
        "threshold": config.DEPOSIT_RATIO_FLAG_THRESHOLD,
        "explanation": (
            f"Deposit ({deposit:,}) is {ratio}x the monthly rent ({rent:,}). "
            + (
                f"This exceeds the typical threshold of {config.DEPOSIT_RATIO_FLAG_THRESHOLD}x "
                "and is worth questioning."
                if flagged
                else "This is within the typical range."
            )
        ),
    }
