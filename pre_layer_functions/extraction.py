# pre_layer_functions/extraction.py — regex-based key term extraction
#
# Self-skipping: returns None/empty for any field not found.
# Safe to always run, including on pure-knowledge queries with no listing.

from __future__ import annotations

import re
from typing import Any


def extract_key_terms(text: str) -> dict[str, Any]:
    """
    Extract structured fields from raw listing/agreement text using regex.

    Returns a dict with keys for each field; value is None if not found.
    This is a cheap no-op when there's nothing to find — do not gate it.
    """
    if not text or not text.strip():
        return _empty_result()

    return {
        "rent": _extract_rent(text),
        "deposit": _extract_deposit(text),
        "lockin_months": _extract_lockin(text),
        "notice_period": _extract_notice_period(text),
        "maintenance_responsibility": _extract_maintenance(text),
        "bhk_type": _extract_bhk(text),
        "locality": _extract_locality(text),
        "city": _extract_city(text),
        "broker_name": _extract_named_entity(text, "broker"),
        "landlord_name": _extract_named_entity(text, "landlord"),
        "builder_name": _extract_named_entity(text, "builder"),
        "project_name": _extract_project_name(text),
    }


def _empty_result() -> dict[str, Any]:
    return {
        "rent": None,
        "deposit": None,
        "lockin_months": None,
        "notice_period": None,
        "maintenance_responsibility": None,
        "bhk_type": None,
        "locality": None,
        "city": None,
        "broker_name": None,
        "landlord_name": None,
        "builder_name": None,
        "project_name": None,
    }


# ---------------------------------------------------------------------------
# Individual extractors
# ---------------------------------------------------------------------------

def _parse_amount(raw: str) -> int | None:
    """Convert an amount string like '25,000', '25000', '25k', '2.5L', '2.5 lakh' to int."""
    raw = raw.strip().replace(",", "").replace(" ", "")

    # Handle lakh/lac notation: 2.5L, 2.5 lakh, 2.5 lac
    m = re.match(r"(\d+(?:\.\d+)?)\s*(?:l(?:akh|ac)?)\b", raw, re.IGNORECASE)
    if m:
        return int(float(m.group(1)) * 100_000)

    # Handle k notation: 25k
    m = re.match(r"(\d+(?:\.\d+)?)\s*k\b", raw, re.IGNORECASE)
    if m:
        return int(float(m.group(1)) * 1_000)

    # Plain number
    m = re.match(r"(\d+)", raw)
    if m:
        return int(m.group(1))

    return None


def _extract_rent(text: str) -> int | None:
    """Extract monthly rent amount."""
    patterns = [
        r"rent\s*(?:is|:|-|of|amount)?\s*(?:rs\.?|₹|inr)?\s*([\d,]+(?:\.\d+)?\s*(?:k|l(?:akh|ac)?)?)",
        r"(?:rs\.?|₹|inr)\s*([\d,]+(?:\.\d+)?\s*(?:k|l(?:akh|ac)?)?)\s*(?:per\s+month|p\.?m\.?|/\s*month|monthly)",
        r"([\d,]+(?:\.\d+)?\s*(?:k|l(?:akh|ac)?)?)\s*(?:per\s+month|p\.?m\.?|/\s*month|monthly)\s*rent",
        r"monthly\s+rent\s*(?:is|:|-|of)?\s*(?:rs\.?|₹|inr)?\s*([\d,]+(?:\.\d+)?\s*(?:k|l(?:akh|ac)?)?)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return _parse_amount(m.group(1))
    return None


def _extract_deposit(text: str) -> int | None:
    """Extract security deposit amount."""
    patterns = [
        r"(?:security\s+)?deposit\s*(?:is|:|-|of|amount)?\s*(?:rs\.?|₹|inr)?\s*([\d,]+(?:\.\d+)?\s*(?:k|l(?:akh|ac)?)?)",
        r"(?:rs\.?|₹|inr)\s*([\d,]+(?:\.\d+)?\s*(?:k|l(?:akh|ac)?)?)\s*(?:security\s+)?deposit",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return _parse_amount(m.group(1))
    return None


def _extract_lockin(text: str) -> int | None:
    """Extract lock-in period in months."""
    patterns = [
        r"lock[- ]?in\s*(?:period|of)?\s*(?:is|:|-|of)?\s*(\d+)\s*(year|month|yr|mo)",
        r"(\d+)\s*(year|month|yr|mo)\w*\s*lock[- ]?in",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            unit = m.group(2).lower()
            if unit.startswith("y"):
                return val * 12
            return val
    return None


def _extract_notice_period(text: str) -> str | None:
    """Extract notice period mention."""
    m = re.search(
        r"notice\s+period\s*(?:is|:|-|of)?\s*(\d+\s*(?:day|week|month|yr|year)\w*)",
        text,
        re.IGNORECASE,
    )
    return m.group(0).strip() if m else None


def _extract_maintenance(text: str) -> str | None:
    """Extract maintenance responsibility mentions."""
    patterns = [
        r"(tenant|lessee|renter).{0,40}(maintenance|repair|upkeep)",
        r"(landlord|lessor|owner).{0,40}(maintenance|repair|upkeep)",
        r"(maintenance|repair).{0,40}(tenant|landlord|lessee|lessor|owner|renter)",
    ]
    matches = []
    for pat in patterns:
        found = re.findall(pat, text, re.IGNORECASE)
        for groups in found:
            matches.append(" ".join(groups).strip())
    return "; ".join(matches) if matches else None


def _extract_bhk(text: str) -> str | None:
    """Extract BHK type (e.g. '2BHK', '3 BHK')."""
    m = re.search(r"(\d)\s*bhk", text, re.IGNORECASE)
    return f"{m.group(1)}BHK" if m else None


def _extract_locality(text: str) -> str | None:
    """Extract locality — looks for common patterns like 'in <Locality>' or 'locality: <Name>'."""
    patterns = [
        r"(?:locality|area|location|sector|neighbourhood|neighborhood)\s*(?:is|:|-)\s*([A-Z][A-Za-z\s]{2,30})",
        r"(?:in|at|near)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,3})\s*(?:,|\.|;|\n|$)",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1).strip()
    return None


def _extract_city(text: str) -> str | None:
    """Extract city name from text."""
    # Common Indian metros and tier-2 cities
    cities = [
        "Mumbai", "Delhi", "Bangalore", "Bengaluru", "Hyderabad", "Chennai",
        "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Lucknow", "Gurgaon",
        "Gurugram", "Noida", "Ghaziabad", "Navi Mumbai", "Thane",
        "Chandigarh", "Indore", "Bhopal", "Kochi", "Coimbatore",
        "Mysore", "Mysuru", "Nagpur", "Vizag", "Visakhapatnam",
    ]
    text_lower = text.lower()
    for city in cities:
        if city.lower() in text_lower:
            return city
    return None


def _extract_named_entity(text: str, entity_type: str) -> str | None:
    """Extract a named entity (broker, landlord, builder) if explicitly labeled."""
    patterns = {
        "broker": [
            r"broker\s*(?:name|:|-|is)?\s*:?\s*([A-Z][A-Za-z\s]{2,40}?)(?:\.|,|;|\n|$)",
            r"(?:contact|through|via)\s+(?:broker\s+)?([A-Z][A-Za-z\s]{2,40}?)(?:\.|,|;|\n|$)",
        ],
        "landlord": [
            r"(?:landlord|owner|lessor)\s*(?:name|:|-|is)?\s*:?\s*([A-Z][A-Za-z\s]{2,40}?)(?:\.|,|;|\n|$)",
        ],
        "builder": [
            r"(?:builder|developer|promoter)\s*(?:name|:|-|is)?\s*:?\s*([A-Z][A-Za-z\s]{2,40}?)(?:\.|,|;|\n|$)",
        ],
    }
    for pat in patterns.get(entity_type, []):
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None


def _extract_project_name(text: str) -> str | None:
    """Extract project/society name if explicitly labeled."""
    patterns = [
        r"(?:project|society|complex|apartment|tower|residence)\s*(?:name|:|-|is)?\s*:?\s*([A-Z][A-Za-z0-9\s]{2,50}?)(?:\.|,|;|\n|$)",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None
