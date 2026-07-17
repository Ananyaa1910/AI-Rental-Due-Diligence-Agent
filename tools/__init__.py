# tools — the 5 tools bound to the agent via bind_tools (§4)
#
# Do not add tools beyond these 5 for MVP (guardrail #9).

from tools.rent_comparables import search_rent_comparables
from tools.entity_reputation import search_entity_reputation
from tools.rera_check import check_rera_registration
from tools.locality_info import search_locality_info
from tools.verification_query import post_verification_query

all_tools = [
    search_rent_comparables,
    search_entity_reputation,
    check_rera_registration,
    search_locality_info,
    post_verification_query,
]

__all__ = [
    "all_tools",
    "search_rent_comparables",
    "search_entity_reputation",
    "check_rera_registration",
    "search_locality_info",
    "post_verification_query",
]
