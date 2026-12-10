"""sov-expert: SOV Expert Kit."""

from __future__ import annotations

from sov_expert.config import (
    ApiCheapSlotConfig,
    ConfigError,
    LocalBrokerConfig,
    RouterConfig,
    SpendingApprovalRequiredError,
    SubscriptionDisabledError,
    SubscriptionLaneConfig,
)
from sov_expert.egress import EgressAllowlistProxy, is_public_ip
from sov_expert.pack import (
    MAX_INDEX_BYTES,
    ExpertPack,
    PackValidationError,
    compose_packs,
    load_pack,
)
from sov_expert.state import StateError, StateStore, normalize_scope, scope_ancestors

__version__ = "0.1.1"
__all__ = [
    "__version__",
    "MAX_INDEX_BYTES",
    "ApiCheapSlotConfig",
    "ConfigError",
    "EgressAllowlistProxy",
    "ExpertPack",
    "LocalBrokerConfig",
    "PackValidationError",
    "RouterConfig",
    "SpendingApprovalRequiredError",
    "StateError",
    "StateStore",
    "SubscriptionDisabledError",
    "SubscriptionLaneConfig",
    "compose_packs",
    "is_public_ip",
    "load_pack",
    "normalize_scope",
    "scope_ancestors",
]
