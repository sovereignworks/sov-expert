"""sov-expert: SOV Expert Kit."""

from __future__ import annotations

from sov_expert.changesets import ChangesetStore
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
    UiResourceSpec,
    compose_packs,
    load_pack,
)
from sov_expert.schemas import (
    ContractValidationError,
    list_contracts,
    load_schema,
    validate_contract,
)
from sov_expert.state import StateError, StateStore, normalize_scope, scope_ancestors

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "MAX_INDEX_BYTES",
    "ApiCheapSlotConfig",
    "ChangesetStore",
    "ConfigError",
    "ContractValidationError",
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
    "UiResourceSpec",
    "compose_packs",
    "is_public_ip",
    "list_contracts",
    "load_pack",
    "load_schema",
    "normalize_scope",
    "scope_ancestors",
    "validate_contract",
]
