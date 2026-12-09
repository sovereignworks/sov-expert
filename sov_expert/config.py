"""Capability-tier routing and subscription/spending safety configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when router configuration violates safety invariants."""


class SubscriptionDisabledError(PermissionError):
    """Raised when a subscription lane is requested but not explicitly enabled."""


class SpendingApprovalRequiredError(PermissionError):
    """Raised when the optional api-cheap paid slot is requested without Mark's approval."""


@dataclass(frozen=True)
class LocalBrokerConfig:
    base_url: str = "http://127.0.0.1:8080"
    model: str = "local-junior"
    timeout_s: float = 60.0
    max_tool_steps: int = 6


@dataclass(frozen=True)
class SubscriptionLaneConfig:
    name: str
    vendor_profile: str  # e.g., "claude", "codex", "agy"
    command: tuple[str, ...]
    allow_network: bool = True
    env_allowlist: tuple[str, ...] = ()


@dataclass(frozen=True)
class ApiCheapSlotConfig:
    """Blank disabled-by-default paid API slot; requires Mark's explicit word to enable."""

    enabled: bool = False
    approved_by_mark: bool = False
    provider: str = ""
    base_url: str = ""
    model: str = ""


@dataclass(frozen=True)
class ResolvedLane:
    lane_id: str
    kind: str  # "local" | "subscription" | "api-cheap"
    local: LocalBrokerConfig | None = None
    subscription: SubscriptionLaneConfig | None = None
    api_cheap: ApiCheapSlotConfig | None = None


@dataclass(frozen=True)
class RouterConfig:
    default_tier: str = "fast-local"
    allow_background_polling: bool = False
    enabled_subscriptions: tuple[str, ...] = ()
    local_lanes: dict[str, LocalBrokerConfig] = field(
        default_factory=lambda: {"local-default": LocalBrokerConfig()}
    )
    subscription_lanes: dict[str, SubscriptionLaneConfig] = field(default_factory=dict)
    tiers: dict[str, str] = field(default_factory=lambda: {"fast-local": "local-default"})
    api_cheap: ApiCheapSlotConfig = field(default_factory=ApiCheapSlotConfig)

    def __post_init__(self) -> None:
        if self.allow_background_polling:
            raise ConfigError("Background polling of subscriptions is strictly forbidden")
        if self.api_cheap.enabled and (
            not self.api_cheap.approved_by_mark
            or not self.api_cheap.provider.strip()
            or not self.api_cheap.base_url.strip()
        ):
            raise SpendingApprovalRequiredError(
                "api-cheap slot cannot be enabled without approved_by_mark=true and provider config"
            )

    def resolve(self, tier_or_lane: str | None = None) -> ResolvedLane:
        target = tier_or_lane or self.default_tier
        lane_id = self.tiers.get(target, target)

        if lane_id == "api-cheap":
            if not self.api_cheap.enabled or not self.api_cheap.approved_by_mark:
                raise SpendingApprovalRequiredError(
                    "api-cheap slot is disabled by default and requires Mark's explicit approval"
                )
            return ResolvedLane(lane_id="api-cheap", kind="api-cheap", api_cheap=self.api_cheap)

        if lane_id in self.local_lanes:
            return ResolvedLane(lane_id=lane_id, kind="local", local=self.local_lanes[lane_id])

        if lane_id in self.subscription_lanes:
            if lane_id not in self.enabled_subscriptions:
                raise SubscriptionDisabledError(
                    f"Subscription lane {lane_id!r} is disabled (enabled_subscriptions="
                    f"{list(self.enabled_subscriptions)})"
                )
            return ResolvedLane(
                lane_id=lane_id,
                kind="subscription",
                subscription=self.subscription_lanes[lane_id],
            )

        raise ConfigError(f"Unknown capability tier or lane: {target!r}")


def load_router_config(path: str | Path | None) -> RouterConfig:
    """Load router configuration YAML, or return safe defaults when path is None."""
    if path is None:
        return RouterConfig()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        return RouterConfig()
    if not isinstance(raw, dict):
        raise ConfigError("Router config must be a YAML mapping")

    if raw.get("allow_background_polling", False):
        raise ConfigError("allow_background_polling must be false")

    enabled_subs_raw = raw.get("enabled_subscriptions") or []
    if not isinstance(enabled_subs_raw, list) or not all(
        isinstance(x, str) for x in enabled_subs_raw
    ):
        raise ConfigError("enabled_subscriptions must be a list of lane names")

    local_lanes: dict[str, LocalBrokerConfig] = {}
    for lname, ldata in (raw.get("local_lanes") or {"local-default": {}}).items():
        if not isinstance(ldata, dict):
            raise ConfigError(f"Invalid local lane {lname!r}")
        local_lanes[str(lname)] = LocalBrokerConfig(
            base_url=str(ldata.get("base_url", "http://127.0.0.1:8080")),
            model=str(ldata.get("model", "local-junior")),
            timeout_s=float(ldata.get("timeout_s", 60.0)),
            max_tool_steps=int(ldata.get("max_tool_steps", 6)),
        )

    sub_lanes: dict[str, SubscriptionLaneConfig] = {}
    for sname, sdata in (raw.get("subscription_lanes") or {}).items():
        if not isinstance(sdata, dict):
            raise ConfigError(f"Invalid subscription lane {sname!r}")
        cmd = sdata.get("command") or []
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
            raise ConfigError(f"Subscription lane {sname!r} requires a non-empty command list")
        env_allow = sdata.get("env_allowlist") or []
        sub_lanes[str(sname)] = SubscriptionLaneConfig(
            name=str(sname),
            vendor_profile=str(sdata.get("vendor_profile", "generic")),
            command=tuple(cmd),
            allow_network=bool(sdata.get("allow_network", True)),
            env_allowlist=tuple(str(x) for x in env_allow),
        )

    tiers_raw: dict[str, Any] = raw.get("tiers") or {"fast-local": next(iter(local_lanes))}
    tiers = {str(k): str(v) for k, v in tiers_raw.items()}

    cheap_raw = raw.get("api_cheap") or {}
    if not isinstance(cheap_raw, dict):
        raise ConfigError("api_cheap must be a mapping")
    api_cheap = ApiCheapSlotConfig(
        enabled=bool(cheap_raw.get("enabled", False)),
        approved_by_mark=bool(cheap_raw.get("approved_by_mark", False)),
        provider=str(cheap_raw.get("provider", "")),
        base_url=str(cheap_raw.get("base_url", "")),
        model=str(cheap_raw.get("model", "")),
    )

    return RouterConfig(
        default_tier=str(raw.get("default_tier", "fast-local")),
        allow_background_polling=False,
        enabled_subscriptions=tuple(enabled_subs_raw),
        local_lanes=local_lanes,
        subscription_lanes=sub_lanes,
        tiers=tiers,
        api_cheap=api_cheap,
    )
