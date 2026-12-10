"""Capability-tier routing and strict subscription/spending safety configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when router configuration violates safety or type invariants."""


class SubscriptionDisabledError(PermissionError):
    """Raised when a subscription lane is requested but not explicitly enabled."""


class SpendingApprovalRequiredError(PermissionError):
    """Raised when the optional api-cheap paid slot is requested without Mark's approval."""


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ConfigError(
            f"{name} must be a real YAML boolean (true/false), got {type(val).__name__}"
        )
    return val


@dataclass(frozen=True)
class LocalBrokerConfig:
    base_url: str = "http://127.0.0.1:8080"
    model: str = "local-junior"
    timeout_s: float = 60.0
    max_tool_steps: int = 6


@dataclass(frozen=True)
class SubscriptionLaneConfig:
    name: str
    vendor_profile: str
    command: tuple[str, ...]
    allow_network: bool = False
    allowed_egress_hosts: tuple[str, ...] = ()
    env_allowlist: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if _require_bool(self.allow_network, f"subscription_lanes.{self.name}.allow_network"):
            raise ConfigError(
                f"{self.name}.allow_network=true is forbidden; use allowed_egress_hosts"
            )
        if not self.vendor_profile.strip():
            raise ConfigError(f"subscription_lanes.{self.name}.vendor_profile is required")


@dataclass(frozen=True)
class ApiCheapSlotConfig:
    enabled: bool = False
    approved_by_mark: bool = False
    provider: str = ""
    base_url: str = ""
    model: str = ""

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "api_cheap.enabled")
        _require_bool(self.approved_by_mark, "api_cheap.approved_by_mark")


@dataclass(frozen=True)
class ResolvedLane:
    lane_id: str
    kind: str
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
        if _require_bool(self.allow_background_polling, "allow_background_polling"):
            raise ConfigError("Background polling of subscriptions is strictly forbidden")
        if self.api_cheap.enabled and not (
            self.api_cheap.approved_by_mark
            and self.api_cheap.provider.strip()
            and self.api_cheap.base_url.strip()
        ):
            raise SpendingApprovalRequiredError(
                "api-cheap requires approved_by_mark=true and provider"
            )
        for s in self.enabled_subscriptions:
            if s not in self.subscription_lanes:
                raise ConfigError(f"enabled_subscriptions references undefined lane: {s!r}")
        known = set(self.local_lanes) | set(self.subscription_lanes) | {"api-cheap"}
        for tier, target in self.tiers.items():
            if target not in known:
                raise ConfigError(f"tiers.{tier} references undefined lane: {target!r}")

    def resolve(self, tier_or_lane: str | None = None) -> ResolvedLane:
        lane_id = self.tiers.get(target := tier_or_lane or self.default_tier, target)
        if lane_id == "api-cheap":
            if not (self.api_cheap.enabled and self.api_cheap.approved_by_mark):
                raise SpendingApprovalRequiredError("api-cheap is disabled without Mark's approval")
            return ResolvedLane("api-cheap", "api-cheap", api_cheap=self.api_cheap)
        if lane_id in self.local_lanes:
            return ResolvedLane(lane_id, "local", local=self.local_lanes[lane_id])
        if lane_id in self.subscription_lanes:
            if lane_id not in self.enabled_subscriptions:
                raise SubscriptionDisabledError(f"Subscription lane {lane_id!r} is disabled")
            return ResolvedLane(
                lane_id, "subscription", subscription=self.subscription_lanes[lane_id]
            )
        raise ConfigError(f"Unknown capability tier or lane: {target!r}")


def _parse_subscription_lane(sname: str, sdata: object) -> SubscriptionLaneConfig:
    if not isinstance(sdata, dict):
        raise ConfigError(f"Invalid subscription lane {sname!r}")
    cmd = sdata.get("command") or []
    vp = sdata.get("vendor_profile")
    egress = sdata.get("allowed_egress_hosts") or []
    if not (isinstance(cmd, list) and cmd and all(isinstance(x, str) for x in cmd)):
        raise ConfigError(f"Subscription lane {sname!r} requires a non-empty command list")
    if not isinstance(vp, str) or not vp.strip():
        raise ConfigError(f"Subscription lane {sname!r} requires an explicit vendor_profile")
    if not isinstance(egress, list) or not all(isinstance(x, str) for x in egress):
        raise ConfigError(f"Subscription lane {sname!r} allowed_egress_hosts must be strings")
    return SubscriptionLaneConfig(
        name=sname,
        vendor_profile=vp.strip(),
        command=tuple(cmd),
        allow_network=_require_bool(sdata.get("allow_network", False), f"{sname}.allow_network"),
        allowed_egress_hosts=tuple(x.strip().lower() for x in egress if x.strip()),
        env_allowlist=tuple(str(x) for x in (sdata.get("env_allowlist") or [])),
    )


def load_router_config(path: str | Path | None) -> RouterConfig:
    """Load router configuration YAML with strict boolean validation."""
    if path is None:
        return RouterConfig()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        return RouterConfig()
    if not isinstance(raw, dict):
        raise ConfigError("Router config must be a YAML mapping")
    if _require_bool(raw.get("allow_background_polling", False), "allow_background_polling"):
        raise ConfigError("allow_background_polling must be false")
    enabled_subs = raw.get("enabled_subscriptions") or []
    if not isinstance(enabled_subs, list) or not all(isinstance(x, str) for x in enabled_subs):
        raise ConfigError("enabled_subscriptions must be a list of lane names")
    local_lanes = {
        str(k): LocalBrokerConfig(
            base_url=str(v.get("base_url", "http://127.0.0.1:8080")),
            model=str(v.get("model", "local-junior")),
            timeout_s=float(v.get("timeout_s", 60.0)),
            max_tool_steps=int(v.get("max_tool_steps", 6)),
        )
        for k, v in (raw.get("local_lanes") or {"local-default": {}}).items()
        if isinstance(v, dict)
    }
    sub_lanes = {
        str(sname): _parse_subscription_lane(str(sname), sdata)
        for sname, sdata in (raw.get("subscription_lanes") or {}).items()
    }
    tiers_raw: dict[str, Any] = raw.get("tiers") or {"fast-local": next(iter(local_lanes))}
    cheap = raw.get("api_cheap") or {}
    if not isinstance(cheap, dict):
        raise ConfigError("api_cheap must be a mapping")
    api_cheap = ApiCheapSlotConfig(
        enabled=_require_bool(cheap.get("enabled", False), "api_cheap.enabled"),
        approved_by_mark=_require_bool(
            cheap.get("approved_by_mark", False), "api_cheap.approved_by_mark"
        ),
        provider=str(cheap.get("provider", "")),
        base_url=str(cheap.get("base_url", "")),
        model=str(cheap.get("model", "")),
    )
    return RouterConfig(
        default_tier=str(raw.get("default_tier", "fast-local")),
        allow_background_polling=False,
        enabled_subscriptions=tuple(enabled_subs),
        local_lanes=local_lanes,
        subscription_lanes=sub_lanes,
        tiers={str(k): str(v) for k, v in tiers_raw.items()},
        api_cheap=api_cheap,
    )
