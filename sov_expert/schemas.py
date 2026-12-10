"""Versioned JSON Schema 2020-12 contract registry & validator for composable SOV Apps."""

from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

_SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"
_CONTRACT_RE = re.compile(r"^sov\.([a-z0-9]+(?:\.[a-z0-9]+)*)@([1-9][0-9]*)$")


class ContractValidationError(ValueError):
    """Raised when a SOV App payload violates its declared JSON Schema 2020-12 contract."""


def list_contracts() -> list[str]:
    out: list[str] = []
    for p in sorted(_SCHEMAS_DIR.glob("*.json")):
        if m := re.fullmatch(r"(.+)\.v([1-9][0-9]*)\.json", p.name):
            out.append(f"sov.{m.group(1)}@{m.group(2)}")
    return out


@lru_cache(maxsize=32)
def _load_schema_raw(contract_id: str) -> dict[str, Any]:
    m = _CONTRACT_RE.fullmatch(str(contract_id or "").strip())
    if m is None:
        raise ContractValidationError(f"Invalid contract ID: {contract_id!r}")
    path = (_SCHEMAS_DIR / f"{m.group(1)}.v{m.group(2)}.json").resolve()
    if not path.is_relative_to(_SCHEMAS_DIR) or not path.is_file():
        raise ContractValidationError(f"Unknown contract schema: {contract_id!r}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_schema(contract_id: str) -> dict[str, Any]:
    return copy.deepcopy(_load_schema_raw(contract_id))


@lru_cache(maxsize=32)
def _validator_for(contract_id: str) -> Draft202012Validator:
    return Draft202012Validator(_load_schema_raw(contract_id))


def validate_contract(contract_id: str, payload: Any) -> dict[str, Any]:
    validator = _validator_for(contract_id)
    errors = sorted(validator.iter_errors(payload), key=lambda e: [str(p) for p in e.path])
    if errors:
        e = errors[0]
        loc = ".".join(str(p) for p in e.path) or "<root>"
        raise ContractValidationError(f"{contract_id} invalid at {loc}: {e.message}")
    if not isinstance(payload, dict):
        raise ContractValidationError(f"{contract_id}: payload must be a JSON object")
    return payload
