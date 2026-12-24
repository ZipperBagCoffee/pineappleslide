"""Shared base for every data format that travels between engine stages.

Every format forbids unknown fields and is validated once, where the data enters
a stage. A failed validation names each wrong field and why, then stops.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

FORMAT_VERSION = 1

# The 12 message intents (research doc 08, section 2.1).
Intent = Literal[
    "MAGNITUDE", "RANKING", "TREND", "PART_WHOLE", "DEVIATION", "DISTRIBUTION",
    "CORRELATION", "FLOW", "SPATIAL", "UNCERTAINTY", "LOOKUP", "SINGLE_VALUE",
]
INTENTS: tuple[str, ...] = Intent.__args__  # type: ignore[attr-defined]

# Field measurement types (research doc 08, section 2.1): nominal, ordinal, quantitative, temporal.
FieldType = Literal["N", "O", "Q", "T"]

Audience = Literal["executive", "practitioner", "expert"]
Purpose = Literal["present", "read"]

# How strongly a statement may be worded (research I002, synthesis 4).
ClaimStatus = Literal["observed", "associated", "hypothesis", "verified"]


class Spec(BaseModel):
    """Base model: unknown fields are an error, not silently dropped."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SpecError(ValueError):
    """A data format was violated. The message lists each wrong field and why."""


S = TypeVar("S", bound=Spec)


def load_spec(model: type[S], data: Any, what: str) -> S:
    """Validate `data` as `model`; on failure raise SpecError naming every wrong field."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        errors = exc.errors()
        lines = [f"{what}: {len(errors)} invalid field(s)"]
        for err in errors:
            where = ".".join(str(part) for part in err["loc"]) or "(whole document)"
            shown = repr(err.get("input"))
            if len(shown) > 80:
                shown = shown[:77] + "..."
            lines.append(f"  - {where}: {err['msg']} (got {shown})")
        raise SpecError("\n".join(lines)) from None


def read_data_file(path: Path) -> Any:
    """Read a .json or .yaml file into plain data; fail loudly on anything else."""
    path = Path(path)
    if not path.is_file():
        raise SpecError(f"{path}: file not found")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise SpecError(f"{path}: not valid JSON ({exc})") from None
    if suffix in (".yaml", ".yml"):
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise SpecError(f"{path}: not valid YAML ({exc})") from None
    raise SpecError(f"{path}: unsupported file type {suffix!r} (use .json or .yaml)")


def load_spec_file(model: type[S], path: Path, what: str | None = None) -> S:
    return load_spec(model, read_data_file(path), what or f"{model.__name__} in {path}")


def dump_spec_file(spec: Spec, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
