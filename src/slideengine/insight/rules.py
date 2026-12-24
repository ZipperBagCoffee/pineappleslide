"""Rule data of the insight stage, read from `registry/insight/*.yaml`.

Thresholds, weights and gate rules live in those files with their source; this module
gives them a checked form. A value without a source is an error.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from ..config import read_registry_yaml
from ..specs import SpecError


class Values:
    """Sourced values by dotted path, e.g. `series_shape.min_periods`."""

    def __init__(self, file: str, entries: dict[str, dict[str, Any]]):
        self.file, self.entries = file, entries

    def get(self, path: str) -> Any:
        if path not in self.entries:
            raise SpecError(f"registry/insight/{self.file} has no value {path!r}")
        return self.entries[path]["value"]

    def proposed(self) -> list[str]:
        """Paths of the values no outside source fixes."""
        return sorted(path for path, entry in self.entries.items() if entry.get("proposed"))


def _flatten(file: str, node: Any, path: str, out: dict[str, dict[str, Any]]) -> None:
    if isinstance(node, dict) and "value" in node:
        if not node.get("source"):
            raise SpecError(f"registry/insight/{file} {path}: a value needs a source")
        out[path] = node
        return
    if not isinstance(node, dict):
        raise SpecError(f"registry/insight/{file} {path}: expected a group or an entry with `value` and `source`")
    for key, child in node.items():
        _flatten(file, child, f"{path}.{key}" if path else str(key), out)


def _values(file: str) -> Values:
    entries: dict[str, dict[str, Any]] = {}
    _flatten(file, read_registry_yaml("insight", file), "", entries)
    return Values(file, entries)


@dataclass(frozen=True)
class FilterRules:
    """The gate rules of filters.yaml; the ids are what the selection record cites."""

    trivial: dict[str, dict[str, Any]]          # by name
    duplicates: dict[str, dict[str, Any]]       # by name
    placement: dict[str, dict[str, Any]]        # by name
    multiplicity: dict[str, Any]
    reversal: dict[str, Any]

    def rule_id(self, group: str, name: str) -> str:
        rules = getattr(self, group)
        if name not in rules:
            raise SpecError(f"registry/insight/filters.yaml has no {group} rule named {name!r}")
        return rules[name]["id"]


@dataclass(frozen=True)
class InsightRules:
    detectors: Values
    priority: Values
    exhibits: Values
    filters: FilterRules


@lru_cache(maxsize=None)
def load_insight_rules() -> InsightRules:
    raw = read_registry_yaml("insight", "filters.yaml")
    groups = {}
    for group in ("trivial", "duplicates", "placement"):
        rules = raw.get(group) or []
        missing = [r for r in rules if not all(r.get(k) for k in ("id", "name", "description", "source"))]
        if missing:
            raise SpecError(f"registry/insight/filters.yaml {group}: every rule needs id, name, description and source")
        groups[group] = {r["name"]: r for r in rules}
    for single in ("multiplicity", "reversal"):
        if not all(raw.get(single, {}).get(k) for k in ("id", "description", "source")):
            raise SpecError(f"registry/insight/filters.yaml {single}: needs id, description and source")
    reversal = dict(raw["reversal"])
    for key in ("levels_min", "levels_max"):
        reversal[key] = reversal[key]["value"]
    filters = FilterRules(trivial=groups["trivial"], duplicates=groups["duplicates"], placement=groups["placement"],
                          multiplicity=raw["multiplicity"], reversal=reversal)
    return InsightRules(detectors=_values("detectors.yaml"), priority=_values("priority.yaml"),
                        exhibits=_values("exhibits.yaml"), filters=filters)
