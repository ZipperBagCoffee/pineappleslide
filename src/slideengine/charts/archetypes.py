"""The drawing archetypes as chart selection needs them: fields and option names.

Read from `registry/charts/archetypes.yaml`, the contract between the chart registry and the
drawing functions. Selection uses it to keep a chart spec inside what its drawing function reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from ..config import read_registry_yaml
from ..specs import SpecError


@dataclass(frozen=True)
class ArchetypeField:
    name: str
    types: tuple[str, ...]
    required: bool
    max_count: int


@dataclass(frozen=True)
class Archetype:
    name: str
    kind: str                                  # chart | composite
    table: str                                 # data | analysis_result | chart_spec
    fields: tuple[ArchetypeField, ...]
    options: dict[str, Any]                    # option name -> default
    option_values: dict[str, tuple[Any, ...]]  # option name -> accepted values, where the file lists them

    def field(self, name: str) -> ArchetypeField | None:
        return next((f for f in self.fields if f.name == name), None)


@dataclass(frozen=True)
class Archetypes:
    by_name: dict[str, Archetype]
    common_options: dict[str, Any]             # option name -> default
    transforms: tuple[str, ...]

    def get(self, name: str) -> Archetype:
        if name not in self.by_name:
            raise SpecError(f"registry/charts/archetypes.yaml has no archetype {name!r}")
        return self.by_name[name]

    def knows_option(self, archetype: str, option: str) -> bool:
        return option in self.common_options or option in self.get(archetype).options


@lru_cache(maxsize=None)
def load_archetypes() -> Archetypes:
    raw = read_registry_yaml("charts", "archetypes.yaml")
    by_name = {}
    for entry in raw["archetypes"]:
        fields = tuple(ArchetypeField(name=f["name"], types=tuple(f["types"]), required=bool(f["required"]),
                                      max_count=int(f.get("max_count", 1))) for f in entry.get("fields", []))
        options = {o["name"]: o.get("default") for o in entry.get("options", [])}
        values = {o["name"]: tuple(o["values"]) for o in entry.get("options", []) if isinstance(o.get("values"), list)}
        by_name[entry["name"]] = Archetype(name=entry["name"], kind=entry["kind"], table=entry["table"], fields=fields,
                                           options=options, option_values=values)
    common = {o["name"]: o.get("default") for o in raw["common_options"]}
    return Archetypes(by_name=by_name, common_options=common, transforms=tuple(t["name"] for t in raw["transforms"]))
