"""Reads the engine's data files (theme, layouts, fixed wording, limits).

Rules and values live in `registry/` as data, not in code. This module is the
one place that reads them, and it fails loudly on a missing or broken file.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from .specs import Box, SpecError

REGISTRY_DIR = Path(__file__).parent / "registry"


def registry_path(*parts: str) -> Path:
    return REGISTRY_DIR.joinpath(*parts)


def read_registry_yaml(*parts: str) -> Any:
    path = registry_path(*parts)
    if not path.is_file():
        raise SpecError(f"engine data file missing: {path}")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SpecError(f"engine data file {path} is not valid YAML ({exc})") from None


# ---------------------------------------------------------------- languages

def available_languages() -> list[str]:
    """Languages that have a fixed-wording file."""
    return sorted(p.stem for p in registry_path("text").glob("*.yaml"))


@lru_cache(maxsize=None)
def load_text(language: str) -> dict[str, dict[str, str]]:
    """Fixed wording for a language. An unknown language is an error, not a silent fallback."""
    if language not in available_languages():
        raise SpecError(
            f"language {language!r} has no wording file; available: {', '.join(available_languages())}. "
            f"Add {registry_path('text', language + '.yaml')} to support it."
        )
    return read_registry_yaml("text", f"{language}.yaml")


def phrase(language: str, group: str, key: str, **values: Any) -> str:
    """One fixed phrase, with its blanks filled."""
    pack = load_text(language)
    try:
        template = pack[group][key]
    except KeyError:
        raise SpecError(f"wording {group}.{key} is missing for language {language!r}") from None
    return template.format(**values)


# ---------------------------------------------------------------- theme

@lru_cache(maxsize=None)
def load_theme(name: str = "default") -> dict[str, Any]:
    return read_registry_yaml("theme", f"{name}.yaml")


def fonts_for(language: str, theme: str = "default") -> list[str]:
    """Font names in fallback order: the first is the main font for the language."""
    fonts = load_theme(theme)["fonts"]
    return list(fonts["by_language"].get(language, fonts["default"]))


def font_size(role: str, theme: str = "default") -> float:
    sizes = load_theme(theme)["font_sizes_pt"]
    if role not in sizes:
        raise SpecError(f"theme {theme!r} has no font size for text role {role!r}")
    return float(sizes[role])


def color(name: str, theme: str = "default") -> str:
    colors = load_theme(theme)["colors"]
    if name not in colors or not isinstance(colors[name], str):
        raise SpecError(f"theme {theme!r} has no single color named {name!r}")
    return colors[name]


# ---------------------------------------------------------------- layouts and limits

@lru_cache(maxsize=None)
def load_layouts() -> dict[str, Any]:
    return read_registry_yaml("layouts.yaml")


def layout_names() -> list[str]:
    return sorted(load_layouts()["layouts"])


def slot(layout: str, name: str) -> Box:
    """The box of a named slot. `title`, `source` and `page_number` are shared by all layouts."""
    data = load_layouts()
    if layout not in data["layouts"]:
        raise SpecError(f"unknown slide layout {layout!r}; available: {', '.join(layout_names())}")
    slots = data["layouts"][layout]["slots"]
    if name in slots:
        return Box(**slots[name])
    if name in data["shared"] and data["layouts"][layout]["kind"] != "cover":
        return Box(**data["shared"][name])
    raise SpecError(f"layout {layout!r} has no slot {name!r} (slots: {', '.join(slots)})")


def layout_kind(layout: str) -> str:
    data = load_layouts()
    if layout not in data["layouts"]:
        raise SpecError(f"unknown slide layout {layout!r}; available: {', '.join(layout_names())}")
    return data["layouts"][layout]["kind"]


@lru_cache(maxsize=None)
def load_limits() -> dict[str, Any]:
    return read_registry_yaml("limits.yaml")
