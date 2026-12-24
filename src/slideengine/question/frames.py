"""The closed frame: the value lists a question spec may use, read from registry data."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from ..config import read_registry_yaml


@lru_cache(maxsize=None)
def load_frames() -> dict[str, Any]:
    return read_registry_yaml("question", "frames.yaml")


@lru_cache(maxsize=None)
def load_templates() -> dict[str, Any]:
    return read_registry_yaml("question", "sub_question_templates.yaml")


def cue_types(question: str) -> list[str]:
    """Question types whose cue words appear in the question, highest type first
    (research doc 17, section 3.2: a word list to cross-check the model's type)."""
    frames = load_frames()
    text = question.lower()
    words = set(re.findall(r"[a-z]+", text))
    found = []
    for qtype in frames["type_precedence"]:
        cues = frames["type_cues"].get(qtype, {})
        if words & set(cues.get("words", [])) or any(phrase in text for phrase in cues.get("phrases", [])):
            found.append(qtype)
    return found


def higher_type(first: str, second: str) -> str:
    order = load_frames()["type_precedence"]
    return min(first, second, key=order.index)
