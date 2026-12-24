"""The order categories have by themselves: two, three, four rooms; Low, Medium, High."""

from __future__ import annotations

import re
from functools import lru_cache

from ..config import read_registry_yaml


@lru_cache(maxsize=1)
def _number_words() -> dict[str, int]:
    words = read_registry_yaml("charts", "selection.yaml")["natural_order"]["number_words"]
    return {word: number for names in words.values() for number, word in enumerate(names)}


def _leading_number(label: str) -> tuple[float, str, bool] | None:
    """(number, the rest, is it a range) of a label that starts with a quantity: "Three rooms", "3회", "20-29", "65+"."""
    text = label.strip().casefold()
    first, _, rest = text.partition(" ")
    if first in _number_words():
        return _number_words()[first], rest.strip(), False
    found = re.match(r"([<>≤≥]=?)?\s*(\d+(?:\.\d+)?)(\s*[-–~]\s*\d+(?:\.\d+)?|\s*\+)?\s*(.*)$", text)
    if not found:
        return None
    below = 0.5 if (found.group(1) or "").startswith(("<", "≤")) else 0       # "<20" comes before "20-29"
    return float(found.group(2)) - below, found.group(4), bool(found.group(1) or found.group(3))


def natural_order(labels, declared=()) -> list | None:
    """The labels in their own order, or None when nothing says that they have one.

    `declared` is the order the person gave (RunInputs.state_order). Next come the ordered scales of
    registry/question/profile_rules.yaml, then quantities of one thing. A number that follows its noun ("Store 3") is a
    name and gives no order, and neither do bare numbers, which can be codes.
    """
    labels = list(dict.fromkeys(labels))
    if len(labels) < 2 or not all(isinstance(label, str) for label in labels):
        return None
    scales = read_registry_yaml("question", "profile_rules.yaml")["types"]["ordered_scales"]
    for scale in ([list(map(str, declared))] if declared else []) + scales:
        rank = {step.casefold(): place for place, step in enumerate(scale)}
        if all(label.strip().casefold() in rank for label in labels):
            return sorted(labels, key=lambda label: rank[label.strip().casefold()])
    numbers = [_leading_number(label) for label in labels]
    if None in numbers:
        return None
    things = {re.sub(r"s$", "", rest) for _, rest, _ in numbers}       # "1 room", "2 rooms"
    named = things != {""} or any(is_range for _, _, is_range in numbers)
    if len(things) != 1 or not named or len({number for number, _, _ in numbers}) != len(labels):
        return None
    return [label for _, label in sorted(zip([number for number, _, _ in numbers], labels))]
