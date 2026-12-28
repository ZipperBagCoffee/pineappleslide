"""The charts of the catalog in words, for whoever chooses the form of a picture, by what one compares in them.

`quick` chooses from this catalog by its rules, and the amounts of data that stand there are for these rules alone. A report draws each picture by code of
its own, so here the catalog is a reminder and no limit: without it a model draws lines, bars and dots, and does not weigh a box plot or a beeswarm where one
would show more."""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

from ..charts.registry import ChartItem, load_chart_registry
from .ask import prompt

KNOWN = ("high", "medium", "low")
PLAIN_TABLE = "CH-0112"


@lru_cache(maxsize=None)
def charts() -> str:
    """The general charts the engine can draw and does not advise against, by purpose, well-known ones first. A single number is no chart, and one without a purpose of its own puts several others together."""
    purposes = defaultdict(list)
    for item in sorted(load_chart_registry().items, key=lambda item: KNOWN.index(item.familiarity)):
        if item.status == "drawable" and item.tier not in ("discouraged", "specialist") and item.id != PLAIN_TABLE and item.intents and item.intents[0] != "SINGLE_VALUE":     # a plain table is a block of the page
            purposes[item.intents[0].lower()].append(_name(item))
    return prompt("charts", **{purpose: "; ".join(names) for purpose, names in purposes.items()}).strip()


def _name(item: ChartItem) -> str:
    return re.sub(r" \([^)]*\)", "", item.name_en)
