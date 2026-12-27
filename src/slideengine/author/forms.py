"""The charts of the catalog in words, for whoever chooses the form of a picture: what one compares in them, and for how much data they are.

`quick` chooses from this catalog by its rules. A report draws each picture by code of its own, so here the catalog is a reminder and no limit: without it a
model draws lines, bars and dots, and does not weigh a box plot or a beeswarm where one would show more."""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache

from ..charts.registry import ChartItem, load_chart_registry
from .ask import prompt

COUNTED = {"obs_per_group": "cases in each group", "n_rows": "cases", "n_groups": "groups", "n_categories": "categories", "n_time_points": "points in time",
           "n_series": "series", "n_cycles": "cycles"}            # the conditions of the catalog that say for how much data a form is, ...
NEEDED = {"has_geo": "places", "has_boundary": "borders of the areas"}          # ... and what the data must hold for it
LEAST = ("obs_per_group", "n_rows", "n_cycles")      # too few of these and a form shows nothing. The other lower limits only tell `quick` which of two forms it takes.
KNOWN = ("high", "medium", "low")
PLAIN_TABLE = "CH-0112"


@lru_cache(maxsize=None)
def charts(fields: bool = False) -> str:
    """The charts the engine can draw and does not advise against: the general ones by purpose, well-known ones first. `fields`: also the names of those that mostly one field uses.
    A single number is no chart, and one without a purpose of its own puts several others together."""
    purposes, special = defaultdict(list), defaultdict(list)
    for item in sorted(load_chart_registry().items, key=lambda item: KNOWN.index(item.familiarity)):
        if item.status != "drawable" or item.tier == "discouraged" or item.id == PLAIN_TABLE:          # a plain table is a block of the page and no picture
            continue
        if item.tier == "specialist":
            special[item.domain or "general"].append(_name(item))
        elif item.intents and item.intents[0] != "SINGLE_VALUE":
            purposes[item.intents[0].lower()].append(_name(item) + _amount(item))
    named = [f"- {field.replace('-', ', ')}: {'; '.join(names)}" for field, names in special.items()]
    return prompt("charts", fields="\n".join(["What one field or another uses. A report of any field can take them, where its readers see what stands in them:", *named]) if fields else "",
                  **{purpose: "; ".join(names) for purpose, names in purposes.items()}).strip()


def _name(item: ChartItem) -> str:
    return re.sub(r" \([^)]*\)", "", item.name_en)


def _amount(item: ChartItem) -> str:
    amounts = []
    for each in item.conditions:
        if each.var not in COUNTED or each.op not in ("between", ">=", "<="):
            continue
        least, most = each.value if each.op == "between" else (each.value, None) if each.op == ">=" else (None, each.value)
        least = least if each.var in LEAST else None
        if least or most:
            amounts.append(f"{least} to {most} {COUNTED[each.var]}" if least and most else f"at least {least} {COUNTED[each.var]}" if least else f"at most {most} {COUNTED[each.var]}")
    amounts += [f"needs {NEEDED[each.var]}" for each in item.conditions if each.var in NEEDED and each.value is True]
    return f" ({', '.join(amounts)})" if amounts else ""
