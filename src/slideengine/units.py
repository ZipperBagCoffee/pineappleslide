"""What the name of a data column says about its values: the unit, and the words a reader sees.

One place for the analysis, the insight stage and the charts, so that a fact and the axis that shows it agree.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

from .config import read_registry_yaml

_RATE = r"(?:_per_((?:\d+_)?[a-z]+))?"          # leak_kPa_per_min, visits_days_per_100_patients
_IN_BRACKETS = re.compile(r"\s*\(([^()]+)\)\s*$")


@lru_cache(maxsize=1)
def _suffixes() -> list[tuple[re.Pattern, str]]:
    """The endings of registry/methods/limits.yaml `display.unit_suffixes`, longest first, with or without a rate."""
    known = read_registry_yaml("methods", "limits.yaml")["display"]["unit_suffixes"]["value"]
    return [(re.compile(f"{re.escape(ending)}{_RATE}$", re.I), unit)
            for ending, unit in sorted(known.items(), key=lambda item: -len(item[0]))]


def _spelled(text: str) -> str:
    """A unit as a column name spells it: "kPa/min" and "kPa per min" are both kpa_per_min."""
    text = text.casefold().replace("%", "pct").replace("/", " per ")
    return re.sub(r"[^\w]+", "_", text).strip("_")


def _from_column(column: str) -> tuple[str, str]:
    """(name without its unit, unit). A name that ends in no known unit keeps its words and has unit ""."""
    for ending, unit in _suffixes():
        if (found := ending.search(column)) and found.start():
            per = found.group(1)
            return column[:found.start()], f"{unit}/{per.replace('_', ' ')}" if per else unit
    return column, ""


def name_and_unit(column: str, label: str = "") -> tuple[str, str]:
    """(what a reader calls the column, its unit). `label` is the author's own name for it, such as "Leak rate (kPa/min)".

    The brackets at the end of a label are a unit only when the column name ends the same way or the unit is a known
    one: "Revenue (net)" has none.
    """
    base, unit = _from_column(column)
    if not label:
        return base.replace("_", " "), unit
    if brackets := _IN_BRACKETS.search(label):
        written, spelled = brackets.group(1).strip(), _spelled(brackets.group(1))
        amount, _, per = spelled.partition("_per_")
        known = {_spelled(name) for _, name in _suffixes()}
        if (_spelled(column).endswith("_" + spelled) or (unit and spelled == _spelled(unit))
                or (not unit and amount in known and (per or "_per_" not in spelled))):
            return label[:brackets.start()], "%" if spelled == "pct" else written
    return label, unit


def column_unit(column: str, label: str = "") -> str:
    """The unit of a column's values from its name, else from the author's label. "" when neither says."""
    return name_and_unit(column, label)[1]


def difference_unit(unit: str) -> str:
    """The unit of a difference: two percentages differ by percentage points, two amounts by an amount."""
    return "pp" if unit == "%" else unit


def with_unit(name: str, unit: str) -> str:
    """An axis title: the name with its unit, which is not written twice."""
    return f"{name} ({unit})" if unit and not name.endswith(f"({unit})") else name


def uncertainty_decimals(uncertainty: float, decimals: int) -> int:
    """Decimals worth printing for an estimate with this standard uncertainty or interval half-width, at most `decimals`.

    Two significant digits of the uncertainty and the estimate to the same place (JCGM 100:2008, GUM, 7.2.6).
    """
    if not math.isfinite(uncertainty) or uncertainty <= 0:
        return decimals
    return min(decimals, max(0, 1 - math.floor(math.log10(float(f"{uncertainty:.1e}")))))
