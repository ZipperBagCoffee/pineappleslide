"""Functions a report takes with it: they are copied into make_charts.py and analysis.py, which need nothing of slideengine.

The engine uses the same functions, so it reads, types and writes every value exactly as the scripts will.
"""

import copy
import json
import math
import re
import types

import numpy as np
import pandas as pd


def shaped(table, kinds):
    """The columns as numbers, dates, yes/no and text, the same way wherever the table comes from."""
    for name, kind in kinds.items():
        column = table[name]
        gaps = bool(column.isna().any())
        if kind == "float" or (kind == "int" and gaps):
            table[name] = column.astype(float)
        elif kind == "int":
            table[name] = column.astype("int64")
        elif kind == "bool":
            table[name] = column.map({True: True, False: False, "True": True, "False": False}).astype("boolean" if gaps else bool)
        elif kind == "date":
            table[name] = pd.to_datetime(column, format="ISO8601")
        else:                                               # a blank is a missing value, as a sheet reader sees it
            table[name] = column.astype(object).where(column.notna() & (column != ""), np.nan)
    return table


def kinds_of(frame):
    """What each column holds: date, bool, int, float or text."""
    tests = (("bool", pd.api.types.is_bool_dtype), ("int", pd.api.types.is_integer_dtype), ("float", pd.api.types.is_float_dtype),
             ("date", pd.api.types.is_datetime64_any_dtype))
    return {name: next((kind for kind, holds in tests if holds(frame[name])), "text") for name in frame.columns}


def read_table(book, sheet, rows, kinds):
    """One sheet of the workbook as the table the pictures draw from. A sheet does not tell of blank rows at its end, `rows` does."""
    table = pd.read_excel(book, sheet_name=sheet, dtype=object, keep_default_na=False, na_values=[""])
    return shaped(table.reindex(range(rows)), kinds)


def read_facts(book):
    """The sheet Facts: single numbers with the way they are written on the slides."""
    rows = pd.read_excel(book, sheet_name="Facts", dtype=object, keep_default_na=False, na_values=[""])
    rows = rows.astype(object).where(rows.notna(), None).to_dict("records")
    def number(held):
        return None if held is None else float(held)
    return {row["name"]: types.SimpleNamespace(value=number(row["value"]), text=row["written"] or "", number=row["number"] or "", unit=row["unit"] or "", means=row["means"] or "",
                                               part=number(row.get("part")), whole=number(row.get("whole"))) for row in rows}


def read_given(folder):
    """The tables the analysis works on, by name, from the files in `folder`."""
    given = {}
    for name, about in json.loads((folder / "tables.json").read_text(encoding="utf-8")).items():
        given[name] = shaped(pd.read_csv(folder / about["file"], dtype=object, keep_default_na=False, na_values=[""]), about["columns"])
    return given


def analysed(space, tables):
    """What the code of an analysis gives. `analyse` works on the data; `more_1`, `more_2` and so on follow in turn, each with the data and a
    copy of the results so far, and return only the facts, tables and notes they add."""
    def run(name, *known):
        given = space[name]({key: table.copy() for key, table in tables.items()}, *known)
        if not isinstance(given, dict):
            raise TypeError("%s() must return a dict with facts, tables and notes" % name)
        notes = given.get("notes") or []
        return {"facts": dict(given.get("facts") or {}), "tables": dict(given.get("tables") or {}), "notes": list(notes) if isinstance(notes, (list, tuple)) else [notes]}
    result, number = run("analyse"), 1
    while "more_%d" % number in space:
        added = run("more_%d" % number, copy.deepcopy(result))
        result = {"facts": {**result["facts"], **added["facts"]}, "tables": {**result["tables"], **added["tables"]},
                  "notes": [*result["notes"], *(note for note in added["notes"] if note not in result["notes"])]}
        number += 1
    return result


def plain(value):
    """A value as plain JSON data. Missing values become null, dates become text."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [plain(item) for item in value]
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def share_of(fact):
    """(part, whole, what is counted) of a fact that is a share of something, as the analysis hands it over: 90, 200 and "patients". None where it is no such share."""
    if fact.get("part") is None and fact.get("whole") is None:
        return None
    return fact.get("part"), fact.get("whole"), printed(str(fact.get("what") or "").strip())


def said_of(fact):
    """(value, unit, text) of a fact as the analysis hands it over. A date, a clock time or a name is all text and has no value. A share is worked out from its two counts."""
    if share := share_of(fact):
        return 100 * share[0] / share[1], "%", ""
    value, unit, text = fact.get("value"), printed(str(fact.get("unit") or "").strip()), printed(str(fact.get("text") or "").strip())
    return (None, unit, text or value.strip()) if isinstance(value, str) else (value, unit, text)


def written(value, unit, digits, text, share=None):
    """A fact as a slide writes it. Beside a value its text counts only where it is a year or a code with the same digits: 2011, not 2,011."""
    if share:
        return share_text(share, digits)
    names = bool(re.fullmatch(r"\d+", text)) and not unit and value == int(text)
    return text if value is None or names else fact_text(value, unit, chosen_digits(value, digits))


def share_text(share, digits=None, named=True):
    """A share as a slide writes it, never without the two counts it comes from: 90/200 patients (45%). Without `named` what they count is left out."""
    part, whole, what = share
    value = 100 * part / whole
    digits = chosen_digits(value, digits) if 0 < part < whole else 0       # nobody says 100.0% of them
    while 0 < part < whole and round(value, digits) in (0, 100):        # 35/79,302 are 0.04% and not 0.0%
        digits += 1
    for more in range(4):                                                # 120.5/500 USD are 24.1%, but 120/500 are not
        places = [0 if float(count).is_integer() else usual_digits(count) + more for count in (part, whole)]
        if round(100 * round(part, places[0]) / (round(whole, places[1]) or whole), digits) == round(value, digits):
            break
    counts = "/".join(number_text(count, place) for count, place in zip((part, whole), places))
    gap = "" if len(what) == 1 and "가" <= what <= "힣" else " "      # 90/200명
    return f"{counts}{gap + what if named and what else ''} ({fact_text(value, '%', digits)})"


def number_text(value, digits):
    """A number with thousands separators and this many digits after the point, with the minus sign that charts use too."""
    written = f"{value:,.{digits}f}".replace("-", "\u2212")
    return written[1:] if written.startswith("\u2212") and not re.search(r"[1-9]", written) else written      # no "-0.0"


def printed(words):
    """The words with their units as they are printed: m² for m2 and W/m² for W/m^2, but CO2 as it is; 95% for 95 %."""
    power = r"(?<![^\W\d_])((?:[kcmµn]?m|s|ft|in))(?:\^|\*\*)?([23])(?![\w.])"
    return re.sub(r"(?<=\d)\s%", "%", re.sub(power, lambda match: match[1] + "²³"[int(match[2]) - 2], words))


def fact_text(value, unit, digits):
    """A number with its unit, as a slide shows it."""
    number = number_text(value, digits)
    if not unit:
        return number
    if unit in ("$", "€", "£", "₩", "¥"):
        return f"\u2212{unit}{number[1:]}" if number.startswith("\u2212") else unit + number
    return with_unit(number, unit)


def with_unit(number, unit):
    """A written number and its unit: 7 m/s, but 42%, 1.6× and 35명."""
    return number + ("" if unit[0] in "%°‰×x" or "가" <= unit[0] <= "힣" else " ") + unit


def chosen_digits(value, digits):
    """Digits after the point: as many as were asked for, as far as a reader can use them, else what suits the size of the number."""
    asked = isinstance(digits, (int, float)) and not isinstance(digits, bool)
    return min(6, max(0, int(digits))) if asked else usual_digits(value)


def usual_digits(value):
    """Digits after the point for a number nobody chose them for."""
    size = abs(value)
    if size >= 100 or float(value).is_integer():
        return 0
    return 1 if size >= 10 else 2 if size >= 0.1 else min(6, 1 - math.floor(math.log10(size)))
