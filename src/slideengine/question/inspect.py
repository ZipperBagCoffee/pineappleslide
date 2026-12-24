"""What data files hold, before any question is asked: `slideengine inspect`.

Lists the sheets and columns of one or several files as `run` reads them, and the columns that could join two tables: which
side repeats its key, and what finds no match on the other side. Nothing is joined here. That equal values mean the same
thing is for a person to confirm, so a pair of plain running numbers, which agree in any two files, is marked.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from ..author.brief import SHOWN_NOTES, Source, read_file
from ..config import read_registry_yaml
from ..profile.columns import classify, label_text, parse_cells
from ..specs import SpecError

SAMPLE_VALUES = 3           # engine default: values shown per column, and per side without a match


@dataclass
class _Table:
    """A table with its cells as the labels a chart would show. A missing cell stays missing."""

    place: dict[str, Any]                       # {"sheet": ...}, with the "file" in front when several files are read
    summary: dict[str, Any]
    labels: dict[str, pd.Series] = field(default_factory=dict)
    distinct: dict[str, set[str]] = field(default_factory=dict)

    @property
    def columns(self) -> list[dict[str, Any]]:
        return self.summary["columns"]

    def keys(self, names: list[str]) -> Counter:
        """How many rows hold each combination of values. A row that misses one of them has no key."""
        cells = pd.DataFrame({i: self.labels[name] for i, name in enumerate(names)}).dropna()
        return Counter(zip(*(cells[i] for i in cells)))


def inspect_data(path: Path, *, sheet: str | None = None) -> dict[str, Any]:
    """What a data file holds: its sheets, their columns, and columns that could join two sheets.

    Rows are counted as they are in the file (identical rows included). Without `sheet` every sheet of a
    workbook is read; one that is no table is listed with the reason.
    """
    path = Path(path)
    tables = _read_file(path, sheet)
    return {"file": path.name, "sheets": [t.summary for t in tables], "join_candidates": _join_candidates(tables)}


def inspect_files(paths: list[Path]) -> dict[str, Any]:
    """The same for several files, with the columns that could join any two of their tables."""
    paths = [Path(path) for path in paths]
    places = [path.resolve() for path in paths]
    if repeated := sorted({path.as_posix() for path, place in zip(paths, places) if places.count(place) > 1}):
        raise SpecError(f"the same file was given twice: {', '.join(repeated)}")
    names = [path.name for path in paths]
    files, tables = [], []
    for path in paths:
        name = path.name if names.count(path.name) == 1 else path.as_posix()
        found = _read_file(path, None, name)
        files.append({"file": name, "sheets": [t.summary for t in found]})
        tables += found
    return {"files": files, "join_candidates": _join_candidates(tables)}


def _read_file(path: Path, sheet: str | None, file: str | None = None) -> list[_Table]:
    parts = read_file(path)
    if sheet is not None:
        names = [part.sheet for part in parts]
        if sheet not in names:
            raise SpecError(f"{path.name}: there is no sheet {sheet!r} " + ("in this kind of file" if names == [None] else f"(sheets: {', '.join(names)})"))
        parts = [part for part in parts if part.sheet == sheet]
    if all(part.table.empty for part in parts):
        raise SpecError(f"{path.name}: there are no rows below the header")
    return [_described(part, {"sheet": part.sheet} if file is None else {"file": file, "sheet": part.sheet}) for part in parts]


def _described(part: Source, place: dict[str, Any]) -> _Table:
    raw = part.table
    if raw.empty:
        return _Table(place, {"sheet": part.sheet, "error": "no rows below a header", "notes": part.notes, "guessed": part.guessed})
    rules = read_registry_yaml("question", "profile_rules.yaml")
    columns, labels, distinct = [], {}, {}
    for name in raw.columns:
        kind = classify(name, parse_cells(raw[name], name, rules["reading"]), None, len(raw), rules)
        present = kind.values.dropna()
        shown = {value: label_text(value) for value in present.unique()}
        values = list(shown.values())
        # One value per row and none missing. A measurement with decimals is never a key, however distinct.
        key = len(values) == len(raw) and not pd.api.types.is_float_dtype(kind.values)
        columns.append({"name": name, "dtype": str(kind.values.dtype), "profile_type": kind.type,
                        "n_unique": len(values), "missing_rate": 1 - len(present) / len(raw),
                        "is_key_candidate": key, "sample_values": values[:SAMPLE_VALUES]})
        labels[name] = present.astype(object).map(shown).reindex(kind.values.index)
        distinct[name] = set(values)
    return _Table(place, {"sheet": part.sheet, "n_rows": len(raw), "n_cols": len(columns), "columns": columns, "notes": part.notes, "guessed": part.guessed}, labels, distinct)


# ---------------------------------------------------------------- columns that could join two tables

def _join_candidates(tables: list[_Table]) -> list[dict[str, Any]]:
    """Pairs of columns of two tables where one side is a key: of the same name with some values in common, or
    label columns of different names where the key holds every value of the other. Where no single column is a key,
    the columns that both tables have are tried together."""
    found = []
    for left, right in combinations([t for t in tables if "error" not in t.summary], 2):
        single = [_candidate(left, right, [(a["name"], b["name"])])
                  for a in left.columns for b in right.columns if _could_join(left, a, right, b)]
        found += single or _joined_by_several(left, right)
    return found


def _could_join(left: _Table, a: dict[str, Any], right: _Table, b: dict[str, Any]) -> bool:
    if not (a["is_key_candidate"] or b["is_key_candidate"]):
        return False
    ours, theirs = left.distinct[a["name"]], right.distinct[b["name"]]
    if ours.isdisjoint(theirs):
        return False
    if a["name"].casefold() == b["name"].casefold():
        return True
    contained = (a["is_key_candidate"] and theirs <= ours) or (b["is_key_candidate"] and ours <= theirs)
    return contained and "Q" not in (a["profile_type"], b["profile_type"])


def _joined_by_several(left: _Table, right: _Table) -> list[dict[str, Any]]:
    """The fewest labels and dates of both tables that together are a key of one of them. When not even all of them
    are one, the pair is listed as N:M: joined as they are, its rows would multiply."""
    theirs = {b["name"].casefold(): b for b in right.columns if b["profile_type"] != "Q"}
    pairs = [(a["name"], b["name"]) for a in left.columns if a["profile_type"] != "Q"
             and (b := theirs.get(a["name"].casefold())) and left.distinct[a["name"]] & right.distinct[b["name"]]]
    if not pairs:
        return []

    def is_key(columns):
        return any(max(table.keys(names).values(), default=0) == 1
                   for table, names in ((left, [a for a, _ in columns]), (right, [b for _, b in columns])))

    if is_key(pairs):
        for pair in list(pairs):
            fewer = [p for p in pairs if p != pair]
            if fewer and is_key(fewer):
                pairs = fewer
    candidate = _candidate(left, right, pairs)
    return [candidate] if candidate["shared_values"] else []


def _candidate(left: _Table, right: _Table, pairs: list[tuple[str, str]]) -> dict[str, Any]:
    ours, theirs = left.keys([a for a, _ in pairs]), right.keys([b for _, b in pairs])
    shared = ours.keys() & theirs.keys()

    def side(table: _Table, names: list[str]) -> dict[str, Any]:
        return {**table.place, **({"column": names[0]} if len(names) == 1 else {"columns": names})}

    def alone(table: _Table, keys: Counter) -> dict[str, Any]:
        lost = [key for key in keys if key not in shared]
        return {"values": len(lost), "rows": sum(keys[key] for key in lost),
                "rows_without_key": table.summary["n_rows"] - sum(keys.values()),
                "examples": [" / ".join(key) for key in lost[:SAMPLE_VALUES]]}

    def many(keys: Counter) -> bool:
        return max(keys.values(), default=0) > 1

    return {
        "left": side(left, [a for a, _ in pairs]), "right": side(right, [b for _, b in pairs]),
        "shared_values": len(shared), "left_values": len(ours), "right_values": len(theirs),
        "cardinality": ("N" if many(ours) else "1") + ":" + (("M" if many(ours) else "N") if many(theirs) else "1"),
        "unmatched": {"left": alone(left, ours), "right": alone(right, theirs)},
        "matched_rows": sum(ours[key] * theirs[key] for key in shared),
        "running_numbers": len(pairs) == 1 and _is_counter(ours) and _is_counter(theirs)}


def _is_counter(keys: Counter) -> bool:
    """Whole numbers without a gap, each once: a row number says where a row stands in its file, not what it is."""
    if max(keys.values()) > 1 or not all(key.isascii() and key.isdigit() for key, in keys):
        return False
    numbers = [int(key) for key, in keys]
    return max(numbers) - min(numbers) == len(numbers) - 1


# ---------------------------------------------------------------- text

def inspection_text(result: dict[str, Any]) -> str:
    """The inspection of one or several files as aligned tables for a terminal."""
    kinds = {"N": "category", "O": "ordered category", "Q": "number", "T": "date"}
    files, lines = result.get("files") or [result], []
    for file in files:
        lines += [*([""] if lines else []), file["file"]]
        for table in file["sheets"]:
            name = f"sheet {table['sheet']!r}: " if table["sheet"] is not None else ""
            notes = [f"  note in the file: {note}" for note in [note for note in table["notes"] if note not in table["guessed"]][:SHOWN_NOTES]]
            notes += [f"  how it was read: {guess}" for guess in table["guessed"]]
            if "error" in table:
                lines += ["", f"{name}not a table ({table['error']})", *notes]
                continue
            rows = [("column", "type", "dtype", "unique", "missing", "key", "examples")]
            rows += [(c["name"], kinds[c["profile_type"]], c["dtype"], f"{c['n_unique']:,}", f"{c['missing_rate']:.1%}",
                      "yes" if c["is_key_candidate"] else "-", ", ".join(c["sample_values"])) for c in table["columns"]]
            lines += ["", f"{name}{table['n_rows']:,} rows, {table['n_cols']} columns", *notes, *_aligned(rows)]
    if sum(len(file["sheets"]) for file in files) > 1:
        lines += ["", f"Columns that could join two {'tables' if 'files' in result else 'sheets'}:"]
        lines += [line for join in result["join_candidates"] for line in _join_lines(join)] or ["  none found"]
    return "\n".join(lines) + "\n"


def _join_lines(join: dict[str, Any]) -> list[str]:
    def side(place: dict[str, Any]) -> str:
        table = place.get("file", "")
        if place["sheet"] is not None:
            table = f"{table}[{place['sheet']}]" if table else str(place["sheet"])
        return f"{table}.{place['column']}" if "column" in place else f"{table}.({', '.join(place['columns'])})"

    left, right = side(join["left"]), side(join["right"])
    lines = [f"  {left} = {right}  {join['cardinality']}  "
             f"({join['shared_values']:,} shared values of {join['left_values']:,} and {join['right_values']:,})"]
    for name, lost in ((left, join["unmatched"]["left"]), (right, join["unmatched"]["right"])):
        if lost["values"]:
            more = ", ..." if lost["values"] > len(lost["examples"]) else ""
            lines.append(f"      no match for {lost['values']:,} values of {name} in {lost['rows']:,} rows: "
                         f"{', '.join(lost['examples'])}{more}")
        if lost["rows_without_key"]:
            lines.append(f"      {lost['rows_without_key']:,} rows of {name} have no key")
    if join["cardinality"] == "N:M":
        lines.append(f"      repeats on both sides: joined as they are, the tables give {join['matched_rows']:,} rows. "
                     "Bring both to one grain first")
    if join["running_numbers"]:
        lines.append("      both are plain running numbers: equal numbers need not be the same thing. Check before joining")
    return lines


def _aligned(rows: list[tuple[str, ...]]) -> list[str]:
    def columns_of(text: str) -> int:       # a wide (e.g. Hangul) character takes two terminal columns
        return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)

    widths = [max(columns_of(row[i]) for row in rows) for i in range(len(rows[0]))]
    return ["  " + "  ".join(cell + " " * (width - columns_of(cell)) for cell, width in zip(row, widths)).rstrip()
            for row in rows]
