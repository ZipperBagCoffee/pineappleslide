"""The numbers and tables a report stands on, and the check that nothing else is stated.

The analysis code hands over facts (one number each, with what it means) and tables. A page never types a number: it names
the fact, `{name}`, and the engine writes the value. Digits that stand in a text anyway must be part of a name the question or
the data uses, beside the same word as there ("3.3 MW turbine", "line 7"), else the text is sent back.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from .brief import Source
from .standalone import chosen_digits, fact_text, number_text, printed, said_of, shaped, written

# As they are told: a design value in a file was read, not measured, and what a model knows of the world was looked up by nobody. That stood among what was assumed, and a page
# gave three figures of a published count beside two of the data as if all five came from it (cholera, D033).
BASES = {"measured": "read from the data", "computed": "worked out from the data", "assumed": "assumed", "recalled": "not in the data: recalled from elsewhere and not looked up"}
FACTS_MAX, TABLES_MAX, ROWS_MAX, COLUMNS_MAX = 90, 25, 6000, 30          # what the analysis is asked to stay within
SLACK = 4 / 3                           # it goes back only beyond this: writing it anew for a few facts too many helps no reader
SHEET_NAME_MAX = 31                     # Excel's limit; every table becomes a sheet
EXACT_MAX = 2 ** 53                     # up to here a decimal number holds every whole number
RESERVED = ("index", "tables", "facts", "sources", "history")        # sheets of the workbook that are not evidence tables
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_SLOT = re.compile(r"\{([^{}]*)\}")
# A number, but not the digits of a name (CO2, PM2.5, COVID-19), of 3D or of "20th"; a currency code before it does not make it a name.
_NUMBER = re.compile(r"(?:(?<![A-Za-z0-9_.])(?<![A-Za-z]-)[-+−]?|(?<=\bUSD|\bEUR|\bGBP|\bKRW|\bJPY|\bCNY|\bCHF|\bINR))"
                     r"(?:\d[\d,]*+(?:\.\d++)?+|\.\d++)(?:[eE][-+]?\d++)?+(?!(?:st|nd|rd|th|D)\b)")
_SIGN_BEFORE = re.compile(r"(?<![\w)])([-+−])\s?[$€£₩¥]\s?$")      # the sign of "−$42" stands before the currency
_DIGITS = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[가-힣]+|[^\W\d_가-힣]+(?:/[^\W\d_가-힣]+[²³]?)*|[%‰°$€£₩¥]")
_LITTLE_WORDS = frozenset("a an the at by in of on to from for with and or is are was were be than about over under between up down after before per "
                          "as that this it its only just nearly almost around more less most least".split())
# What stands in no description of a thing: behind one of these another thing is spoken of. "More" may stand there, "578 more deaths". Of the verbs only those that help others are
# here, for there is no end to them.
_JOINING = _LITTLE_WORDS - {"more", "less"} | frozenset(
    "but nor not no if when while where which who whose because since until although so then without within among against versus vs via into through during across behind beyond except "
    "both either neither each every all any some these those their his her our your my they we you he she i nobody everybody has have had do does did can could may might must shall should will "
    "would cannot there here above below plus minus including excluding".split())
_LABEL = re.compile(r"(?i)\b(?:step|stage|phase|case|option|panel|part|scenario|round|level|figure|page|no\.|#)\s*\d{1,2}\b(?!\s?[%‰°])|"
                    r"^\s*(?:[1-9]|1[0-2])\s*$|^\s*\d{1,2}[.)]\s|\d{1,2}\s?(?:단계|번째)")
_FORMAT_SPEC = re.compile(r"%[-+ #0]*\d*(?:\.\d+)?[a-zA-Z%]|\{[^{}]*\}")
_COLOR = re.compile(r"^#[0-9A-Fa-f]{3,8}$|^C\d$|^0?\.\d+$|^tab:\w+$")
PLAIN_ENDS = {0.0, 1.0, 100.0}          # the ends of a share scale may be typed into a picture


@dataclass
class Fact:
    name: str
    value: float | None
    unit: str
    digits: int
    means: str
    basis: str
    text: str                           # as it is written on a page, unit included

    @property
    def number(self) -> str:
        """As written, without the unit."""
        return self.text if self.value is None or self.text != fact_text(self.value, self.unit, self.digits) else number_text(self.value, self.digits)


@dataclass
class Table:
    name: str
    frame: pd.DataFrame
    means: str
    columns: dict[str, str] = field(default_factory=dict)       # column -> what it holds, with its unit


@dataclass
class Evidence:
    facts: dict[str, Fact] = field(default_factory=dict)
    tables: dict[str, Table] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def for_code(self) -> dict[str, dict[str, Any]]:
        """Facts as the code of a picture gets them."""
        return {fact.name: {"value": fact.value, "text": fact.text, "number": fact.number, "unit": fact.unit, "means": fact.means}
                for fact in self.facts.values()}


# ---------------------------------------------------------------- from the result of the analysis code

def read_evidence(result: dict[str, Any]) -> tuple[Evidence, list[str]]:
    """The facts and tables of one run of the analysis code, and what is wrong with them."""
    evidence, wrong = Evidence(notes=[str(note) for note in _listed(result.get("notes"))]), []
    facts, tables = result.get("facts") or {}, result.get("tables") or {}
    if not isinstance(facts, dict) or not facts:
        return evidence, ["analyse() returned no facts: return {'facts': {name: {'value', 'unit', 'digits', 'means', 'basis'}}, ...}"]
    for name, given in facts.items():
        fact, faults = _fact(name, given if isinstance(given, dict) else {"value": given})
        wrong += [f"fact {name}: {fault}" for fault in faults]
        if fact is not None:
            evidence.facts[name] = fact
    sheets: dict[str, str] = {}
    for name, given in tables.items():
        where, frame = f"table {name}", _frame(given)
        if (other := sheets.setdefault(name.lower(), name)) != name:        # to Excel the two names are one
            wrong.append(f"{where}: its name differs from {other} only in small and capital letters; give it another one")
        if not all(str(column).strip() for column in frame.columns):
            wrong.append(f"{where}: a column has no name")
        if not _NAME.match(name) or len(name) > SHEET_NAME_MAX or name.lower() in RESERVED:
            wrong.append(f"{where}: a table name has letters, digits and _, starts with a letter, is at most {SHEET_NAME_MAX} long and "
                         f"is not one of {', '.join(RESERVED)}")
        if frame.empty:
            wrong.append(f"{where}: it has no rows")
        if len(frame) > ROWS_MAX * SLACK or len(frame.columns) > COLUMNS_MAX * SLACK:
            wrong.append(f"{where}: {len(frame):,} rows and {len(frame.columns)} columns; at most {ROWS_MAX:,} and {COLUMNS_MAX}: keep what a picture draws")
        about = given.get("about") or {}
        means = printed(str(about.get("means") or "").strip())
        if not means:
            wrong.append(f"{where}: say in 'means' what one row is and what the table shows")
        columns = about.get("columns") if isinstance(about.get("columns"), dict) else {}
        evidence.tables[name] = Table(name, frame, means, {str(key): printed(str(value)) for key, value in columns.items() if str(key) in frame.columns})
    return evidence, wrong


def crowded(evidence: Evidence) -> list[str]:
    """Whether an analysis holds more than anybody can explain. It is asked once, of the analysis itself: what a page turns out to need
    later is added however much is there, and a finished report does not fail for it."""
    counted = [(len(evidence.facts), FACTS_MAX, "facts", ": keep the ones the explanation needs, put series into tables"), (len(evidence.tables), TABLES_MAX, "tables", "")]
    return [f"{number} {what} are too many (at most {most}){then}" for number, most, what, then in counted if number > most * SLACK]


def _listed(value: Any) -> list:
    return value if isinstance(value, list) else [value] if value else []


def _fact(name: str, entry: dict[str, Any]) -> tuple[Fact | None, list[str]]:
    """One fact, or None when it holds nothing that can be written, and what is wrong with it."""
    (value, unit, text), faults = said_of(entry), []
    means, basis = (printed(str(entry.get(key) or "").strip()) for key in ("means", "basis"))
    if not _NAME.match(name):
        faults.append("a name is made of letters, digits and _ and starts with a letter")
    if value is None and not text:
        return None, [*faults, "its value is missing or not a finite number"]
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
        return None, [*faults, f"value must be one number, got {str(value)[:60]!r}"]
    if isinstance(value, int) and abs(value) > EXACT_MAX:
        return None, [*faults, f"{value} has more digits than a number holds; if it names something, give it as 'text'"]
    if not means:
        faults.append("say in 'means' what the number is, in words a newcomer understands")
    if (basis or "computed") not in BASES:
        faults.append(f"basis must be one of {', '.join(BASES)}")
    if value is None:
        return Fact(name, None, unit, 0, means, basis or "computed", text), faults
    value = float(value)
    if text and not _says(text, value, unit):
        faults.append(f"'text' says {text!r} but the value is {value}{f' {unit}' if unit else ''}: leave 'text' out, or leave 'value' out if it is a date, a time or a name")
    digits = chosen_digits(value, entry.get("digits"))
    return Fact(name, value, unit, digits, means, basis or "computed", written(value, unit, digits, text)), faults


def _says(text: str, value: float, unit: str) -> bool:
    """Whether a text written for a number is this number, rounded as the text rounds it, and nothing else but its unit."""
    number = (text.replace(unit, "", 1) if unit else text).strip()
    return bool(_NUMBER.fullmatch(number)) and abs(_amount(number) - value) <= 0.5 * 10.0 ** -_places(number) + 1e-9


def _amount(number: str) -> float:
    return float(number.replace(",", "").replace("−", "-"))


def _places(number: str) -> int:
    return len(re.split(r"[eE]", number.partition(".")[2])[0])


def _frame(given: dict[str, Any]) -> pd.DataFrame:
    """A table as it came back from the analysis or out of a record. A whole number too long for a sheet is a name."""
    frame, kinds = pd.DataFrame(given["rows"], columns=given["columns"], dtype=object), dict(given["kinds"])
    for name in [name for name, kind in kinds.items() if kind == "int"]:
        if any(abs(value) > EXACT_MAX for value in frame[name].dropna()):
            frame[name], kinds[name] = frame[name].map(lambda value: None if value is None else str(value)), "text"
    return shaped(frame, kinds)


def _alike(one: str, other: str) -> bool:
    """Whether two descriptions say the same, however they are punctuated and whatever is in capitals. "MW" is no "mW", "revenue - cost" is not "revenue + cost", and "(a - b) / c"
    is not "a - b / c". The hyphen of a word is no sign and may be missing; in "revenue-cost" nobody can tell, so it is also read as one."""
    return any(len(first := _gist(one, blank)) == len(second := _gist(other, blank)) and all(map(_same_word, first, second)) for blank in (r"\s", ""))


def _gist(text: str, blank: str) -> list[str]:
    """The words of a description, its numbers and the signs one calculates with. `blank` is what stands around a "-" that is one, and around any sign in brackets that hold a calculation."""
    text = re.sub(r"\b(?:[^\W\d_]\.){2,}", lambda short: short.group().replace(".", ""), text)       # U.S.
    text = re.sub(rf"\(([^()]*{blank}[-–−+*×÷/]{blank}[^()]*)\)", r"⟨\1⟩", text)
    minus = r"(?<!\w)[-–−]" if blank else "[-–−]"
    found = re.findall(rf"\d+(?:[.,]\d+)*|[^\W\d_]+|!=|{minus}|[+*×·÷/^~%‰°$€£₩¥²³<>=≠≤≥±⟨⟩]", text)
    return ["-" if part in "–−" else part for part in found]


def _same_word(one: str, other: str) -> bool:
    """Whether two words differ in their capitals at most, unless these make another unit of it: "MW" and "mW", and any single letter but an article or "I". No list holds
    every unit, but one that is on none looks like one, "mΩ" or "MWp". Any other word with capitals within it is a name, "eBay" or "NoSQL", and somebody may write it larger."""
    if one == other or one.casefold() != other.casefold():
        return one == other
    if len(one) == 1:
        return one in "AaIi"
    signs = all(re.fullmatch(_SYMBOL, word) for word in (one, other)) or any(_LIKE_A_UNIT.fullmatch(word) and not word.isupper() for word in (one, other))
    return not signs or _symbol(one) == _symbol(other)


def differences(first: Evidence, second: Evidence, *, exact: bool = False) -> list[str]:
    """What is not the same in two lots of evidence. When it was worked out anew, sums added in another order may differ in their
    last digits, and what each entry stands for is still the same; what was only written and read back is the same to the last digit (`exact`),
    and there the words are not read. Whole numbers never differ."""
    found = [f"{name} is missing" for part in ("facts", "tables") for name in getattr(first, part) if name not in getattr(second, part)]
    found += [f"{name} is new" for part in ("facts", "tables") for name in getattr(second, part) if name not in getattr(first, part)]
    for name in [name for name in first.facts if name in second.facts]:
        one, other = first.facts[name], second.facts[name]
        same = one.value == other.value or not (exact or None in (one.value, other.value) or one.value.is_integer() and other.value.is_integer()) \
            and math.isclose(one.value, other.value, rel_tol=1e-9, abs_tol=1e-12)
        if not same or one.text != other.text:
            found.append(f"{name} is {one.text} and then {other.text}" + ("" if one.text != other.text else f" ({one.value!r} and {other.value!r})"))
        elif not exact and not (_alike(one.means, other.means) and one.basis == other.basis):
            found.append(f"{name} stands for {one.means!r} ({one.basis}) and then for {other.means!r} ({other.basis})")
    for name in [name for name in first.tables if name in second.tables]:
        said, then = ({"": table.means, **table.columns} for table in (first.tables[name], second.tables[name]))
        if not exact and not (said.keys() == then.keys() and all(_alike(said[column], then[column]) for column in said)):
            found.append(f"what table {name} and its columns stand for is not the same")
        one, other = first.tables[name].frame, second.tables[name].frame
        if list(one.columns) != list(other.columns):
            found.append(f"table {name} has the columns {', '.join(one.columns)} and then {', '.join(other.columns)}")
            continue
        for column in one.columns:
            try:
                pd.testing.assert_series_equal(one[column], other[column], check_exact=exact or not pd.api.types.is_float_dtype(one[column]), rtol=1e-9, atol=1e-12)
            except AssertionError as error:
                found.append(f"table {name}, column {column}: " + " ".join(str(error).split())[:300])
    return found


# ---------------------------------------------------------------- in words, for the model

def describe_facts(evidence: Evidence, names: list[str] | None = None) -> str:
    chosen = [fact for fact in evidence.facts.values() if names is None or fact.name in names]
    return "\n".join(f"{{{fact.name}}} = {fact.text}   {fact.means} [{BASES.get(fact.basis, fact.basis)}]" for fact in chosen) or "(none)"     # it is told before it is corrected


def describe_tables(evidence: Evidence, names: list[str] | None = None, rows: int = 3) -> str:
    parts = []
    for table in evidence.tables.values():
        if names is not None and table.name not in names:
            continue
        frame = table.frame
        lines = [f'"{table.name}": {table.means} ({len(frame):,} rows)']
        for column in frame.columns:
            lines.append(f"  - {column!r}: {_short(frame[column])}" + (f"   {table.columns[column]}" if column in table.columns else ""))
        shown = frame if len(frame) <= max(rows, 12 if names is not None else rows) else frame.head(rows)
        lines += ["  " + ("all rows:" if len(shown) == len(frame) else "first rows:"),
                  *("    " + row for row in shown.to_csv(index=False, float_format="%.6g").splitlines())]
        parts.append("\n".join(lines))
    return "\n".join(parts) or "(none)"


def _short(column: pd.Series) -> str:
    held = column.dropna()
    if held.empty:
        return "empty"
    if pd.api.types.is_numeric_dtype(held) and not pd.api.types.is_bool_dtype(held):
        return f"{held.min():.6g} to {held.max():.6g}"
    if pd.api.types.is_datetime64_any_dtype(held):
        return f"{held.min()} to {held.max()}"
    values = list(dict.fromkeys(held.astype(str)))
    return ", ".join(repr(value[:50]) for value in values[:10]) + (f" ... {len(values)} different" if len(values) > 10 else "")


# ---------------------------------------------------------------- numbers in the text of a page

@dataclass
class Filled:
    text: str
    spans: list[tuple[int, int, str]] = field(default_factory=list)      # start, end, fact name
    wrong: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Known:
    """Digits a text may repeat, because they are part of a name in the question or the data."""

    beside: frozenset[str] = frozenset()        # with the word before or after them: "line 7", "3.3 mw"
    alone: frozenset[str] = frozenset()         # years and codes that are names by themselves: "2011", "10023"
    units: frozenset[str] = frozenset()         # a number before one of these is a measurement, never a name by itself

    def as_lists(self) -> dict[str, list[str]]:
        return {name: sorted(getattr(self, name)) for name in ("beside", "alone", "units")}

    @classmethod
    def from_lists(cls, lists: dict[str, list[str]]) -> Known:
        return cls(**{name: frozenset(held) for name, held in lists.items()})


# The digits of a formula: "(diameter / 2)²", "0.5 × density", "ratio^(1/3)", "× 1,000". They stand beside a sign and are small or a power of ten.
_OPERATOR, _OPERAND = r"[×*/^+−·÷√]", r"(?:0\.5|\d|10|100|1,?000(?:,?000)?)"
_IN_FORMULA = re.compile(rf"(?:(?<={_OPERATOR})|(?<={_OPERATOR}\s)){_OPERAND}(?![.,]?\d|\s?%)|(?<![\d.,]){_OPERAND}(?=\s?{_OPERATOR})")


# What stands directly before or after a number and is read as part of it.
_MONEY = "$€£₩¥"
_GAP = re.compile(r"(?:[^\S\n]|[\u200b\u2060\ufeff])+")                  # spaces of any kind and number, also those without width
_SIGN_ON = re.compile(rf"(?:[{_MONEY}]\s?)?([-+−–])(\s*)(?:[{_MONEY}]\s?)?$")          # "−{fee}", "−${fee}" and "$−{fee}"
_MONEY_ON = re.compile(rf"([{_MONEY}])\s?[-+−–]?$")
_LITTLE_WORD_ON = re.compile(rf"(?i)\b(?:{'|'.join(sorted(_LITTLE_WORDS - {'a'}))})$")
_CLAUSE = re.compile(r"[.,;:!?](?=\s)|\n")
_NO_AMOUNT = re.compile(r"(?i)\b(?:1[89]|2[01])\d\d\b|\bper\s\d[\d,]*")      # a year, and the end of a unit such as "per 1,000"
_REST_OF_FORMULA = re.compile(r"=|\s[×÷*/^+]\s|\s[-−–]\s?[{\d(]")
# Units as they are written the world over: percent and points, signs, times, symbols of measures with their prefixes, and the names of these.
# No list holds the words for what is counted ("room nights"), so those are never judged.
_POINTS, _PERCENT = r"(?:pp|p)\b|\s?points?\b|\s?포인트", r"%|per ?cent(?:age)?|퍼센트"
_TIMES = {"s": r"s|sec|seconds?|초", "min": r"min|minutes?|분", "h": r"h|hrs?|hours?|hourly|시간|시속", "day": r"d|days?|daily|일|하루", "week": r"weeks?|weekly|주",
          "month": r"months?|monthly|개월|월|달", "year": r"yr|years?|yearly|annual(?:ly)?|annum|년|연|해"}
_SYMBOL = (r"[nµμmck]?m(?:\^?[23]|[²³])?|[nµμm]?s(?:\^?2|²)?|min|h|yr|[µμmk]?g|t|ha|[mdc]?[lL]|[µμmkMGT]?(?:Wh?|VA?|A|J|eV|N|Pa|Hz)|[kKMGTP]i?[Bb]|B|K|mol|bar|dB|mph|kn|"
           r"(?:ft|mi|yd)(?:\^?[23]|[²³])?|lb|oz|gal|hp")
_TIME_WORD = r"seconds?|minutes?|hours?|days?|weeks?|months?|years?"
_ENDS = r"(?![A-Za-z0-9_]|-[A-Za-z])"
# Measures written out: a power, a prefix and a name lead to the symbols above, "square kilometres" to km² and "킬로와트시" to kWh. Of two names that
# begin alike the longer one stands first. 초 and 줄 need their prefix: alone they also begin the word for "more than" and are the rows of a table.
_POWERS = {"³": r"cubic|세제곱|입방", "²": r"square|제곱|평방"}
_PREFIXES = {"n": r"nano|나노", "µ": r"micro|마이크로", "m": r"milli|밀리", "c": r"centi|센티", "d": r"deci|데시", "k": r"kilo|킬로", "M": r"mega|메가", "G": r"giga|기가",
             "T": r"tera|테라", "P": r"peta|페타"}
_NAMES = {"m": r"met(?:re|er)s?|미터", "g": r"gram(?:me)?s?|그램", "kg": r"kilos?", "t": r"tonnes?|tons?|톤", "L": r"lit(?:re|er)s?|리터", "s": r"seconds?|(?<=[리노로])초",
          "Wh": r"watt[- ]?hours?|와트시", "W": r"watts?|와트", "VA": r"volt[- ]?amp(?:ere)?s?", "V": r"volts?|볼트", "A": r"amp(?:ere)?s?|암페어", "J": r"joules?|(?<=[로가])줄",
          "eV": r"electron[- ]?volts?|전자볼트", "N": r"newtons?|뉴턴", "Pa": r"pascals?|파스칼", "Hz": r"hertz|헤르츠", "B": r"bytes?|바이트", "b": r"bits?|비트", "mol": r"moles?",
          "dB": r"decibels?|데시벨", "cal": r"calories?|칼로리", "hp": r"horsepower|마력", "ha": r"hectares?|헥타르", "ac": r"acres?|에이커", "ft": r"foot|feet|피트",
          "in": r"inch(?:es)?|인치", "yd": r"yards?|야드", "mi": r"miles?|마일", "mi/h": r"mph", "kn": r"knots?|노트(?!북)", "lb": r"pounds?|파운드", "oz": r"ounces?|온스", "gal": r"gallons?|갤런",
          "°C": r"(?:degrees?\s)?(?:celsius|centigrade)|degrees?\sc", "°F": r"(?:degrees?\s)?fahrenheit|degrees?\sf", "K": r"(?:degrees?\s)?kelvins?|켈빈", "°": r"degrees?"}


def _written_out(group: str) -> str:
    """The pattern of a measure that is written out. `group` opens a group for each of its names: one that is kept, or none."""
    power, prefix, name = ("|".join(f"{group}{words})" for words in names.values()) for names in (_POWERS, _PREFIXES, _NAMES))
    return rf"(?:(?:{power})\s?)?(?:{prefix})?(?:{name})(?:\s(?:{group}cubed)|{group}squared)))?"


_NAMED, _SIGNS = re.compile(_written_out("(")), (*_POWERS, *_PREFIXES, *_NAMES, "³", "²")           # which names, and the sign each of them leads to
_SPELLED = _written_out("(?:") + _ENDS
_MEASURE = (rf"(?:(?i:(?:{_PERCENT})(?:{_POINTS})?|pp\b|points?\b|포인트)|‰|°(?:[A-Z](?![a-z]))?|[{_MONEY}]|(?i:{_SPELLED}(?:\sper\s(?:{_SPELLED}|(?:{_TIME_WORD}){_ENDS}))*)|"
            rf"(?:{_SYMBOL}|(?i:{_TIME_WORD})){_ENDS}|시간|개월|년)")
_PER = rf"\s?/\s?(?:{_MEASURE}|{'|'.join(_TIMES.values())}|[^\W\d_]+){_ENDS}"
_PER_ONE = rf"/\s?(?!(?:hrs|{_TIME_WORD.replace('?', '')})\b)(?:{_MEASURE}|{'|'.join(_TIMES.values())}){_ENDS}"         # "12 / year"; "energy / hours" is a division
_UNIT_ON = re.compile(rf"[ -]?({_MEASURE}(?:{_PER})*|[^\W\d_]+/(?:{_SYMBOL}|{'|'.join(_TIMES.values())}){_ENDS}|{_PER_ONE})")
_UNIT_TYPED = rf"(?:{_MEASURE})(?:{_PER}|\sper\s{_MEASURE})*"
_IN_BRACKETS = re.compile(rf"\s?[(\[]\s?({_UNIT_TYPED})\s?[)\]]")                   # "547 (MW)"
_NEXT_LINE = re.compile(rf"[^\S\n]*\n\s*(?={_UNIT_TYPED}\s*(?:[.,;:!?]|\n|\Z))")      # the unit stands there alone; "MW class turbines" on the next line is none
_UNIT_AHEAD = re.compile(rf"(?:\bin\s|[(\[]\s?)({_UNIT_TYPED})\s?[)\]]?\s*(?:(?:it|this|that|they|these)\s)?(?:is|are|was|were|:|=)?\s*\Z")       # "output in MW is 547"
_UNIT_OF_TITLE = re.compile(r"[(\[]([^()\[\]]+)[)\]]|,\s*([^,()\[\]]+)$|\s/\s*([^,()\[\]\s]+)$|\bin\s+([^,()\[\]]+)$")      # "Output (MW)", "Output, MW", "Output / MW", "Output in megawatts"
_UNIT_IN = re.compile(rf"(?<![A-Za-z0-9_/.-])({_MEASURE}(?:{_PER}|\sper\s{_MEASURE})*)")
_MEASURED = re.compile(rf"(?>(?![{_MONEY}])({_MEASURE}))\s(?!(?:{_SYMBOL}){_ENDS})")           # the measure of "tonnes of CO2", but "N m" is one
_POINTS_TO = re.compile(r"\s+(?:to|at|out|towards?|away|back)\b(?!\s*[{\d])")      # there "points" is what something does
_NEXT_WORD = r"[^\S\n]+"                                                     # not in the next line: the items of a list stand in one each, and each says something of its own
_SAID_OF = {"°": ("°C", "°F"), "lb": ("£",)}                                # "15 degrees" and "42 pounds" may mean these
_PREFIX = {"n": -9, "µ": -6, "m": -3, "c": -2, "d": -1, "": 0, "k": 3, "K": 3, "M": 6, "G": 9, "T": 12, "P": 15}        # the power of ten each stands for
# What a unit looks like that is on no list: a prefix, maybe the gram, tonne or metre it belongs to, and one or two capitals with no more than three small letters behind them, as in "mΩ", "mWp",
# "MMBtu", "kWhel" and the "MtCO" of "MtCO2". "eBay", "NoSQL", "PhD", "mRNA" and "nVidia" do not, "pH" counts no henries, and "KPIs" are several of something.
_LIKE_A_UNIT = re.compile(rf"(?!(?:pH|[A-Z]{{2,}}s)$)[{''.join(_PREFIX)}μp](?:eV|[gmt]?[A-Z\u03a9\u2126]{{1,2}}[a-z]{{0,3}})")


def _scales(words: dict[int, str], before: str = "", behind: str = r"(?![A-Za-z0-9])") -> re.Pattern:
    """The pattern of what makes a thousand or a million of the number it stands behind, with a group for each power of ten."""
    return re.compile(rf"{before}(?:{'|'.join(f'(?P<p{power}>{word})' for power, word in words.items())}){behind}")


# "1.2 million"; "12k", directly behind the digits; "$3m", where the letter is a unit elsewhere; "3만 명". A Korean word counts only before something
# that is counted: 만 is also the word for "only", and 조 the first half of many others.
_COUNTED = rf"(?=여?\s?(?:원|달러|유로|엔|위안|명|건|개|회|대|곳|가구|세대|마리|{_MEASURE})(?:[은는이가을를의에로과와도만씩당]|으로|에서|까지|부터|이상|이하)?(?![가-힣]))"
_SCALE_WORD = _scales({2: "hundreds?", 3: "thousands?", 6: "millions?", 9: "billions?", 12: "trillions?"}, "(?i)[ -]?")
_SCALE_KOREAN = _scales({7: "천만", 6: "백만", 5: "십만", 11: "천억", 10: "백억", 9: "십억", 4: "만", 8: "억", 12: "조(?![건회개])", 3: "천", 2: "백"}, behind=_COUNTED)
_SCALE_LETTER = _scales({3: "k", 6: "M|mn", 9: "bn", 12: "tn"})
_SCALE_OF_MONEY = _scales({3: "[kK]", 6: "mn|MM|[mM]", 9: "bn|[bB]", 12: "tn|[tT]"})


def _sign_on(before: str, after: str = "") -> str:
    """The sign a reader takes for that of the number behind it, unless something stands before it to subtract from: a number, or a word
    in a formula. "1 − {share}", "lead = output − {loss}" and "{low}–{high}" hold none, "by −{share}" and "averaged − {share}" do. A label
    in brackets is looked past: "growth (annual) − {share}" holds one."""
    if (sign := _SIGN_ON.search(before)) is None or before[:sign.start()].endswith("+/"):
        return ""
    ahead = before[:sign.start()].rstrip()
    gap = before[len(ahead):sign.start()]
    while label := _label_behind(ahead):
        ahead = ahead[:-len(label)].rstrip()
    apart, last = bool(gap), ahead[-1:]
    if not ahead or apart and not sign[2]:                                          # "by −{share}"
        return sign[1]
    if last.isdigit() or last in ")]}%‰°²³" + _MONEY or apart and last in "\"'”’":
        return ""
    if not last.isalpha() or sign[2] and _LITTLE_WORD_ON.search(ahead):             # "change: − {share}", "was − {share}"
        return sign[1]
    if sign[1] in "-–" and not apart or sign[1] == "–" or "\n" in gap + sign[2] and sign[1] == "-":        # "non-{share}", a dash, an item of a list
        return ""
    if (number := re.search(r"[\d}](?=[^\d}]*$)", ahead)) and (unit := _UNIT_ON.match(ahead, number.end())) and unit.end() == len(ahead):         # "5 kW − {loss}"
        return ""
    clause, rest = _CLAUSE.split(ahead)[-1], _CLAUSE.split(after)[0]
    formula = _REST_OF_FORMULA.search(clause) or _REST_OF_FORMULA.search(rest) or re.search(r"[(\[][^\W\d_]+$", clause)
    return "" if formula or sign[1] == "-" and re.search(r"\s-\s", rest) else sign[1]


def _label_behind(text: str) -> str:
    """The brackets a text ends with, if they hold no amount: "(kW)", "(YoY)" and "(2024)", but not "({gap} + {n})" or "(a − b)"."""
    depth = 0
    for start in range(len(text) - 1, -1, -1) if text[-1:] in (")", "]") else ():
        depth += (text[start] in ")]") - (text[start] in "([")
        if depth == 0:
            held = _NO_AMOUNT.sub("", text[start + 1:-1])
            return "" if "{" in held or _NUMBER.search(held) or re.search(r"\s[×÷*/^+−–-]\s", held) else text[start:]
    return ""


def _meant(unit: str) -> str:
    """A unit by what it says: "percent" is %, "percentage points", "pp" and "%p" are points, "MWh per year" is MWh/year, "feet per second"
    ft/s. Of "tonnes of CO2" it is the tonnes."""
    parts = []
    for part in re.split(r"\s?/\s?|\s+per\s+", printed(unit.strip())):
        part = measure[1] if (measure := _MEASURED.match(part)) else part
        word = part.lower() if len(part) > 1 else part                              # "Days" are days, but T is no t
        time = next((name for name, words in _TIMES.items() if re.fullmatch(words, word)), None)
        parts.append("points" if re.search(r"points?$|포인트$|^(?:%|p)p$", word) else "%" if re.fullmatch(_PERCENT, word) else time or _symbol(part))
    return re.sub(r"/s/s$", "/s²", "/".join(parts))


def _symbol(part: str) -> str:
    """One part of a unit in the one way it is compared: "kilowatts" as kW, "square metres" as m², "ml" as mL, "KB" as kB."""
    if found := _NAMED.fullmatch(part.lower()):
        return "".join(sorted((sign for sign, given in zip(_SIGNS, found.groups()) if given), key=lambda sign: sign in _POWERS))
    return re.sub(r"^K(?=[Bb]$)", "k", re.sub(r"^([mdc]?)l$", r"\1L", part.replace("μ", "µ")))


def _measured_in(unit: str, own: str) -> str:
    """What a typed unit means beside a fact with this unit: some words are said of several."""
    head, *more = unit.split("/")
    return "/".join([own.split("/")[0], *more]) if own.split("/")[0] in _SAID_OF.get(head, ()) else unit


def _scale_on(before: str, after: str) -> tuple[int, str]:
    """The power of ten that a word or a letter behind a number multiplies it by, and that word; 0 where there is none."""
    kinds = (_SCALE_WORD, _SCALE_KOREAN, _SCALE_OF_MONEY if _MONEY_ON.search(before) else _SCALE_LETTER)
    found = next((found for kind in kinds if (found := kind.match(after))), None)
    return (int(found.lastgroup[1:]), found.group()) if found else (0, "")


def _apart(unit: str) -> tuple[int, str]:
    """The scale a unit holds and what is left of it: "million $" and "$M" are 6 and "$", "만 명" is 4 and "명"."""
    head = re.split(r"/|\bper\b", unit)[0]
    for start in [0, *(match.end() for match in re.finditer(rf"[\s{_MONEY}]", head))]:
        power, word = _scale_on(head[:start], unit[start:])
        if power:
            return power, " ".join((unit[:start] + unit[start + len(word):]).split())
    return 0, unit


def _in_scale(power: int, fact: Fact) -> tuple[int, Fact]:
    """The power of ten a fact is counted in, by its unit or by the scale its meaning names ("visitors, in millions"), and the fact without it."""
    own, unit = _apart(fact.unit)
    if not own and any(_scale_on("", fact.means[match.start():])[0] == power for match in re.finditer(r"\b\w", fact.means)):
        own = power
    return own, replace(fact, unit=unit)


def _a_name(unit: str, own: Collection[str]) -> bool:
    """Whether what could be a unit is rather the name of something, as the capital in "turbine (B)". Beside kW a W is no name."""
    return bool(re.fullmatch("[A-Z]", unit)) and not any(each.split("/")[0].endswith(unit) for each in own)


def _next_to(after: str, own: Collection[str]) -> str:
    """What stands behind a number that is said to be in `own`, with a unit in brackets or alone on the next line as if it stood beside it."""
    after = " " + after[line.end():] if (line := _NEXT_LINE.match(after)) else after
    held = _IN_BRACKETS.match(after)
    return f" {held[1]}{after[held.end():]}" if held and not _a_name(held[1], own) else after


def _unit_ahead(before: str, own: Collection[str]) -> str:
    """The unit that is named before a number: "output in MW is", "lead (MW):"."""
    found = _UNIT_AHEAD.search(before)
    return found[1] if found and not _a_name(found[1], own) else ""


def _last_word(title: str, held: Collection[str]) -> str:
    """The last word of a title where it is a unit that follows from one the numbers are in, by another power of ten: "Power MW" over values in kW.
    Any other word or sign there may be a name: "Vitamin C", "Wait min"."""
    last = title.split()[-1] if len(title.split()) > 1 else ""
    return last if len(last) > 1 and any(_factor(own, _meant(last)) not in (None, 1) for own in held) else ""


def unit_of_another(titles: list[str], about: list[str], unit: str = "") -> str:
    """The first unit that is written over or beside numbers, as their unit, as a title or at the end of one, and is not the one they are said to be in. Nothing
    where that is not told, or where one of them is in it."""
    held = set().union(*map(_units_in, about))

    def ends(text: str) -> list[str]:                       # "Energy / year" says what the energy is counted per
        found = [(part.strip(), slash) for groups in _UNIT_OF_TITLE.findall(text) for slash, part in zip((False, False, True, False), groups) if part]
        return [name for part, slash in found for name in ([f"{own}/{part}" for own in sorted(held) if "/" not in own] if slash and _meant(part) in _TIMES else [part])]
    named = [unit.strip(), *ends(unit), *(name.strip() for title in titles for name in (title, *ends(title), _last_word(title, held)) if not _a_name(name.strip(), held))]

    def another(typed: str) -> bool:                        # "USD/MWh" and "starts/day" count no measure
        return bool(_UNIT_ON.fullmatch(f" {typed.split('/')[0]}")) and _another_measure(typed, held)
    return next((unit for unit in named if unit and (found := _UNIT_ON.fullmatch(f" {unit}")) and another(_meant(found[1]))), "")


def _unit_beside(before: str, after: str, fact: Fact, bare: bool) -> list[str]:
    """The currency and the unit typed around a number that are not those of the fact. `bare`: only the number is written, so its own unit
    may follow, or what it is counted in with the rest of it further on: "12 MWh in a year"."""
    own, marks = _meant(fact.unit), []
    if (money := _MONEY_ON.search(before)) and not (bare and own.split("/")[0] == money[1]):
        marks.append(money[1])
    if not bare and not after[:1].isspace() and (fact.unit or after[:1] != "/") and (longer := _UNIT_ON.match(fact.unit + after)) and longer.end() > len(fact.unit):
        return [*marks, after[:longer.end() - len(fact.unit)]]                      # "42%" and "p", "3 MW" and "h" or "/year"
    after = _next_to(after, {own} if bare else ())          # behind a whole fact, "547 kW (W)", a capital names something
    if (typed := _UNIT_ON.match(after)) is None:
        ahead = _unit_ahead(before, {own}) if bare else ""
        return marks + [ahead] * _another_measure(_meant(ahead), {own})
    unit, rest = _measured_in(_meant(typed[1]), own), after[typed.end():]
    signs = typed[1][0] in "‰°" + _MONEY or unit.startswith("%") or unit == "points" and bool(re.search(_PERCENT, typed[1].lower()))
    itself = re.match(rf"[ -]?{re.escape(fact.unit)}{_ENDS}", after)                 # "40 N m", "30 degree days"
    if bare and (unit == own or itself and itself.end() >= typed.end() or own.endswith(unit) and unit[:1] == "/" or unit.startswith(own + "/") and " per " in typed[1]):
        return marks                                                                # "12 MWh", "12 / year", "12 MWh per year"
    if not (own and _UNIT_ON.match(fact.unit)):                                     # it counts something, and so does the word behind it
        return marks + [typed[1]] * signs
    if not bare:                                                                    # after the whole fact a word or a letter may begin something else
        if unit == "points" and not signs:                                          # "{share} points to trouble"
            other = not _POINTS_TO.match(rest)
        else:                                                                       # "{wait} year after year", "{share} T cells"
            other = signs or _factor(own, unit) is not None or "/" in unit or len(unit) > 1 and bool(re.fullmatch(_SYMBOL, typed[1]))
        return marks + [typed[1]] * other
    if own.startswith(unit + "/"):
        sentence = printed(re.split(r"[.!?]\s|\n", before)[-1] + " " + re.split(r"[.!?]\s|\n", rest)[0])
        told = all(re.search(rf"(?i)(?<![A-Za-z])(?:{_TIMES.get(part, re.escape(part))})(?![A-Za-z])", sentence) for part in own.split("/")[1:])
        other = re.match(r"\s?(?:per|an?|every|each)(?=\s)", rest)
        if told or other and not _UNIT_ON.match(rest, other.end()):
            return marks
    return [*marks, typed[1]]


def _dressed(before: str, after: str, fact: Fact, bare: bool) -> list[str]:
    """What is typed around a fact and makes another quantity of it: a sign, or a currency or unit that is not its own."""
    before, after = _GAP.sub(" ", before), _GAP.sub(" ", after)
    sign, (power, word), (own, rest) = _sign_on(before, after), _scale_on(before, after), _apart(fact.unit)
    marks = [sign] * bool(sign and not (sign == "+" and fact.value is not None and fact.value > 0))
    if power and (bare or fact.text[-1:].isdigit()):                                # "$1,234" and "million"
        own, fact = _in_scale(power, fact)
        marks, after = marks + [word.strip(" -")] * (own != power), after[len(word):]
    elif bare and own and rest and re.match(rf" ?{re.escape(rest)}(?!\w)", after):    # "12" and "tonnes" for million tonnes
        marks.append(rest)
    return marks + _unit_beside(before, after, fact, bare)


def _says_unit_itself(after: str, fact: Fact) -> bool:
    """Whether the words behind a fact say its unit once more, of the same thing, as in "the {n} undated mapped deaths": it was printed as "the 578 deaths undated mapped deaths" (D027,
    D029). Only words that describe the thing stand between them. "{n} and 12 other deaths" speaks of two things."""
    if not fact.text.endswith(f" {fact.unit}") or len(fact.unit) < 2 or fact.unit in _JOINING:             # "42%", "12 A" and "4 in" repeat no word
        return False
    again = re.match(rf"((?:{_NEXT_WORD}[^\W\d_]+(?:-[^\W\d_]+)*)*?){_NEXT_WORD}{re.escape(fact.unit)}{_ENDS}", after)
    return again is not None and _JOINING.isdisjoint(again[1].lower().split()) and not (fact.unit == "points" and _POINTS_TO.match(after, again.end()))


def units_once(text: str, evidence: Evidence) -> str:
    """The text with `{fact:number}` where it says the unit of the fact itself. For whoever breaks it into lines before it is filled: `fill` takes what stands behind a line end for the next
    item of a list."""
    def slot(match: re.Match) -> str:
        name = match.group(1).strip().partition(":")[0]
        fact = evidence.facts.get(name)
        return f"{{{name}:number}}" if fact is not None and _says_unit_itself(text[match.end():], fact) else match.group()
    return _SLOT.sub(slot, text)


def fill(text: str, evidence: Evidence, known: Known | None = None, *, formulas: bool = False) -> Filled:
    """The text with every `{fact}` replaced by its value. `{fact:number}` leaves the unit out, and so does `{fact}` where the text says the unit itself.
    With `known`, digits typed into the text are judged too; those of `formulas` may stay."""
    out, spans, wrong, last = "", [], [], 0
    bare = _SLOT.sub(lambda match: " " * len(match.group()), text)
    if formulas:
        bare = _IN_FORMULA.sub(lambda match: " " * len(match.group()), bare)
    for match in _SLOT.finditer(text):
        out += printed(text[last:match.start()])
        name, _, part = match.group(1).strip().partition(":")
        fact = evidence.facts.get(name)
        if fact is None:
            wrong.append(f"{{{match.group(1)}}} is not a fact")
            out += match.group()
        else:
            shown = fact.number if part.strip() == "number" or _says_unit_itself(text[match.end():], fact) else fact.text
            wrong += [f"{mark!r} is typed beside {match.group()}, which is written {shown!r}: that makes another number of it. A fact brings its own sign and "
                      f"unit; {{{name}:number}} leaves the unit out" for mark in _dressed(text[:match.start()], text[match.end():], fact, part.strip() == "number")]
            spans.append((len(out), len(out) + len(shown), name))
            out += shown
        last = match.end()
    out += printed(text[last:])
    if known is not None:
        wrong += [f"the number {number} is typed; name a fact, or leave it out (digits may stand only inside a name, beside the same word as in "
                  "the question or the data)" for number in typed_numbers(bare, known)]
    return Filled(out, spans, wrong)


def known_numbers(question: str, context: str, sources: list[Source], evidence: Evidence | None = None) -> Known:
    """The digits in the names of the question, the data and the evidence: "3.3 MW turbine", "server 5", "output at 7 m/s", "2011"."""
    texts, frames = [question, context], [source.table for source in sources]
    for source in sources:
        texts += [source.name, source.file, *source.notes, *map(str, source.table.columns)]
    if evidence is not None:
        frames += [table.frame for table in evidence.tables.values()]
        for table in evidence.tables.values():
            texts += [table.means, *table.columns.values(), *map(str, table.frame.columns)]
        # What a number is defined by ("output at 7 m/s") stands beside it in the workbook, so a page may repeat it.
        texts += [text for fact in evidence.facts.values() for text in ([fact.means] if fact.value is not None else [fact.means, fact.text])]
    alone = {str(year) for frame in frames for name in frame.columns for year in _years(frame[name])}
    for frame in frames:
        for name, value in _labels(frame):
            texts.append(f"{name} {value}" if _DIGITS.fullmatch(value) else value)
            if _DIGITS.fullmatch(value) and len(value) >= 4:
                alone.add(_bare(value))
    beside = {key for text in texts for match in _DIGITS.finditer(str(text)) for key in _beside(str(text), match)}
    units = {_stem(word) for fact in (evidence.facts.values() if evidence else ()) for word in _WORD.findall(fact.unit)[:1]}
    return Known(frozenset(beside), frozenset(alone), frozenset(units | set("%‰°")))


def _years(column: pd.Series) -> set[int]:
    """The years in a column of dates, or of whole numbers that can only be years."""
    held = column.dropna()
    if pd.api.types.is_datetime64_any_dtype(held):
        return set(held.dt.year.unique().tolist())
    return set(held.unique().tolist()) if pd.api.types.is_integer_dtype(held) and len(held) and held.between(1800, 2200).all() else set()


def _labels(frame: pd.DataFrame, most: int = 400) -> list[tuple[str, str]]:
    """(column, text) for the different texts of a table's text columns: labels, not measurements."""
    return [(str(name), value) for name in frame.columns if frame[name].dtype == object or pd.api.types.is_string_dtype(frame[name])
            for value in frame[name].dropna().astype(str).unique()[:most].tolist()]


def _beside(text: str, match: re.Match) -> set[str]:
    """A number together with the word before it and with the word after it. Little words are looked past, and so are other numbers:
    in "servers 5 and 7" both stand beside "server"."""
    number = _bare(match.group())
    before = [word for word in _WORD.findall(text[max(0, match.start() - 60):match.start()]) if word.lower() not in _LITTLE_WORDS]
    after = [word for word in _WORD.findall(text[match.end():match.end() + 60]) if word.lower() not in _LITTLE_WORDS]
    return {f"{_stem(word)} {number}" for word in before[-1:]} | {f"{number} {_stem(word)}" for word in after[:1]}


def _stem(word: str) -> str:
    """A word as compared: one or several, whatever ending. Korean endings hang on the word, so its first letter has to do."""
    return word[0] if "가" <= word[0] <= "힣" else word.lower().rstrip("s") or word.lower()


def _bare(number: str) -> str:
    """A number as compared: no sign, no thousands separators, no trailing zeros after the point."""
    number = number.lstrip("-+−").replace(",", "")
    number = "0" + number if number.startswith(".") else number
    return number.rstrip("0").rstrip(".") if "." in number else number


def typed_numbers(text: str, known: Known) -> list[str]:
    """Numbers in a text that are neither part of a name from the question or the data nor the label of a step."""
    return [number for number, _match in _typed(text, known)]


def _typed(text: str, known: Known) -> list[tuple[str, re.Match]]:
    labels = [match.span() for match in _LABEL.finditer(text)]
    found = []
    for match in _NUMBER.finditer(text):
        number, beside = _bare(match.group()), _beside(text, match)
        measured = beside & {f"{number} {unit}" for unit in known.units}        # "7%" is no name because there is a line 7
        if (measured or beside) & known.beside or (number in known.alone and not measured):
            continue
        if not any(start <= match.start() and match.end() <= end for start, end in labels):
            sign = _SIGN_BEFORE.search(text[:match.start()])
            found.append(((sign[1] if sign and match.group()[0] not in "-+−" else "") + match.group(), match))
    return found


# ---------------------------------------------------------------- numbers in a picture

_OPEN_PERCENT = re.compile(r"(?<=\d) %")


def typed_in_code(source: str, texts: list[str], known: Known) -> list[str]:
    """Words of the code that hold a typed number and were drawn (`texts`). What only names a column, a color or a shape is not drawn;
    a bare number counts when it stands alone, because it may also be a key whose value has the same digits."""
    drawn, tree = {" ".join(text.split()) for text in texts}, ast.parse(source)
    skipped = {id(part) for node in ast.walk(tree) if isinstance(node, ast.FormattedValue) and node.format_spec for part in ast.walk(node.format_spec)}
    skipped |= {id(node.slice) for node in ast.walk(tree) if isinstance(node, ast.Subscript)}
    skipped |= {id(node.body[0].value) for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.Module)) and node.body and isinstance(node.body[0], ast.Expr)}
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str) or id(node) in skipped or _COLOR.match(node.value):
            continue
        words = _OPEN_PERCENT.sub("%", " ".join(node.value.split()))         # as the picture shows them
        if not (words in drawn if _DIGITS.fullmatch(words) else any(words in text for text in drawn)):
            continue
        if any(float(_bare(number) or 0) not in PLAIN_ENDS for number in typed_numbers(_FORMAT_SPEC.sub(" ", node.value), known)):
            found.append(words)
    return list(dict.fromkeys(found))


def unbacked(texts: list[str], evidence: Evidence, tables: list[str], known: Known) -> list[str]:
    """Texts of a drawn picture with a number that is neither a fact, nor a cell of its tables, nor a known name.
    They may be right (a difference worked out in the code), so they are shown to the model and kept in the record."""
    columns = [(held, _units_in(table.columns.get(column, ""))) for name in tables if (table := evidence.tables.get(name)) for column, held in _numbers(table.frame)]
    said = {_bare(number) for fact in evidence.facts.values() if fact.value is None for number in _NUMBER.findall(fact.text)}
    found = []
    for text in map(as_read, texts):
        for _number, match in _typed(text, known):
            signed, value = _signed(text, match)
            if not signed and (_bare(match.group()) in said or value in PLAIN_ENDS):
                continue
            if not (_is_cell(text, match, columns) or any(_is(text, match, fact) for fact in evidence.facts.values() if fact.value is not None)):
                found.append(text)
                break
    return list(dict.fromkeys(found))


def told_by_tables(texts: list[str], tables: list[tuple[str, dict[str, str] | None, int | None]], evidence: Evidence, code: str = "") -> list[str]:
    """The facts whose value stands in a cell of these tables, in no other unit, and is written in these texts. Who draws from a table shows such a number
    without reading the fact. Each table comes with its columns that are shown, by the unit over them, and how many rows; None where nobody knows, as with
    a picture. Its `code` tells: where it names columns of numbers of a table, the others are not shown. Where it names none, as in "iloc[:, 2]" or a loop over them, each may be."""
    named, held = {node.value if isinstance(node, ast.Constant) else node.attr for node in ast.walk(ast.parse(code)) if isinstance(node, (ast.Constant, ast.Attribute))}, []
    for name, shown, rows in tables:
        if (table := evidence.tables.get(name)) is not None:
            numbers = _numbers(table.frame.head(rows) if rows else table.frame)
            seen = shown if shown is not None else named.intersection(column for column, _cells in numbers) or table.frame.columns
            held += [(abs(cells), _units_in(", ".join(filter(None, [table.columns.get(column), (shown or {}).get(column)]))), column in seen) for column, cells in numbers]
    sure = any if all(shown is not None for _name, shown, _rows in tables) else all
    there = []
    for fact in evidence.facts.values():
        if fact.value is not None:
            own = _meant(fact.unit)
            holding = [(units, seen) for cells, units, seen in held if np.isclose(cells, abs(fact.value), rtol=1e-9, atol=0).any() and not _another_measure(own, units)]
            units = [units for units, seen in holding if seen]
            if any(own in one for one in units) or units and not any(own in one for one, _seen in holding):          # else it is of a column that is not shown: that one has its unit
                there.append((fact, units))

    def told(line: str, match: re.Match, fact: Fact, units: list[set[str]]) -> bool:
        """A share says that it is one, unless it stands alone in its cell and its column says so: "4 of 4 flights" are no 4%, and neither is the 4 under "Flights".
        Where nobody knows the column, every one that holds the number has to say so."""
        typed = _UNIT_ON.match(line, match.end())
        return _is(line, match, fact) and (_meant(fact.unit) != "%" or line.strip() == match.group() and sure("%" in one for one in units) or bool(typed) and _meant(typed[1]) == "%")
    lines = list(map(as_read, texts))
    return [fact.name for fact, units in there if any(told(line, match, fact, units) for line in lines for match in _NUMBER.finditer(line))]


def as_read(text: str) -> str:
    """A text as one line with single spaces, as a reader takes it in wherever its lines are broken: "0.5 MW", "42%"."""
    return _OPEN_PERCENT.sub("%", _GAP.sub(" ", " ".join(text.split())).strip())


def _signed(text: str, match: re.Match) -> tuple[bool, float]:
    """Whether a number in a text has a sign, and what it is with it: "9 points less" may stand for -9, "-9" not for 9."""
    number = match.group()
    sign = "" if number[0] in "-+−" else _sign_on(text[:match.start()], text[match.end():])
    return bool(sign) or number[0] in "-+−", _amount(number) * (-1 if sign in ("-", "−", "–") else 1)


def _is(text: str, match: re.Match, fact: Fact) -> bool:
    """Whether a number in a text is the value of a fact, rounded as it is written there. It counts in the unit of the fact or in one that follows
    from it: any other makes another number of it, however well the digits agree."""
    signed, number = _signed(text, match)
    before, after, lift = text[:match.start()], text[match.end():], 1.0
    power, word = _scale_on(before, after)
    if power:                                               # "1.2 million €" may be 1,234,567 € and 1.2 million €
        own, fact = _in_scale(power, fact)
        after, lift = after[len(word):], 10.0 ** (own - power)
    typed = _UNIT_ON.match(_next_to(after, {_meant(fact.unit)}))
    if not _unit_beside(before, after, fact, True):         # its own unit, a word that is none, or nothing: then a share may stand as a part of one
        scales = [1, 0.01] if not typed and _meant(fact.unit) == "%" and _digits_of(number) > 1 else [1]
    else:
        scales = [_factor(_meant(fact.unit), _meant(typed[1]))] if typed else []
    return any(_rounded(match, number, (fact.value if signed else abs(fact.value)) * scale * lift) for scale in scales if scale)


def _is_cell(text: str, match: re.Match, columns: list[tuple[np.ndarray, set[str]]]) -> bool:
    """Whether a number in a text is one of these cells, rounded as it is written there: as it is, before a percent sign also as a share, and in every
    unit that follows from one its column is said to be in. Behind the name of another measure than any of these a cell counts no more as it is:
    547 kW are no 547 MW."""
    (signed, number), after = _signed(text, match), text[match.end():]
    power, word = _scale_on(text[:match.start()], after)
    named = set().union(*(units for _held, units in columns))
    typed = _UNIT_ON.match(_next_to(after[len(word):], named))
    unit = _meant(typed[1] if typed else _unit_ahead(text[:match.start()], named))
    for held, units in columns:
        scales = {factor for own in units if (factor := _factor(own, unit))} | ({1, 100} if unit == "%" else set())
        if power or not _another_measure(unit, units):
            scales |= {1, 10.0 ** -power}
        if any(np.any(_rounded(match, number, (held if signed else np.abs(held)) * scale)) for scale in scales):
            return True
    return False


def _another_measure(unit: str, units: set[str]) -> bool:
    """Whether a unit is of another kind than all that a column is said to be in. A share and points do not tell, nor does what something is counted per
    unless the column says it too: "m/h" is not "m/s"."""
    if "/" in unit and (rates := {own for own in units if "/" in own and own.split("/")[0] == unit.split("/")[0]}):
        return unit not in rates
    open_ = {"", "%", "points"}
    held = {own for own in units if own.split("/")[0] not in open_}
    return unit.split("/")[0] not in open_ and bool(held) and all(_measured_in(unit, own).split("/")[0] != own.split("/")[0] for own in held)


def _rounded(match: re.Match, number: float, value: float | np.ndarray) -> bool | np.ndarray:
    """Whether a value is this number, rounded as the number is written."""
    return abs(value - number) <= 0.5 * 10.0 ** -_places(match.group()) + 1e-9


def _units_in(words: str) -> set[str]:
    """The units that the meaning of a column names, "wind speed, m/s" and "energy (MWh per year)", each also without what it is counted per. None
    where it names a scale as well: a cell of "million tonnes" may be written as 12 million t and as 12 Mt."""
    words = _GAP.sub(" ", words)
    if any(_scale_on("", words[match.start():])[0] for match in re.finditer(r"\b\w", words)):
        return set()
    named = {_meant(match[1]) for match in _UNIT_IN.finditer(words)}
    return named | {unit.split("/")[0] for unit in named}


def _factor(own: str, other: str) -> float | None:
    """What a value is multiplied by to be written in another unit: a share as a percentage, kW as MW, m² as km². None where the one does not
    follow from the other by itself."""
    if (own, other) == ("", "%"):
        return 100
    (one, *per), (two, *rest) = own.split("/"), other.split("/")
    for cut in range(1, min(len(one), len(two)) + 1) if per == rest else ():
        if one[-cut:] == two[-cut:] and one[:-cut] in _PREFIX and two[:-cut] in _PREFIX:
            return 10.0 ** ((_PREFIX[one[:-cut]] - _PREFIX[two[:-cut]]) * {"²": 2, "³": 3}.get(one[-1], 1))
    return None


def _digits_of(value: float) -> int:
    return len(f"{abs(value):.11e}".split("e")[0].replace(".", "").rstrip("0"))


def _numbers(frame: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    """The columns of a table that hold numbers, each with the different ones it holds."""
    return [(name, frame[name].dropna().unique().astype(float)) for name in frame.columns
            if pd.api.types.is_numeric_dtype(frame[name]) and not pd.api.types.is_bool_dtype(frame[name])]
