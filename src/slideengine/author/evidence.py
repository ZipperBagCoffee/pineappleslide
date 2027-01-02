"""The numbers and tables a report stands on, and the check that nothing else is stated.

The analysis code hands over facts (one number each, with what it means) and tables. A page never types a number: it names
the fact, `{name}`, and the engine writes the value. Digits that stand in a text anyway must be part of a name the question or
the data uses, beside the same word as there ("3.3 MW turbine", "line 7"), else the text is sent back.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .brief import Source
from .standalone import chosen_digits, fact_text, number_text, printed, said_of, share_of, share_text, shaped, written

# As they are told: a design value in a file was read, not measured, and what a model knows of the world was looked up by nobody. Told apart, so that
# no page sets a recalled figure beside one of the data as if both came from it.
BASES = {"measured": "read from the data", "computed": "worked out from the data", "given": "told by the person who asked", "assumed": "assumed",
         "recalled": "a usual value, not from these data"}
ROWS_MAX = 20_000                       # of one table: a picture draws no more
WHOLE = 40                              # rows up to which a table is shown whole: in 8 reports results took up to 40 rows, records some hundred and more
SLACK = 4 / 3                           # it goes back only beyond this: writing it anew for a few rows too many helps no reader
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
_MONEY = "$€£₩¥"
PLAIN_ENDS = {0.0, 1.0, 100.0}          # the ends of a share scale may be typed into a picture
YEARS = range(1800, 2201)               # whole numbers that can be years
COUNTED_IN = [10.0 ** power for power in (3, 4, 6, 8, 9, 12)]        # thousands, millions and so on; Korean counts in ten thousands and hundred millions


@dataclass
class Fact:
    name: str
    value: float | None
    unit: str
    digits: int
    means: str
    basis: str
    text: str                           # as it is written on a page, unit included
    part: float | None = None           # of a share: how many they are, ...
    whole: float | None = None          # ... of how many
    what: str = ""                      # what these two count
    of: str = ""                        # of any other percentage: what it is a percentage of

    @property
    def share(self) -> tuple[float, float, str] | None:
        return None if self.whole is None else (self.part, self.whole, self.what)

    @property
    def number(self) -> str:
        """As written, without the unit. A share keeps its two counts and leaves out what they count."""
        if self.share:
            return share_text(self.share, self.digits, named=False)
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
        return {fact.name: {"value": fact.value, "text": fact.text, "number": fact.number, "unit": fact.unit, "means": fact.means, "part": fact.part, "whole": fact.whole}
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
        if len(frame) > ROWS_MAX * SLACK:
            wrong.append(f"{where}: {len(frame):,} rows, at most {ROWS_MAX:,}: keep what a picture draws")
        about = given.get("about") or {}
        means = printed(str(about.get("means") or "").strip())
        if not means:
            wrong.append(f"{where}: say in 'means' what one row is and what the table shows")
        columns = about.get("columns") if isinstance(about.get("columns"), dict) else {}
        evidence.tables[name] = Table(name, frame, means, {str(key): printed(str(value)) for key, value in columns.items() if str(key) in frame.columns})
    return evidence, wrong


def _listed(value: Any) -> list:
    return value if isinstance(value, list) else [value] if value else []


def _fact(name: str, entry: dict[str, Any]) -> tuple[Fact | None, list[str]]:
    """One fact, or None when it holds nothing that can be written, and what is wrong with it."""
    share, faults = share_of(entry), []
    if share and (fault := _share_fault(entry, share)):
        return None, [fault]
    value, unit, text = said_of(entry)
    means, basis, of = (printed(str(entry.get(key) or "").strip()) for key in ("means", "basis", "of"))
    if not _NAME.match(name):
        faults.append("a name is made of letters, digits and _ and starts with a letter")
    if value is None and not text:
        return None, [*faults, "its value is missing or not a finite number"]
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
        return None, [*faults, f"value must be one number, got {str(value)[:60]!r}"]
    if isinstance(value, int) and abs(value) > EXACT_MAX:
        return None, [*faults, f"{value} has more digits than a number holds; if it names something, give it as 'text'"]
    if not means:
        faults.append("say in 'means' what the number is, in words the readers understand")
    if basis and basis not in BASES:
        faults.append(f"basis must be one of {', '.join(BASES)}")
    if value is None:
        return Fact(name, None, unit, 0, means, basis, text), faults
    value = float(value)
    if text and not _says(text, value, unit):
        faults.append(f"'text' says {text!r} but the value is {value}{f' {unit}' if unit else ''}: leave 'text' out, or leave 'value' out if it is a date, a time or a name")
    digits = chosen_digits(value, entry.get("digits"))
    if value.is_integer() and (basis in ("given", "assumed") or (value, unit) == (100, "%")):       # nobody says "within 1.0 years" or "100.0% of them"
        digits = 0
    said = written(value, unit, digits, text, share)
    if share:
        return Fact(name, value, unit, digits, means, basis, said, float(share[0]), float(share[1]), share[2]), faults
    return Fact(name, value, unit, digits, means, basis, said, of=of), faults


def _share_fault(entry: dict[str, Any], share: tuple[Any, Any, str]) -> str:
    """Why a share cannot be worked out from its two counts, or "" when it can."""
    part, whole, what = share
    if not all(isinstance(count, (int, float)) and not isinstance(count, bool) for count in (part, whole)):
        return "a share needs 'part' and 'whole', each one number"
    if not 0 <= part <= whole or not whole:
        return f"'part' is {part} and 'whole' is {whole}: a part is not below 0 nor above its whole, and the whole is not 0"
    if not what:
        return "say in 'what' what 'part' and 'whole' count, such as patients or hours"
    value, said = 100 * part / whole, entry.get("value")
    if isinstance(said, (int, float)) and not isinstance(said, bool) and abs(said - value) > 0.5 * 10.0 ** -chosen_digits(value, entry.get("digits")) + 1e-9:
        return f"'value' says {said}, but 'part' is {value:.6g}% of 'whole': leave 'value' out, or correct the counts"
    return ""


def of_nothing(evidence: Evidence) -> list[str]:
    """The percentages worked out from the data of which nobody could say what they are a percentage of."""
    return [f"fact {name}: {fact.text} of what? A share of a whole, whether of patients, tests, hours or money, has 'part', 'whole' and 'what' in the place of 'value' and 'unit'; any other percentage says in 'of' what it is a percentage of"
            for name, fact in evidence.facts.items() if fact.basis in ("measured", "computed") and _SHARE.search(fact.unit) and not (fact.share or fact.of)]


def _says(text: str, value: float, unit: str) -> bool:
    """Whether a text written for a number says this number first, rounded as the text rounds it, in no other unit: "21% more", "4 of 20", and "9% fewer" for -9%."""
    said = text.replace(unit, "", 1) if unit else text
    if (found := _NUMBER.search(said)) is None or unit not in ("%", "‰") and said[found.end():].lstrip()[:1] in ("%", "‰"):
        return False
    number, rest = found.group(), said[:found.start()] + said[found.end():]
    sign = number[0] if number[0] in "-+−" else before[1] if (before := re.search(rf"([-+−])\s?[{_MONEY}]?\s?$", said[:found.start()])) else ""
    down = sign != "+" if sign else value < 0 and re.search(r"[^\W\d_]", rest)       # without a sign a word tells which way it goes
    return bool(_rounded(number.lstrip("-+−"), -value if down else value))


def _amount(number: str) -> float:
    return float(number.replace(",", "").replace("−", "-"))


def _rounded(number: str, value: float | np.ndarray) -> bool | np.ndarray:
    """Whether a value is this number, rounded as the number is written."""
    places = len(re.split(r"[eE]", number.partition(".")[2])[0])
    return abs(value - _amount(number)) <= 0.5 * 10.0 ** -places + 1e-9


def _frame(given: dict[str, Any]) -> pd.DataFrame:
    """A table as it came back from the analysis or out of a record. A whole number too long for a sheet is a name."""
    frame, kinds = pd.DataFrame(given["rows"], columns=given["columns"], dtype=object), dict(given["kinds"])
    for name in [name for name, kind in kinds.items() if kind == "int"]:
        if any(abs(value) > EXACT_MAX for value in frame[name].dropna()):
            frame[name], kinds[name] = frame[name].map(lambda value: None if value is None else str(value)), "text"
    return shaped(frame, kinds)


# The signs of measures with their prefixes, as they are written the world over.
_SYMBOL = re.compile(r"[nµμmck]?m(?:\^?[23]|[²³])?|[nµμm]?s(?:\^?2|²)?|min|h|yr|[µμmk]?g|t|ha|[mdc]?[lL]|[µμmkMGT]?(?:Wh?|VA?|A|J|eV|N|Pa|Hz)|[kKMGTP]i?[Bb]|B|K|mol|bar|dB|mph|kn|"
                     r"(?:ft|mi|yd)(?:\^?[23]|[²³])?|lb|oz|gal|hp")
# What a unit looks like that is on no list: a prefix, maybe the gram, tonne or metre it belongs to, and one or two capitals with no more than three small letters behind them, as in "mΩ", "mWp",
# "MMBtu", "kWhel" and the "MtCO" of "MtCO2". "eBay", "NoSQL", "PhD", "mRNA" and "nVidia" do not, "pH" counts no henries, and "KPIs" are several of something.
_LIKE_A_UNIT = re.compile(r"(?!(?:pH|[A-Z]{2,}s)$)[nµμmcdkKMGTPp](?:eV|[gmt]?[A-Z\u03a9\u2126]{1,2}[a-z]{0,3})")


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
    signs = all(_SYMBOL.fullmatch(word) for word in (one, other)) or any(_LIKE_A_UNIT.fullmatch(word) and not word.isupper() for word in (one, other))
    return not signs or _symbol(one) == _symbol(other)


def _symbol(sign: str) -> str:
    """The sign of a unit in the one way it is compared: "ml" as mL, "KB" as kB."""
    return re.sub(r"^K(?=[Bb]$)", "k", re.sub(r"^([mdc]?)l$", r"\1L", sign.replace("μ", "µ")))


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
    return "\n".join(f"{{{fact.name}}} = {fact.text}   {fact.means} [{BASES.get(fact.basis, fact.basis)}{f'; in % of {fact.of}' if fact.of else ''}]" for fact in chosen) or "(none)"     # it is told before it is corrected


def describe_tables(evidence: Evidence, names: list[str] | None = None, rows: int = 3) -> str:
    """The tables in words. One that holds results is shown whole: by its first rows alone nobody saw the group in which the answer was another one."""
    parts = []
    for table in evidence.tables.values():
        if names is not None and table.name not in names:
            continue
        frame = table.frame
        lines = [f'"{table.name}": {table.means} ({len(frame):,} rows)']
        for column in frame.columns:
            lines.append(f"  - {column!r}: {_short(frame[column])}" + (f"   {table.columns[column]}" if column in table.columns else ""))
        shown = frame if len(frame) <= WHOLE else frame.head(rows)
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


# The digits of a formula: "(diameter / 2)²", "0.5 × density", "ratio^(1/3)", "a × 1,000". They are small or a power of ten, and a sign joins them to what
# stands before them or follows them: "+5 days" and "fell by −100" are numbers.
_OPERATOR, _OPERAND = r"[×*/^+−·÷√]", r"(?:0\.5|\d|10|100|1,?000(?:,?000)?)"
_IN_FORMULA = re.compile(rf"(?:(?<=√)|(?<=[\w)}}²³]{_OPERATOR})|(?<=[\w)}}²³]\s{_OPERATOR}\s)){_OPERAND}(?![.,]?\d|\s?%)|(?<![\d.,]){_OPERAND}(?=\s?{_OPERATOR})")


# What stands behind a fact and tells whether the words there say its unit once more.
_ENDS = r"(?![A-Za-z0-9_]|-[A-Za-z])"
_POINTS_TO = re.compile(r"\s+(?:to|at|out|towards?|away|back)\b(?!\s*[{\d])")      # there "points" is what something does
_NEXT_WORD = r"[^\S\n]+"                                                     # not in the next line: the items of a list stand in one each, and each says something of its own


def _says_unit_itself(after: str, fact: Fact) -> bool:
    """Whether the words behind a fact say its unit once more, of the same thing, as in "the {n} undated mapped deaths": it was printed as "the 578 deaths undated mapped deaths".
    Only words that describe the thing stand between them. "{n} and 12 other deaths" speaks of two things. Behind a share it may also be "of the patients"."""
    if fact.share:
        return bool(fact.what) and re.match(rf"{_NEXT_WORD}(?:(?:of|all|the|these|those){_NEXT_WORD})*{re.escape(fact.what)}{_ENDS}", after) is not None
    if fact.unit in ("%", "‰", "°"):
        return after.startswith(fact.unit) and fact.text.endswith(fact.unit)
    if not fact.text.endswith(f" {fact.unit}") or len(fact.unit) < 2 or fact.unit in _JOINING:             # "12 A" and "4 in" repeat no word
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
    bare = _IN_FORMULA.sub(lambda match: " " * len(match.group()), text) if formulas else text
    bare = _SLOT.sub(lambda match: " " * len(match.group()), bare)
    for match in _SLOT.finditer(text):
        out += printed(text[last:match.start()])
        name, _, part = match.group(1).strip().partition(":")
        fact = evidence.facts.get(name)
        if fact is None:
            wrong.append(f"{{{match.group(1)}}} is not a fact")
            out += match.group()
        else:
            shown = fact.number if part.strip() == "number" or _says_unit_itself(text[match.end():], fact) else fact.text
            if (typed := re.search(rf"(?:^|(?<=\s))[-−]$|[{_MONEY}]$", out)) and typed.group() in (shown.replace("−", "-") if typed.group() == "-" else shown)[:2]:
                out = out[:typed.start()]                   # "${fee}" and "−{loss}": the fact brings its own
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
    return set(held.unique().tolist()) if pd.api.types.is_integer_dtype(held) and len(held) and held.isin(YEARS).all() else set()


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
    labels = [match.span() for match in _LABEL.finditer(text)]
    found = []
    for match in _NUMBER.finditer(text):
        number, beside = _bare(match.group()), _beside(text, match)
        measured = beside & {f"{number} {unit}" for unit in known.units}        # "7%" is no name because there is a line 7
        if (measured or beside) & known.beside or (number in known.alone and not measured):
            continue
        if not any(start <= match.start() and match.end() <= end for start, end in labels):
            sign = _SIGN_BEFORE.search(text[:match.start()])
            found.append((sign[1] if sign and match.group()[0] not in "-+−" else "") + match.group())
    return found


# ---------------------------------------------------------------- numbers in a picture

_PERCENT = r"(?:%|per ?cent(?:age)?\b|퍼센트)(?! ?(?:p|points?|포인트)\b)"
_SHARE = re.compile(rf"(?i)(?<!\d){_PERCENT}")              # in a unit, or in what a column is said to hold; "95% range" names none
_PERCENT_ON = re.compile(rf"(?i) ?{_PERCENT}")              # behind a number


def unbacked(texts: list[str], evidence: Evidence, tables: list[str], known: Known) -> list[str]:
    """Texts of a drawn picture with a number that is neither the value of a fact or one of its two counts, nor that of a cell of its tables, nor a known name.
    They may be right (a difference worked out in the code), so they are shown to the model and kept in the record."""
    values = [np.array([held for fact in evidence.facts.values() for held in (fact.value, fact.part, fact.whole) if held is not None], dtype=float)]
    values = np.concatenate(values + [cells for name in tables if name in evidence.tables for _column, cells in _numbers(evidence.tables[name].frame)])
    said = {_bare(number) for fact in evidence.facts.values() if fact.value is None for number in _NUMBER.findall(fact.text)}

    def backed(number: str) -> bool:
        plain = number[0] not in "-+−" and (_bare(number) in said or _amount(number) in PLAIN_ENDS)
        return plain or _stands_for(number, values)
    return [text for text in dict.fromkeys(map(as_read, texts)) if not all(map(backed, typed_numbers(text, known)))]


def told_by_tables(texts: list[str], tables: list[tuple[str, dict[str, str] | None, int | None]], evidence: Evidence, code: str = "") -> list[str]:
    """The facts whose value stands in a cell of these tables, under no other unit, and is written in these texts. Who draws from a table shows such a number
    without reading the fact. Each table comes with its columns that are shown, by the unit over them, and how many rows; None where nobody knows, as with
    a picture. Its `code` tells: where it names columns of numbers of a table, the others are not shown. Where it names none, as in "iloc[:, 2]" or a loop over them, each may be."""
    named, columns = {node.value if isinstance(node, ast.Constant) else node.attr for node in ast.walk(ast.parse(code)) if isinstance(node, (ast.Constant, ast.Attribute))}, []
    for name, shown, rows in tables:
        if (table := evidence.tables.get(name)) is not None:
            held = _numbers(table.frame.head(rows) if rows else table.frame)
            seen = shown if shown is not None else named.intersection(column for column, _cells in held) or table.frame.columns
            columns += [(abs(cells), f"{table.columns.get(column, '')}, {(shown or {}).get(column, '')}", column in seen) for column, cells in held]
    sure = any if all(shown is not None for _name, shown, _rows in tables) else all
    units = {fact.unit for fact in evidence.facts.values()} - {""}
    numbers = [(match.group(), line == match.group(), bool(_PERCENT_ON.match(line, match.end()))) for line in map(as_read, texts) for match in _NUMBER.finditer(line)]

    def told(fact: Fact) -> bool:
        """A share says that it is one, unless it stands alone in its cell and its column says so: "4 of 4 flights" are no 4%, and neither is the 4 under "Flights".
        Where nobody knows the column, every one that holds the number has to say so."""
        share = bool(_SHARE.search(fact.unit))
        holding = [(_says_unit(words, fact.unit), words, seen) for cells, words, seen in columns if np.isclose(cells, abs(fact.value), rtol=1e-9, atol=0).any()]
        if fact.unit and not share:                         # 4 kW are no wind of 4 m/s: a column in the unit of other facts holds none of these
            others = [unit for unit in units if _stem(unit) != _stem(fact.unit)]
            holding = [(own, words, seen) for own, words, seen in holding if own or not any(_says_unit(words, unit, _stem) for unit in others)]
        shown = [own for own, _words, seen in holding if seen]
        if not shown or not any(shown) and any(own for own, _words, _seen in holding):          # or it is of a column that is not shown: that one has its unit
            return False
        return any((percent or alone and sure(shown) if share else not percent) and _stands_for(number, np.array([fact.value])) for number, alone, percent in numbers)
    return [fact.name for fact in evidence.facts.values() if fact.value is not None and told(fact)]


def _says_unit(words: str, unit: str, alike: Callable[[str], str] = str) -> bool:
    """Whether what a column is said to hold names this unit, to the letter unless `alike` says otherwise: "the start of a job, min" counts no jobs."""
    if _SHARE.search(unit):
        return bool(_SHARE.search(words))
    named, held = (set(map(alike, _WORD.findall(said))) for said in (unit, words))
    return bool(named) and named <= held


def _stands_for(number: str, values: np.ndarray) -> bool:
    """Whether a number in a picture is one of these values, rounded as it is written there: as it is, a share as a percentage or the other way round, or counted in
    thousands or more. What unit stands beside it is not read. "9 points less" may stand for -9, "-9" not for 9. No share is more than 1 and no percentage more
    than 100, or 2,498.9 hours would be the source of a 25 that was worked out in the code."""
    values = values if number[0] in "-+−" else abs(values)
    ways = [values, values[abs(values) <= 1] * 100, values[abs(values) <= 100] / 100, *(way for times in COUNTED_IN for way in (values * times, values / times))]
    return any(_rounded(number, way).any() for way in ways)


def as_read(text: str) -> str:
    """A text as one line with single spaces, as a reader takes it in wherever its lines are broken and whatever its spaces are: "0.5 MW", "42%"."""
    return re.sub(r"(?<=\d) %", "%", re.sub(r"[\s\u200b\u2060\ufeff]+", " ", text).strip())


def _numbers(frame: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    """The columns of a table that hold numbers, each with the different ones it holds."""
    return [(name, frame[name].dropna().unique().astype(float)) for name in frame.columns
            if pd.api.types.is_numeric_dtype(frame[name]) and not pd.api.types.is_bool_dtype(frame[name])]
