"""Check displayed precision, not a tolerance. Only actual tick artists are exempt.

Value labels, legend entries, annotations and diagram text are checked even if
their text happens to equal a tick. Engine-owned annotations and placed labels
can be repaired before drawing. An unsupported label generated inside a drawing
function stays visible and is reported as a failed check.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

import pandas as pd
from matplotlib import pyplot as plt

from .. import config, draw
from ..render import script, xlsx
from ..render.style import make_style
from ..specs import ChartSpec, FactLedger, TextElement
from ..specs.deck import NumberSpan
from ..story.wording import _names, context_labels, direction_errors, fact_context, null_value, pack, template, without_context, wording_kind
from .windows import CLAUSE, declared_windows, printed_time_unit, question_windows, repeated_windows, time_unit, window_errors


# An abbreviated number states its value in units of its scale: "$27.0M", "2,700만". The suffix is part of the number
# only directly after the digits, and not when it begins another word (M in "5Months", 만 in "5만큼", 조 in "3조건").
SCALES = {suffix: divisor for scales in draw.NUMBER_SCALES.values() for divisor, suffix in scales}
SCALE = r"(?:[KMB](?![A-Za-z0-9])|만(?!큼)|억|조(?![각건]))"
SIGN = r"[+−-]?(?:[$€£¥₩]\s?[+−-]?)?"
NUMBER = re.compile(rf"(?<!\d){SIGN}(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?(?:\s*%|{SCALE})?|(?<!\d){SIGN}\.\d+(?:%|{SCALE})?")
DATE = re.compile(r"(?<!\d)\d{4}(?:-\d\d(?:-\d\d(?:[ T]\d\d:\d\d:\d\d)?)?)?(?!\d)")
KOREAN_DATE = re.compile(r"(?<!\d)(?:19|20)\d\d년(?:\s*\d{1,2}월(?:\s*\d{1,2}일)?)?")
CALENDAR = re.compile(r"(?<![\d.,$€£¥₩-])(?:19|20)\d\d(?:-\d\d(?:-\d\d)?)?(?![\d%]|[.,]\d)")
# The digit of a period or phase label names a part of the plan or the year. It states no value.
PERIOD_LABEL = re.compile(r"(?<![A-Za-z0-9])(?:Q[1-4]|H[12]|[Pp]hase\s?[1-9])(?![A-Za-z0-9])|(?<!\d)[1-4]\s?분기(?!점)")
# A date written out for a reader. The month name, the year sign or the full day-month-year form says that it is a date, so
# its digits are read together or not at all: "3 November 2026", "14 and 15 December 2026", "2026년 11월 3일", "Q3 2026".
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
               "December")
_MONTH = "(?:" + "|".join(rf"{m}|{m.upper()}|{m[:3]}\b\.?" for m in MONTH_NAMES) + r"|Sept\b\.?)"
_YEAR = r"(?:19|20)\d\d"
_DAY = r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?"
_AND = r"\s*(?:-|–|—|~|&|\b(?:and|to)\b)\s*"
_DAYS = rf"{_DAY}(?:(?:,\s*{_DAY})*,?{_AND}{_DAY})?"
_KO_AND = r"\s*(?:과|와|,|·|~|-|–|및|부터|에서)\s*"
_BEFORE_DATE, _AFTER_DATE = r"(?<![\w$€£¥₩+−-])(?<!\d[.,])", r"(?![\w%]|[.,]\d|\s?%)"
ENGLISH_DATES = [re.compile(_BEFORE_DATE + body + _AFTER_DATE) for body in (
    rf"{_DAYS}\s+(?:of\s+)?{_MONTH}(?:{_AND}{_DAYS}\s+{_MONTH})*,?\s+{_YEAR}",          # 14 and 15 December 2026
    rf"{_DAY}\s+(?:of\s+)?{_MONTH},?\s+{_YEAR}",                                       # the last day of such a list alone
    rf"{_MONTH}\s+{_DAYS}(?:{_AND}{_MONTH}\s+{_DAYS})*,?\s+{_YEAR}",                   # December 14, 2026
    rf"{_MONTH}(?:{_AND}{_MONTH})*\s+{_YEAR}")]                                         # November 2026
KOREAN_DATES = re.compile(
    rf"(?<!\d){_YEAR}년\s*\d{{1,2}}월(?:{_KO_AND}\d{{1,2}}월)*"
    rf"(?:\s*\d{{1,2}}(?:일)?(?:{_KO_AND}(?:\d{{1,2}}월\s*)?\d{{1,2}}(?:일)?)*(?<=일))?")
NUMERIC_DATES = (re.compile(rf"(?<![\d.,$€£¥₩-])(?P<y>{_YEAR})(?P<s>[-/.])\s?(?P<a>\d{{1,2}})(?P=s)\s?(?P<b>\d{{1,2}})(?![\d%]|[.,]\d)"),
                 re.compile(rf"(?<![\d.,/$€£¥₩-])(?P<a>\d{{1,2}})(?P<s>[-/.])(?P<b>\d{{1,2}})(?P=s)(?P<y>{_YEAR})(?![\d%]|[.,]\d)"))
# A year that its own word marks as one. Its key ("2026y") never lets a bare 2026 pass, which can be an amount.
MARKED_YEARS = re.compile(rf"(?<!\d)({_YEAR})년(?!\s*(?:간|동안))|(?<![A-Za-z0-9])(?:Q[1-4]|H[12]|FY)[\s-]?({_YEAR})(?![\d%]|[.,]\d)"
                          rf"|(?<![\d.,$€£¥₩-])({_YEAR})[\s-]?(?:Q[1-4]|H[12])(?![A-Za-z0-9])")
# A part and its whole: "317 of 540", "540건 중 317건".
_WHOLE = r"\d{1,3}(?:,\d{3})+|\d+"
PART_OF = re.compile(rf"(?<![\w$€£¥₩+−-])(?<!\d[.,])(?P<part>{_WHOLE})\s*(?:/|\b(?:out\s+)?of\b)\s*(?:(?:the|all)\s+)*(?P<whole>{_WHOLE}){_AFTER_DATE}"
                     .replace(r"(?![\w%]", r"(?![A-Za-z0-9%]"))
PART_OF_KO = re.compile(rf"(?<![\d.,])(?P<whole>{_WHOLE})\s?(?:[가-힣]+\s){{0,3}}[가-힣]*중(?:에서?)?\s?(?P<part>{_WHOLE})(?![\d%]|[.,]\d|\s?%)")
# When a thing to do is due or how long it runs ("the 6-month cohort", "within 30 days", "3개월 이내"). Only for actions:
# in a claim the same words can state a result.
SCHEDULE = re.compile(
    r"(?<![\d.,])\d{1,3}-(?:day|week|month|quarter|year)s?(?![a-z])"
    r"|(?:(?<=\bwithin\s)|(?<=\bafter\s))\d{1,3}\s(?:days?|weeks?|months?|quarters?|years?)(?![a-z])"
    r"|(?<![\d.,])\d{1,3}\s?(?:일|주|개월|분기|년)\s?(?:이내|안에|내에|뒤|후)", re.I)

# What the text around a number says it is: money, a percentage or percentage points. Without any sign it is plain.
CURRENCY_SIGNS = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₩": "KRW"}
CURRENCY_WORD = r"(USD|EUR|GBP|JPY|KRW)"
GAP = r"[^\S\n]*"       # the unit stands on the same line as its number ("CP 1.69" above "PP 1.26" is no unit)
CURRENCY_AFTER = re.compile(rf"{GAP}(?:{CURRENCY_WORD}(?![A-Za-z])|원(?![인칙본료소래천점]))")
CURRENCY_BEFORE = re.compile(rf"(?<![A-Za-z]){CURRENCY_WORD}{GAP}$")
POINTS_AFTER = re.compile(rf"{GAP}(?:pp(?![A-Za-z])|p\.p\.|percentage[ -]points?(?![a-z])|%p(?![A-Za-z])|퍼센트\s?포인트)")
PERCENT_AFTER = re.compile(rf"{GAP}(?:percent(?![a-z])|퍼센트)")
# A sample size is a statement about how many were counted, so words next to the number must say so.
SAMPLE_BEFORE = re.compile(r"(?:(?<![A-Za-z])n\s*[=:]|표본(?:\s?(?:크기|수))?(?:[은는이가])?|sample(?: size)?(?: of| is|:)?|(?<![A-Za-z])of)\s*$", re.I)
SAMPLE_AFTER = re.compile(r"\s*(?:개\s*)?(?:(?:[A-Za-z-]+\s+){0,2}(?:rows?|cases?|units?|observations?|patients?|pairs?)(?![A-Za-z])|(?:개의?\s*)?표본|행|건|명|쌍)", re.I)
SAMPLE = "sample"       # the unit of a fact's n in `_values`: only a number with such a word next to it can state it

# A trend, or a step away from one, whose interval includes no change (story/wording.py names these kinds), and the words
# that tell a reader so. Another wording is not wrong, it only gives way to the engine's own sentence.
UNCLEAR_TRENDS = ("stretch_trend_uncertain", "stretch_jump_uncertain", "F08_uncertain")
SAYS_UNCLEAR = {"en": re.compile(r"\b(?:unclear|uncertain|inconclusive)\b|\bno clear\b|\bnot clear(?:ly)?\b|\bcould (?:still )?be (?:zero|no change)\b", re.I),
                "ko": re.compile(r"뚜렷(?:하지|이 다르지) 않|불확실|불분명|0일 수(?:도)? 있")}

# Text that only the engine itself writes: internal phrases, and column names of its tables. A reader must never see it.
ENGINE_PHRASES = ("Range between supplied bounds",)
ENGINE_NAMES = {"upper", "lower", "upper2", "lower2", "ci low", "ci high", "difference pp", "null value"}
SNAKE_CASE = re.compile(r"(?<![\w.])[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+(?![\w.])")


class _AnyDate:
    """The dates of data without a profile: nothing tells which are right, so none is judged."""

    def __contains__(self, text):
        return text[:2] in ("19", "20")


def _written_dates(text):
    """[(start, end, dates)] of every date written out in a text. Each date is the set of its possible readings as ISO
    text, because 03/11/2026 can be two days. A day that does not exist (45 November) is no date."""
    found, taken = [], []

    def add(match, dates):
        if dates and all(dates) and not any(a < match.end() and match.start() < b for a, b in taken):
            found.append((match.start(), match.end(), dates))

    def day(year, month, number):
        try:
            return date(int(year), int(month), int(number)).isoformat()
        except ValueError:
            return None

    for pattern in ENGLISH_DATES:
        for match in pattern.finditer(text):
            *parts, year = re.findall(r"[A-Z][A-Za-z]{2,}|\d+", match[0])
            months = {m[:3].upper(): i for i, m in enumerate(MONTH_NAMES, 1)}
            read, waiting, month = [], [], None
            day_first = parts[0].isdigit()
            for i, part in enumerate(parts):
                if not part.isdigit():
                    month = months[part[:3].upper()]
                    read += [day(year, month, d) for d in waiting]
                    waiting = []
                    if not day_first and not any(p.isdigit() for p in parts[i + 1:i + 2]):
                        read.append(f"{year}-{month:02d}")
                elif day_first:
                    waiting.append(part)
                else:
                    read.append(day(year, month, part))
            add(match, [{d} if d else set() for d in read])
    for match in KOREAN_DATES.finditer(text):
        year, read, month = match[0][:4], [], None
        parts = re.findall(r"(\d+)(월)?", match[0][5:])
        for i, (number, sign) in enumerate(parts):
            if sign:
                month = int(number)
                if not parts[i + 1:] or parts[i + 1][1]:
                    read.append(f"{year}-{month:02d}" if 1 <= month <= 12 else None)
            else:
                read.append(day(year, month, number))
        add(match, [{d} if d else set() for d in read])
    for pattern in NUMERIC_DATES:
        for match in pattern.finditer(text):
            year, a, b = match["y"], match["a"], match["b"]
            orders = [(a, b)] if match.start("y") < match.start("a") else [(a, b), (b, a)]
            add(match, [{d for x, y in orders if (d := day(year, x, y))}])
    # A list with a day nobody knows can still end in a known one, so overlapping readings stay. Whole years come last.
    taken = [(start, end) for start, end, _ in found]
    for match in MARKED_YEARS.finditer(text):
        add(match, [{next(filter(None, match.groups())) + "y"}])
    return found


def cover_dates(*texts):
    """The dates written out in the title and subtitle of a report. They say when the report or its data was made, so the
    report may repeat them. A bare year is left out: "2026" alone can be an amount."""
    return {day for text in texts if text for _, _, dates in _written_dates(text) for day in set().union(*dates)}


def _known_date(day, dates):
    return day in dates or (day.endswith("y") and day[:-1] in dates)


def _without_dates(text, dates):
    """The text with every written-out date blanked that is one of `dates`. Every other position stays the same."""
    return _blank(text, [(start, end) for start, end, found in _written_dates(text)
                         if all(any(_known_date(day, dates) for day in options) for options in found)])


def _fact_dates(fact, language):
    """The dates a fact is about ("2025-07"), which a sentence may write out as "July 2025"."""
    dates = {label for label in context_labels(fact, language) if DATE.fullmatch(label)} if fact else set()
    return dates | {day[:7] for day in dates if len(day) >= 10}


class _Dates:
    """Several collections of dates read as one."""

    def __init__(self, *parts):
        self.parts = parts

    def __contains__(self, text):
        return any(text in part for part in self.parts)


# What makes "Only 3" a quantity and no name: more digits, a unit, a counted thing or a whole behind it.
COUNTED_AFTER = re.compile(r"\s*(?:%|(?:out\s+)?of\s+(?:the\s+|all\s+)*\d|/\s*\d|(?:rows?|cases?|units?|observations?|patients?|pairs?)(?![A-Za-z])"
                           r"|[개건명행쌍](?![가-힣])|만(?!큼)|억)|[KMB](?![A-Za-z0-9])|[.,]\d")


def is_quantity(name):
    """Is this declared name nothing but a number with its unit ("40%", "5 pp", "12 kPa")? Then it is no name."""
    rest = NUMBER.sub(" ", name)
    words = re.findall(r"[^\W\d_]+(?:/[^\W\d_]+)?", rest)
    match = NUMBER.search(name)
    return bool(match) and (not words or len(words) == 1 and words[0].split("/")[0] in _measured_units() | {"percent", "퍼센트", "원"}
                            or bool(POINTS_AFTER.fullmatch(name[match.end():])))


def _without_names(text, names, labels=()):
    """The text with the names blanked that the author declared ("Only 2", "2-counter"), as whole words in the same letter
    case, also where a picture breaks the line inside one. The digits of a name stand for nothing else, so "only 2 cases",
    "Only 2.5" and "Only 2%" stay numbers. In small letters a name with a time window reads as part of the sentence ("were
    finished within 24 hours"), so windows.py judges it, unless the person wrote it so (`labels`)."""
    names = {n for n in names if not (n[:1].islower() and " " in n and declared_windows((n,)))} | set(labels)
    for name in sorted((n for n in names if not is_quantity(n)), key=lambda n: (-len(n), n)):
        spans = []
        words = r"\s+".join(map(re.escape, name.split()))
        for match in re.finditer(r"(?<![\w$€£¥₩+−-])(?<!\d[.,])" + words + r"(?![A-Za-z0-9_])", text):
            after = text[match.end():]
            unit = re.match(r"\s*([^\s.,;:)]+)", after)
            if name[-1].isdigit() and (COUNTED_AFTER.match(after) or POINTS_AFTER.match(after) or PERCENT_AFTER.match(after)
                                       or CURRENCY_AFTER.match(after) or unit and unit[1].split("/")[0] in _measured_units()):
                continue
            spans.append(match.span())
        text = _blank(text, spans)
    return text


def _labels(facts):
    """The names that these facts keep of their own measures, as the person wrote them."""
    return list(dict.fromkeys(fact.params["declared_name"] for fact in facts if fact.params.get("declared_name")))


def _without_windows(text, names, facts=(), kept=()):
    """The text with every time window blanked that repeats one of a declared name ("repairs finished within 24 hours" for
    the column "Finished within 24 hours, station dispatch (%)"). A number of `kept` inside one has a fact of its own."""
    return _blank(text, [(a, b) for a, b in repeated_windows(text, [*names, *_labels(facts)])
                         if not any(a <= start and end <= b for start, end in kept)])


def question_names(question, language="en"):
    """What the numbers of a question name instead of asking for: its time windows ("repairs finished within 24 hours") and
    its written-out dates ("1 July 2025"). A deck that lists them in `names` may repeat them. Every other number of the
    question, such as a goal, still needs a fact."""
    dates = [question[start:end] for start, end, _ in _written_dates(question)]
    return list(dict.fromkeys([*question_windows(question, tuple(pack(language)["direction"].values())), *dates]))


def _part_and_whole(fact):
    """(cases counted, cases in all) behind a share, or None. Both come from the share itself, so 58.7% of 540 allows
    "317 of 540" and nothing else. A change in percent and a weighted share count no cases."""
    value, params = fact.value, fact.params
    share = fact.type in ("F04", "F05", "F06") or (fact.type == "F01" and fact.aggregation == "rate")
    if not share or value.unit != "%" or params.get("weighted"):
        return None
    counted = next((params[k] for k in ("events", "cases", "count") if params.get(k) is not None), None)
    for whole in (value.n, params.get("n_total"), params.get("whole")):
        if not whole or whole != int(whole):
            continue
        part = value.number * whole / 100
        if 0 <= part <= whole and abs(part - round(part)) <= 1e-9 * whole and counted in (None, round(part)):
            return round(part), int(whole)
    return None


def _without_parts(text, facts, kept=()):
    """The text with every "317 of 540" blanked whose two numbers are the cases behind one share of `facts`. A number
    inside one of the `kept` stretches has a fact of its own and stays."""
    found = [m for pattern in (PART_OF, PART_OF_KO) for m in pattern.finditer(text)]
    known = {_part_and_whole(fact) for fact in facts} if found else ()
    spans = [m.span(name) for m in found if tuple(int(m[k].replace(",", "")) for k in ("part", "whole")) in known
             for name in ("part", "whole")]
    return _blank(text, [(a, b) for a, b in spans if not any(a < end and start < b for start, end in kept)])


@dataclass
class Audit:
    replacements: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    figures: dict[str, list[str]] = field(default_factory=dict)


def _dates(profile, table=None, sources=()):
    dates = set()
    for c in profile.columns if profile else []:
        for date in (c.time_start, c.time_end):
            if date:
                dates.update((date, date[:10], date[:7], date[:4]))
    for date in (profile.dates_analysed or ()) if profile else ():
        dates.update((date, date[:7], date[:4]))
    for source in sources:
        for col in source.select_dtypes(include=["datetime", "datetimetz"]).columns.intersection(table.columns):
            # A series label can show just the date of an audited quote timestamp.
            for value in pd.Index(table[col].dropna()).intersection(source[col].dropna()):
                dates.update((str(value), value.date().isoformat()))
    return dates


def _count_columns(facts, table):
    """The columns of a chart's table that hold counts: the analysis counted every value of them and found none of them
    as a percentage. The chart's own cells (FIG.) are no evidence, because they are what is checked."""
    found = [f for f in facts if "FIG." not in f.id]
    counts = {float(f.value.number) for f in found if f.aggregation in ("count", "count_distinct") and f.value.unit in ("", "count")}
    percents = {float(f.value.number) for f in found if f.value.unit == "%"}
    columns = {}
    for col in table.select_dtypes(include="number").columns if table is not None else ():
        columns[col] = {float(x) for x in table[col].dropna()}
    return {col for col, cells in columns.items() if cells and cells <= counts and not cells <= percents}


def _values(facts, table, sources=()):
    """Match raw sheet cells to the same column of the exhibit's source tables."""
    for fact in facts:
        v = fact.value
        for x in (v.number, v.ci_low, v.ci_high):
            if x is not None:
                yield x, v.unit
        if v.n is not None:
            counts = fact.type == "F01" and (v.number == v.n or fact.aggregation in ("count", "count_distinct"))
            yield v.n, "count" if counts else SAMPLE
        elif fact.aggregation in ("count", "count_distinct") and _part_and_whole(fact):
            yield _part_and_whole(fact)[1], SAMPLE  # a share of counted cases: its whole is the sample
        if v.ci_level is not None:
            yield v.ci_level, "fraction"
        if isinstance(fact.params.get("interval_level"), (int, float)):
            yield fact.params["interval_level"], "fraction"
    if table is None:
        return
    counted = _count_columns(facts, table)
    for source in sources:
        for col in source.select_dtypes(include="number").columns.intersection(table.columns):
            cells = table[col].dropna().unique()
            unit = source.attrs.get("units", {}).get(col)
            if unit is None and col in counted:
                unit = "count"
            for value in pd.Index(cells).intersection(source[col].dropna()):
                yield float(value), unit


def read_number(token):
    """(printed number, decimal places, scale divisor or None) of one NUMBER match."""
    scale = SCALES.get(token[-1])
    raw = re.sub(r"[%,$€£¥₩\s]", "", token[:-1] if scale else token).replace("−", "-")
    return float(raw), len(raw.partition(".")[2]), scale


def unit_kind(match):
    """What one NUMBER match of a text says it is: ("currency", code), ("pp", ""), ("percent", ""), ("percent_word", "")
    or ("plain", ""). A bare number of a range ("1.3 to 2.5 pp") stays plain: it makes no claim about its unit."""
    token, before, after = match.group(), match.string[:match.start()], match.string[match.end():]
    if token.endswith("%"):
        return ("pp", "") if re.match(r"p(?![a-z])", after, re.I) else ("percent", "")
    if sign := next((c for c in token if c in CURRENCY_SIGNS), None):
        return "currency", CURRENCY_SIGNS[sign]
    if POINTS_AFTER.match(after):
        return "pp", ""
    if PERCENT_AFTER.match(after):
        return "percent_word", ""
    if word := CURRENCY_AFTER.match(after) or CURRENCY_BEFORE.search(before):
        return "currency", word.group(1) or "KRW"
    return "plain", ""


@lru_cache(maxsize=1)
def _other_units():
    """The units a column name can carry that are not money."""
    from ..analysis import load_method_registry
    units = set(load_method_registry().limits.get("display.unit_suffixes").values())
    return units - set(CURRENCY_SIGNS.values()) | {"%", "pp", "count", "fraction", "ratio", SAMPLE}


@lru_cache(maxsize=1)
def _measured_units():
    """The units that can stand behind a measured number ("days", "kPa")."""
    return _other_units() - {"%", "count", "fraction", "ratio", SAMPLE}


def _unit_allows(kind, code, unit, match):
    """May a number printed as this kind state a value of this unit? An unknown unit (None or "") contradicts no money."""
    if unit == SAMPLE:
        text = match.string
        return kind == "plain" and bool(SAMPLE_BEFORE.search(text[:match.start()]) or SAMPLE_AFTER.match(text[match.end():]))
    if kind == "currency":
        return unit not in _other_units() and (unit not in CURRENCY_SIGNS.values() or unit == code)
    if kind == "pp":
        return unit in (None, "pp")
    if kind == "percent_word":
        return unit != "pp" and unit not in CURRENCY_SIGNS.values()
    if kind == "plain" and (measured := time_unit(unit)):       # 5.3 hours are not "5.3 days"
        return printed_time_unit(match.string[match.end():]) in (None, measured)
    return True         # "percent" is judged with its value in `_matches`; a plain number names no unit to contradict


def rounds_to(value, printed, places):
    """Is `printed` this value at that many decimals? A value exactly between two (21.25) may be printed as either:
    which one a program picks hangs on the last bit of a sum."""
    value = float(value)
    gap, half = abs(value - printed), 0.5 * 10.0 ** -places
    return round(value, places) == printed or abs(gap - half) <= 4 * math.ulp(max(abs(value), abs(printed), half))


def _matches(match, values):
    """Does this NUMBER match of a text state one of the (value, unit) pairs, at the precision and in the unit it prints?"""
    token = match.group()
    target, places, scale = read_number(token)
    kind, code = unit_kind(match)
    values = [(x, unit) for x, unit in values if _unit_allows(kind, code, unit, match)]
    if scale:       # strictly the value in units of the scale: $5M is five million, never a sample size of 5
        return any(unit not in ("%", "pp") and rounds_to(float(x) / scale, target, places) for x, unit in values)
    for x, unit in values:
        candidates = [x]
        if kind == "percent":
            if unit in (None, "", "fraction", "ratio") and abs(x) <= 1:
                candidates = [x * 100] if unit is not None else [x, x * 100]
            elif unit not in (None, "%"):
                continue
        elif unit == "%" and abs(target) <= 1:
            candidates.append(x / 100)
        if any(rounds_to(v, target, places) for v in candidates):
            return True
    return False


def crosses(token, values, null):
    """Does this printed number hide on which side of the no-effect value its estimate or bound lies (1.043 as 1.0)?"""
    if null is None:
        return False
    target, places, scale = read_number(token)
    if scale or token.endswith("%") or target != null:
        return False
    hidden = [x for x in values if x is not None and rounds_to(x, target, places)]
    return bool(hidden) and not any(draw.same_level(x, null) for x in hidden)


def interval_values(spec, table):
    """Every estimate and bound a chart draws."""
    columns = [c for role, c in spec.fields.items() if role.rstrip("0123456789") in ("estimate", "lower", "upper")]
    return [float(x) for c in columns if c in table and pd.api.types.is_numeric_dtype(table[c]) for x in table[c].dropna()]


def null_level(spec, table):
    """The no-effect value a chart compares its intervals with: a declared column, or a reference line at 1 on a ratio axis."""
    if "null_value" in table and table["null_value"].nunique() == 1:
        return float(table["null_value"].dropna().iloc[0])
    levels = [r.get("value") if isinstance(r, dict) else r for r in spec.options.get("reference_lines") or []]
    return next((float(x) for x in levels if isinstance(x, (int, float)) and x in (0, 1)), None)


def hidden_crossings(spec, table, texts):
    """Printed estimates and bounds that round onto the no-effect value although they differ from it."""
    values, null = interval_values(spec, table), null_level(spec, table)
    found = []
    for text in texts if values and null is not None else ():
        tokens = [m.group() for m in NUMBER.finditer(text)]
        # A lone number equal to the null can be the label of the null line itself, so only stated intervals are read.
        if len(tokens) > 1 and any(crosses(token, values, null) for token in tokens):
            found.append(f"{spec.id}: {text!r} (a value that differs from {null:g} is printed as {null:g})")
    return found


def raw_names(texts, columns=()):
    """Texts that show an internal phrase or a table's column name instead of a name for the reader."""
    snake = {str(c) for c in columns if "_" in str(c)}
    found = []
    for text in texts:
        plain = " ".join(text.split())
        # A line label adds its level: "null value 1". A one-word name with a number ("upper 4.2") can be a reader's word.
        before_number = NUMBER.sub("", plain).strip().casefold().replace("_", " ")
        if (any(phrase in plain for phrase in ENGINE_PHRASES) or plain.casefold().replace("_", " ") in ENGINE_NAMES
                or (" " in before_number and before_number in ENGINE_NAMES)
                or any(name in snake or name.casefold().replace("_", " ") in ENGINE_NAMES for name in SNAKE_CASE.findall(plain))):
            found.append(text)
    return list(dict.fromkeys(found))


def problems(text, ledger, profile=None, fact=None, language="en", table=None, *, dates=None, values=None, names=()):
    """What is wrong with the numbers of a text. `names`: names with digits that the author declared; they state no value."""
    if dates is None:
        dates = _dates(profile, table)
    own = [fact] if fact else []
    text = _without_names(text, names, _labels(own or ledger.facts))
    misread = window_errors(text, [*names, *_labels(own)], bound=bool(own))
    text = _without_windows(text, names, own)
    text = _without_dates(text, _Dates(dates, _fact_dates(fact, language)))
    text = _without_parts(text, [fact] if fact else ledger.facts)
    if fact:
        text = without_context(text, fact, language)
    cleaned = PERIOD_LABEL.sub(" ", DATE.sub(lambda m: " " if m.group() in dates else m.group(), text))
    errors = misread + (direction_errors(text, fact, language) if fact else [])
    for match in NUMBER.finditer(cleaned):
        token = match.group()
        if values is None:
            values = list(_values([fact] if fact else ledger.facts, table))
        if not _matches(match, values):
            errors.append(f"unsupported number {token}")
        elif fact and crosses(token, (fact.value.number, fact.value.ci_low, fact.value.ci_high), null_value(fact)):
            errors.append(f"{token} hides a value that differs from the no-effect value {null_value(fact):g}")
    return errors


def _hidden_doubt(text, fact, language, dates, names=(), statement=None):
    """[error] when a text prints the estimate of a trend that the data cannot tell from no change and does not say so.
    The interval says it too. `statement`: the part of the text that speaks of this fact, by default all of it."""
    if wording_kind(fact) not in UNCLEAR_TRENDS or SAYS_UNCLEAR.get(language, SAYS_UNCLEAR["en"]).search(statement or text):
        return []
    v, tokens = fact.value, _number_tokens(text, [fact], dates, language, names=names)

    def printed(*numbers):
        return any(_matches(token, [(x, v.unit) for x in numbers]) for token in tokens)

    if not printed(v.number, abs(v.number)) or printed(v.ci_low) and printed(v.ci_high):
        return []
    return [f"the interval of {fact.id} includes no change, and the sentence does not say so"]


def _unclear_sentence(fact, language):
    """The engine's own sentence for an unclear trend, with the name the person gave the measure instead of its column's."""
    return template(fact.model_copy(update={"measure": fact.params.get("declared_name") or fact.measure}), language)


def repair(text, fact, ledger, profile, language, where, audit, table=None, *, dates=None, names=(), claims=False):
    """The text, or the engine's own sentence for its fact when something is wrong. `claims`: it is a sentence of a slide,
    so it also has to say when its trend is unclear. A label in a picture has no room for that."""
    errors = problems(text, ledger, profile, fact, language, table, dates=dates, names=names)
    doubt = _hidden_doubt(text, fact, language, dates, names) if claims and fact else []
    errors += doubt
    if not errors:
        return text
    reason = f"{where}: {text!r} ({', '.join(errors)})"
    if fact:
        replacement = _unclear_sentence(fact, language) if doubt else template(fact, language)
        if not problems(replacement, ledger, profile, fact, language, dates=dates, names=names):
            audit.replacements.append(f"{reason} → {replacement!r}")
            return replacement
    audit.failures.append(reason)
    return text


def _without_fact_names(text, facts, names=()):
    """The text with the names of the data these facts are about blanked, and the names the author declared. Every other
    position stays the same. A group called "Grew and shrank" is one name: it holds no verb and does not end a statement.
    What counts as a name is what story/wording.py leaves out of its direction check: a single word only with a capital."""
    found = {name for fact in facts for name in _names(fact)} | set(names)
    for name in sorted(found, key=lambda name: (-len(name), name)):
        words = name.split()
        if not words or len(words) == 1 and name == name.lower() and name.isascii():
            continue
        pattern = r"(?<![A-Za-z0-9])" + r"[\s-]+".join(map(re.escape, words)) + r"(?![A-Za-z0-9])"
        text = _blank(text, [m.span() for m in re.finditer(pattern, text, re.I if len(words) > 1 else 0)])
    return text


def _clauses(text):
    """(start, end) of each statement of a text."""
    edges = [0, *(edge for m in CLAUSE.finditer(text) for edge in m.span()), len(text)]
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if text[a:b].strip()]


def _clause_errors(text, stated, language, names=()):
    """Direction words against the facts of their own clause. `stated` holds (position, fact) of every bound number.

    In "cost rose 12.4%, wait fell 3.1 days" each verb is read with its own number. A clause without a number can
    speak of any fact of the sentence, so it is wrong only when it contradicts all of them.
    """
    text = _without_fact_names(text, [fact for _, fact in stated], names)
    everything = [fact for _, fact in stated if fact.direction]
    errors = []
    for start, end in _clauses(text):
        inside = [fact for position, fact in stated if start <= position < end]
        if any("of_units" in fact.params for fact in inside):
            continue                        # "6 of 8 teams fell and D rose by 2": the verb of a count has no direction to be held against
        own = [fact for fact in inside if fact.direction] or everything
        wrong = [direction_errors(text[start:end], fact, language) for fact in own]
        if wrong and all(wrong):
            errors.extend(wrong[0])
    return list(dict.fromkeys(errors))


def _blank(text, matches):
    """The text with these stretches replaced by spaces of the same length, so that positions stay valid."""
    for start, end in matches:
        text = text[:start] + " " * (end - start) + text[end:]
    return text


def without_schedule(text):
    """The text of an action with its due dates and time spans blanked. Every other position stays the same."""
    text = _without_dates(text, _AnyDate())
    text = _blank(text, [m.span() for m in SCHEDULE.finditer(text)])
    return _blank(text, [m.span() for pattern in (KOREAN_DATE, CALENDAR) for m in pattern.finditer(text)])


def _number_tokens(text, facts, dates, language, *, names=(), kept=()):
    """The numbers of a text that state a value: no date of the data, no period label such as Q2, no digit of a declared
    name or of a bound fact's own label, and not the cases behind a bound share ("58.7%, 317 of 540")."""
    text = _without_windows(_without_names(text, names, _labels(facts)), names, facts, kept)
    text = _without_dates(text, _Dates(dates, *(_fact_dates(fact, language) for fact in facts)))
    text = _without_parts(text, facts, kept)
    text = _blank(text, [m.span() for m in DATE.finditer(text) if m.group() in dates])
    text = _blank(text, [m.span() for m in PERIOD_LABEL.finditer(text)])
    for fact in facts:
        for label in context_labels(fact, language):
            text = _blank(text, [m.span() for m in re.finditer(r"(?<![\d.])" + re.escape(label) + r"(?![\d.])", text, re.I)])
    return list(NUMBER.finditer(text))


def _field_value(fact, name):
    """(value, unit) of one field of a fact, as `_matches` reads them."""
    value = getattr(fact.value, name)
    return value, {"n": "count", "ci_level": "fraction"}.get(name, fact.value.unit)


def _states_fall(token, text, value, unit, fact, language, names=()):
    """Is this the size of a fall ("wait fell 3.1 days" for a change of -3.1)? The falling verb must be in its clause, and
    a group called "Only shrank" is no verb."""
    if value >= 0 or fact.direction not in ("decrease", "lower") or not _matches(token, [(abs(value), unit)]):
        return False
    text = _without_fact_names(text, [fact], names)
    clause = next(text[a:b] for a, b in _clauses(text) if a <= token.start() < b)
    return bool(re.search(pack(language)["direction"]["decrease"], clause, re.I))


def bind_numbers(text, bindings, language="en", *, names=()):
    """Spans for a text whose numbers state these (fact, field) pairs in this order. A year or a date ("in 2025, costs
    rose 4.0%") is no such number, unless the pairs only add up when it is counted ("sales reached 2000")."""
    facts = [fact for fact, _ in bindings]
    undated = _blank(text, [m.span() for m in KOREAN_DATE.finditer(text)])
    whole = [(0, len(text))]                # nothing blanked: the pairs name the count and the sample themselves
    tokens = _number_tokens(undated, facts, _AnyDate(), language, names=names)
    if len(tokens) != len(bindings):
        tokens = _number_tokens(undated, facts, _AnyDate(), language, names=names, kept=whole)
    if len(tokens) != len(bindings):
        tokens = _number_tokens(text, facts, (), language, names=names, kept=whole)
    if len(tokens) != len(bindings):
        raise ValueError(f"{text!r} holds {len(tokens)} numbers for {len(bindings)} facts")
    return [NumberSpan(start=token.start(), end=token.end(), fact_id=fact.id, field=name)
            for token, (fact, name) in zip(tokens, bindings)]


def span_problems(element, ledger, profile=None, language="en", *, dates=None, claims=True, names=()):
    """Every number must state the value of its own span, and nothing else in the ledger can stand in for it.
    `claims=False`: the text is a thing to do, so its verbs say nothing about a fact ("Reduce the 4.0% overrun")."""
    text, errors, known = element.text, [], {fact.id: fact for fact in ledger.facts}
    for span in element.spans:
        if span.fact_id not in known:
            errors.append(f"no fact {span.fact_id!r} in the ledger")
        elif span.end > len(text):
            errors.append(f"the span of {span.fact_id} ends outside the text")
    if errors:
        return errors
    labels = _labels(known[s.fact_id] for s in element.spans)
    errors = window_errors(_without_names(text, names, labels), [*names, *labels], bound=True)
    tokens = _number_tokens(text, [known[s.fact_id] for s in element.spans], _dates(profile) if dates is None else dates, language,
                            names=names, kept=[(s.start, s.end) for s in element.spans])
    stated, used = [], set()
    for token in tokens:
        found = [i for i, s in enumerate(element.spans) if s.start < token.end() and token.start() < s.end]
        if len(found) != 1 or found[0] in used:
            errors.append(f"number {token.group()} needs one span of its own")
            continue
        used.add(found[0])
        span = element.spans[found[0]]
        fact = known[span.fact_id]
        value, unit = _field_value(fact, span.field)
        stated.append((token.start(), fact))
        if value is None or not (_matches(token, [(value, unit)])
                                 or span.field == "number" and _states_fall(token, text, value, unit, fact, language, names)):
            errors.append(f"{token.group()} is not the {span.field} of {fact.id}")
        elif span.field in ("number", "ci_low", "ci_high") and crosses(token.group(), (value,), null_value(fact)):
            errors.append(f"{token.group()} hides a value that differs from the no-effect value {null_value(fact):g}")
    errors.extend(f"the span of {s.fact_id} holds no number" for i, s in enumerate(element.spans) if i not in used)
    return errors + (_clause_errors(text, stated, language, names) if claims else [])


def _span_lines(element):
    """One element per line of the text, each with the spans that lie in it. Lines of a list state separate things,
    and only some of them may have spans. A span over a line break stays with the whole text, where it is reported."""
    lines, start = [], 0
    for text in element.text.split("\n"):
        end = start + len(text)
        spans = [s.model_copy(update={"start": s.start - start, "end": s.end - start})
                 for s in element.spans if start <= s.start and s.end <= end]
        lines.append(element.model_copy(update={"text": text, "spans": spans}))
        start = end + 1
    return lines if sum(len(line.spans) for line in lines) == len(element.spans) else [element]


def _unclear_span(element, ledger, language, dates, names):
    """(fact, error) of the first span that states an unclear trend as a change, or None. Its own clause must say it."""
    clauses = _clauses(_without_fact_names(element.text, [ledger.get(span.fact_id) for span in element.spans], names))
    for span in element.spans:
        fact = ledger.get(span.fact_id)
        own = next((element.text[a:b] for a, b in clauses if a <= span.start < b), element.text)
        if span.field == "number" and (errors := _hidden_doubt(element.text, fact, language, dates, names, own)):
            return fact, errors[0]
    return None


def _several_facts(text, facts, ledger, dates, language, names=()):
    """The errors of one sentence about several facts without spans. A number that fits exactly one of them is its."""
    stated, errors, values = [], window_errors(_without_names(text, names, _labels(facts)), [*names, *_labels(facts)], bound=True), list(_values(ledger.facts, None))
    for token in _number_tokens(text, facts, dates, language, names=names):
        fits = [fact for fact in facts if _matches(token, [(fact.value.number, fact.value.unit)])
                or _states_fall(token, text, fact.value.number, fact.value.unit, fact, language, names)]
        if len(fits) == 1:
            stated.append((token.start(), fits[0]))
        elif not fits and not _matches(token, values):
            errors.append(f"unsupported number {token.group()}")
    return errors + (_clause_errors(text, stated, language, names) if stated else [])


# Parts of a sentence, set apart by " · ": the sentence of a fact cannot stand in for them, so they are never repaired.
FRAGMENT_ROLES = ("subtitle", "source", "kpi_label", "kpi_value")


def rows_behind(fact, ledger):
    """The rows analysed where this fact was computed, when it only counts some of them ("540 visits ended on the
    second day"). Its own n is that count again, so the sample of its chart is all the rows."""
    if fact is None or fact.aggregation not in ("count", "count_distinct") or not (fact.focus or fact.subspace):
        return None
    if fact.params.get("n_total") is not None:
        return fact.params["n_total"]
    section, colon, _ = fact.id.partition(":")
    name = "@rows_analysed" + (f".{section}" if colon else "")
    return next((f.value.number for f in ledger.facts if f.id == name), None)


def _named_trends(text, facts, language):
    """The trends whose stretch ("2025-01 to 2025-06") this text names."""
    return [fact for fact in facts if (stretch := fact_context(fact, language).get("stretch")) and stretch in text]


def _judges(part, facts, language):
    """(the facts a part of a line about several facts can speak of, is it one of these for certain?). A part that names
    the stretch of a trend ("2025-01 to 2025-06 95% CI -1.3 to 1.8 pp") speaks of that trend and of no other."""
    named = _named_trends(part, facts, language)
    return named or facts, bool(named)


def _check_fragments(element, ledger, profile, language, where, audit, dates, is_instruction, names):
    """Each part against the element's fact, or against one of its facts. Reading instructions and the source's own name
    state no fact."""
    several = [ledger.get(fid) for fid in element.fact_ids] if len(element.fact_ids) > 1 else []
    fact = ledger.get(element.fact_ids[0]) if len(element.fact_ids) == 1 else None
    rows = rows_behind(fact, ledger)
    own = [*_values([fact], None), (rows, SAMPLE)] if rows is not None else None
    for i, part in enumerate(element.text.split(" · ")):
        unbound = is_instruction(part) or (element.role == "source" and i == 0)
        if several and not unbound:
            judges, certain = _judges(part, several, language)
            found = [problems(part, ledger, profile, judge, language, dates=dates, names=names) for judge in judges]
            if not all(found):
                continue
            if certain:
                audit.failures.append(f"{where}: {part!r} ({', '.join(found[0])})")
                continue
        errors = problems(part, ledger, profile, None if unbound else fact, language, dates=dates,
                          values=None if unbound else own, names=names)
        if errors:
            audit.failures.append(f"{where}: {part!r} ({', '.join(errors)})")


def _lists_actions(slide, element):
    """Does this text say what to do, not what was found?"""
    return (element.role == "action" or element.id == "decision_body"
            or slide.layout == "next_steps" and element.id == "body")


def column_names(profile):
    """The titles of columns that hold a digit, as they are written and as they are said: "failed_again_14d", "column 2".

    "24h" is not one of them: it could be read as a value. The profile of a merged report writes the section in front
    ("again:failed_again_14d").
    """
    written = [name for column in profile.columns if (name := column.name.rpartition(":")[2]).isidentifier() and re.search(r"\d", name)]
    said = [text for name in written if not is_quantity(text := name.replace("_", " ").strip())]
    return list(dict.fromkeys([*written, *said, *(text[:1].upper() + text[1:] for text in said)]))


def check_numbers(deck, ledger, profile=None, audit=None, *, judge_dates=True):
    """Repair in place. For multi-line notes the parallel fact ids bind each line.

    judge_dates=False: there is no profile to hold dates and source lines against, so they are left unjudged.
    The dates printed on the cover are the report's own, and `deck.names` are names the author declared.
    """
    audit = audit or Audit()
    columns = column_names(profile) if profile else []
    cover = [e.text for s in deck.slides for e in s.elements
             if isinstance(e, TextElement) and e.role in ("cover_title", "cover_subtitle")]
    dates, names = _dates(profile) | cover_dates(*cover, *deck.names) if judge_dates else _AnyDate(), [*deck.names, *columns]
    audit.failures.extend(f"names: {name!r} is a number with its unit, not a name, so it is still checked" for name in deck.names
                          if is_quantity(name))
    reading_label = config.phrase(deck.language, "deck", "how_to_read", text="")
    guides = {*config.load_text(deck.language).get("chart_guides", {}).values(),
              *pack(deck.language).get("table_guides", {}).values()}
    for slide in deck.slides:
        for e in slide.elements:
            if (not isinstance(e, TextElement) or e.role in ("page_number", "kicker")
                    or (e.role == "source" and not judge_dates)):
                continue
            actions = _lists_actions(slide, e)
            if e.spans:
                # Several facts: no single fact's sentence can stand in for this one, so an error is reported, not repaired,
                # except a title that hides an unclear trend.
                for part in _span_lines(e):
                    seen = part.model_copy(update={"text": without_schedule(part.text)}) if actions else part
                    errors = (span_problems(seen, ledger, profile, deck.language, dates=dates, claims=not actions,
                                            names=names)
                              if part.spans else problems(seen.text, ledger, profile, language=deck.language, dates=dates,
                                                          names=names))
                    unclear = None if errors or actions else _unclear_span(part, ledger, deck.language, dates, names)
                    if unclear and e.role == "title":
                        # One of its facts is told wrongly, and the engine has a sentence for exactly that fact.
                        said, fact = e.text, unclear[0]
                        e.text, e.spans, e.fact_ids = _unclear_sentence(fact, deck.language), [], [fact.id]
                        e.lines, e.paragraph_starts = [], []
                        audit.replacements.append(f"{slide.id}/{e.id}: {said!r} ({unclear[1]}) → {e.text!r}")
                        break
                    if unclear:
                        errors = [unclear[1]]
                    if errors:
                        audit.failures.append(f"{slide.id}/{e.id}: {part.text!r} ({', '.join(errors)})")
                continue
            if e.role in FRAGMENT_ROLES:
                _check_fragments(e, ledger, profile, deck.language, f"{slide.id}/{e.id}", audit, dates,
                                 lambda text: text.startswith(reading_label) or text in guides, names)
                continue
            if e.role == "action":
                # A thing to do makes no claim about direction, so only its numbers are held against its own fact.
                stated = FactLedger(facts=[ledger.get(fid) for fid in e.fact_ids]) if e.fact_ids else ledger
                values = [(x, unit) for value, unit in _values(stated.facts, None) for x in (value, abs(value))]
                errors = problems(without_schedule(e.text), stated, profile, language=deck.language, dates=dates, values=values, names=names)
                if errors:
                    audit.failures.append(f"{slide.id}/{e.id}: {e.text!r} ({', '.join(errors)})")
                continue
            lines = e.text.split("\n")
            ids = e.fact_ids or (slide.fact_ids[:1] if e.role == "title" else [])
            for i, line in enumerate(lines):
                fid = ids[i] if len(ids) == len(lines) else ids[0] if len(ids) == 1 else None
                instruction = e.role == "annotation" and line.startswith(reading_label)
                fact = ledger.get(fid) if fid and not instruction else None
                if actions and not problems(without_schedule(line), ledger, profile, fact, deck.language, dates=dates,
                                            names=names):
                    continue
                if fact is None and len(lines) == 1 and len(ids) > 1:
                    errors = _several_facts(line, [ledger.get(x) for x in ids if x], ledger, dates, deck.language, names)
                    if errors:
                        audit.failures.append(f"{slide.id}/{e.id}: {line!r} ({', '.join(errors)})")
                    continue
                if fact is None and not instruction and problems(line, ledger, profile, None, deck.language, dates=dates, names=names):
                    # A limit is bound to no fact, but it can name the stretch of the trend it speaks of.
                    if any(not problems(line, ledger, profile, trend, deck.language, dates=dates, names=names)
                           and not _hidden_doubt(line, trend, deck.language, dates, names)
                           for trend in _named_trends(line, ledger.facts, deck.language)):
                        continue
                lines[i] = repair(line, fact, ledger, profile, deck.language, f"{slide.id}/{e.id}", audit,
                                  dates=dates, names=names, claims=not actions)
            if lines != e.text.split("\n"):
                e.text = "\n".join(lines)
                e.lines, e.paragraph_starts = [], []
    return audit


def figure_texts(spec, table, language, group_colors=None, *, with_ticks=None):
    """Use the same fields, options, workbook rows, dimensions and style as make_charts.

    Automatic tick labels are left out of the result. A list given as `with_ticks` receives every text, ticks included.
    """
    chart = isinstance(spec, ChartSpec)
    entry, = script.figure_entries([spec] if chart else [], [] if chart else [spec])
    if not chart:
        frames = xlsx._scene_frames(spec)
        table = frames[entry["sheet"]]
        for key, name in entry["extra_sheets"].items():
            entry["options"][key] = frames[name].to_dict("records")
    before = set(plt.get_fignums())
    try:
        fig = draw.draw(entry["draw_function"], table.copy(), entry["fields"], entry["options"],
                        make_style("default", language, *entry["size"], group_colors=group_colors))
        fig.canvas.draw()
        texts = draw.drawn_texts(fig, include_ticks=False)
        if with_ticks is not None:
            with_ticks.extend(draw.drawn_texts(fig, include_ticks=True))
        if chart and spec.draw_function == "control_chart":
            # These ticks are calculated results, not automatic scale marks.
            texts.extend(t.get_text() for ax in fig.axes for t in ax.get_yticklabels())
        return texts
    finally:
        for n in set(plt.get_fignums()) - before:
            plt.close(n)


def _direction_shares(spec, sources):
    """{legend word: share of all cases in percent} of a flow chart coloured by direction, added up from the source
    amounts. The legend is written inside the drawing function, so its numbers are held against this second sum."""
    if not isinstance(spec, ChartSpec) or spec.draw_function != "sankey" or "direction" not in spec.fields:
        return {}
    direction, amount = spec.fields["direction"], spec.fields["value"]
    source = next((s for s in sources if direction in s and amount in s), None)
    if source is None:
        return {}
    totals = source.groupby(direction, observed=True)[amount].sum()
    words = {"Up": "Up", "Stay": "Unchanged", "Down": "Down"}
    given = spec.options.get("words") or {}
    return {given.get(move.lower(), word): 100 * float(totals[move]) / float(totals.sum())
            for move, word in words.items() if move in totals}


def check_figure(spec, table, ledger, profile, language, audit, bindings=None, *, sources=(), group_colors=None, names=()):
    """Keep all failures. Only a drawing exception leaves no figure to show."""
    names = [*names, *column_names(profile)] if profile else names
    start = len(audit.failures)
    audit.figures.pop(spec.id, None)
    lead = None
    if isinstance(spec, ChartSpec):
        if spec.fact_ids:
            lead = ledger.get(spec.fact_ids[0])
        for annotation in spec.annotations:
            fact = ledger.get(annotation.fact_id) if annotation.fact_id else lead
            annotation.text = repair(annotation.text, fact, ledger, profile, language, spec.id, audit, table, names=names)
    else:
        for node in spec.nodes:
            fid = (bindings or {}).get(node.id)
            if fid:
                fact = ledger.get(fid)
                node.lines = [repair(line, fact, ledger, profile, language, spec.id, audit, names=names) for line in node.lines]
    everything = []
    try:
        texts = figure_texts(spec, table, language, group_colors, with_ticks=everything)
    except Exception as exc:  # A drawing plug-in may fail after creating a matplotlib figure.
        audit.failures.append(f"{spec.id}: {type(exc).__name__}: {exc}")
        return " / ".join(audit.failures[start:])
    audit.figures[spec.id] = texts
    if isinstance(spec, ChartSpec):
        audit.failures.extend(f"{spec.id}: {text!r} (internal name shown to the reader)"
                              for text in raw_names(everything, table.columns))
        audit.failures.extend(hidden_crossings(spec, table, texts))
    dates = _dates(profile, table, sources)
    ids = set(spec.fact_ids) if isinstance(spec, ChartSpec) else set()
    facts, counted = [], _count_columns(ledger.facts, table)
    for fact in ledger.facts:
        if fact.id.rpartition(":")[2].startswith("FIG."):
            if fact.id not in ids:
                continue
            params = fact.params
            row, col = params.get("row"), params.get("column")
            if (not params.get("formula") or params.get("source_fact") not in ids
                    or col not in table or row not in table.index or pd.isna(table.at[row, col])
                    or table.at[row, col] != fact.value.number):
                audit.failures.append(f"{spec.id}: {fact.id} has no matching formula and sheet cell")
                continue
            if fact.value.unit == "%" and col in counted:
                continue        # a count that the chart calls a percentage proves nothing: "225%" for 225 cases
        facts.append(fact)
        if fact.id in ids:      # "2025-07" on the line that marks the switch its own facts are about
            dates |= _fact_dates(fact, language)
    values = list(_values(facts, table, sources))
    # A name such as "Site 12" is evidence for that exact label only. Its
    # digits must never authorize an unrelated number elsewhere on the plot.
    labels = set()
    if isinstance(spec, ChartSpec):
        for role in ("label", "series", "group", "category"):
            column = spec.fields.get(role)
            if column in table and not pd.api.types.is_numeric_dtype(table[column]):
                for source in sources:
                    if column in source:
                        found = set(table[column].dropna()) & set(source[column].dropna())
                        # The drawing functions print "65_or_over" as "65 or over".
                        labels.update(found, (v.replace("_", " ") for v in found if isinstance(v, str)))
        # What a column is called for the reader ("Change at 12 weeks (kg)"), as an axis or legend title prints it.
        labels.update(str(v) for v in (spec.options.get("display_names") or {}).values() if not is_quantity(str(v)))
    legend = _direction_shares(spec, sources)
    axis_labels = ({spec.options.get("x_label"), spec.options.get("y_label")} - {None}
                   if isinstance(spec, ChartSpec) else set())
    param_labels = [v for v in (lead.params.values() if lead else ())
                    if isinstance(v, str) and any(c.isdigit() for c in v)]
    for text in texts:
        checked = "" if text in labels else text
        if checked and text in axis_labels and param_labels:
            for item in sorted(param_labels, key=len, reverse=True):
                checked = re.sub(r"(?<![\d.])" + re.escape(item) + r"(?![\d.])", " ", checked)
        # A legend entry "Down 23.8%" may state the share of its own direction only.
        share = next((legend[word] for word in legend if text.startswith(word + " ")), None)
        errors = problems(checked, ledger, profile, language=language, dates=dates,
                          values=values if share is None else [(share, "%")], names=names)
        if lead:
            errors.extend(direction_errors(text, lead, language))
        if errors:
            audit.failures.append(f"{spec.id}: {text!r} ({', '.join(errors)})")
    return " / ".join(audit.failures[start:]) or None
