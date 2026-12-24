"""The date at which a question divides the time axis: "was it already rising before July?".

Only the person's own words divide it. A date counts when it stands next to a word such as "before" or "since"; a range
("from March to September") does not. Without a written date, the question may name what changed on it: a column of the
data whose two values follow each other in time. Nothing is looked for in the values themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
_MONTH = "(?:" + "|".join(f"{name}|{name[:3]}\\.?" + ("|sept\\.?" if name == "september" else "") for name in _MONTHS) + ")"
_YEAR = r"(?:19|20)\d{2}"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_DATE = (rf"(?:{_YEAR}-\d{{2}}(?:-\d{{2}})?|{_DAY}\s+(?:of\s+)?{_MONTH}\b(?:,?\s+{_YEAR})?"
         rf"|{_MONTH}\s+{_DAY}\b(?:,?\s+{_YEAR})?|{_MONTH}(?:\s+{_YEAR}|\b)|Q[1-4](?:\s+{_YEAR})?|{_YEAR}\b)")
_DATE_KO = rf"(?:(?:{_YEAR}년\s*)?\d{{1,2}}월(?:\s*\d{{1,2}}일)?|{_YEAR}년)"
_RANGES = (rf"\b(?:from|between)\s+{_DATE}\s*(?:to|until|till|through|and|-|–)\s*{_DATE}", rf"{_DATE_KO}\s*(?:부터|에서|~|-)\s*{_DATE_KO}(?:\s*까지)?")
_CUE = re.compile(rf"\b(before|prior to|after|since|from|starting|as of)\s+(?:the\s+)?({_DATE})", re.IGNORECASE)
_CUE_KO = re.compile(rf"({_DATE_KO})\s*(전후|이전|전(?![체국부반])|이후|부터|이래|까지)")
_SIDES = {"before": "before", "prior to": "before", "이전": "before", "전": "before", "after": "after", "이후": "after"}
_PAST_THE_DATE = ("after", "까지")            # the stretch that follows starts where the named date ends
_DIVIDES = re.compile(r"\b(?:before|prior to|after|since)\b|이전|이후|전후", re.IGNORECASE)


@dataclass(frozen=True)
class PeriodSwitch:
    first_after: pd.Period               # first period of the stretch from the date on
    mixed: pd.Period | None              # the period the date falls inside: it belongs to neither stretch
    asked: str | None                    # "before" or "after" when the question asks about one stretch
    evidence: str                        # the words of the question, or the column value, that give the date

    def side(self, periods: pd.PeriodIndex) -> list[str | None]:
        return [None if p == self.mixed else "after" if p >= self.first_after else "before" for p in periods]


def _span(text: str, periods: pd.PeriodIndex) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """(first day, day after the last) of a written date. A missing year is taken from the data when only one fits."""
    low = text.casefold()
    year = re.search(_YEAR, low)
    rest = low.replace(year.group(), " ", 1) if year else low
    month = quarter = day = None
    if iso := re.fullmatch(rf"({_YEAR})-(\d{{2}})(?:-(\d{{2}}))?", low):
        month, day = int(iso.group(2)), int(iso.group(3)) if iso.group(3) else None
    elif korean := re.search(r"(\d{1,2})월(?:\s*(\d{1,2})일)?", rest):
        month, day = int(korean.group(1)), int(korean.group(2)) if korean.group(2) else None
    elif named := re.search(r"\bq([1-4])", rest):
        quarter = int(named.group(1))
    elif word := re.search(_MONTH, rest):
        month = next(i for i, name in enumerate(_MONTHS, 1) if name.startswith(word.group().rstrip(".")[:3]))
        number = re.search(r"\d{1,2}", rest)
        day = int(number.group()) if number else None
    years = [int(year.group())] if year else sorted(set(periods.year))
    spans = []
    for y in years:
        try:
            if quarter:
                start = pd.Timestamp(y, 3 * quarter - 2, 1)
                end = start + pd.DateOffset(months=3)
            elif month:
                start = pd.Timestamp(y, month, day or 1)
                end = start + (pd.Timedelta(days=1) if day else pd.DateOffset(months=1))
            else:
                start, end = pd.Timestamp(y, 1, 1), pd.Timestamp(y + 1, 1, 1)
        except ValueError:                # 31 June: not a date
            return None
        if periods[0].start_time < end and start <= periods[-1].end_time:
            spans.append((start, end))
    return spans[0] if len(spans) == 1 else None


def _place(date: pd.Timestamp, periods: pd.PeriodIndex) -> tuple[pd.Period, pd.Period | None]:
    period = pd.Period(date, freq=periods.freq)
    return (period, None) if period.start_time == date else (period + 1, period)


def _written(text: str, periods: pd.PeriodIndex) -> tuple[list, list[str]]:
    """Every (first period after, mixed period, words) the text divides the axis at, and the sides it names."""
    for pattern in _RANGES:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    found = [(m.group(1).casefold(), m.group(2), m.group()) for m in _CUE.finditer(text)]
    found += [(m.group(2), m.group(1), m.group()) for m in _CUE_KO.finditer(text)]
    places, sides = [], []
    for cue, date, words in found:
        if (span := _span(date, periods)) is None:
            continue
        start, end = span
        place = _place(start, periods)
        # "after June" starts in July. "After 1 July" is said of a change made on that day.
        if cue in _PAST_THE_DATE and not (place[1] is None and (end - start).days == 1 and cue == "after"):
            place = _place(end, periods)
        places.append((*place, words))
        sides.append(_SIDES.get(cue))
    return places, sides


def _named_change(text: str, frame: pd.DataFrame, time_column: str) -> list[tuple[pd.Timestamp, str]]:
    """The dates at which a column the question names passes from its first value to its second, for good."""
    low, found = re.sub(r"[_\s]+", " ", text.casefold()), []
    for name in frame.columns:
        if name == time_column or frame[name].nunique() != 2 or pd.api.types.is_numeric_dtype(frame[name]):
            continue
        spans = frame[time_column].groupby(frame[name].astype("string")).agg(["min", "max"]).sort_values("min")
        if not spans["min"].iloc[1] > spans["max"].iloc[0]:
            continue
        names = [re.escape(re.sub(r"[_\s]+", " ", str(value).casefold())) for value in spans.index]
        if any(re.search(rf"(?<![a-z0-9]){value}(?![a-z0-9])", low) for value in names):
            found.append((spans["min"].iloc[1].normalize(), str(spans.index[1])))
    return found


def find_switch(text: str, focus: list[str], frame: pd.DataFrame, time_column: str, periods: pd.PeriodIndex,
                shortest: int) -> PeriodSwitch | None:
    """The one date that divides the axis, with at least `shortest` observed periods on both sides, or None.

    `focus` holds the dates the question spec singles out on the time axis: they say which date a sentence such as
    "before the change of dispatch" means."""
    places, sides = _written(text, periods)
    if not places and _DIVIDES.search(text):
        spans = [(value, _span(value, periods)) for value in focus]
        places = [(*_place(span[0], periods), value) for value, span in spans if span]
        places = places or [(*_place(date, periods), value) for date, value in _named_change(text, frame, time_column)]
    if len({place[:2] for place in places}) != 1:
        return None                       # no date, or several: the question does not divide the axis in two
    first_after, mixed, evidence = places[0]
    named = set(sides)
    switch = PeriodSwitch(first_after, mixed, named.pop() if len(named) == 1 else None, evidence)
    seen = switch.side(pd.PeriodIndex(frame[time_column].dropna(), freq=periods.freq).unique())
    return switch if min(seen.count("before"), seen.count("after")) >= shortest else None
