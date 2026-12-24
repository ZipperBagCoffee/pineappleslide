"""Time windows that name a measure: the 24 hours of "Finished within 24 hours" say what was counted, not what was found.

A window is read from a name that the person declared (a display name, a column name) or from their question. It holds the
relation (within, after), the number, the unit and what it is about (finished). A question may repeat it: it states no
result. A claim may repeat it only inside the name of a measure: a share or count of that subject ("71.9% of repairs were
finished within 24 hours") or the declared words themselves ("Repairs finished within 24 hours by district"). There the
number states no value. "Repairs were on average finished within 24 hours" says what was found, so it needs a fact. Another
number, unit, relation or subject is no repetition: "finished within 24 days", "sales doubled within 24 hours".
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

# Where one statement of a sentence ends and the next begins. A comma inside a number ("1,234") is not such a place.
CLAUSE = re.compile(r",(?!\d)|[;·]|\b(?:and|while|whereas|but)\b|반면(?:에)?", re.I)
_STATEMENT_END = re.compile(CLAUSE.pattern + r"|[.?!](?=\s|$)|\s[—–]\s", re.I)

# One unit in every spelling. "m" is left out: it can be a minute, a month, a metre or a million.
_UNITS = {"millisecond": ("milliseconds?|msecs?|ms", "밀리초"), "second": ("seconds?|secs?|s", "초"), "minute": ("minutes?|mins?", "분"),
          "hour": ("hours?|hrs?|h", "시간"), "day": ("days?|d", "일"), "week": ("weeks?|wks?|w", "주"),
          "month": ("months?|mos?", "개월|달"), "quarter": ("quarters?", "분기"), "year": ("years?|yrs?|y", "년")}
_EN_UNIT, _KO_UNIT = ("|".join(spellings[i] for spellings in _UNITS.values()) for i in (0, 1))
_COUNT = r"(?<![\w$€£¥₩+−.,])(?P<n>\d{1,3}(?:,\d{3})+|\d+)"
# The word that says how the number bounds the time. "by" is left out: "fell by 24 hours" is the size of a change.
_RELATION = r"within|after|before|at least|at most|at|in|over|under|during|for|up to|less than|more than|longer than|shorter than"
_KO_RELATION = {"이내": "within", "안": "within", "내": "within", "후": "after", "뒤": "after", "전": "before", "이상": "at least",
                "이하": "at most", "초과": "over", "미만": "under", "동안": "during"}
_POINTS = ("within", "after", "at", "in")       # what a name without such a word ("failed_again_14d") can mean
_WITH_RELATION = re.compile(rf"(?<![\w-])(?P<rel>{_RELATION})\s+(?:the\s+)?(?:first\s+)?{_COUNT}[\s-]*(?P<u>{_EN_UNIT})(?![\w-])", re.I)
_KOREAN = re.compile(rf"{_COUNT}\s?(?P<u>{_KO_UNIT})\s?(?P<rel>{'|'.join(_KO_RELATION)})(?:에서|에|의|로)?(?![가-힣])")
# "a 14-day outcome", "failed again 14d": no word says how the number bounds the time.
_BARE = re.compile(rf"(?<!\w)(?:within-)?(?<![$€£¥₩+−.,])(?P<n>\d+)(?:[\s-](?P<long>second|minute|hour|day|week|month|quarter|year)"
                   rf"|(?P<short>{_EN_UNIT}))(?![\w-])", re.I)
# What a bare window describes. "a 24-hour reduction" and "a 24-hour repair time" are sizes: neither holds such a word.
_DESCRIBED = {"window", "period", "limit", "mark", "goal", "target", "threshold", "deadline", "standard", "outcome", "status",
              "follow", "followup", "share", "rate", "percentage", "proportion"}
# Words that say nothing about the subject of a window, so they cannot tie a text to it.
_COMMON = {"a", "an", "the", "of", "in", "at", "on", "by", "to", "with", "from", "for", "than", "or", "not", "no", "is", "are", "was",
           "were", "be", "been", "did", "do", "does", "has", "have", "had", "how", "what", "which", "when", "who", "why", "many",
           "much", "more", "less", "larger", "smaller", "that", "this", "it", "its", "again", "already", "same", "each", "all", "any",
           "share", "rate", "percent", "percentage", "proportion", "number", "count", "average", "mean", "median", "total",
           "비율", "비중", "건수", "평균", "전체", "얼마나", "어떻게"}
_WORD = re.compile(r"[^\W\d_]+")
# How a claim names a measure of the cases inside a window: a counting noun, or a number that counts them, tied to the cases.
_MEASURE = re.compile(r"\b(?:shares?|rates?|percentages?|percent|proportions?|numbers?|counts?|changes?|differences?|gaps?)\s+(?P<tie>[a-z]+)", re.I)
_COUNTED = re.compile(r"(?<![\w.,])\d(?:[\d.,]*\d)?(?P<share>\s?(?:%|percent\b))?\s+(?P<tie>[a-z]+)", re.I)
_OF_CASES = {"of", "in", "for", "that", "which", "with"}
_BE = {"is", "are", "was", "were"}
_KO_MEASURE = re.compile(r"\d\s?%|[가-힣]*(?:율|률|비중|건수)")
# How a number sums up all cases. Between a measure and its window it makes the window a result again.
_SUMMARY = re.compile(r"\b(?:average|mean|median)\b|평균|중앙값", re.I)
# The unit right behind a number, on its line. A Korean unit can carry a particle, but "3일부" is no day.
_UNIT_AFTER = re.compile(rf"[^\S\n]*-?(?:(?P<en>{_EN_UNIT})(?!\w)|(?P<ko>{_KO_UNIT})(?:[이가은는을를의에로만씩]|보다|이나|까지)?(?![가-힣]))", re.I)


@dataclass(frozen=True)
class Window:
    relation: str | None        # None: only the length is named ("failed_again_14d")
    count: int
    unit: str
    about: frozenset[str]       # stems of the words it belongs to


@dataclass(frozen=True)
class _Found:
    start: int
    end: int
    window: Window
    words: tuple[str, ...]      # the words behind `window.about`, as written
    described: bool             # a bare window that belongs to a word of `_DESCRIBED`
    before: str                 # the statement it stands in, on both sides
    after: str
    asked: bool                 # in a question


def _stem(word):
    """One form for "failed", "fails" and "failure". A Korean word keeps its first two syllables: its endings follow them."""
    word = word.casefold()
    if re.match("[가-힣]", word):
        return word[:2] if len(word) > 1 else ""
    return re.sub(r"(?<=[a-z]{3})(?:ures?|ings?|ions?|ed|es|s|e)$", "", word)


def _telling(words):
    return tuple(word for word in words if word.casefold() not in _COMMON and _stem(word) and _stem(word) not in _COMMON)


def _unit(text):
    return next(unit for unit, spellings in _UNITS.items() if re.fullmatch("|".join(spellings), text, re.I))


def time_unit(name):
    """The time unit that the unit of a value names ("hours" → "hour"), or None."""
    return _unit(name) if name and re.fullmatch(f"{_EN_UNIT}|{_KO_UNIT}", name, re.I) else None


def printed_time_unit(after):
    """The time unit that stands right behind a number, given the text after it, or None."""
    match = _UNIT_AFTER.match(after)
    return _unit(match["en"] or match["ko"]) if match else None


def _around(text, start, end):
    """The same statement before a window, and after it."""
    edges = [m.span() for m in _STATEMENT_END.finditer(text)]
    left = max((b for _, b in edges if b <= start), default=0)
    right = min((a for a, _ in edges if a >= end), default=len(text))
    if not _WORD.search(text[left:start] + text[end:right]):         # "Within 24 hours, 72% of repairs were finished"
        right = min((a for a, _ in edges if a > right), default=len(text))
    return text[left:start], text[end:right]


def _described(after):
    """The words that a bare window describes, up to a noun of `_DESCRIBED` and what that noun is of: "24-hour finish rate",
    "24-hour share of finished repairs". None without such a noun before the first small word."""
    words = _WORD.findall(re.match(r"(?:[\s-]+[^\W\d_]+)*", after)[0])
    noun = next((i for i, word in enumerate(words) if word.casefold() in _DESCRIBED | _COMMON), None)
    if noun is None or words[noun].casefold() not in _DESCRIBED:
        return None
    rest = words[noun + 1:]
    complement = rest[1:] if rest and rest[0].casefold() in ("of", "for", "in") else []
    end = next((i for i, word in enumerate(complement) if word.casefold() in _COMMON), len(complement))
    return tuple(words[:noun] + complement[:end])


def _find(text):
    found = []
    for pattern in (_WITH_RELATION, _KOREAN, _BARE):
        for match in pattern.finditer(text):
            if any(f.start < match.end() and match.start() < f.end for f in found):
                continue
            left, right = _around(text, *match.span())
            before, after = _telling(_WORD.findall(left)), _telling(_WORD.findall(right))
            groups = match.groupdict()
            relation, described = groups.get("rel"), False
            if pattern is _KOREAN:
                relation, words = _KO_RELATION[relation], (*before, *after)
            elif relation:
                relation, words = " ".join(relation.casefold().split()), before or after
            else:
                phrase = _described(text[match.end():])
                described = phrase is not None
                words = _telling(phrase) if described else before or after
            unit = _unit(groups.get("u") or groups.get("long") or groups["short"])
            window = Window(relation, int(match["n"].replace(",", "")), unit, frozenset(map(_stem, words)))
            closing = re.search(r"[.?!](?=\s|$)", text[match.end():])
            found.append(_Found(match.start(), match.end(), window, words, described, left, right,
                                bool(closing) and closing[0] == "?"))
    return found


@lru_cache(maxsize=256)
def declared_windows(names):
    """The windows that these names hold. A column name is read as words: "finished_within_24h"."""
    return tuple(dict.fromkeys(f.window for name in names
                               for f in _find(name.replace("_", " ") if name.isidentifier() else name) if f.window.about))


def _same_role(found, known):
    """Does a window of a text bound the time in the same way as a declared one?"""
    said = found.window.relation
    return found.described if said is None else said in ((known.relation,) if known.relation else _POINTS)


@lru_cache(maxsize=256)
def _vocabulary(names):
    """The stems of every word that the person used for the data."""
    return frozenset(_stem(word) for name in names for word in _telling(_WORD.findall(name.replace("_", " "))))


def _names_a_measure(found, vocabulary):
    """Does a claim use the window inside the name of a measure? Otherwise it states the window as a result."""
    before, after = found.before, found.after
    if re.search("[가-힣]", before + after):
        lead = max((m.end() for m in re.finditer(r"\d\s?%", before)), default=0)     # its noun follows: "24시간 내 완료한 비율"
        if _SUMMARY.search(before[lead:]):
            return False
        return bool(lead or _KO_MEASURE.search(after)) or _only_declared(before + " " + after, vocabulary)
    if not _WORD.search(before):                    # "Within 24 hours, 72% of repairs were finished"
        return _counts_cases(after, vocabulary)
    if _counts_cases(before, vocabulary):
        return True
    return (_only_declared(before, vocabulary, summaries="%" in after) and not re.search(r"\d", before)
            and ("%" in after or not _SUMMARY.search(after)))


def _only_declared(text, vocabulary, summaries=False):
    """Nothing but words of the data: no verb form such as "were", no "most", and an average only where its value follows."""
    words = _WORD.findall(_SUMMARY.sub(" ", text) if summaries else text)
    return all(_stem(word) in vocabulary for word in words)


def _counts_cases(text, vocabulary):
    for pattern in (_MEASURE, _COUNTED):
        for match in pattern.finditer(text):
            tie, share = match["tie"].casefold(), match.groupdict().get("share")
            if (tie in _OF_CASES or _stem(tie) in vocabulary or share and tie in _BE) and not _SUMMARY.search(text[match.end():]):
                return True
    return False


def _same_window(found, known):
    """Is it the declared window about its own subject? In a question, a bare one ("a 14-day outcome") needs no subject."""
    said = found.window
    return ((said.count, said.unit) == (known.count, known.unit) and _same_role(found, known)
            and (bool(said.about & known.about) or said.relation is None and found.asked))


def _judged(text, names):
    """(window, is it a declared one, may the text repeat it) for every window of a text."""
    names = tuple(names)
    known = declared_windows(names)
    for found in _find(text) if known else ():
        same = any(_same_window(found, window) for window in known)
        # A bare window is tied to its subject by its own noun phrase already.
        yield found, same, same and (found.asked or found.window.relation is None or _names_a_measure(found, _vocabulary(names)))


def repeated_windows(text, names):
    """(start, end) of every stretch of a text that only repeats a window of these names."""
    return [(found.start, found.end) for found, _, allowed in _judged(text, names) if allowed]


def window_errors(text, names, bound=False):
    """What is wrong with the windows about a declared subject, whatever values the data holds: a value that happens to be
    48, such as the number of stations, is no evidence for "finished within 48 hours". `bound`: the text speaks for a fact,
    whose label would cover the window. Without one the number itself is still checked, and a typed title may use new words."""
    errors, known = [], declared_windows(tuple(names))
    for found, same, allowed in _judged(text, names):
        said = " ".join(text[found.start:found.end].split())
        if not same and any(_same_role(found, window) and found.window.about & window.about for window in known):
            errors.append(f"{said!r} is not the declared time window")
        elif same and not allowed and (bound or _SUMMARY.search(found.before + found.after)
                                       or len(_telling(words := _WORD.findall(found.before))) < len(words)):
            errors.append(f"{said!r} names a measure and is stated as a result")
    return errors


def question_windows(question, verbs=()):
    """The windows of a question as names ("repairs finished within 24 hours"). A verb of change (`verbs`, patterns) stays
    out: it belongs to what the question asks, and the direction check must still read it in an answer."""
    names = []
    for found in _find(question):
        words = [word for word in found.words if not any(re.search(verb, word, re.I) for verb in verbs)]
        if words and (found.window.relation or found.described):
            window = question[found.start:found.end]
            first = found.described or re.search("[가-힣]", window)
            names.append(" ".join([window, *words] if first else [*words, window]))
    return list(dict.fromkeys(names))
