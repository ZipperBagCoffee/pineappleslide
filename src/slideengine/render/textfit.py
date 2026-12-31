"""Text fitting: the engine, not the viewer, decides where every line breaks.

Widths are measured from the font files (Pillow), character by character, with
the same fallback order the theme gives to html, pptx and the pictures: a
character is drawn with the first font in the list that has it (so Hangul in an
Arial deck is measured in Malgun Gothic). Kerning is off in all three places.

Where a line may break is a setting of the language (`line_break_unit` in its
wording file). "word": only at spaces; a word wider than the box is then broken
between Hangul, kana or Han characters, and a Latin word stays whole. Any other
value: also between any two such characters. A forced line break in the text is always kept.

Lines are filled first, which gives the fewest lines. When that takes apart words read as one (a number and what it
counts, a range, a name, a short bracket) or leaves one word alone on the last line, the same number of lines is
broken where the reader pauses instead (`_refine`). So the height of a text, and what stands below it, does not change.

Text that does not fit its box is shrunk step by step, down to
`text_fit.min_font_scale` and, in a deck made to be presented, never below
`text_fit.presenting_min_pt` (registry/limits.yaml). If it still does not fit it
is kept whole, never cut, and reported.

A source line that takes more lines than its place holds gets the room first (`settle_footer`), so that it
is neither shrunk nor drawn outside its box.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font
from PIL import ImageFont

from .. import config
from ..specs import DeckSpec, FigureElement, ShapeElement, Slide, SpecError, TextElement
from .style import PT_PER_PX, language_setting, line_height_px, text_layout, verify_settings

# Unicode blocks whose characters may be separated at a line end
# (Unicode Standard: Hiragana and Katakana, CJK Unified Ideographs, Hangul Syllables).
_BREAK_ANYWHERE = ((0x3040, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3))
_ROUNDING_PX = 1e-6           # float rounding only
_FORCED_BREAK = re.compile("\r\n|[\n\r\v\u2028\u2029]")
_ENDS_WITH_NUMBER = re.compile(r"\d $")                       # a number, then exactly one space
_WHOLE_PIXEL_ROLES = ("cover_title", "kpi_value")             # large display text
FOOTER_BOTTOM_PX = 702        # a source line may grow down to here: two full-size lines, with the footer rule in place
FOOTER_GAP_PX = 8             # between the content and the footer rule, the smallest gap of registry/layouts.yaml
FIGURE_KEEPS = 0.85           # a picture gives up at most 15 % of its height to the footer (engine choice)

# What a line break costs (engine choice). The scale is the empty space it is worth: a line that is left x
# empty costs x * x, so APART is worth a whole empty line, LOOSE a line left half empty and PLAIN one left a quarter empty.
_APART = 1.0                  # inside a quantity, a range or a formula; a line that starts with a separator
_LOOSE = 0.25                 # inside a name, a bracket or a separated part; after a word that leads into the next
_PLAIN = 0.0625               # between any two other words; after a comma, a colon or a full stop a break is free
_PUNCTUATION = ".,;:!?()[]{}\"'\u2018\u2019\u201c\u201d"
_NUMBER = re.compile(r"[(\[]?[+\-\u2212\u00b1~$\u20ac\u00a3\u00a5\u20a9]*\d[\d,.:/\-\u2212\u2013]*%?")
_NUMBER_WORDS = frozenset("two three four five six seven eight nine ten eleven twelve".split())    # "one" is a pronoun too
_CODE = re.compile(r"[(\[]?[A-Z]{2,}")                        # a unit, currency or statistic written in capitals
_OPERATORS = frozenset("= < > + ~ \u2264 \u2265 \u2248 \u2260 \u00b1 \u00d7 \u00f7".split())
_DASHES = frozenset("\u2013 \u2014".split())
_PART_ENDS = _DASHES | frozenset("\u00b7 \u2022 |".split())        # a separator closes the line before it
_NOT_FIRST = _PART_ENDS | frozenset("- / &".split())
_LIST_SEPARATORS = "\u00b7\u2022|"                                 # between two items of a line: a line break says the same
_UNSEEN_END = re.compile(rf"(?: +[{_LIST_SEPARATORS}])* *$")       # what is not drawn where a line breaks
_SENTENCE_STOP = "."                                               # drawn instead, when the separator closes a sentence
# How a sentence shows. Closed word classes and word forms, not vocabulary. A stop inside the text, but not
# after a capitalised short form ("St. Mary") or one of the lower-case ones; an English verb form that only a clause has,
# unless a word before it makes the clause part of a name ("rows that have no date"); the end of a Korean predicate.
_STOP_INSIDE = re.compile(r"(?:(?<![\w.])(?!(?:vs|etc|approx|incl|excl|al|fig|eq|no)\.)[a-z\uac00-\ud7a3][\w'\u2019-]+|[%)\]])"
                          r"[.!?] +[A-Z\uac00-\ud7a3]")
_CLAUSE_VERBS = frozenset(("is are was were has have had do does did can cannot could may might must shall should will "
                           "would").split())
_CLAUSE_IN_NAME = frozenset("that which who whom whose where what how why whether".split())
_KOREAN_PREDICATE = re.compile("(?:\ub2c8\ub2e4|\uc774\ub2e4|\uc138\uc694|\uc2dc\uc624|\uc5b4\uc694|\uc544\uc694|\uc608\uc694)$")
# Closed word classes, not vocabulary: words that only lead into the next one.
_LEADS_ON = frozenset(("a an the of to in on at by for from with without into per via than as and or but nor not no "
                       "after before between under over against during until within "
                       "\ud55c \ub450 \uc138 \ub124 \uac01 \ucd1d \uc57d \ubc0f \uc774 \uadf8 \uc81c").split())


class Face:
    """One font file: which characters it has and how wide each one is."""

    def __init__(self, name: str, path: str) -> None:
        self.name, self.path = name, path
        info = FT2Font(path)
        self.units_per_em = info.units_per_EM
        self._has = set(info.get_charmap())
        # At a size of one pixel per font unit, an advance in pixels is the advance in font units.
        self._font = ImageFont.truetype(path, size=self.units_per_em, layout_engine=ImageFont.Layout.BASIC)
        self._advance: dict[str, float] = {}

    def has(self, char: str) -> bool:
        return ord(char) in self._has

    def advance_em(self, char: str) -> float:
        if char not in self._advance:
            self._advance[char] = self._font.getlength(char) / self.units_per_em
        return self._advance[char]

    def leans_out_em(self, char: str) -> float:
        """How far a letter such as a j reaches to the left of where it begins."""
        return max(0.0, -self._font.getbbox(char)[0] / self.units_per_em)


@lru_cache(maxsize=None)
def faces(fonts: tuple[str, ...], bold: bool) -> tuple[Face, ...]:
    """Font files for the names, in fallback order. The first one has to be installed: another in its place would break the lines
    elsewhere. One that only helps out is left out where it is missing, and a text that needs it is reported (`missing_characters`)."""
    found = [Face(name, path) for name in fonts if (path := _font_file(name, bold))]
    if not found or found[0].name != fonts[0]:
        for folder in {matplotlib.get_cachedir(), matplotlib.get_configdir()}:      # matplotlib remembers there which fonts it found; the next start looks again
            for known in Path(folder).glob("fontlist*.json"):
                known.unlink(missing_ok=True)
        raise SpecError(f"the font {fonts[0]} is not installed, and the pages are measured and drawn with it. Install it, regular and bold, and "
                        "start again. \"What it needs\" in README.md says where it comes from")
    return tuple(found)


def _font_file(name: str, bold: bool) -> str | None:
    properties = font_manager.FontProperties(family=name, weight="bold" if bold else "normal")
    try:
        return font_manager.findfont(properties, fallback_to_default=False)
    except ValueError:
        return None


def _face_for(char: str, fallback: tuple[Face, ...]) -> Face | None:
    for face in fallback:
        if face.has(char):
            return face
    return None


def leans_out_px(text: str, fonts: tuple[str, ...], font_size_pt: float, bold: bool) -> float:
    """How far the first letters of its lines reach out of a box that they stand at the left edge of."""
    firsts = {line[0] for line in text.splitlines() if line.strip()}
    known = faces(fonts, bold)
    return max(((_face_for(char, known) or known[0]).leans_out_em(char) for char in firsts), default=0.0) * font_size_pt / PT_PER_PX


def text_width_px(text: str, fonts: tuple[str, ...], font_size_pt: float, bold: bool = False) -> float:
    fallback = faces(tuple(fonts), bold)
    em = 0.0
    for char in text:
        face = _face_for(char, fallback) or fallback[0]
        em += face.advance_em(char)
    return em * font_size_pt / PT_PER_PX


def missing_characters(text: str, fonts: tuple[str, ...], bold: bool = False) -> list[str]:
    """Characters none of the fonts has (the viewer would pick a font of its own for them)."""
    fallback = faces(tuple(fonts), bold)
    return sorted({c for c in text if not c.isspace() and _face_for(c, fallback) is None})


def _breaks_anywhere(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _BREAK_ANYWHERE)


def line_breaks(language: str) -> dict[str, Any]:
    """How lines may break in a language, as the keyword arguments of `fit_text`."""
    return {"break_unit": language_setting(language, "line_break_unit"),
            "glue_units": tuple(config.load_text(language).get("glue_units", ()))}


def _units(paragraph: str, by_word: bool, glue_units: tuple[str, ...] = ()) -> list[str]:
    """Pieces that are never split: a word with the spaces after it; when not `by_word`,
    also each character that may be separated from its neighbour. A number and the unit
    one space after it ("126,868.5 USD") are one piece."""
    units: list[str] = []
    start = 0
    for i in range(1, len(paragraph)):
        before, after = paragraph[i - 1], paragraph[i]
        if before == " " and after != " ":
            split = not (glue_units and _ENDS_WITH_NUMBER.search(paragraph[:i])
                         and paragraph.startswith(tuple(glue_units), i))
        else:
            split = not by_word and _breaks_anywhere(before) and _breaks_anywhere(after)
        if split:
            units.append(paragraph[start:i])
            start = i
    units.append(paragraph[start:])
    return units


def _hang_separators(units: list[str]) -> list[str]:
    """A list separator that stands alone belongs to the piece before it, so that no line starts with it."""
    joined: list[str] = []
    for i, unit in enumerate(units):
        if joined and i + 1 < len(units) and joined[-1].endswith(" ") and unit.strip() in tuple(_LIST_SEPARATORS):
            joined[-1] += unit
        else:
            joined.append(unit)
    return joined


def _drawn(text: str) -> str:
    """The text of a line that another one follows: without the spaces and list separators at its end."""
    return _UNSEEN_END.sub("", text)


def keeps_words(lines: list[str], text: str) -> bool:
    """Do these lines hold every word of the text whole? Where a line breaks, a list separator is not drawn, or a stop
    is drawn for it."""
    separators = tuple(_LIST_SEPARATORS)
    drawn = [word for word in " ".join(lines).split() if word not in separators]
    given = text.split()
    asked = [(word, following in separators) for word, following in zip(given, [*given[1:], ""]) if word not in separators]
    return len(drawn) == len(asked) and all(
        seen == word or (separated and seen == word + _SENTENCE_STOP) for seen, (word, separated) in zip(drawn, asked))


def _is_hangul(char: str) -> bool:
    return "\uac00" <= char <= "\ud7a3"


def _is_sentence(part: str) -> bool:
    """Is this text between two list separators a sentence, not an item of a list? Only what its form shows: a sentence
    with none of the marks above (an English one with an ordinary verb and no stop) counts as an item."""
    words = [word.strip(_PUNCTUATION) for word in part.split()]
    if len(words) < 2:
        return False
    if _STOP_INSIDE.search(part) or _KOREAN_PREDICATE.search(words[-1]):
        return True
    if words[-1][-1:] == "\ub2e4" and len(words[-1]) > 1 and _is_hangul(words[-1][-2]):
        return (ord(words[-1][-2]) - 0xAC00) % 28 > 0           # a syllable closed by a consonant before it: a plain predicate
    for i, word in enumerate(words[:-1]):                        # a clause has something before its verb and after it
        if word.lower() in _CLAUSE_IN_NAME:
            return False
        if i and (word in _CLAUSE_VERBS or word.endswith(("n't", "n\u2019t"))):
            return True
    return False


def _line_ends(units: list[str], fits) -> list[str]:
    """What is drawn after each piece when a line breaks there: a stop where a list separator stands between two statements
    and the first has no mark of its own, else nothing. They are statements when either one is a sentence: what stands
    before a sentence is no item of a list, also when it has no verb ("Counts only"). `fits`: does a piece with its stop
    still go on a line?"""
    ends, parts, closing = [""] * len(units), [""], []
    for i, unit in enumerate(units):
        parts[-1] += unit
        if _drawn(unit) != unit.rstrip(" "):                     # the piece carries a separator
            closing.append(i)
            parts.append("")
    parts = [_drawn(part) for part in parts]
    sentence = [_is_sentence(part) for part in parts]
    for k, i in enumerate(closing):
        if (parts[k][-1:].isalnum() or parts[k][-1:] in tuple(")]%\"'\u2019\u201d")) and (sentence[k] or sentence[k + 1]) \
                and fits(_drawn(units[i]) + _SENTENCE_STOP):
            ends[i] = _SENTENCE_STOP
    return ends


def _is_latin(char: str) -> bool:
    return char.isascii() and char.isalpha()


def _pause_cost(words: list[str], i: int, mixed: bool) -> float:
    """What it costs the reader when the line ends between words i-1 and i. `mixed`: Latin words in a Hangul text."""
    before, after = words[i - 1], words[i]
    if after in _NOT_FIRST or before in _OPERATORS or after in _OPERATORS:
        return _APART
    if before in _PART_ENDS or before[-1] in ",;:.!?":
        return 0.0
    bare, following = before.strip(_PUNCTUATION), after.strip(_PUNCTUATION)
    leads_on = bare in _LEADS_ON or (len(bare) > 1 and bare.istitle() and bare.lower() in _LEADS_ON)
    number, next_number = _NUMBER.fullmatch(before), _NUMBER.match(after)
    if before.lower() in _NUMBER_WORDS and following[:1].isalpha() and following not in _LEADS_ON:
        return _APART                                                  # "four weeks"
    if number and following:
        if _CODE.match(after):
            return _APART                                              # "95% CI", "500 GWh"
        if following in _LEADS_ON:                                     # "3 to 5" is one range, "3 of the" is not
            return _APART if i + 1 < len(words) and _NUMBER.match(words[i + 1]) else _PLAIN
        if not before.endswith("%") and following[0].isalpha():
            return _APART                                              # "12 days", "4.5 mm/min"
    if next_number and (_CODE.fullmatch(before) or (leads_on and i > 1 and _NUMBER.fullmatch(words[i - 2]))):
        return _APART                                                  # "CI 4.2", the second half of "3 to 5"
    if leads_on or before == "/":
        return _LOOSE
    if len(following) == 1 and _is_hangul(following) and following not in _LEADS_ON:
        return _LOOSE                                                  # a one-syllable noun leans on the word before it
    if len(bare) == 1 and _is_hangul(bare) and next_number:
        return _LOOSE                                                  # ... and is the label of the number after it
    if before[-1] not in _PUNCTUATION and bare[:1].isupper() and (after[0].isupper() or next_number):
        return _LOOSE                                                  # "North Harbour", "March 2024"
    if mixed and _is_latin(before[-1]) and _is_latin(after[0]):
        return _LOOSE                                                  # a Latin name inside a Hangul sentence
    return _PLAIN


def _ends_part(word: str) -> bool:
    return word in _PART_ENDS or word[-1] in ".!?"


def _whole_parts(words: list[str]) -> list[tuple[int, int]]:
    """Runs of words (first, last) read as one: a bracket, and each part between separators or sentence ends."""
    runs, opened = [], None
    for i, word in enumerate(words):
        if "(" in word and opened is None:
            opened = i
        if ")" in word and opened is not None:
            runs.append((opened, i))
            opened = None
    ends = [i for i, word in enumerate(words) if _ends_part(word)]
    if ends:
        runs.extend(zip([0] + [i + 1 for i in ends], ends + [len(words) - 1]))
    return [(first, last) for first, last in runs if last > first]


def _refine(units: list[str], ends: list[str], filled: list[int], max_width_px: float, measure) -> list[int]:
    """Better places for the same number of line breaks. `filled`: the unit each line starts with when lines are filled.
    `ends`: what is drawn after a unit that ends a line (`_line_ends`).

    A break can move no further down than where filling puts it, and no further up than where filling from the end
    puts it; between the two the cheapest breaks are found line by line. Nothing is measured but the pieces."""
    text = "".join(units)
    words, word_at = [], {}
    for match in re.finditer(r"[^ ]+", text):
        word_at[match.start()] = len(words)
        words.append(match.group())
    space = measure("n n") - measure("nn")
    left, offset, unseen = [0.0], [0], []           # where each unit starts, in pixels and in characters; its undrawn end
    for unit, end in zip(units, ends):
        body = unit.rstrip(" ")
        whole = measure(body) + space * (len(unit) - len(body))
        left.append(left[-1] + whole)
        offset.append(offset[-1] + len(unit))
        unseen.append(whole - measure(_drawn(unit) + end))
    count, limit = len(units), max_width_px + _ROUNDING_PX

    def width(i: int, j: int) -> float:
        return left[j] - left[i] - unseen[j - 1]

    mixed = any(map(_is_hangul, text))
    unit_of = {word_at[at]: i for i, at in enumerate(offset[:-1]) if at in word_at}     # word -> the unit it starts
    pause = [0.0] * count
    for word, i in unit_of.items():
        if word:
            pause[i] = _pause_cost(words, word, mixed)
    part_starts = {i for word, i in unit_of.items() if word and _ends_part(words[word - 1])}
    # A few words behind the last dash complete what stands before it: the two are one part, which may break before the dash.
    tail = max(part_starts, default=None)
    if tail is not None and text[:offset[tail]].split()[-1] in _DASHES and width(tail, count) < max_width_px / 2:
        part_starts.discard(tail)
    else:
        tail = None
    for first, last in _whole_parts(words):
        start = unit_of.get(first)
        end = next((unit_of[word] for word in range(last + 1, len(words)) if word in unit_of), count)
        if start is not None and end != tail and width(start, end) <= limit:
            for i in range(start + 1, end):
                pause[i] = max(pause[i], _LOOSE)

    def fragment(line: str) -> bool:
        """Is a last line only a bracket ("(n = 12)"), or only a quantity with the word that leads into it ("of 12 days")?"""
        if line[:1] in "([" and line[-1:] in ")]" and not re.search(r"[)\]].", line):
            return True
        first, *rest = line.split()
        return (first in _LEADS_ON and 1 <= len(rest) <= 2 and bool(_NUMBER.fullmatch(rest[0].rstrip(_PUNCTUATION)))
                and (len(rest) == 1 or _pause_cost(rest, 1, mixed) == _APART))

    def stub(i: int, j: int, across: float) -> bool:
        """Is this line one word (or one number with its unit, or a last line that is a fragment or the few words behind a
        dash) that takes less than half of `across`?"""
        line = text[offset[i]:offset[j]].strip()
        one = j == i + 1 or " " not in line or (j == count and (i == tail or fragment(line)))
        return one and not (j == count and i in part_starts) and width(i, j) < across / 2

    def cost(i: int, j: int) -> float:
        """Of the line of units i..j-1, with the break before it. The last line is not to be a stub either, but a
        whole part or sentence may be short."""
        if j == count and i in part_starts:
            return pause[i]
        empty = max(0.0, 1 - width(i, j) / max_width_px)
        return pause[i] + empty * empty + (_LOOSE if stub(i, j, max_width_px) else 0.0)

    def faults(starts: list[int]) -> tuple[float, set[int]]:
        """What is taken apart and what stands alone, and the units that stand alone."""
        lines = list(zip(starts, starts[1:] + [count]))
        widest = max(width(i, j) for i, j in lines)
        stubs = {i for i, j in lines if stub(i, j, widest)}
        return sum(pause[i] for i in starts[1:] if pause[i] > _PLAIN) + _LOOSE * len(stubs), stubs

    as_filled, alone = faults(filled)
    if not as_filled:
        return filled                               # nothing is taken apart and no word is left alone
    highest, j = [], count                          # filling from the end
    for _ in filled[1:]:
        i = j - 1
        while i > 0 and width(i - 1, j) <= limit:
            i -= 1
        highest.append(i)
        j = i
    highest.reverse()

    best = {0: (0.0, [0])}
    for top, bottom in zip(highest + [count], filled[1:] + [count]):
        reached = {}
        for j in range(top, bottom + 1):
            ways = [(so_far + cost(i, j), starts) for i, (so_far, starts) in best.items()
                    if i < j and (j == i + 1 or width(i, j) <= limit)]
            if ways:
                total, starts = min(ways)
                reached[j] = (total, starts + [j])
        best = reached
    if count not in best:
        return filled
    starts = best[count][1][:-1]
    refined, now_alone = faults(starts)
    # One lone word is not traded for another: a word that did not stand alone before counts twice.
    return starts if refined + _LOOSE * len(now_alone - alone) < as_filled else filled


def break_paragraph(paragraph: str, max_width_px: float, measure, break_unit: str = "word",
                    glue_units: tuple[str, ...] = ()) -> list[str]:
    """The fewest lines the width allows, broken where the reader pauses. A forced line break is kept. A list separator
    ("·", "•", "|") is not drawn where a line breaks: between items of a list the break stands for it, and between statements
    a full stop does, because a sentence can also break in its middle. A piece that cannot be split and is wider than the
    box stays whole on its own line; a number and its unit that are wider than the box together are split between the two."""
    parts = _FORCED_BREAK.split(paragraph)
    if len(parts) > 1:
        return [line for part in parts for line in break_paragraph(part, max_width_px, measure, break_unit, glue_units)]
    by_word = break_unit == "word"
    limit = max_width_px + _ROUNDING_PX
    if by_word and measure(paragraph.strip()) <= limit:
        return [paragraph.strip()]
    units: list[str] = []
    for unit in _units(paragraph.strip(), by_word, glue_units):
        if measure(unit.rstrip()) <= limit:
            units.append(unit)
            continue
        for word in _units(unit, by_word):
            units.extend(_units(word, False) if by_word and measure(word.rstrip()) > limit else [word])
    units = _hang_separators(units)
    ends = _line_ends(units, lambda piece: measure(piece) <= limit)
    starts, line = [0], ""
    for i, unit in enumerate(units):
        candidate = line + unit
        if line and measure(_drawn(candidate) + ends[i]) > limit:
            starts.append(i)
            line = unit
        else:
            line = candidate

    def lines_from(starts: list[int]) -> list[str]:
        """The drawn lines. Only they lose a separator or get a stop; the element keeps its whole text."""
        lines = ["".join(units[i:j]) for i, j in zip(starts, starts[1:] + [len(units)])]
        return [*(_drawn(line) + ends[j - 1] for line, j in zip(lines, starts[1:])), lines[-1].rstrip()]

    lines = lines_from(starts)
    if len(starts) == 1 or max_width_px <= 0:
        return lines
    refined = lines_from(_refine(units, ends, starts, max_width_px, measure))
    # Pieces are added up to find the breaks; a renderer that kerns can draw a whole line a little wider than that.
    widest = max(limit, *(measure(line) for line in lines))
    return refined if all(measure(line) <= widest for line in refined) else lines


def two_lines(text: str, max_width_px: float, measure) -> str:
    """A title with a line break where its reader pauses: after a comma or colon, else near the middle and not after a word
    that leads into the next. Unchanged when it fits one line, cannot be told on two, or has no spaces to break at."""
    words = text.split(" ")
    if "\n" in text or measure(text) <= max_width_px or len(words) < 3:
        return text
    mixed, ways = any(map(_is_hangul, text)), []
    for i in range(1, len(words)):
        first, second = (measure(" ".join(part)) / max_width_px for part in (words[:i], words[i:]))
        if first <= 1 and second <= 1:
            pause = _pause_cost(words, i, mixed)
            ways.append((pause + (_LOOSE if pause else 0.0) + (first - second) ** 2, i))
    if not ways:
        return text
    best = min(ways)[1]
    return " ".join(words[:best]) + "\n" + " ".join(words[best:])


@dataclass
class Fit:
    """How one text element was laid out."""

    slide_id: str
    element_id: str
    role: str
    asked_font_size_pt: float
    font_size_pt: float
    line_height_px: float
    lines: list[str]
    paragraph_starts: list[int]
    line_widths_px: list[float]
    indent_px: float
    box_width_px: float
    box_height_px: float
    text_height_px: float
    problems: list[str] = field(default_factory=list)   # empty = fits

    @property
    def fits(self) -> bool:
        return not self.problems


def paragraph_gap_px(font_size_pt: float, theme: str) -> float:
    """Space before the 2nd and later bullet paragraphs, in whole points like the line pitch."""
    return round(float(text_layout(theme)["paragraph_gap_em"]) * font_size_pt) / PT_PER_PX


def bullet_indent_px(font_size_pt: float, theme: str) -> float:
    return float(text_layout(theme)["bullet_indent_em"]) * font_size_pt / PT_PER_PX


def line_tops_px(element: TextElement, theme: str) -> list[float]:
    """Top of each line of a fitted element, measured from the top of its box."""
    pitch = line_height_px(element.font_size_pt, theme)
    gap = paragraph_gap_px(element.font_size_pt, theme) if element.bullet else 0.0
    starts = set(element.paragraph_starts)
    tops, y = [], 0.0
    for i in range(len(element.lines)):
        if i > 0 and i in starts:
            y += gap
        tops.append(y)
        y += pitch
    return tops


def _lay_out(element: TextElement, fonts: tuple[str, ...], size_pt: float, theme: str, slide_id: str,
             break_unit: str, glue_units: tuple[str, ...] = ()) -> Fit:
    indent = bullet_indent_px(size_pt, theme) if element.bullet else 0.0
    # PowerPoint draws a line slightly wider or narrower than the font file says (measured, verify.yaml),
    # so lines are broken a little short of the box edge.
    slack = float(verify_settings()["text_placement"]["width_slack_share"])
    available = (element.box.width - indent) * (1 - slack)

    def measure(text: str) -> float:
        return text_width_px(text, fonts, size_pt, element.bold)

    lines: list[str] = []
    starts: list[int] = []
    for paragraph in _FORCED_BREAK.split(element.text):
        starts.append(len(lines))
        broken = break_paragraph(paragraph, available, measure, break_unit, glue_units)
        lines.extend(broken)
    widths = [measure(line) for line in lines]
    pitch = line_height_px(size_pt, theme)
    gaps = (len(starts) - 1) * paragraph_gap_px(size_pt, theme) if element.bullet else 0.0
    height = len(lines) * pitch + gaps

    problems = []
    widest = max(widths, default=0.0)
    if widest > available + _ROUNDING_PX:
        problems.append(f"a word is {widest:.0f} px wide but the box gives {available:.0f} px")
    if height > element.box.height + _ROUNDING_PX:
        problems.append(f"{len(lines)} lines need {height:.0f} px but the box is {element.box.height:.0f} px high")
    return Fit(
        slide_id=slide_id, element_id=element.id, role=element.role,
        asked_font_size_pt=element.font_size_pt, font_size_pt=size_pt, line_height_px=pitch,
        lines=lines, paragraph_starts=starts, line_widths_px=widths, indent_px=indent,
        box_width_px=element.box.width, box_height_px=element.box.height, text_height_px=height,
        problems=problems,
    )


def _sizes_to_try(element: TextElement, theme: str, purpose: str) -> list[float]:
    """The element's size, then smaller ones down to its floor.

    Floor: the size times `min_font_scale`. In a deck made to be presented the floor is also never
    below `presenting_min_pt`, and an exempt role (`exempt_roles`: footers, table cells) or one whose
    theme size is already below that minimum is not shrunk at all.
    """
    limits = config.load_limits()["text_fit"]
    asked = element.font_size_pt
    floor = asked * float(limits["min_font_scale"])
    if purpose == "present":
        presenting_min = float(limits["presenting_min_pt"])
        if element.role in limits["exempt_roles"] or config.font_size(element.role, theme) < presenting_min:
            return [asked]
        floor = max(floor, presenting_min)
    step = float(text_layout(theme)["shrink_step_pt"])
    sizes, size = [asked], asked - step
    while size > floor:
        sizes.append(size)
        size -= step
    if floor < asked:
        sizes.append(floor)
    if element.role in _WHOLE_PIXEL_ROLES:
        # Prefer sizes on both the point and screen pixel grids. At 96 dpi
        # a fractional display em changes glyph outlines in Chromium print
        # (39 pt against 40 pt). Keep the floor.
        sizes = [s for s in sizes[:-1] if (s / PT_PER_PX).is_integer()] + sizes[-1:]
    return [round(s, 2) for s in sizes]      # pptx stores sizes in hundredths of a point


def fit_text(element: TextElement, fonts: tuple[str, ...], theme: str, slide_id: str, *,
             break_unit: str = "word", glue_units: tuple[str, ...] = (), purpose: str = "present") -> Fit:
    """Lay the element out at its size, or at the largest smaller size that fits. The last try is kept."""
    fit = None
    for size in _sizes_to_try(element, theme, purpose):
        fit = _lay_out(element, fonts, size, theme, slide_id, break_unit, glue_units)
        if fit.fits:
            break
    return fit


def settle_footer(slide: Slide, fonts: tuple[str, ...], theme: str, breaks: dict[str, Any],
                  fixed_figures: frozenset[str] = frozenset()) -> None:
    """Give the source line the height its lines need at full size. First down into the free margin; then the footer
    rises, into the space the content leaves above it and, if that is not enough, into the picture: what stands below the
    picture moves up and the picture gets lower. A slide whose content cannot give way stays as it is, and is reported.

    `fixed_figures`: pictures that cannot be drawn at another size."""
    source = next((e for e in slide.elements if isinstance(e, TextElement) and e.role == "source"), None)
    if source is None:
        return
    needed = math.ceil(_lay_out(source, fonts, source.font_size_pt, theme, slide.id, **breaks).text_height_px)
    if needed <= source.box.height:
        return
    rise = max(0, source.box.y + needed - FOOTER_BOTTOM_PX)
    if rise:
        rule = next((e for e in slide.elements if e.id == "footer_rule"), None)
        if rule is None or not _raise_content(slide, rule.box.y - rise - FOOTER_GAP_PX, rule.box.y, fixed_figures):
            return
        rule.box.y -= rise
        source.box.y -= rise
    source.box.height = needed


def _raise_content(slide: Slide, floor: float, rule_y: float, fixed_figures: frozenset[str]) -> bool:
    """Make everything above the footer rule end at `floor`. False, with nothing changed, when that is not possible."""
    content = [e for e in slide.elements if e.box.y + e.box.height <= rule_y]
    over = max((e.box.y + e.box.height for e in content), default=0) - floor
    if over <= 0:
        return True
    figures = [e for e in content if isinstance(e, FigureElement)]
    if not figures:
        return False
    foot = max(e.box.y + e.box.height for e in figures)
    texts = [e for e in content if isinstance(e, TextElement)]
    boxes = {}
    for element in content:
        top, bottom = element.box.y, element.box.y + element.box.height
        if top >= foot:                                                   # below the picture: it moves up with it
            boxes[element.id] = {"y": top - over}
        elif bottom <= foot - over:
            continue
        elif isinstance(element, FigureElement):
            if element.figure_id in fixed_figures or element.box.height - over < FIGURE_KEEPS * element.box.height:
                return False
            boxes[element.id] = {"height": element.box.height - over}
        elif isinstance(element, ShapeElement) and element.box.height > over and not any(
                t.box.y + t.box.height > bottom - over and t.box.y < bottom and t.box.y >= top for t in texts if _over(t, element)):
            boxes[element.id] = {"height": element.box.height - over}      # a panel beside the picture, with room below its text
        elif isinstance(element, ShapeElement) and element.box.height <= 1:
            boxes[element.id] = {"y": top - over}                          # the line that closes such a panel
        else:
            return False
    for element in content:
        if element.id in boxes:
            element.box = element.box.model_copy(update=boxes[element.id])
    return True


def _over(text: TextElement, shape: ShapeElement) -> bool:
    return text.box.x < shape.box.x + shape.box.width and shape.box.x < text.box.x + text.box.width


def fit_deck(deck: DeckSpec, purpose: str = "present",
             fixed_figures: frozenset[str] = frozenset()) -> tuple[DeckSpec, list[Fit]]:
    """A copy of the deck with every text element's lines (and, if shrunk, size) filled in, and the space of a slide
    divided between a long source line and the content above it. A picture may come out lower than it was."""
    fonts = tuple(config.fonts_for(deck.language, deck.theme))
    breaks = line_breaks(deck.language)
    fitted = deck.model_copy(deep=True)
    fits: list[Fit] = []
    for slide in fitted.slides:
        settle_footer(slide, fonts, deck.theme, breaks, fixed_figures)
        for index, element in enumerate(slide.elements):
            if not isinstance(element, TextElement):
                continue
            fit = fit_text(element, fonts, deck.theme, slide.id, **breaks, purpose=purpose)
            missing = missing_characters(element.text, fonts, element.bold)
            if missing:
                fit.problems.append(
                    "characters not in the deck fonts (each viewer picks its own font for them): " + " ".join(missing)
                )
            fits.append(fit)
            slide.elements[index] = element.model_copy(update={
                "font_size_pt": fit.font_size_pt, "lines": fit.lines, "paragraph_starts": fit.paragraph_starts,
            })
    return fitted, fits
