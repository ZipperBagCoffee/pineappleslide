"""What the person gives: the question and the data. Reads the files as they are and says what is in them, for a model
that will decide what to compute.

Raw files are not tidy: notes above the header, an unnamed index column, thousands separators. What can be read safely is
read; what the person wrote around the table is passed on as text, because it often says what the columns mean. Where the rows alone do not
tell which of them holds the titles, the words do: the engine reads it one way, says so, and has the model settle it before anything is
computed (`settle_titles`).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..profile.columns import EXACT_DIGITS
from ..specs import SpecError
from .ask import GaveUp, Model, Unusable, need, prompt, settings

SHOWN_ROWS, SHOWN_NOTES = 4, 12
SHOWN_LINES, BELOW = 12, 6      # of a file whose titles are not certain: this many at least, and so many of its records
SHOWN_VALUES = 8                # different values listed for a text column
WHOLE_ROWS, WHOLE_CHARACTERS = 400, 16_000      # a table of words within this size is a code book or a list of terms: shown whole
TO_SETTLE = ("The file does not tell whether that is right; what the words and the values mean does. Whoever computes with this table settles it first: where it "
             "is to be read the other way, the first lines of the code put titles and rows in their place, and `notes` says so.")
DECIMAL_COMMA = "The file writes decimals with a comma: 1.234,5 was read as 1234.5."
SNIFFED_LINES, HEAD_BYTES = 60, 200_000
BLANKS = ("", "nan", "na", "n/a", "#n/a", "null", "none", "nat", "-", "--", ".", "?")       # among numbers and dates, in any case
_NUMBER = re.compile(r"^\s*[-+]?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?([eE][-+]?\d+)?\s*$")
_COMMA_DECIMAL = re.compile(r"^\s*[-+]?(\d{1,3}(\.\d{3})+|\d+),\d+\s*$")
_POINT_THOUSANDS = re.compile(r"^\s*[-+]?[1-9]\d{0,2}(\.\d{3})+\s*$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}(-\d{2})?([ T]\d{2}:\d{2}.*)?$")
_YEAR = re.compile(r"^\s*(1[5-9]|2[01])\d{2}\s*$")         # may be the title of a column: 2019, 2020
_DATE_AND_TIME = re.compile(r"(?<!\S)(\d{4}-\d{2}-\d{2}) (?=\d{2}:\d{2})")
_QUOTED = re.compile(r'(?<!\S)"[^"]*"(?!\S)')               # a name in quotes holds its spaces: "Ann Lee" 5
_IN_DIGITS = re.compile(r"^[\W\d_]*\d[\W\d_]*$")            # a digit and no letter: 40, $2,000, 40%, 05/01/2024

csv.field_size_limit(2**31 - 1)                             # a cell may hold a long text


@dataclass(frozen=True)
class Layout:
    """Which row of a file holds the titles, or None, on which its records begin, and whether the first column is the one without a title."""

    titles: int | None
    data: int
    first_untitled: bool = False


@dataclass(frozen=True)
class Unsettled:
    """A file whose rows do not tell which of them holds the titles: all of them, how it was read, and what is said about that."""

    rows: list[list]
    layout: Layout
    guesses: list[str]


@dataclass
class Source:
    """One table of the person's data and where it came from."""

    name: str                       # how the code of the model finds it: tables["name"]
    file: str
    table: pd.DataFrame
    notes: list[str] = field(default_factory=list)      # lines of the file outside the table, and after them how it was read
    sheet: str | None = None        # of a workbook, or the name of one of several tables in a json file
    sha256: str = ""
    guessed: list[str] = field(default_factory=list)    # those of the notes that say how it was read where the file itself does not tell
    unsettled: Unsettled | None = field(default=None, repr=False)


@dataclass
class Brief:
    """All a report starts from. Only the question and the data are needed."""

    question: str
    sources: list[Source]
    language: str = "en"
    audience: str = ""
    context: str = ""               # facts, terms or limits the data cannot tell

    def tables(self) -> dict[str, pd.DataFrame]:
        return {source.name: source.table for source in self.sources}

    def words(self) -> dict[str, str]:
        """The parts every prompt repeats."""
        names = settings()["languages"]
        return {"question": self.question, "language": names.get(self.language, self.language),
                "audience": self.audience or settings()["audience"], "context": self.context or "(nothing)"}


def read_sources(paths: list[Path]) -> list[Source]:
    """Every table of every file. Two files with one name are told apart by a number, and the words of a sheet that holds no table,
    such as a title page, go to the first table of its workbook."""
    found: list[Source] = []
    for path in map(Path, paths):
        parts = read_file(path)
        tables = [part for part in parts if len(part.table)]
        if not tables:
            raise SpecError(f"{path.name}: there are no rows below the header")
        tables[0].notes[:0] = [f"sheet {part.sheet} holds no table, only: {' / '.join(part.notes)}" for part in parts if part.notes and part.table.empty]
        for source in tables:
            taken = [other.name for other in found]
            if source.name in taken:
                source.name = next(name for number in range(2, 1000) if (name := f"{source.name}_{number}") not in taken)
            source.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            found.append(source)
    if not found:
        raise SpecError("no data file was given")
    return found


def settle_titles(model: Model, brief: Brief) -> None:
    """Has somebody who understands the words say which line of a file holds the titles, where the lines themselves do not tell. Read the wrong way
    a year is counted as sales, or every number stands under the title beside its own, and nothing that is computed later shows it."""
    for source in brief.sources:
        if source.unsettled:
            try:
                _settle(model, brief, source, source.unsettled)
            except GaveUp:                                  # it stays as the engine read it, and both ways are told
                model.say(f"  which line of {source.file} holds the titles stays open; how it was read is told")


def _settle(model: Model, brief: Brief, source: Source, known: Unsettled) -> None:
    rows, shown = known.rows, known.rows[:max(SHOWN_LINES, known.layout.data + BELOW)]

    def read(answer: dict[str, Any]) -> tuple[Layout, str]:
        titles, data, untitled, why = (need(answer, key, kind) for key, kind in (("titles", int), ("data", int), ("untitled", str), ("why", str)))
        if not (0 <= titles < data <= len(shown) and untitled in ("first", "last", "none")):
            raise Unusable(f"'titles' is the number of a line, or 0 when no line holds titles; 'data' is the number of a line below it, at most {len(shown)}; "
                           "'untitled' is \"first\", \"last\" or \"none\"")
        fewer = titles > 0 and _width(rows[titles - 1]) < max(map(_width, rows[data - 1:]))
        if fewer and untitled == "none":
            raise Unusable(f"line {titles} has fewer cells than the records below it: say in 'untitled' whether the first or the last column is the one without a title")
        return Layout(titles - 1 if titles else None, data - 1, fewer and untitled == "first"), why
    lines = "\n".join(f"{number}: " + " | ".join(str(cell).strip() or "(empty)" for cell in row) for number, row in enumerate(shown, start=1))
    layout, why = model.ask("titles", prompt("titles", question=brief.question, context=brief.words()["context"], file=source.file, lines=lines,
                                             read="\n".join(f"- {guess}" for guess in known.guesses)), read)
    above = layout.data if layout.titles is None else layout.titles
    told = ("No line holds titles; the columns are numbered. " if layout.titles is None else f"The titles were taken from line {layout.titles + 1}"
            + (", and the first column has none. " if layout.first_untitled else ". ")) + why.strip()
    source.table = _table(rows, layout)
    beside = [] if layout.titles is None else rows[layout.titles + 1:layout.data]          # between the titles and the records: their units
    as_it_looks = layout == known.layout and layout.titles is not None and _width(rows[layout.titles]) >= max(map(_width, rows[layout.data:]))
    doubt = [] if as_it_looks else [told]                   # a title for every column, in the line where one looks for them: nobody has to check that
    source.notes = [*_lines([*rows[:above], *beside]), *(note for note in source.notes if note not in (*_lines(rows), *known.guesses)), *doubt]
    source.guessed = [*(guess for guess in source.guessed if guess not in known.guesses), *doubt]
    source.unsettled = None
    model.say(f"  {source.file}: {told}")


def read_file(path: Path, encoding: str | None = None) -> list[Source]:
    """What a file holds, sheet by sheet. A sheet without a table comes with an empty one, and with its words as notes. `encoding`: of a text
    file, where the person names it."""
    if not path.is_file():
        raise SpecError(f"data file not found: {path}")
    if path.stat().st_size == 0:
        raise SpecError(f"{path.name}: the file is empty")
    kind = path.suffix.lower()
    if kind in (".csv", ".tsv", ".txt", ".dat"):
        return [_read_text_table(path, encoding)]
    if kind in (".xlsx", ".xlsm"):
        return _read_book(path)
    if kind == ".json":
        return _read_json(path)
    raise SpecError(f"{path.name}: unsupported data file type {kind!r} (use .csv, .tsv, .txt, .dat, .xlsx or .json)")


def _read_book(path: Path) -> list[Source]:
    try:
        with pd.ExcelFile(path, engine="openpyxl") as book:         # nothing counts as missing yet: "NA" may be a region
            grids = {name: pd.read_excel(book, sheet_name=name, header=None, dtype=object, na_filter=False) for name in book.sheet_names}
    except Exception as error:          # openpyxl raises several unrelated types for a broken workbook
        raise SpecError(f"{path.name}: cannot be opened as an Excel workbook ({error})") from None
    parts = [_from_rows(_held([["" if pd.isna(cell) else cell for cell in row] for row in grid.itertuples(index=False)]),
                        f"{path.stem}:{name}", f"{path.name}, sheet {name}", name) for name, grid in grids.items()]
    if len(tables := [part for part in parts if len(part.table)]) == 1:
        tables[0].name, tables[0].file = path.stem, path.name
    return parts


def _read_json(path: Path) -> list[Source]:
    try:
        data = json.loads(_decoded(path), parse_int=lambda digits: digits if len(digits.lstrip("-")) > EXACT_DIGITS else int(digits))
        tables = ({name: pd.json_normalize(part) for name, part in data.items()}
                  if isinstance(data, dict) and data and all(isinstance(part, list) and part and isinstance(part[0], dict)
                                                             for part in data.values()) else {None: pd.DataFrame(data)})
    except (ValueError, TypeError) as error:
        raise SpecError(f"{path.name}: not a table in json ({error})") from None
    names = {name: path.stem if name is None else f"{path.stem}:{name}" for name in tables}
    if empty := [names[name] for name, table in tables.items() if table.empty]:
        raise SpecError(f"{path.name}: there are no rows in {', '.join(empty)}")
    return [Source(names[name], path.name, _typed(_named(table)), sheet=name) for name, table in tables.items()]


def _named(table: pd.DataFrame) -> pd.DataFrame:
    """The names of rows become a column, and columns without names are numbered, as in a file without a header row."""
    table = table if isinstance(table.index, pd.RangeIndex) else table.reset_index()
    return table.set_axis(_unlike([f"column_{name + 1}" if isinstance(name, int) else str(name).strip() for name in table.columns]), axis=1)


def _unlike(titles: list[str]) -> list[str]:
    """A name for every column, each only once."""
    names: list[str] = []
    for index, title in enumerate(titles, start=1):
        title = title or f"column_{index}"
        while title in names:
            title = f"{title}_{index}"
        names.append(title)
    return names


def _decoded(path: Path, encoding: str | None = None) -> str:
    """The text of a file whatever wrote it: UTF-8, Excel's "Unicode text", or an older Korean or western encoding."""
    raw = path.read_bytes()
    if encoding:
        try:
            return raw.decode(encoding).removeprefix("\ufeff")
        except LookupError:
            raise SpecError(f"{path.name}: unknown encoding {encoding!r}") from None
        except UnicodeDecodeError as error:
            raise SpecError(f"{path.name}: this is not {encoding} text (byte {error.start} cannot be decoded)") from None
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    # A letter of a Korean file is a pair of high bytes; an accented letter of a western file stands alone.
    high = re.findall(rb"[\x80-\xff]+", raw[:HEAD_BYTES])
    korean = 2 * sum(len(run) % 2 == 0 for run in high) > len(high)
    for encoding in ("utf-8-sig", *(("cp949", "cp1252") if korean else ("cp1252", "cp949")), "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if "\0" in text:
        raise SpecError(f"{path.name}: this is not a text file; save it as CSV in UTF-8")
    return text


def _read_text_table(path: Path, encoding: str | None = None) -> Source:
    text = _decoded(path, encoding)
    sample = "\n".join([line for line in text.splitlines() if line.strip()][:SNIFFED_LINES])

    def fit(mark: str) -> tuple[int, int, int]:
        """How many rows this separator cuts into the same number of cells, how many cells come out clean, a number or a date and not
        half a name, and how few begin with a space. A comma or a semicolon may also stand inside a name: "Miami, FL"."""
        rows = list(csv.reader(io.StringIO(sample), delimiter=mark))
        widths = [len(row) for row in rows]
        usual = max(set(widths), key=widths.count, default=1)
        clean = sum(bool(_NUMBER.match(cell) or _COMMA_DECIMAL.match(cell) or _ISO_DATE.match(cell.strip())) for row in rows for cell in row)
        return (widths.count(usual), clean, -sum(cell.startswith(" ") for row in rows for cell in row)) if usual > 1 else (0, 0, 0)
    try:
        mark = "\t" if path.suffix.lower() == ".tsv" and "\t" in sample else max("\t|;,", key=fit)          # as good as each other: a comma is found in names more often
        spaced = _spaced(text) if fit(mark)[0] == 0 else []
        rows = spaced or _held(list(csv.reader(io.StringIO(text), delimiter=mark)))
    except csv.Error as error:
        raise SpecError(f"{path.name}: cannot be read as a table ({error})") from None
    if not rows:
        raise SpecError(f"{path.name}: the file holds no data")
    notes = []
    if _decimal_commas(rows, mark):
        rows = [[cell.replace(".", "").replace(",", ".") if _COMMA_DECIMAL.match(cell) or _POINT_THOUSANDS.match(cell) else cell for cell in row] for row in rows]
        notes.append(DECIMAL_COMMA)
    source = _from_rows(rows, path.stem, path.name, by_r=_shaped_as_by_r(rows) and _quoted_as_by_r(sample, " " if spaced else mark))
    source.notes, source.guessed = source.notes + notes, source.guessed + notes
    return source


def _spaced(text: str) -> list[list[str]]:
    """The rows of a file whose columns are set apart by spaces, as instruments write them: numbers by one or more, words by two
    or more, because a name may hold one. Nothing when the rows are not of one width: such a file is no table of this kind."""
    def cut(line: str) -> list[str]:
        return next(csv.reader([line], delimiter=" ", skipinitialspace=True)) if _QUOTED.search(line) else line.split()
    lines = [line.strip().lstrip("#% ") for line in text.splitlines() if line.strip(" \t#%")]
    joined = [_DATE_AND_TIME.sub(r"\1T", line) for line in lines]
    for lines in ([lines, joined] if joined != lines else [lines]):       # a date and its time are two columns only below two names
        rows = []
        for line in lines:
            cells = cut(line)
            clear = _QUOTED.search(line) or 2 * sum(cell[0] in "+-.0123456789" for cell in cells) > len(cells)
            rows.append(cells if clear else re.split(r"\s{2,}", line))
        widths = [len(row) for row in rows]
        usual = max(set(widths), key=lambda width: (widths.count(width), width), default=1)
        start = widths.index(usual) if rows else 0
        if usual == 1 or any(width != usual for width in widths[start:]):
            continue
        names = cut(lines[start - 1]) if start else []
        if len(names) == usual:                             # short names above the numbers: "t p q"
            rows[start - 1] = names
        elif lines is not joined and joined != lines:
            continue
        elif len(names) == usual - 1 > 1 and _name_rows([row[0] for row in rows[start:]]):        # R gives the names of rows no title
            rows[start - 1] = names
        return rows
    return []


def _held(rows: list[list]) -> list[list]:
    """The rows that hold anything."""
    return [row for row in rows if any(str(cell).strip() for cell in row)]


def _decimal_commas(rows: list[list[str]], mark: str) -> bool:
    """Whether 12,5 means twelve and a half here. 1,200 could be both; it is a decimal in a file whose cells are separated by
    semicolons, as they are where decimals take the comma. A decimal point anywhere (0.5 or 1,234.5) settles it the other way."""
    decimal = [cell for row in rows for cell in row if "," in cell and _COMMA_DECIMAL.match(cell)]
    if not decimal or not (mark == ";" or any(not _NUMBER.match(cell) for cell in decimal)):
        return False
    return not any("." in cell and _NUMBER.match(cell) and not _POINT_THOUSANDS.match(cell) for row in rows for cell in row)


def _name_rows(cells: list) -> bool:
    """Whether the first cells of the rows can be their names, as R writes them: different words, or whole numbers."""
    cells = [str(cell).strip() for cell in cells]
    return len(set(cells)) == len(cells) and all(cell.isdigit() or not _NUMBER.match(cell) for cell in cells)


def _first_row(first: list, body: list[list]) -> str:
    """What the first full row of a table can be. "titles": a word or a date stands over numbers. "years": they stand over other
    numbers. "year": one of them could also be a measurement, and so could several over numbers that look like years. Beside a name they are taken
    for titles in any order, for amounts look like years more often than all titles of a table do. Numbers that go "up", such as 1, 2, 3, may
    be titles too. "data": a number, a date or a word for "missing" stands where no title would say it. With nothing but "words" the cells do
    not tell."""
    over = []
    for column, cell in enumerate(str(cell).strip() for cell in first):
        below = [text for row in body[:SNIFFED_LINES] if column < len(row) and (text := str(row[column]).strip()).lower() not in BLANKS]
        dated = all(_ISO_DATE.match(text) and not _NUMBER.match(text) for text in below)
        if below and cell and (dated or all(_NUMBER.match(text) for text in below)):
            over.append((cell, dated, bool(_ISO_DATE.match(cell) and not _NUMBER.match(cell)), all(map(_YEAR.match, below))))
    if any(not _NUMBER.match(cell) and cell.lower() not in BLANKS and not (date and dated) for cell, dated, date, _years in over):
        return "titles"
    numbers = [cell for cell, _dated, date, _years in over if not date and cell.lower() not in BLANKS]
    if over and len(numbers) < len(over):
        return "data"
    sizes, yearly = [float(cell.replace(",", "")) for cell in numbers], bool(numbers) and all(map(_YEAR.match, numbers))
    if yearly and not all(years for *_rest, years in over):
        return "years" if len(numbers) > 1 else "year"
    if yearly and not _NUMBER.match(str(first[0]).strip()):
        return "year"
    steps = [b - a for a, b in zip(sizes, sizes[1:])]
    return "words" if not sizes else "up" if steps and (min(steps) > 0 or yearly and max(steps) < 0) else "data"


def _periods(row: list, body: list[list]) -> bool:
    """Whether the numbers of a row can be those of months above amounts, 1, 2, 3 or 12, 11 or 12, 1: behind a word, one after the other. Two of them stand so in
    many a record, such as the score 1, 2, and are asked about only over numbers mostly larger than the twelve months there are."""
    cells = [str(cell).strip() for cell in row]
    behind = [cell for cell in cells[1:] if cell]
    if not cells[0] or _NUMBER.match(cells[0]) or len(behind) < 2 or not all(cell.isdecimal() and 1 <= int(cell) <= 12 for cell in behind):
        return False
    below = sorted(abs(float(str(cell).replace(",", ""))) for line in body[:SNIFFED_LINES] for cell in line[1:] if _NUMBER.match(str(cell)))
    return {(int(b) - int(a)) % 12 for a, b in zip(behind, behind[1:])} in ({1}, {11}) and bool(below) and (len(behind) > 2 or below[len(below) // 2] > 12)


def _short_above(rows: list[list], widths: list[int], start: int, usual: int) -> int | None:
    """The row of words above the first full one that has one cell fewer. R writes the header so, without a title for the names of the
    rows, and so it is where nobody gave the remarks beside a table a title. Rows of data that end in a blank may stand between."""
    for index in range(start - 1, -1, -1):
        if widths[index] != usual - 1:
            break
        if not any(_NUMBER.match(cell) or _ISO_DATE.match(cell.strip()) for cell in map(str, rows[index])):
            return index
    return None


def _shaped_as_by_r(rows: list[list]) -> bool:
    """Whether every row below the first has one cell more, blank or not, and begins with a name of its own, as R writes the names of rows.
    Where that last cell is blank in all of them, the rows only end with a separator."""
    return ({len(row) for row in rows[1:]} == {len(rows[0]) + 1} and _name_rows([row[0] for row in rows[1:]])
            and any(str(row[-1]).strip() for row in rows[1:]))


def _quoted_as_by_r(text: str, mark: str) -> bool:
    """Whether the quotation marks stand where R sets them: around every title, every name of a row, and a column of words from top to
    bottom, but not around numbers or a missing NA. Where everything stands in quotes and some of it is written in digits, whatever
    wrote the file quotes all there is, and its marks do not tell where the titles belong."""
    ends = "\n" + re.escape(mark)
    cell = re.compile(rf'(?<![^{ends}])"((?:[^"]|"")*)(?:"|\Z)')
    marked = cell.sub(lambda found: '"' + re.sub(f"[{ends}]", "", found[1]), text)         # one mark stays, in front of each cell that stood in two
    rows = [line.split(None if mark == " " else mark) for line in marked.split("\n") if line.strip(f'" {mark}')]
    if len(rows) < 2:                                       # sixty lines of bare separators, and the table after them: nothing speaks for R
        return False
    names, *columns = zip_longest(*rows[1:], fillvalue="")

    def quoted(cells: tuple | list) -> set[bool]:
        return {cell.startswith('"') for cell in cells if cell.strip('" ').lower() not in BLANKS}
    if False in quoted(rows[0]) | quoted(names) or any(len(quoted(column)) == 2 for column in columns):
        return False
    held = [cell for column in columns for cell in column if cell.strip()]
    in_digits = any(kind.match(cell[1:]) for cell in held for kind in (_NUMBER, _ISO_DATE, _IN_DIGITS))
    return not in_digits or any(not cell.startswith('"') for cell in held)


def _lines(rows: list[list]) -> list[str]:
    return [" ".join(str(cell).strip() for cell in row if str(cell).strip()) for row in rows]


def _width(row: list) -> int:
    """How many cells a row has up to the last one that holds anything."""
    return max((index + 1 for index, cell in enumerate(row) if str(cell).strip()), default=0)


def _table(rows: list[list], layout: Layout) -> pd.DataFrame:
    """The records under their titles. A column without a title is numbered, and one that holds nothing either is left out."""
    header = [] if layout.titles is None else [*([""] if layout.first_untitled else []), *(str(cell).strip() for cell in rows[layout.titles])]
    body = rows[layout.data:]
    wide = max(len(header), max(len(row) for row in body))
    names = _unlike(header + [""] * (wide - len(header)))
    cells = pd.DataFrame([list(row) + [""] * (wide - len(row)) for row in body], columns=names, dtype=object)
    empty = [column for column in names if column.startswith("column_") and (cells[column].astype(str).str.strip() == "").all()]
    return _typed(cells.drop(columns=empty))


def _from_rows(rows: list[list], name: str, file: str, sheet: str | None = None, by_r: bool = False) -> Source:
    """The table among the rows of a file: it starts at the first row as wide as most of them. What stands above is a note. `by_r`: its shape
    and its quotation marks are those of R. That is settled before anything is made of what its first record looks like."""
    widths = [len(row) if by_r else _width(row) for row in rows]
    usual = sorted(widths, reverse=True)[(len(widths) - 1) // 2] if rows else 0        # reached by half of all rows; blank cells at the end shorten a row
    start = next((index for index, width in enumerate(widths) if width >= usual), 0)
    lines = _lines(rows)
    if not (body := rows[start + 1:]) and not (by_r and any(map(_NUMBER.match, map(str, rows[start])))):        # R writes its short header above a single row too
        return Source(name, file, pd.DataFrame(), lines, sheet)
    named = not str(rows[start][0]).strip() and any(str(row[0]).strip() for row in body)       # only the column of names has no title: "", 2019, 2020
    holds, above = "titles" if named else _first_row(rows[start], body), 0 if by_r else _short_above(rows, widths, start, usual)
    if above is not None and above < start - 1:             # rows of data stand before it already
        holds = "data"
    short = above is not None and (holds in ("data", "up") or by_r and holds != "titles")
    bare = not named and not short and (holds == "data" or all(_NUMBER.match(cell) or _ISO_DATE.match(cell) for cell in map(str, rows[start]) if cell.strip()))
    other = " | ".join(str(cell).strip() for cell in rows[start])
    start = above if short else start
    header, body, guessed, first = rows[start], rows[start + 1:], [], False
    if bare:
        guessed.append("The file has no header row; the columns are numbered.")
    elif (titled := _width(header)) < (wide := max(map(_width, body))) or {len(row) for row in body} == {len(header) + 1}:         # nothing says which title is missing; R and pandas take the first
        names = _name_rows([row[0] for row in body])
        first = names and all(width >= usual > titled for width in widths[start + 1:])        # a blank at the end stands where nobody wrote a remark
        guessed.append(f"The header has {f'{wide - titled} titles' if wide > titled + 1 else 'one title'} fewer than there are columns; the {'first' if first else 'last'} "
                       f"column was taken as the one without."
                       + (" If it is the last one, a column of remarks, every title belongs one column further left." if first else
                          " If it is the first one, as where R writes the names of rows, every title belongs one column further right." if names else ""))
    if short and holds != "data":
        guessed.append(f"If the line above the table, {lines[above]}, is only a remark, the header is its first row: {other}.")
    elif above is not None and not short and not bare and holds != "titles":
        guessed.append(f"If the line above the header, {lines[above]}, holds the titles, as R writes them, the row taken as the header is the first row of data: {other}.")
    elif holds in ("up", "year") and not short and not bare:
        guessed.append(f"If the numbers in the row taken as the header are measurements, the file has no header and that is its first row of data: {other}.")
    if not (short or bare or by_r) and (above is None or holds in ("titles", "words")):       # a division may stand over a caption over the titles
        told = [" | ".join(str(cell).strip() for cell in row) for row in body[:2]]
        if len(body) > 1 and (_first_row(body[0], body[1:]) in ("titles", "years", "year") or _periods(body[0], body[1:])):
            guessed.append(f"If the row taken as the header is only a remark above the table, the line below it holds the titles: {told[0]}.")
        elif len(body) > 2 and _first_row(body[1], body[2:]) == "titles":            # units, and the titles over them
            guessed.append(f"Words stand over numbers in the second line below the row taken as the header: {told[1]}. If they are units, the records begin below them, and the "
                           f"line above them may hold the titles: {told[0]}.")
    layout = Layout(None, start) if bare else Layout(start, start + 1, first)
    titles = [] if bare else [title for cell in header if (title := str(cell).strip())]
    twice = [f"More than one column is titled {title}; those after the first carry the number of their place behind it." for title in dict.fromkeys(titles) if titles.count(title) > 1]
    return Source(name, file, _table(rows, layout), [*lines[:start], *guessed, *twice], sheet, guessed=[*guessed, *twice], unsettled=Unsettled(rows, layout, guessed) if guessed else None)


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    """Numbers and dates where a whole column holds them; everything else stays text. A word such as NA means "missing" only among
    numbers and dates: in a column of names it may be one."""
    typed = {}
    for name in frame.columns:
        column = frame[name]
        if column.dtype != object and not pd.api.types.is_string_dtype(column):
            typed[name] = column
            continue
        text = column.map(lambda cell: "" if pd.api.types.is_scalar(cell) and pd.isna(cell) else str(cell).strip()).astype(object)
        empty, blank = text == "", text.str.lower().isin(BLANKS)
        held, cells = text[~blank], column[~blank]
        typed[name] = text.where(~empty, None)
        if held.empty:
            continue
        if cells.map(lambda cell: isinstance(cell, bool)).all():
            typed[name] = column.where(~blank).astype("boolean")
        elif held.str.match(_NUMBER).all() and not held.str.match(r"^0\d").any():
            plain = text.where(~blank, np.nan).str.replace(",", "", regex=False)
            if not plain[~blank].str.match(rf"^[-+]?\d{{{EXACT_DIGITS + 1},}}$").any():       # longer ones are names: neither Excel nor a decimal holds them
                typed[name] = pd.to_numeric(plain)
        elif held.str.match(_ISO_DATE).all() or cells.map(lambda cell: hasattr(cell, "isoformat")).all():
            dates = _dates(text.where(~blank, None))
            typed[name] = typed[name] if dates is None else dates
    return pd.DataFrame(typed)


def _dates(text: pd.Series) -> pd.Series | None:
    """The column as dates, or None when that would lose something: a day that does not exist, or the clocks of several places."""
    try:
        dates = pd.to_datetime(text, errors="coerce", format="ISO8601")
    except ValueError:                                      # several offsets from UTC in one column
        return None
    return dates if (dates.isna() == text.isna()).all() else None


def describe(sources: list[Source]) -> str:
    """The tables in words: size, what stands above them, every column with its range or values, and the first rows."""
    return "\n\n".join(_describe(source) for source in sources)


def _describe(source: Source) -> str:
    frame = source.table
    lines = [f'tables["{source.name}"]   file {source.file}, {len(frame):,} rows, {len(frame.columns)} columns']
    lines += [f"  note in the file: {note[:400]}" for note in [note for note in source.notes if note not in source.guessed][:SHOWN_NOTES]]
    lines += [f"  how it was read: {guess}" for guess in source.guessed]
    if source.guessed and (source.unsettled or DECIMAL_COMMA in source.guessed):
        lines.append(f"  {TO_SETTLE}")
    for name in frame.columns:
        lines.append(f"  - {name!r}: {_describe_column(frame[name])}")
    rows = frame.head(SHOWN_ROWS).to_csv(index=False)
    if len(frame) <= WHOLE_ROWS and not any(pd.api.types.is_numeric_dtype(frame[name]) for name in frame.columns):
        whole = frame.to_csv(index=False)
        rows = whole if len(whole) <= WHOLE_CHARACTERS else rows
    lines.append("  first rows:" if len(rows.splitlines()) <= SHOWN_ROWS + 1 < len(frame) + 1 else "  all rows:")
    lines += ["    " + row for row in rows.splitlines()]
    return "\n".join(lines)


def _describe_column(column: pd.Series) -> str:
    held, missing = column.dropna(), int(column.isna().sum())
    gap = f", {missing:,} missing" if missing else ""
    if held.empty:
        return "empty"
    different = held.nunique()
    if pd.api.types.is_bool_dtype(held):
        return f"yes/no, {int(held.sum()):,} yes{gap}"
    if pd.api.types.is_numeric_dtype(held):
        middle = "" if different == 1 else f", median {held.median():.6g}, mean {held.mean():.6g}"
        few = f", values {', '.join(f'{value:.6g}' for value in sorted(held.unique()))}" if 1 < different <= SHOWN_VALUES else ""
        order = ", rises row by row" if different == len(held) > 2 and held.is_monotonic_increasing else ""
        return f"number, {held.min():.6g} to {held.max():.6g}{middle}, {different:,} different{few}{order}{gap}"
    if pd.api.types.is_datetime64_any_dtype(held):
        return f"date, {held.min()} to {held.max()}, {different:,} different{gap}"
    most = held.astype(str).value_counts()
    shown = "; ".join(f"{str(value)[:60]!r} x{count:,}" for value, count in most.head(SHOWN_VALUES).items())
    return f"text, {different:,} different: {shown}{' ...' if different > SHOWN_VALUES else ''}{gap}"
