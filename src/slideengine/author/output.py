"""Writes a finished report: the deck in three formats, the data behind it, the script that draws its pictures, the record.

The pictures of the deck are the ones make_charts.py draws from deck_data.xlsx. That script carries the code of every
picture, so whoever opens it can see and change how each one was made.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import io
import json
import pprint
import re
import shutil
import tempfile
import time
import tokenize
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from importlib import metadata
from itertools import count, zip_longest
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pandas as pd
import xlsxwriter

from .. import __version__, config
from ..draw import kit
from ..question.llm import RECORD_SUBDIR
from ..render import html, pdf, pptx, script, textfit, xlsx
from ..render.export import BUNDLE_DIR, RECORD_DIR, Attention, ExportResult
from ..specs import DeckSpec, FigureElement, SpecError, dump_spec_file
from ..verify import parity, rerun, shots
from . import sandbox
from .analysis import check_again
from .ask import Unusable, settings
from .evidence import BASES, Evidence, Known, Table, differences, fill, read_evidence, told_by_tables
from .figures import Picture, measured, picture_style
from .pages import build_deck
from .standalone import (analysed, chosen_digits, fact_text, kinds_of, number_text, plain, printed, read_facts, read_given, read_table, said_of, shaped, usual_digits,
                         with_unit, written)
from .story import NAME, PictureBlock, Story, TableBlock, read_story, story_problems, unit_problems
from .turns import alone

BUNDLE_FILE = "authored.json"
ANALYSIS_NAME = "analysis.py"
ANALYSIS_DIR = "analysis"                   # inside the record: the code that worked out the numbers, with its data
SUMMARY_NAME = "summary.md"                 # inside the record: the answer, what it rests on and what to check
ASKED_NAME = "asked.json"                   # inside the record: what was asked, and from which data
BESIDE = "unfinished_files"                 # where the files of a report lie until all of them are written and checked
MOVES, MOVED = "slideengine_moves.txt", "slideengine_moved.txt"     # inside that: what has changed places so far, and the same when all of it has
OURS = "What slideengine has moved in the folder above this one. It is needed to put things back when a run was stopped."      # their first line: whose folder it is one sees by it
RECALLED = "Not from this data, recalled and not looked up"
SUMMARY = ("Answer", "What the answer hangs on", "Data", "Assumed, not measured", RECALLED, "Where a number comes from", "Numbers worked out while drawing", "What could be wrong", "To look at",
           "How it was made")               # the parts of the summary, in their order
BUNDLE_VERSION = 1
READ_AS = "how it was read"                 # of a source, where the file itself does not tell which way is right
_DESCRIPTION = ".//{http://purl.org/dc/elements/1.1/}description"        # of an svg file: the words of the picture


@dataclass
class Report:
    """Everything a report is made of. Writing it needs no model."""

    question: str
    language: str
    story: Story
    evidence: Evidence
    pictures: dict[str, Picture]
    sources: list[dict[str, Any]] = field(default_factory=list)     # file, table, rows, columns, sha256
    analysis: str = ""                                              # the code that worked out the facts and tables
    known: Known = field(default_factory=Known)                     # digits its texts may repeat, because they name something
    left: list[str] = field(default_factory=list)                   # what the last readers of the pages still objected to

    def deck(self) -> DeckSpec:
        deck, sizes, wrong = build_deck(self.story, self.evidence, self.language)
        if wrong:
            raise SpecError("the pages do not fit: " + "; ".join(f"{page}: {line}" for page, lines in wrong.items() for line in lines))
        if changed := [name for name, size in sizes.items() if tuple(self.pictures[name].size) != size]:
            raise SpecError(f"pictures drawn for another size: {', '.join(changed)}")
        return deck


# ---------------------------------------------------------------- the bundle: a report as one file

def save_bundle(report: Report, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    tables = {}
    for table in report.evidence.tables.values():
        frame = table.frame
        rows = [[None if pd.isna(value) else value.isoformat() if hasattr(value, "isoformat") else value for value in row]
                for row in frame.astype(object).itertuples(index=False, name=None)]
        tables[table.name] = {"means": table.means, "about": table.columns, "columns": list(frame.columns), "kinds": kinds_of(frame), "rows": rows}
    data = {"bundle_version": BUNDLE_VERSION, "question": report.question, "language": report.language, "sources": report.sources,
            "story": report.story.model_dump(exclude_none=True), "facts": [asdict(fact) for fact in report.evidence.facts.values()],
            "notes": report.evidence.notes, "tables": tables, "known": report.known.as_lists(), "analysis": report.analysis, "left": report.left,
            "pictures": [{"name": picture.name, "size": list(picture.size), "idea": picture.idea, "code": picture.code} for picture in report.pictures.values()]}
    path = folder / BUNDLE_FILE
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    return path


def load_bundle(folder: Path) -> Report:
    """A bundle may have been edited or come from somebody else, so its numbers, its texts and its code are checked again, and its
    pictures are drawn and measured again: whoever changed one may have used other numbers or placed its words badly."""
    path = Path(folder) / BUNDLE_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["bundle_version"] != BUNDLE_VERSION:
            raise SpecError(f"{path}: bundle version {data['bundle_version']} is not {BUNDLE_VERSION}")
        evidence, wrong = read_evidence({"facts": {fact["name"]: fact for fact in data["facts"]}, "notes": data["notes"], "tables": {
            name: {**table, "about": {"means": table["means"], "columns": table["about"]}} for name, table in data["tables"].items()}})
        pictures = {item["name"]: Picture(item["name"], item["code"], tuple(item["size"]), item["idea"]) for item in data["pictures"]}
        report = Report(data["question"], data["language"], read_story(data["story"]), evidence, pictures, data["sources"], data["analysis"],
                        Known.from_lists(data["known"]), data["left"])
    except (OSError, ValueError, KeyError, TypeError, Unusable) as error:
        raise SpecError(f"{path}: not a report this engine wrote ({type(error).__name__}: {error})") from None
    wrong += story_problems(report.story, evidence, report.known, whole=False)
    wrong += [f"there is no drawing of picture {picture.name}" for _, picture in report.story.pictures() if picture.name not in pictures]
    if wrong:
        raise SpecError(f"{path}: " + "; ".join(wrong))
    for what, code, entry in [("the analysis", report.analysis, "analyse"), *((f"picture {picture.name}", picture.code, "picture") for picture in pictures.values())]:
        if problems := sandbox.problems_in(code, entry):    # the analysis goes with the report as a script for whoever wants to run it
            raise SpecError(f"{path}: the code of {what} may not run: {'; '.join(problems)}")
    report.pictures = _drawn_again(report)
    if failed := [f"{picture.name}: {picture.error}" for picture in report.pictures.values() if picture.error]:
        raise SpecError(f"{path}: these pictures cannot be drawn: " + "; ".join(failed))
    return report


def _drawn_again(report: Report) -> dict[str, Picture]:
    """Its pictures as they are now, without the drawings themselves: `look_at` makes those when somebody looks."""
    with tempfile.TemporaryDirectory(prefix="slideengine-look-") as folder:
        return {picture.name: replace(picture, path=None) for picture in _drawn(report, Path(folder), list(report.pictures.values()))}


def _drawn(report: Report, folder: Path, pictures: list[Picture]) -> list[Picture]:
    with ThreadPoolExecutor(settings()["parallel"]) as pool:
        return list(pool.map(lambda picture: measured(picture.name, picture.code, picture.idea, picture.size, report.evidence, report.known, report.language,
                                                      folder / f"{picture.name}.png"), pictures))


# ---------------------------------------------------------------- make_charts.py

_SCRIPT = '''

# ---------------------------------------------------------------- the data of the pictures

import decimal
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd


{reading}


# ---------------------------------------------------------------- this deck

DATA_FILE = {data_name!r}
OUTPUT_DIR = {figures_dir!r}
DPI = {dpi}

# Fonts and colors of every picture, and the pictograms they use (see `Kit.icon`).
STYLE = {style}

# The rows of each sheet and what its columns hold, so that a label such as "001" stays text and 2.0 stays a decimal number.
SHEETS = {sheets}


{pictures}


# name, function, width and height in slide pixels
PICTURES = [
{listed}
]


def main():
    sys.stdout.reconfigure(errors="backslashreplace")
    here = Path(__file__).resolve().parent
    if not (here / DATA_FILE).is_file():
        raise SystemExit("%s not found next to this script (%s)" % (DATA_FILE, here))
    out = here / OUTPUT_DIR
    out.mkdir(exist_ok=True)
    with pd.ExcelFile(here / DATA_FILE, engine="openpyxl") as book:
        facts = read_facts(book)
        tables = {{name: read_table(book, name, rows, kinds) for name, (rows, kinds) in SHEETS.items()}}
    for name, function, size in PICTURES:
        pd.reset_option("display")
        with np.printoptions(), np.errstate(), decimal.localcontext():          # what one picture sets in the libraries must not reach the next
            save_picture(draw_picture(function(), tables, facts, STYLE, size), out / name, DPI)
        print("drew %s/%s.png and .svg" % (OUTPUT_DIR, name))


if __name__ == "__main__":
    main()
'''


def build_script(report: Report) -> str:
    homes = {picture.name: page for page, picture in report.story.pictures()}
    parts, listed = [], []
    for name in homes:
        picture = report.pictures[name]
        title = " ".join(fill(homes[name].title, report.evidence).text.split())
        parts.append(f"# {title}\n" + wrapped(f"picture_{name}", picture.code, " ".join(picture.idea.split()).replace("\\", "/").replace('"', "'")))
        listed.append(f"    ({name!r}, picture_{name}, ({picture.size[0]}, {picture.size[1]})),")
    packages = sorted({"scipy"} & {part for name in homes for part in _top_modules(report.pictures[name].code)})
    header = _header(["numpy", "pandas", "matplotlib", "openpyxl", *packages], [
        f"Redraws the pictures of this deck from {script.DATA_NAME} (same folder) into {script.FIGURES_DIR}/.",
        f"Run:  python {script.SCRIPT_NAME}      (or: uv run {script.SCRIPT_NAME}, which installs the versions above)",
        "Every picture has a function of its own below; `Kit` holds the drawing tools they share."])
    style = picture_style(report.language)
    icons = {icon for name in homes for icon in report.pictures[name].used["icons"]}
    style["icons"] = {name: parts for name, parts in style["icons"].items() if name in icons}
    return header + inspect.getsource(kit).rstrip("\n") + _SCRIPT.format(
        data_name=script.DATA_NAME, figures_dir=script.FIGURES_DIR, dpi=int(config.load_theme("default")["figure"]["dpi"]),
        reading="\n\n\n".join(inspect.getsource(part).rstrip() for part in (shaped, read_table, read_facts)),
        style=pprint.pformat(style, width=130, sort_dicts=False),
        sheets=pprint.pformat({table.name: (len(table.frame), kinds_of(table.frame)) for table in report.evidence.tables.values()}, width=130, sort_dicts=False),
        pictures="\n\n\n".join(parts), listed="\n".join(listed))


def _header(packages: list[str], lines: list[str]) -> str:
    """PEP 723 block pinning the versions installed right now, then what the script is for."""
    import sys
    pins = ", ".join(f'"{name}=={metadata.version(name)}"' for name in packages)
    return (f'# /// script\n# requires-python = ">={sys.version_info.major}.{sys.version_info.minor}"\n# dependencies = [{pins}]\n# ///\n#\n'
            + "".join(f"# {line}\n" for line in lines) + "\n")


def _top_modules(code: str) -> set[str]:
    return {path.split(".")[0] for path in sandbox._imports(code)}


def _indented(code: str) -> str:
    """The code four spaces further in. Lines inside a text that runs over several lines keep their place."""
    inside: set[int] = set()
    opened: list[int] = []
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.STRING:
            inside.update(range(token.start[0] + 1, token.end[0] + 1))
        elif token.type == tokenize.FSTRING_START:
            opened.append(token.start[0])
        elif token.type == tokenize.FSTRING_END:
            inside.update(range(opened.pop() + 1, token.end[0] + 1))
    return "\n".join(line if number in inside or not line.strip() else "    " + line for number, line in enumerate(code.strip("\n").splitlines(), start=1 + len(code) - len(code.lstrip("\n"))))


def wrapped(name: str, code: str, says: str) -> str:
    """The code of one picture as the body of a function, so that names of different pictures cannot meet. The result is checked to be the
    same program."""
    whole = f'def {name}():\n    """{says}"""\n{_indented(code)}\n\n    return picture'
    made = ast.parse(whole).body[0]
    if [ast.dump(node) for node in made.body[1:-1]] != [ast.dump(node) for node in ast.parse(code).body]:
        raise SpecError(f"the code of {name} cannot be placed in {script.SCRIPT_NAME} without changing it")
    return whole


# ---------------------------------------------------------------- deck_data.xlsx

def write_workbook(report: Report, path: Path) -> None:
    """Index, Tables, Facts and Sources tell what is there; then one sheet per table, starting at A1 as make_charts.py reads it."""
    evidence, slides = report.evidence, {page.id: f"S{number:02d}" for number, page in enumerate(report.story.pages, start=2)}
    used: dict[str, list[str]] = {}
    drawn_from: dict[str, list[str]] = {}                   # the picture or the table on the slide takes the number from a table, not from the fact
    noted: dict[str, list[str]] = {}                        # who only sees the slides does not find these
    shown = {slides[page.id]: [(block.table, {column.column: column.unit for column in block.columns}, block.rows) for block in page.blocks() if isinstance(block, TableBlock)] for page in report.story.pages}
    for slide in report.deck().slides:
        pictures = [report.pictures[element.figure_id] for element in slide.elements if isinstance(element, FigureElement)]
        here = {name for picture in pictures for name in picture.used["facts"]} | {name for element in slide.elements for name in getattr(element, "fact_ids", [])}
        cells = [element.text for element in slide.elements if getattr(element, "role", "") == "table_cell"]
        there = {name for texts, tables, code in [(cells, shown.get(slide.id, []), ""), *((picture.labels, [(name, None, None) for name in picture.used["tables"]], picture.code) for picture in pictures)]
                 for name in told_by_tables(texts, tables, evidence, code)}
        for name in sorted({*here, *there, *slide.fact_ids}):
            (used if name in here else drawn_from if name in there else noted).setdefault(name, []).append(slide.id)
    drawn = []
    for page in report.story.pages:
        where = {"slide": slides[page.id], "slide title": fill(page.title, evidence).text}
        for block in page.blocks():
            if isinstance(block, TableBlock):
                drawn.append({"picture": "(a table)", **where, "what it shows": evidence.tables[block.table].means, "tables": block.table})
            elif isinstance(block, PictureBlock):
                picture = report.pictures[block.name]
                drawn.append({"picture": block.name, **where, "what it shows": fill(block.shows, evidence).text, "tables": ", ".join(picture.used["tables"]), "facts": ", ".join(picture.used["facts"]),
                              "forms that were weighed": "\n".join(f"{fill(option.form, evidence).text}: {fill(option.why, evidence).text}" for option in block.options),
                              "numbers worked out while drawing": "; ".join(picture.unbacked)})
    pictures = pd.DataFrame(drawn, columns=["picture", "slide", "slide title", "what it shows", "tables", "facts", "forms that were weighed", "numbers worked out while drawing"])
    meanings = pd.DataFrame([{"sheet": table.name, "column": column, "holds": table.columns.get(column, ""), "sheet means": table.means if first == 0 else ""}
                             for table in evidence.tables.values() for first, column in enumerate(table.frame.columns)], columns=["sheet", "column", "holds", "sheet means"])
    facts = pd.DataFrame([{"name": fact.name, "value": fact.value, "unit": fact.unit, "written": fact.text, "number": fact.number, "means": fact.means,
                           "basis": BASES.get(fact.basis, fact.basis), "used on": ", ".join(used.get(fact.name, [])),
                           "same number from a table on": ", ".join(drawn_from.get(fact.name, [])), "only in the notes of": ", ".join(noted.get(fact.name, []))}
                          for fact in evidence.facts.values()])
    book = xlsxwriter.Workbook(str(path), {"default_format_properties": {"font_name": xlsx.FONT, "font_size": 10}, "strings_to_formulas": False,
                                           "strings_to_numbers": False, "strings_to_urls": False})
    try:
        formats = {"header": book.add_format({"bold": True, "bottom": 1}), "date": book.add_format({"num_format": "yyyy-mm-dd"}),
                   "datetime": book.add_format({"num_format": "yyyy-mm-dd hh:mm"})}
        book.set_properties({"title": fill(report.story.title, evidence).text})
        for name, frame in (("Index", pictures), ("Tables", meanings), ("Facts", facts), ("Sources", pd.DataFrame(report.sources))):
            xlsx._write_table(book, book.add_worksheet(name), frame, formats)
        for table in evidence.tables.values():
            frame = table.frame.copy()
            for column, kind in kinds_of(frame).items():
                if kind == "date":                          # as text: Excel has no dates before 1900 and cuts off fractions of a second
                    frame[column] = frame[column].map(lambda value: None if pd.isna(value) else value.isoformat()).astype(object)
            xlsx._write_table(book, book.add_worksheet(table.name), frame.astype(object).where(frame.notna(), None), formats)
    finally:
        book.close()


def check_workbook(report: Report, path: Path) -> dict[str, list[str]]:
    """Whether make_charts.py finds in the workbook exactly what the pictures were drawn from when they were judged."""
    with pd.ExcelFile(path, engine="openpyxl") as book:
        read = Evidence(read_facts(book), {table.name: Table(table.name, read_table(book, table.name, len(table.frame), kinds_of(table.frame)), "")
                                           for table in report.evidence.tables.values()})
    return {"failures": [f"read back from {path.name}, {line}" for line in differences(report.evidence, read, exact=True)]}


def check_drawn(report: Report, figures: Path) -> dict[str, list[str]]:
    """Whether the pictures in the files say what the judged versions said. Those were drawn one by one from the results of the analysis,
    these one after the other from the workbook."""
    failures = []
    for picture in report.pictures.values():
        judged, drawn = picture.words, ElementTree.parse(figures / f"{picture.name}.svg").findtext(_DESCRIPTION) or ""
        if judged != drawn:
            pair = next(pair for pair in zip_longest(judged.split("\n"), drawn.split("\n"), fillvalue="") if pair[0] != pair[1])
            failures.append(f"picture {picture.name} says {pair[1]!r} where the version that was judged says {pair[0]!r}")
    return {"failures": failures}


# ---------------------------------------------------------------- the code behind the numbers

_ANALYSIS_MAIN = '''


# ---------------------------------------------------------------- run it on the data

def __run():
    """Reads the data and prints the numbers. All it needs is inside, and its own name is one the analysis cannot have, so that nothing
    here takes the place of something above."""
    import copy
    import json
    import math
    import re
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd

{helpers}

    sys.stdout.reconfigure(errors="backslashreplace")
    result = analysed(globals(), read_given(Path(__file__).resolve().parent / "data"))
    for name, fact in plain(result["facts"]).items():
        fact = fact if isinstance(fact, dict) else {{"value": fact}}
        value, unit, text = said_of(fact)
        print("%-32s %-18s %s" % (name, written(value, unit, fact.get("digits"), text), printed(fact.get("means") or "")))


if __name__ == "__main__":
    __run()
'''


def keep_given(tables: dict[str, pd.DataFrame], folder: Path) -> dict[str, pd.DataFrame]:
    """Writes the tables the analysis is given into the record and returns them as analysis.py will read them there, so that the
    numbers of the report and the numbers of that script come from the same input."""
    data = folder / "data"
    data.mkdir(parents=True, exist_ok=True)
    about = {}
    for number, (name, table) in enumerate(tables.items(), start=1):
        table.to_csv(data / f"table_{number}.csv", index=False, encoding="utf-8")
        about[name] = {"file": f"table_{number}.csv", "columns": kinds_of(table)}
    (data / "tables.json").write_text(json.dumps(about, ensure_ascii=False, indent=1), encoding="utf-8")
    return read_given(data)


def write_analysis(code: str, folder: Path) -> None:
    """The analysis as a script of its own, beside the data it was given: every number can be worked out again."""
    names = {"sklearn": "scikit-learn"}
    packages = sorted({names.get(name, name) for name in {"numpy", "pandas", "scipy", "statsmodels", "sklearn"} & (_top_modules(code) | {"numpy", "pandas"})})
    header = _header(packages, ["Works out every number and table of this report from the data in data/.", f"Run:  python {ANALYSIS_NAME}"])
    helpers = "\n\n".join(_indented(inspect.getsource(part).rstrip()) for part in (
        shaped, read_given, analysed, plain, said_of, written, number_text, printed, with_unit, fact_text, chosen_digits, usual_digits))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ANALYSIS_NAME).write_text(header + code.strip("\n") + _ANALYSIS_MAIN.format(helpers=helpers), encoding="utf-8")


# ---------------------------------------------------------------- pages to look at, and the five files

def look_at(report: Report, folder: Path, width: int = 1280) -> list[Path]:
    """The pages as pictures, drawn quickly from the looked-at versions of the pictures: one png per page."""
    folder.mkdir(parents=True, exist_ok=True)
    fitted, _fits = textfit.fit_deck(report.deck(), "present", frozenset(report.pictures))
    drawn = folder / "pictures"
    drawn.mkdir(exist_ok=True)
    _drawn(report, drawn, [picture for picture in report.pictures.values() if picture.path is None])
    for picture in report.pictures.values():
        if picture.path is not None:
            (drawn / f"{picture.name}.png").write_bytes(picture.path.read_bytes())
    html.write_html(fitted, drawn, folder / "pages.html")
    pdf.print_pdf(folder / "pages.html", folder / "pages.pdf")
    return shots.render_pdf_pages(folder / "pages.pdf", folder, width)


def write_again(bundle: Path, out_dir: Path, *, verify: bool = True) -> ExportResult:
    """A report written anew from its record. Its numbers are worked out once more from the data that lies beside it there: whoever
    changed one in the record may not have changed what it comes from. Where that gives others, nothing is written, for in the place of a good
    report they would pass for its numbers; without `verify` nobody asks. The record of another report in this folder is set aside, and so is
    that of this one made from other data. That of an earlier export of this one loses its summary, its data and its script, also where this
    record lacks some: left beside the new numbers they would pass for what these come from."""
    with alone(out_dir):        # its record may be the very one that another run is replacing
        return _write_again(bundle, out_dir, verify=verify)


def _write_again(bundle: Path, out_dir: Path, *, verify: bool) -> ExportResult:
    mend(Path(out_dir).resolve())
    report, record, there = load_bundle(bundle), Path(bundle).resolve().parent, Path(out_dir).resolve() / RECORD_DIR
    data, target, files = record / ANALYSIS_DIR / "data", there / ANALYSIS_DIR, []
    checks: dict[str, Any] = {"analysis": {"failures": [], "skipped": [f"the numbers, because the data they come from is not in {data.as_posix()}"]}}
    if (data / "tables.json").is_file():
        files = ["tables.json", *_named_in(data / "tables.json")]
    missing = [name for name in files if not (data / name).is_file()]
    if missing:
        checks["analysis"] = {"failures": [f"the numbers cannot be worked out again: {', '.join(missing)} is missing in {data.as_posix()}"]}
    elif files:
        try:
            checks["analysis"] = check_again(report.analysis, report.evidence, read_given(data)) if verify else {"failures": []}
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
            raise SpecError(f"{data.as_posix()} cannot be read ({type(error).__name__}: {error}), so nothing was written") from None
    if verify and (failures := checks["analysis"]["failures"]):
        raise SpecError(f"The numbers of this report could not be confirmed from its data, so nothing was written and {Path(out_dir).as_posix()} stays as it is: {'; '.join(failures)}. Put the "
                        "data or the numbers right; --no-verify writes the report as it is, without this check.")
    own = there.exists() and record.samefile(there)

    def add(new: Path, result: ExportResult) -> None:
        if verify and (failures := result.checks.get("workbook", {}).get("failures")):
            raise SpecError(f"The workbook does not hold the numbers of this report, so {Path(out_dir).as_posix()} stays as it is: {'; '.join(failures)}")
        if not own:
            for name in [name for name in files if name not in missing]:
                (new / ANALYSIS_DIR / "data").mkdir(parents=True, exist_ok=True)
                shutil.copyfile(data / name, new / ANALYSIS_DIR / "data" / name)
            if (record / ASKED_NAME).is_file():             # for whom it was made: without that nobody can tell it from the same report for others
                shutil.copyfile(record / ASKED_NAME, new / ASKED_NAME)
        if files and not missing:
            write_analysis(report.analysis, new / ANALYSIS_DIR)
        told = _told_by_the_run(record / SUMMARY_NAME)
        told.setdefault(SUMMARY[-1], []).append(f"- written again from its record by slideengine {__version__}" + ", without a check of its numbers" * (not verify) + ". What the answer hangs on and what could be wrong is as the run left it" * bool(told))
        script = any((folder / ANALYSIS_DIR / ANALYSIS_NAME).is_file() for folder in (new, *[there] * own))
        (new / SUMMARY_NAME).write_text(summary_of(report, result, told, script=script), encoding="utf-8")

    def settle(swap: Swap) -> None:
        if there.exists() and not own and not _one_report(record, there):
            make_room(there, swap)
        if not own:
            for old in [there / SUMMARY_NAME, target / ANALYSIS_NAME, target / "data" / "tables.json", *(target / "data").glob("table_*.csv")]:
                swap.away(old)
    return write_report(report, out_dir, verify=verify, checks=checks if verify else None, add=add, settle=settle)


def _named_in(path: Path) -> list[str]:
    """The files of the data that a record names."""
    try:
        return [Path(about["file"]).name for about in json.loads(path.read_text(encoding="utf-8")).values()]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise SpecError(f"{path.as_posix()} cannot be read ({type(error).__name__}: {error}), so nothing was written") from None


def write_report(report: Report, out_dir: Path, *, verify: bool = True, checks: dict[str, Any] | None = None,
                 add: Callable[[Path, ExportResult], Any] = lambda record, result: None, settle: Callable[[Swap], Any] = lambda swap: None) -> ExportResult:
    """The five files, the drawings and the record. All of it is written and checked in a folder beside, and takes its place when nothing is left to do but
    that: until then the report that stood here is whole, and when a move fails it is put back. `add` writes what else belongs into the new record,
    `settle` moves away what must not stay in the old one."""
    out_dir = Path(out_dir).resolve()
    with alone(out_dir):
        return _write_report(report, out_dir, verify, checks, add, settle)


def _write_report(report: Report, out_dir: Path, verify: bool, checks: dict[str, Any] | None, add: Callable[[Path, ExportResult], Any], settle: Callable[[Swap], Any]) -> ExportResult:
    mend(out_dir)
    files = _files(out_dir)
    free_to_write(files.values())                           # said at once, and not after some minutes
    beside = next(place for number in count(1) if not (place := out_dir / (BESIDE if number == 1 else f"{BESIDE}_{number}")).exists())
    swap, new = Swap(out_dir, beside), beside / "new"
    try:
        result = _write_all(report, new, verify=verify, checks=checks)
        add(new / RECORD_DIR, result)
        places = {path: out_dir / path.relative_to(new) for path in new.rglob("*") if path.is_file()}
        free_to_write(places.values())
        settle(swap)
        for path in _drawn_by(out_dir / RECORD_DIR, keep=set(report.pictures)):         # they would show old numbers beside the new ones
            swap.away(path)
        for path, place in places.items():
            swap.put(path, place)
        swap.done()
    except BaseException:
        swap.back()                                         # where that fails too, the folder beside stays, and the next run does it (`mend`)
        shutil.rmtree(beside, ignore_errors=True)
        raise
    shutil.rmtree(beside, ignore_errors=True)
    return replace(result, out_dir=out_dir, files=files)


class Swap:
    """Files and folders of a report that change places all together or not at all. What gives way is kept in the folder beside until the last one is in its
    place. Every move is noted there before it is made, so that somebody else can take it back when this process is killed."""

    def __init__(self, out_dir: Path, beside: Path) -> None:
        self.out_dir, self.beside, self.kept = out_dir, beside, count(1)
        (beside / "old").mkdir(parents=True, exist_ok=True)
        if not (beside / MOVES).exists():                   # else somebody goes on with those of a run that was stopped
            (beside / MOVES).write_text(OURS, encoding="utf-8")

    def put(self, path: Path, place: Path) -> None:
        """A new file takes its place, and what stood there goes."""
        self.away(place)
        for folder in reversed([folder for folder in place.parents if not folder.exists()]):
            self._note([folder.relative_to(self.out_dir).as_posix()])
            folder.mkdir()
        self.move(path, place, f"{place.as_posix()} cannot be written")

    def away(self, path: Path) -> None:
        if path.exists():
            self.move(path, self.beside / "old" / f"{next(self.kept)}_{path.name}", f"{path.as_posix()} cannot be written")

    def move(self, path: Path, to: Path, problem: str) -> None:
        self._note([place.relative_to(self.out_dir).as_posix() for place in (path, to)])
        _moved(path, to, problem)

    def _note(self, move: list[str]) -> None:
        """One more line in the notes: a move, or a folder that is made. An empty one says that the last of them that still held has been taken back."""
        with (self.beside / MOVES).open("a", encoding="utf-8") as notes:
            notes.write("\n" + json.dumps(move))           # on a line of its own, also behind one that was cut off

    def _made(self) -> list[list[Path]]:
        """The moves and the new folders that still hold, by the notes."""
        made: list[list[Path]] = []
        for line in (self.beside / MOVES).read_text(encoding="utf-8").splitlines()[1:]:
            try:
                move = [self.out_dir / name for name in json.loads(line)]
            except ValueError:                              # empty, or killed while it was being noted
                continue
            if move:
                made.append(move)
            elif made:
                made.pop()
        return made

    def done(self) -> None:
        """From here on nothing is taken back, and only what lies in the folder beside may still go."""
        _moved(self.beside / MOVES, self.beside / MOVED, f"{(self.beside / MOVES).as_posix()} cannot be closed")

    def back(self) -> None:
        """Everything where it was, and no folder left that was made for the new files: an old one may have to go there. An empty one that stood there before
        stays. A move that was noted and not made is none. Once all is back the notes are closed, for followed a second time, with the new files gone, they would take the old ones away."""
        if not (self.beside / MOVES).is_file():
            return
        folders_noted = _begun_by_us(self.beside / MOVES)
        for path, *moved in reversed(self._made()):
            if not moved and path.is_dir() and not any(path.iterdir()):
                path.rmdir()
            elif moved and (to := moved[0]).exists():
                if not folders_noted and to.is_dir() and path.is_dir() and not any(inside.is_file() for inside in path.rglob("*")):      # begun by 0.2.2 for the new files; any other is somebody's
                    shutil.rmtree(path)
                problem = f"The report that stood in {self.out_dir.as_posix()} is not whole: {path.as_posix()} cannot be put back from {to.as_posix()}"
                if path.exists():
                    raise SpecError(f"{problem}, for something else stands there now. Move that away and run the same command again; nothing is lost.")
                path.parent.mkdir(parents=True, exist_ok=True)
                _moved(to, path, problem)
            self._note([])                                  # so that a way back that was stopped goes on from here
        self.done()


def _begun_by_us(notes: Path) -> bool:
    return notes.read_bytes().startswith(OURS.encode())


def mend(out_dir: Path) -> None:
    """Puts back what a run had moved that was killed on the way, and clears away what it left. A folder of that name without the engine's notes in it is the
    person's own, also where a file of theirs has the name of the notes. 0.2.2 noted the moves alone: such a folder is the engine's when nothing lies in it but
    what 0.2.2 put there, its notes begin with a move that 0.2.2 made, and they name every file that was set aside."""
    def ours(notes: Path) -> bool:
        if not notes.is_file():
            return False
        if _begun_by_us(notes):
            return True
        said, old = notes.read_bytes(), notes.parent / "old"
        if not old.is_dir() or not {path.name for path in notes.parent.iterdir()} <= {"new", "old", notes.name}:
            return False
        if not said.strip():                                # nothing says whose it is, so it goes only where nobody loses anything
            return all(path.is_dir() or path == notes for path in notes.parent.rglob("*"))
        here = re.escape(notes.parent.name)                 # a file that is set aside there under a number, a new one that goes from there to its place, or a record that makes room or takes its place
        move = rf'(?:.*/)?(.*)", "{here}/old/\d+_\1|{here}/new/(.*)", "\2|{RECORD_DIR}", "{RECORD_DIR}_before_\d+|{RECORD_DIR}_unfinished_[0-9a-f]{{8}}", "{RECORD_DIR}'
        return bool(re.match(rf'\s*\["(?:{move})"\]'.encode(), said)) and all(json.dumps(path.relative_to(out_dir).as_posix()).encode() in said for path in old.iterdir())
    with alone(out_dir):
        for beside in sorted(out_dir.glob(f"{BESIDE}*")):
            if ours(beside / MOVES):
                Swap(out_dir, beside).back()
            if ours(beside / MOVED):
                shutil.rmtree(beside, ignore_errors=True)


def summary_of(report: Report, result: ExportResult, told: dict[str, list[str]], *, script: bool = True) -> str:
    """What the report rests on and how it was made, for whoever wants to check it. `told` is what only the run knows that made it, `script` whether the record
    holds the calculation."""
    evidence = report.evidence
    assumed, recalled = ([f"- {fact.text}: {fact.means}" for fact in evidence.facts.values() if fact.basis == basis] for basis in ("assumed", "recalled"))
    worked = [f"- {picture.name}: {'; '.join(picture.unbacked)}" for picture in report.pictures.values() if picture.unbacked]
    parts = {
        "Answer": [fill(report.story.answer, evidence).text],
        "Data": [f"- {source['file']}: {source['rows']:,} rows, sha256 {source.get('sha256', 'not noted')}" for source in report.sources] or ["Not named."],
        "Assumed, not measured": assumed or ["Nothing."],
        **({RECALLED: recalled} if recalled else {}),
        "Where a number comes from": ["- Sheet Facts of deck_data.xlsx lists the numbers with the slides whose words or pictures use them, those that show the same number from a table, and those "
                                      "that hold it only in their notes" + f"; {ANALYSIS_DIR}/{ANALYSIS_NAME} works them out again from the data" * script + ".",
                                      "- What a picture or a table on a slide is made from is in the sheets that sheet Index names beside it; make_charts.py holds the code of each picture."],
        "Numbers worked out while drawing": worked or ["None."],
        "To look at": [f"- {item.line()}" for item in result.needs_attention] or ["Nothing."],
        **told}
    return f"# {report.question}\n\n" + "\n".join(f"## {name}\n\n" + "\n".join(parts[name]) + "\n" for name in SUMMARY if name in parts)


def _told_by_the_run(path: Path) -> dict[str, list[str]]:
    """The parts of an earlier summary that its report itself does not tell."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return {}
    _title, *parts = re.split(rf"(?m)^## ({'|'.join(map(re.escape, SUMMARY))})\n", text)
    return {name: said.strip("\n").splitlines() for name, said in zip(parts[::2], parts[1::2]) if name in ("What the answer hangs on", "What could be wrong", "How it was made")}


def _write_all(report: Report, folder: Path, *, verify: bool, checks: dict[str, Any] | None) -> ExportResult:
    """The whole report in a folder of its own. `checks` are results of checks made before, by name, each with its "failures"."""
    files, record, figures = _files(folder), folder / RECORD_DIR, folder / script.FIGURES_DIR
    record.mkdir(parents=True)
    fitted, fits = textfit.fit_deck(report.deck(), "present", frozenset(report.pictures))
    attention = [Attention("text_fit", f"{fit.slide_id} / {fit.element_id}", problem) for fit in fits for problem in fit.problems]
    dump_spec_file(fitted, record / "deck.json")
    save_bundle(report, record / BUNDLE_DIR)

    write_workbook(report, files[script.DATA_NAME])
    files[script.SCRIPT_NAME].write_text(build_script(report), encoding="utf-8")
    run_closed(files[script.SCRIPT_NAME])
    for name in report.pictures:
        for suffix in (".png", ".svg"):
            if not (figures / (name + suffix)).is_file():
                raise SpecError(f"{script.SCRIPT_NAME} ran but did not write {script.FIGURES_DIR}/{name}{suffix}")
    html.write_html(fitted, figures, files["deck.html"])
    pdf.print_pdf(files["deck.html"], files["deck.pdf"])
    pptx.write_pptx(fitted, figures, files["deck.pptx"])

    checks = dict(checks or {})
    if verify:
        checks["workbook"] = check_workbook(report, files[script.DATA_NAME])
        checks["pictures"] = check_drawn(report, figures)
        checks["parity"] = parity.check_parity(fitted, fits, folder, record)
        checks["rerun"] = rerun.check_rerun(folder, list(report.pictures), record, run=run_closed)
    for name, result in checks.items():
        attention += [Attention("check", name, failure) for failure in result["failures"]]
        attention += [Attention("note", name, f"not checked: {skipped}") for skipped in result.get("skipped", [])]
        attention += [Attention("note", name, note) for note in result.get("notes", [])]
    attention += [Attention("note", source["file"], f"check that it was read as it is meant. {source[READ_AS]}") for source in report.sources if source.get(READ_AS)]
    attention += [Attention("note", f"picture {picture.name}", fault) for picture in report.pictures.values() for fault in picture.faults]
    attention += [Attention("note", "unit", line) for line in unit_problems(report.story, report.evidence)]         # a new report has none, an older record may
    attention += [Attention("note", "reading", line) for line in report.left]
    (record / "needs_attention.json").write_text(json.dumps([asdict(item) for item in attention], ensure_ascii=False, indent=2), encoding="utf-8")
    return ExportResult(out_dir=folder, language=report.language, files=files, slide_count=len(fitted.slides), chart_count=len(report.pictures),
                        needs_attention=attention, checks=checks)


# ---------------------------------------------------------------- one folder, and a report that stands in it already

def place_for(out_dir: Path, asked: dict[str, Any]) -> Path:
    """The record in which a report is made. Started again, it goes on where it stopped. Where another report stands in the folder, or this one
    finished, it is made beside that and takes its place when it is finished too: a run can stop at any question, and nobody shall then
    have lost what they had."""
    mend(out_dir)
    record, place = out_dir / RECORD_DIR, out_dir / f"{RECORD_DIR}_unfinished_{hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()[:8]}"
    if not place.exists():
        known = _asked_in(record) == asked
        if not record.exists() or known and not report_in(record):
            place = record
        elif known and (record / RECORD_SUBDIR[1]).is_dir():        # asked again, it comes out the same; an exported record holds no answers
            shutil.copytree(record / RECORD_SUBDIR[1], place / RECORD_SUBDIR[1], dirs_exist_ok=True)
    place.mkdir(parents=True, exist_ok=True)
    (place / ASKED_NAME).write_text(json.dumps(asked, ensure_ascii=False, indent=1), encoding="utf-8")
    return place


def move_in(place: Path, out_dir: Path, swap: Swap) -> None:
    """The record of a finished report in its place. What stood there goes aside whole, unless it is this report, made from the same answers."""
    record = out_dir / RECORD_DIR
    if place == record:
        return
    ours, theirs = ({path.name for path in (folder / RECORD_SUBDIR[1]).glob("*.json")} for folder in (place, record))
    if _asked_in(record) == _asked_in(place) and ours <= theirs:
        swap.away(place)
        return
    if record.exists():
        make_room(record, swap)
    swap.move(place, record, f"The new report is finished, but its record cannot be moved to {record.as_posix()}")


def _files(folder: Path) -> dict[str, Path]:
    return {name: folder / name for name in ("deck.html", "deck.pdf", "deck.pptx", script.DATA_NAME, script.SCRIPT_NAME)}


def free_to_write(paths: Iterable[Path]) -> None:
    """A deck that is open in PowerPoint cannot be written, and the other files would be new beside it."""
    for path in paths:
        if path.is_dir():
            raise SpecError(f"{path.as_posix()} is a folder, and a file of that name is to be written. Move it away or give it another name.")
        if path.exists():
            _moved(path, path, f"{path.as_posix()} cannot be written")


def _moved(path: Path, to: Path, problem: str) -> None:
    """Windows moves nothing that a program holds open, not even onto itself. One that only looks through new files lets go of them soon."""
    for wait in (0.5, 1, 2, None):
        try:
            path.replace(to)
            return
        except OSError as error:
            if wait is None:
                raise SpecError(f"{problem}: {error}. Close the programs that have it open and run the same command again; nothing is lost.") from None
            time.sleep(wait)


def report_in(record: Path) -> dict[str, Any]:
    """The finished report a record holds, as its bundle has it, or nothing."""
    return _json_in(record / BUNDLE_DIR / BUNDLE_FILE)


def _asked_in(record: Path) -> dict[str, Any]:
    return _json_in(record / ASKED_NAME)


def _json_in(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _one_report(one: Path, other: Path) -> bool:
    """Whether two records belong to one report: the same question, language, code and data, and the same words added to the question. Where one or both do not
    say which, nobody knows, and what was tested for others would stay with it; only two records of the very same pages are one then. Nor may `one` lack data that the other holds: that would be gone. Its pages may
    have been changed by hand."""
    def told(record: Path) -> tuple:
        report = report_in(record)
        return report.get("question"), report.get("language"), report.get("analysis"), [source.get("sha256") for source in report.get("sources") or []]
    mine, theirs = ({path.name: path.read_bytes() for path in (record / ANALYSIS_DIR / "data").glob("*") if path.is_file()} for record in (one, other))
    asked = _asked_in(one)
    return told(one) == told(other) and asked == _asked_in(other) and bool("audience" in asked or report_in(one) == report_in(other)) and all(mine.get(name) == content for name, content in theirs.items())


def make_room(record: Path, swap: Swap) -> None:
    """Another report stood in this folder. Its record stays whole under another name: in its place its tests, its answers and its data would
    pass for what the new numbers come from. Its drawings go, or old numbers would lie beside the new ones."""
    aside = next(place for number in count(1) if not (place := record.with_name(f"{record.name}_before_{number}")).exists())
    for path in _drawn_by(record, keep=set()):
        swap.away(path)
    swap.move(record, aside, f"{record.parent.as_posix()} holds another report, and its record cannot be set aside")


def _drawn_by(record: Path, keep: set[str]) -> list[Path]:
    """The drawings of the report that stood in this folder before. Whatever else lies there is not the engine's to remove."""
    pictures = report_in(record).get("pictures")
    names = {item.get("name") for item in pictures if isinstance(item, dict)} if isinstance(pictures, list) else set()
    return [record.parent / script.FIGURES_DIR / (name + suffix) for name in sorted(name for name in names - keep if isinstance(name, str) and re.match(NAME, name)) for suffix in (".png", ".svg")]


def run_closed(path: Path) -> None:
    """Run make_charts.py behind the wall of the sandbox: it reads and writes only in its own folder."""
    limits = settings()["sandbox"]
    sandbox.run_file(path, {"seconds": limits["script_seconds"], "memory_mb": limits["memory_mb"]})
