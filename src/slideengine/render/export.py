"""The one function `quick` and `compose` call to write a deck's outputs into a folder.

    deck.html, deck.pdf, deck.pptx   the same slides in three formats
    deck_data.xlsx                   the data behind every picture
    make_charts.py                   redraws the pictures from the xlsx
    figures/<id>.png, <id>.svg       the pictures (made by running make_charts.py)
    record/                          what was drawn and what the checks found

A deck bundle is the same input stored as a folder, for `slideengine export`:

    deck.json            DeckSpec
    figures.json         {"charts": [ChartSpec, ...], "diagrams": [DiagramScene, ...]}; optional "dtypes"
                         (text, date and mixed columns of each table) and "group_colors" (see make_style)
    tables/<id>.csv      one table per chart (UTF-8, header row)
    ledger.json          FactLedger (optional): with it the numbers in the slide text are checked
    profile.json         DataProfile (optional): the dates the slide text may state

`slideengine quick` and `compose` keep the bundle of their deck in record/bundle/.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, get_args

import pandas as pd

from .. import config
from ..specs import (
    ChartSpec,
    DataProfile,
    DeckSpec,
    DiagramScene,
    FactLedger,
    FigureElement,
    Purpose,
    Spec,
    SpecError,
    TextElement,
    dump_spec_file,
    load_spec,
    load_spec_file,
    read_data_file,
)
from . import browser, html, pdf, picture, pptx, script, textfit, xlsx

RECORD_DIR = "record"
BUNDLE_DIR = "bundle"           # inside the record: the deck's bundle, ready for `slideengine export --bundle`


class FigureList(Spec):
    charts: list[ChartSpec] = []
    diagrams: list[DiagramScene] = []
    dtypes: dict[str, dict[str, str]] = {}          # chart id -> {column: "str" | "datetime" | "mixed"}
    group_colors: dict[str, dict[str, str]] = {}    # column -> {group: color}


@dataclass
class Bundle:
    deck: DeckSpec
    charts: list[ChartSpec]
    scenes: list[DiagramScene]
    tables: dict[str, pd.DataFrame]
    ledger: FactLedger | None = None
    profile: DataProfile | None = None
    group_colors: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass
class Attention:
    """One thing the person should look at."""

    kind: str          # open (an objection of a reader that still stands), text_fit, check, note
    where: str         # e.g. "S03 / body", or a file name
    message: str

    def line(self) -> str:
        return f"{self.where}: {self.message}"


@dataclass
class ExportResult:
    out_dir: Path
    language: str
    files: dict[str, Path]
    slide_count: int
    chart_count: int
    needs_attention: list[Attention] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)
    unsettled: list[str] = field(default_factory=list)              # what its answer still hangs on: with such a thing it is a draft


def failed_checks(result: ExportResult) -> list[str]:
    """What makes `--strict` stop: every failure of the number, lint, meaning, format and re-run checks that ran.
    A picture that is redrawn with other pixels is a failure of the re-run."""
    return [f"{name}: {text}" for name, report in result.checks.items() for text in report["failures"]]


def check_tools(language: str) -> None:
    """What the files need of this computer. Looked for before the work, and not at its end."""
    browser.find_browser()
    for bold in (False, True):
        textfit.faces(tuple(config.fonts_for(language)), bold)


# ---------------------------------------------------------------- bundle folder

def _csv_dtypes(frame: pd.DataFrame) -> dict[str, str]:
    """The columns a csv reader would guess wrong. In a "mixed" column (text and numbers) each cell is written as json."""
    dtypes = {name: "mixed" if kind == "object" else kind for name, kind in xlsx.column_dtypes(frame).items()}
    for name in frame.columns:
        if {xlsx.cell_kind(value) for value in frame[name].drop_duplicates().tolist()} - {"blank"} == {"date"}:
            dtypes[str(name)] = "datetime"
    return dtypes


def _read_table(path: Path, dtypes: dict[str, str] | None) -> pd.DataFrame:
    if dtypes is None:                                  # a bundle written without column types: let the reader guess
        return pd.read_csv(path, encoding="utf-8-sig")
    table = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, na_values=[""],
                        dtype={name: "str" for name in dtypes})
    for name, kind in dtypes.items():
        if kind == "datetime":
            table[name] = pd.to_datetime(table[name])
        elif kind == "mixed":
            table[name] = pd.Series([None if pd.isna(cell) else json.loads(cell) for cell in table[name]],
                                    index=table.index, dtype=object)
    return table


def _read_ledger(path: Path) -> FactLedger:
    """The facts of a bundle. Reports of some early versions hold some facts several times: an exact copy is read as one fact.
    Two different facts under one id stay an error."""
    data = read_data_file(path)
    if isinstance(data, dict) and isinstance(data.get("facts"), list):
        data["facts"] = list({json.dumps(fact, sort_keys=True): fact for fact in data["facts"]}.values())
    return load_spec(FactLedger, data, f"FactLedger in {path}")


def load_bundle(folder: Path) -> Bundle:
    folder = Path(folder)
    if not folder.is_dir():
        raise SpecError(f"deck bundle folder not found: {folder}")
    deck = load_spec_file(DeckSpec, folder / "deck.json")
    figures = load_spec_file(FigureList, folder / "figures.json")
    tables = {}
    for chart in figures.charts:
        path = folder / "tables" / f"{chart.id}.csv"
        if not path.is_file():
            raise SpecError(f"chart {chart.id!r} has no table: {path} not found")
        try:
            tables[chart.id] = _read_table(path, figures.dtypes.get(chart.id))
        except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError, KeyError) as exc:
            raise SpecError(f"{path}: not a readable UTF-8 csv table ({exc})") from None
    ledger_path = folder / "ledger.json"
    ledger = _read_ledger(ledger_path) if ledger_path.is_file() else None
    profile_path = folder / "profile.json"
    profile = load_spec_file(DataProfile, profile_path) if profile_path.is_file() else None
    return Bundle(deck=deck, charts=figures.charts, scenes=figures.diagrams, tables=tables, ledger=ledger,
                  profile=profile, group_colors=figures.group_colors)


def save_bundle(bundle: Bundle, folder: Path) -> None:
    folder = Path(folder)
    dump_spec_file(bundle.deck, folder / "deck.json")
    dtypes = {chart_id: _csv_dtypes(table) for chart_id, table in bundle.tables.items()}
    dump_spec_file(FigureList(charts=bundle.charts, diagrams=bundle.scenes, dtypes=dtypes,
                              group_colors=bundle.group_colors), folder / "figures.json")
    (folder / "tables").mkdir(parents=True, exist_ok=True)
    for chart_id, table in bundle.tables.items():
        mixed = [name for name, kind in dtypes[chart_id].items() if kind == "mixed"]
        if mixed:
            table = table.copy()
            for name in mixed:
                table[name] = [None if xlsx.cell_kind(cell) == "blank" else json.dumps(cell, ensure_ascii=False, default=str)
                               for cell in table[name].tolist()]
        table.to_csv(folder / "tables" / f"{chart_id}.csv", index=False, encoding="utf-8")
    if bundle.ledger is not None:
        dump_spec_file(bundle.ledger, folder / "ledger.json")
    if bundle.profile is not None:
        dump_spec_file(bundle.profile, folder / "profile.json")


# ---------------------------------------------------------------- input check

def check_inputs(deck: DeckSpec, charts: list[ChartSpec], scenes: list[DiagramScene],
                 tables: dict[str, pd.DataFrame]) -> None:
    """The deck, its figures and their tables must agree. Every disagreement is listed, then it stops."""
    problems: list[str] = []
    sizes: dict[str, tuple[int, int]] = {}
    for kind, items in (("chart", charts), ("diagram", scenes)):
        for item in items:
            if item.id in sizes:
                problems.append(f"figure id {item.id!r} is used more than once")
            sizes[item.id] = (item.size.width, item.size.height)
            try:
                for name in ([item.id] if kind == "chart" else [f"{item.id}_nodes", f"{item.id}_edges", f"{item.id}_texts", f"{item.id}_basis"]):
                    xlsx.check_sheet_name(name, f"{kind} id")
            except SpecError as exc:
                problems.append(str(exc))
    for chart in charts:
        if chart.id not in tables:
            problems.append(f"chart {chart.id!r} has no table")
            continue
        missing = [c for c in chart.fields.values() if c not in tables[chart.id].columns]
        if missing:
            problems.append(f"chart {chart.id!r}: table has no column(s) {missing} (columns: {list(tables[chart.id].columns)})")
    shown: set[str] = set()
    for slide in deck.slides:
        for element in slide.elements:
            where = f"slide {slide.id}, element {element.id}"
            if isinstance(element, FigureElement):
                shown.add(element.figure_id)
                if element.figure_id not in sizes:
                    problems.append(f"{where}: figure {element.figure_id!r} is not among the charts or diagrams")
                elif (round(element.box.width), round(element.box.height)) != sizes[element.figure_id]:
                    w, h = sizes[element.figure_id]
                    problems.append(
                        f"{where}: box is {element.box.width:g}x{element.box.height:g} px but figure "
                        f"{element.figure_id!r} is drawn at {w}x{h} px; a picture must be drawn at the size of its slot"
                    )
            elif isinstance(element, TextElement) and element.bullet and element.align != "left":
                problems.append(f"{where}: bullets are only drawn left-aligned (align is {element.align!r})")
    for figure_id in sizes:
        if figure_id not in shown:
            problems.append(f"figure {figure_id!r} is not shown on any slide")
    if problems:
        raise SpecError("deck inputs do not fit together:\n" + "\n".join(f"  - {p}" for p in problems))


# ---------------------------------------------------------------- export

def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _check_numbers(deck: DeckSpec, ledger: FactLedger, profile: DataProfile | None) -> dict[str, Any]:
    """Every number in the slide text against the ledger. The deck is reported on, never changed."""
    from ..verify.numbers import check_numbers       # imported here: it needs this package
    audit = check_numbers(deck.model_copy(deep=True), ledger, profile, judge_dates=profile is not None)
    unjudged = [] if profile is not None else ["dates and source lines, because there is no data profile (profile.json)"]
    return {"failures": [*audit.failures, *audit.replacements], "unjudged": unjudged}       # unjudged: record/verification.md


def _fixed_figures(deck: DeckSpec, scenes: list[DiagramScene]) -> frozenset[str]:
    """Pictures that keep their size: a placed diagram, and a picture that several slides show."""
    shown = [e.figure_id for slide in deck.slides for e in slide.elements if isinstance(e, FigureElement)]
    return frozenset([scene.id for scene in scenes] + [name for name in shown if shown.count(name) > 1])


def export_deck(deck: DeckSpec, charts: list[ChartSpec], scenes: list[DiagramScene],
                tables: dict[str, pd.DataFrame], ledger: FactLedger | None = None, *,
                out_dir: Path, language: str | None = None, purpose: Purpose = "present",
                verify: bool = True, profile: DataProfile | None = None,
                group_colors: dict[str, dict[str, str]] | None = None) -> ExportResult:
    """Write the five outputs, the pictures and the record into `out_dir`.

    `language` replaces the deck's own language when given. `purpose` "present" keeps shrunk
    text at or above the presenting minimum size; "read" does not. `verify=False` skips the
    three-format comparison and the script re-run (the outputs are the same either way).
    With a `ledger` the numbers in the slide text are always checked (`profile` gives the dates they may state).
    `group_colors` is the fixed color of each compared group (see make_style).
    Raises SpecError when the inputs do not fit together or a tool fails; text that does
    not fit its box and failed checks do not raise: they come back in `needs_attention`.
    """
    checks: dict[str, Any] = {}
    if ledger is not None:
        checks["numbers"] = _check_numbers(deck, ledger, profile)     # in the language the text is written in
    if language is not None and language != deck.language:
        deck = deck.model_copy(update={"language": language})
    config.load_text(deck.language)                      # unknown language stops here
    check_inputs(deck, charts, scenes, tables)
    fitted, fits = textfit.fit_deck(deck, purpose, _fixed_figures(deck, scenes))
    charts = picture.align_compared(fitted, picture.sized_to_slots(fitted, charts), tables, group_colors)

    out_dir = Path(out_dir).resolve()
    record = out_dir / RECORD_DIR
    figures_dir = out_dir / script.FIGURES_DIR
    record.mkdir(parents=True, exist_ok=True)
    attention: list[Attention] = []

    for fit in fits:
        for problem in fit.problems:
            attention.append(Attention("text_fit", f"{fit.slide_id} / {fit.element_id}",
                                       f"text does not fit its box and is shown whole, not cut: {problem}"))
    dump_spec_file(fitted, record / "deck.json")
    _write_json(record / "text_fit.json", [asdict(fit) for fit in fits])

    files = {name: out_dir / name for name in
             ("deck.html", "deck.pdf", "deck.pptx", script.DATA_NAME, script.SCRIPT_NAME)}
    for note in xlsx.write_xlsx(fitted, charts, scenes, tables, ledger, files[script.DATA_NAME], group_colors):
        attention.append(Attention("note", script.DATA_NAME, note))
    files[script.SCRIPT_NAME].write_text(script.build_script(fitted, charts, scenes, tables, group_colors), encoding="utf-8")
    script.run_script(files[script.SCRIPT_NAME])
    for entry in script.figure_entries(charts, scenes):
        for suffix in (".png", ".svg"):
            if not (figures_dir / (entry["id"] + suffix)).is_file():
                raise SpecError(f"{script.SCRIPT_NAME} ran but did not write {script.FIGURES_DIR}/{entry['id']}{suffix}")

    html.write_html(fitted, figures_dir, files["deck.html"])
    pdf.print_pdf(files["deck.html"], files["deck.pdf"])
    pptx.write_pptx(fitted, figures_dir, files["deck.pptx"])

    if verify:
        from ..verify import parity, rerun           # imported here: rendering alone needs no verify code
        checks["parity"] = parity.check_parity(fitted, fits, out_dir, record)
        checks["rerun"] = rerun.check_rerun(out_dir, [e["id"] for e in script.figure_entries(charts, scenes)], record)
    for name, report in checks.items():
        for failure in report["failures"]:
            attention.append(Attention("check", name, failure))
        for skipped in report.get("skipped", []):
            attention.append(Attention("note", name, f"not checked: {skipped}"))
        attention += [Attention("note", name, text) for text in report.get("notes", [])]

    _write_json(record / "needs_attention.json", [asdict(item) for item in attention])
    return ExportResult(out_dir=out_dir, language=fitted.language, files=files, slide_count=len(fitted.slides),
                        chart_count=len(charts) + len(scenes), needs_attention=attention, checks=checks)


def recorded_purpose(bundle_dir: Path) -> Purpose | None:
    """The purpose the report was made for: `purpose` in record/provenance.json, beside the bundle that `quick` and
    `compose` keep in record/bundle/. None for a bundle without that record."""
    path = Path(bundle_dir).resolve().parent / "provenance.json"
    if not path.is_file():
        return None
    try:
        purpose = json.loads(path.read_text(encoding="utf-8")).get("purpose")
    except (ValueError, AttributeError) as exc:
        raise SpecError(f"{path}: not a provenance record ({exc})") from None
    if purpose is not None and purpose not in get_args(Purpose):
        raise SpecError(f"{path}: purpose must be one of {', '.join(get_args(Purpose))}, got {purpose!r}")
    return purpose


def export_bundle(bundle_dir: Path, out_dir: Path, language: str | None = None,
                  purpose: Purpose | None = None, verify: bool = True) -> ExportResult:
    """`purpose` None keeps the purpose the report was made for, or "present" when no record says it."""
    bundle = load_bundle(bundle_dir)
    purpose = purpose or recorded_purpose(bundle_dir) or "present"
    result = export_deck(bundle.deck, bundle.charts, bundle.scenes, bundle.tables, bundle.ledger,
                         out_dir=out_dir, language=language, purpose=purpose, verify=verify,
                         profile=bundle.profile, group_colors=bundle.group_colors)
    lines = ["# Export verification", "", "## Checks", ""]
    lines += [f"- {name}: {len(report['failures']) or 'no'} finding(s)" for name, report in result.checks.items()] or ["None."]
    if bundle.ledger is None:
        lines.append("- numbers: not checked, the bundle has no ledger.json")
    lines += [f"- {name}: not checked: {part}" for name, report in result.checks.items() for part in report.get("unjudged", [])]
    lines += ["", "## Failed checks", ""]
    lines += [f"- {item.line()}" for item in result.needs_attention if item.kind != "note"] or ["None."]
    (result.out_dir / RECORD_DIR / "verification.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
