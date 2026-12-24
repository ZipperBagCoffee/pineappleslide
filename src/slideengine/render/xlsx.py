"""deck_data.xlsx: the data behind every picture of the deck.

Sheets: Index (one row per chart or diagram), one sheet per chart named by the
chart id holding the chart's table exactly as it is drawn, `<id>_nodes` and
`<id>_edges` (and `<id>_texts` when a diagram has free texts, `<id>_basis` with the
evidence of each element when the diagram carries it) per diagram, and
Facts when a fact ledger is given. Bar, line and scatter sheets also get an
editable Excel chart next to the table. The workbook holds values only: no formulas.
make_charts.py reads these sheets, so the table always starts at cell A1.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any

import pandas as pd
import xlsxwriter

from .. import config
from ..draw._base import emphasis_colors, line_tints
from ..draw.basic import LINE_ZOOM_NOTE
from ..specs import (FORMAT_VERSION, ChartSpec, DeckSpec, DiagramScene, FactLedger, FigureElement, Slide, SpecError,
                     TextElement)
from .picture import line_looks
from .style import make_style

FONT = "Arial"                      # xlsx skill: one professional font throughout
INDEX_SHEET, FACTS_SHEET = "Index", "Facts"
_SHEET_NAME_MAX = 31                # Excel limit on sheet names
_SHEET_NAME_FORBIDDEN = set("[]:*?/\\")
_COLUMN_WIDTH = (8, 60)             # narrowest and widest column, in characters
_INDEX_GROUPS = 6                   # groups named in one line of the index; the sheet lists them all
_CHART_SIZE_PX = (640, 360)         # the Excel chart beside a table
_CHART_ROWS = 20                    # rows from one Excel chart to the next: 360 px at 20 px a row, and two of air


def check_sheet_name(name: str, what: str) -> None:
    problems = []
    if not name or len(name) > _SHEET_NAME_MAX:
        problems.append(f"must be 1 to {_SHEET_NAME_MAX} characters")
    if _SHEET_NAME_FORBIDDEN & set(name):
        problems.append("must not contain any of [ ] : * ? / \\")
    if name.startswith("'") or name.endswith("'"):
        problems.append("must not start or end with an apostrophe")
    if name.lower() in (INDEX_SHEET.lower(), FACTS_SHEET.lower(), "history"):
        problems.append("is a reserved sheet name")
    if problems:
        raise SpecError(f"{what} {name!r} cannot be an xlsx sheet name: " + "; ".join(problems))


def cell_kind(value: Any) -> str:
    """How one table cell is stored in the sheet: blank, bool, number, date or text."""
    if value is None or value is pd.NA or value is pd.NaT or (isinstance(value, float) and math.isnan(value)):
        return "blank"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    return "date" if isinstance(value, (dt.datetime, dt.date)) else "text"


def column_dtypes(frame: pd.DataFrame) -> dict[str, str]:
    """{column: dtype} for the columns a reader must not guess: "str" for text, "object" for text mixed with numbers.

    Without it a sheet reader turns the labels "001", "NA" and "None" into 1 and missing values.
    """
    dtypes = {}
    for position, name in enumerate(frame.columns):
        kinds = {cell_kind(value) for value in frame.iloc[:, position].drop_duplicates().tolist()} - {"blank"}
        if "text" in kinds:
            dtypes[str(name)] = "str" if kinds == {"text"} else "object"
    return dtypes


class Exact(float):
    """A number that a sheet keeps as it is. The writer puts 16 digits into the file; 0.1 + 0.2 needs 17 to be read back the same, and a
    count of what is above 0.3 rests on that."""

    def __format__(self, form: str) -> str:
        shown = super().__format__(form)
        return shown if float(shown) == self else repr(float(self))


def _write_table(book, sheet, frame: pd.DataFrame, formats: dict[str, Any], first_row: int = 0) -> None:
    """Header row plus one row per record, each cell written by its own type (never as a formula)."""
    for column, name in enumerate(frame.columns):
        sheet.write_string(first_row, column, str(name), formats["header"])
        longest = len(str(name))
        for offset, value in enumerate(frame[name].tolist(), start=1):
            row = first_row + offset
            kind = cell_kind(value)
            if kind == "blank":
                sheet.write_blank(row, column, None)
                continue
            if kind == "bool":
                sheet.write_boolean(row, column, value)
            elif kind == "number":
                sheet.write_number(row, column, Exact(value))
            elif kind == "date":
                whole_day = not isinstance(value, dt.datetime) or value.time() == dt.time(0)
                sheet.write_datetime(row, column, value, formats["date" if whole_day else "datetime"])
            else:
                sheet.write_string(row, column, str(value))
            longest = max(longest, len(str(value)))
        sheet.set_column(column, column, min(max(longest + 2, _COLUMN_WIDTH[0]), _COLUMN_WIDTH[1]))
    sheet.freeze_panes(first_row + 1, 0)


def _blocks(frame: pd.DataFrame, column: str | None) -> list[tuple[str, int, int]] | None:
    """(name, first row, last row) of each series, rows counted from 0. None if a series is not one block."""
    if column is None:
        return [("", 0, len(frame) - 1)]
    blocks: list[tuple[str, int, int]] = []
    for index, value in enumerate(frame[column].tolist()):
        if blocks and blocks[-1][0] == str(value):
            blocks[-1] = (blocks[-1][0], blocks[-1][1], index)
        elif any(name == str(value) for name, _first, _last in blocks):
            return None
        else:
            blocks.append((str(value), index, index))
    return blocks


def _value_range(chart: ChartSpec) -> dict[str, float]:
    """The value axis that the picture shares with the one beside it, when the sheet holds the drawn units."""
    options = chart.options
    wanted = options.get("value_axis_range")
    if not wanted or (options.get("value_axis") == "percent" and options.get("value_unit") != "%"):
        return {}
    return {"min": float(wanted[0]), "max": float(wanted[1])}


def _excel_charts(book, sheet_name: str, chart: ChartSpec, frame: pd.DataFrame, theme: str, language: str, group_colors):
    """The editable Excel charts beside a table: (charts, reason if there is none). A line chart whose picture enlarges
    its background lines in a second panel gets a second chart with those lines."""
    looks, enlarged = {}, []
    if chart.draw_function == "line" and chart.emphasis.targets and chart.fields.get("series") and not frame.empty:
        looks, enlarged = line_looks(chart, frame, theme, language, group_colors)
        colors = config.load_theme(theme)["colors"]
        same = [name for name, color in looks.items() if color == colors["context_line"]]
        if len(same) > 1:       # Excel names its lines in a legend, where one gray for several would say nothing
            looks.update(zip(same, line_tints(same, list(looks), {"colors": colors}, set(looks.values())) or []))
    drawing, reason = _excel_chart(book, sheet_name, chart, frame, theme, language, looks, group_colors=group_colors)
    if drawing is None or not enlarged:
        return [drawing] if drawing is not None else [], reason
    closer, _reason = _excel_chart(book, sheet_name, chart, frame, theme, language, looks, only=enlarged)
    return [drawing, closer], None


def _excel_chart(book, sheet_name: str, chart: ChartSpec, frame: pd.DataFrame, theme: str, language: str,
                 looks: dict[str, str] | None = None, only: list[str] | None = None, group_colors=None):
    """An editable Excel chart for the bar, line and scatter archetypes; (chart or None, reason if None).
    `looks` gives the color of each line in the picture, `only` the lines to draw."""
    kinds = {"bar": ("category", "value", None), "line": ("x", "y", "series"), "scatter": ("x", "y", "group")}
    if chart.draw_function not in kinds or frame.empty:
        return None, None
    x_role, y_role, series_role = kinds[chart.draw_function]
    series_column = chart.fields.get(series_role) if series_role else None
    blocks = _blocks(frame, series_column)
    if blocks is None:
        return None, f"the rows of one {series_role} are not next to each other in sheet {sheet_name}"
    columns = list(frame.columns)
    x, y = columns.index(chart.fields[x_role]), columns.index(chart.fields[y_role])
    horizontal = chart.draw_function == "bar" and chart.options.get("orientation", "h") == "h"
    excel_type = {"bar": "bar" if horizontal else "column", "line": "line", "scatter": "scatter"}[chart.draw_function]
    colors = config.load_theme(theme)["colors"]
    palette = [colors["accent"]] if len(blocks) == 1 else colors["categorical"]
    spaghetti = excel_type == "line" and chart.options.get("style") == "spaghetti"
    if spaghetti:
        palette = [colors["context"]] * len(blocks)
    if looks and all(name in looks for name, _first, _last in blocks):
        palette = [looks[name] for name, _first, _last in blocks]
    if len(blocks) > len(palette):
        return None, f"{len(blocks)} series but the palette has {len(palette)} colours"
    if only is not None:
        kept = [(block, color) for block, color in zip(blocks, palette) if block[0] in only]
        blocks, palette = [block for block, _color in kept], [color for _block, color in kept]

    font = {"name": FONT, "size": 10}
    drawing = book.add_chart({"type": excel_type})
    for (name, first, last), color in zip(blocks, palette):
        series = {
            "name": name or str(columns[y]),
            "categories": [sheet_name, first + 1, x, last + 1, x],
            "values": [sheet_name, first + 1, y, last + 1, y],
        }
        if excel_type in ("bar", "column"):
            series.update({"fill": {"color": color}, "gap": 80})
            if chart.emphasis.targets and not chart.fields.get("color"):
                names = [str(value) for value in frame.iloc[:, x]]
                fills = emphasis_colors(names, chart.emphasis.targets, make_style(theme, language, 0, 0, group_colors),
                                        column=chart.fields[x_role])
                series["points"] = [{"fill": {"color": fill}} for fill in fills]
        elif excel_type == "line":
            # Match the slide's hairline and centre line (draw.basic, 96 px per inch).
            series.update({"line": {"color": color, "width": 0.75 if spaghetti else 2.25 if (
                name in chart.emphasis.targets or not looks) else 1.5}})
        else:
            series.update({"marker": {"type": "circle", "size": 7, "fill": {"color": color},
                                      "border": {"color": colors["surface"]}}})
        drawing.add_series(series)
    if spaghetti and chart.options.get("center_line") and "path_mean" in columns:
        _, first, last = blocks[0]
        mean = columns.index("path_mean")
        drawing.add_series({"name": "Mean", "categories": [sheet_name, first + 1, x, last + 1, x],
                            "values": [sheet_name, first + 1, mean, last + 1, mean],
                            "line": {"color": colors["accent"], "width": 2.25}})
    drawing.set_title({"none": True})
    drawing.set_legend({"none": True} if spaghetti or len(blocks) == 1 else {"position": "top", "font": font})
    x_axis = {"num_font": font, "name": str(columns[x]) if excel_type == "scatter" else "", "name_font": font}
    measure = measure_name(chart.fields, chart.options, _share_word(chart, language))
    if only is not None:
        closer = (chart.options.get("words") or {}).get("enlarged", LINE_ZOOM_NOTE)
        measure = f"{closer}: {measure}" if measure else closer
        x_axis["label_position"] = "low"             # the values lie on both sides of zero
    y_axis = {"num_font": font, "name": measure, "name_font": font, **({} if only is not None else _value_range(chart)),
              "major_gridlines": {"visible": True, "line": {"color": colors["grid"]}}}
    if horizontal:
        # First row of the table on top, like the picture, with the values along the bottom. xlsxwriter takes the
        # vertical axis of a bar chart, here the categories, as y.
        x_axis.update({"reverse": True, "crossing": "max"})
        x_axis, y_axis = y_axis, x_axis
    drawing.set_x_axis(x_axis)
    drawing.set_y_axis(y_axis)
    drawing.set_size({"width": _CHART_SIZE_PX[0], "height": _CHART_SIZE_PX[1]})
    return drawing, None


def _scene_frames(scene: DiagramScene) -> dict[str, pd.DataFrame]:
    frames = {
        f"{scene.id}_nodes": pd.DataFrame([
            {"id": n.id, "x": n.x, "y": n.y, "width": n.width, "height": n.height,
             "lines": "\n".join(n.lines), "font_size_pt": n.font_size_pt, "style": n.style}
            for n in scene.nodes
        ]),
        f"{scene.id}_edges": pd.DataFrame(
            [{"source": e.source, "target": e.target, "kind": e.kind, "dashed": e.dashed, "label": e.label,
              "label_x": e.label_xy[0] if e.label_xy else None, "label_y": e.label_xy[1] if e.label_xy else None,
              "points": ";".join(f"{x:g},{y:g}" for x, y in e.points)} for e in scene.edges],
            columns=["source", "target", "kind", "dashed", "label", "label_x", "label_y", "points"],
        ),
    }
    if scene.texts:
        frames[f"{scene.id}_texts"] = pd.DataFrame([t.model_dump() for t in scene.texts])
    return frames


def _basis_frame(scene: DiagramScene) -> pd.DataFrame:
    """What each element of a diagram rests on. For the reader: make_charts.py does not need it."""
    return pd.DataFrame([row.model_dump() for row in scene.basis], columns=["element", "text", "evidence", "claim_status"])


def _facts_frame(ledger: FactLedger) -> pd.DataFrame:
    def joined(pairs) -> str:
        return "; ".join(f"{p.field}={p.value}" for p in pairs)

    return pd.DataFrame(
        [{
            "id": f.id, "type": f.type, "definition": f.definition, "value": f.value.number, "unit": f.value.unit,
            "display_decimals": f.value.display_decimals, "n": f.value.n, "ci_low": f.value.ci_low,
            "ci_high": f.value.ci_high, "ci_level": f.value.ci_level, "ci_kind": f.value.ci_kind,
            "direction": f.direction, "measure": f.measure, "aggregation": f.aggregation,
            "subspace": joined(f.subspace), "breakdown": f.breakdown, "focus": joined(f.focus),
            "method_id": f.method_id, "code_ref": f.code_ref, "answers": ", ".join(f.answers),
            "causal_language_allowed": f.causal_language_allowed, "limitations": " | ".join(f.limitations),
        } for f in ledger.facts],
        columns=["id", "type", "definition", "value", "unit", "display_decimals", "n", "ci_low", "ci_high",
                 "ci_level", "ci_kind", "direction", "measure", "aggregation", "subspace", "breakdown", "focus",
                 "method_id", "code_ref", "answers", "causal_language_allowed", "limitations"],
    )


def _parts(chart: ChartSpec) -> list[tuple[dict[str, str], dict[str, Any]]]:
    """(fields, options) of a chart, or of each chart a composite holds."""
    held = [part for part in chart.options.get("parts") or [] if isinstance(part, dict)]
    return [(p.get("fields") or {}, p.get("options") or {}) for p in held] or [(chart.fields, chart.options)]


def measure_name(fields: dict[str, str], options: dict[str, Any], share: str = "") -> str:
    """What the chart measures, in the words on its value axis, with the unit. `share` is the word for a column of
    shares that the engine computed itself, which has no name of its own."""
    column = next((fields[role] for role in ("value", "y", "estimate") if fields.get(role)), None)
    name = options.get("y_label") or options.get("value_axis_label") or (
        options.get("display_names", {}).get(column) or share or str(column).replace("_", " ") if column else "")
    unit = options.get("value_unit")
    return f"{name} ({unit})" if name and unit and unit not in name else name


def _groups(fields: dict[str, str], frame: pd.DataFrame) -> list[str]:
    """The names of the bars, series or panels: the text columns that the chart's fields point to."""
    names: list[str] = []
    for role in ("panel", "series", "group", "color", "category"):
        column = fields.get(role)
        if column in frame.columns:
            values = frame[column].dropna().drop_duplicates().tolist()
            if values and all(cell_kind(value) == "text" for value in values):
                names += [" ".join(str(value).split()) for value in values]
    return list(dict.fromkeys(names))


def _picture_name(slide: Slide, figure: FigureElement) -> str:
    """The heading that stands directly over one of several pictures, or ""."""
    over = [e for e in slide.elements if isinstance(e, TextElement) and e.role == "label"
            and e.box.y + e.box.height <= figure.box.y + 1
            and e.box.x < figure.box.x + figure.box.width and figure.box.x < e.box.x + e.box.width]
    return max(over, key=lambda e: e.box.y).text if over else ""


def _share_word(chart: ChartSpec, language: str) -> str:
    return config.phrase(language, "workbook", "share") if chart.transform == "share" else ""


def describe_chart(deck: DeckSpec, chart: ChartSpec, frame: pd.DataFrame) -> str:
    """One line for the index. A slide's title describes its only picture; beside another picture it may be about
    that one, so there each chart is described by its own heading, measure and groups."""
    said = []
    for slide in deck.slides:
        figures = [e for e in slide.elements if isinstance(e, FigureElement)]
        own = next((e for e in figures if e.figure_id == chart.id), None)
        if own is None:
            continue
        if len(figures) == 1:
            said.append(slide.title_text())
            continue
        parts, share = _parts(chart), _share_word(chart, deck.language)
        measures = list(dict.fromkeys(name for name in (measure_name(*part, share) for part in parts) if name))
        groups = list(dict.fromkeys(name for fields, _options in parts for name in _groups(fields, frame)))
        more = len(groups) - _INDEX_GROUPS
        listed = ", ".join(groups[:_INDEX_GROUPS]) + (f", +{more}" if more > 0 else "")
        heading = _picture_name(slide, own)
        about = " / ".join(name for name in measures if name != heading)
        said.append(" | ".join(part for part in (heading, about, listed) if part) or slide.title_text())
    return " / ".join(dict.fromkeys(said))


def figure_slides(deck: DeckSpec) -> dict[str, list[tuple[str, str]]]:
    """figure id -> [(slide id, slide title)] for every slide that shows it."""
    shown: dict[str, list[tuple[str, str]]] = {}
    for slide in deck.slides:
        for element in slide.elements:
            if isinstance(element, FigureElement):
                shown.setdefault(element.figure_id, []).append((slide.id, slide.title_text()))
    return shown


def write_xlsx(deck: DeckSpec, charts: list[ChartSpec], scenes: list[DiagramScene],
               tables: dict[str, pd.DataFrame], ledger: FactLedger | None, path: Path,
               group_colors: dict[str, dict[str, str]] | None = None) -> list[str]:
    """Write the workbook; return notes for the person (an Excel chart that could not be added)."""
    notes: list[str] = []
    shown = figure_slides(deck)
    book = xlsxwriter.Workbook(str(path), {
        "default_format_properties": {"font_name": FONT, "font_size": 10},
        "strings_to_formulas": False, "strings_to_numbers": False, "strings_to_urls": False,
    })
    try:
        formats = {
            "header": book.add_format({"bold": True, "bottom": 1}),
            "title": book.add_format({"bold": True, "font_size": 12}),
            "date": book.add_format({"num_format": "yyyy-mm-dd"}),
            "datetime": book.add_format({"num_format": "yyyy-mm-dd hh:mm"}),
        }
        book.set_properties({"title": deck.title, "comments": f"slideengine deck data, format version {FORMAT_VERSION}"})

        index = book.add_worksheet(INDEX_SHEET)
        rows = []
        for chart in charts:
            slides = shown.get(chart.id, [])
            rows.append({"Chart id": chart.id, "Slide": ", ".join(s for s, _t in slides),
                         "Chart type": chart.draw_function, "Sheet": chart.id,
                         "Description": describe_chart(deck, chart, tables[chart.id])})
        for scene in scenes:
            slides = shown.get(scene.id, [])
            rows.append({"Chart id": scene.id, "Slide": ", ".join(s for s, _t in slides),
                         "Chart type": f"diagram ({scene.template})", "Sheet": ", ".join([*_scene_frames(scene), *([f"{scene.id}_basis"] if scene.basis else [])]),
                         "Description": " / ".join(t for _s, t in slides)})
        index.write_string(0, 0, f"Data behind the pictures of: {deck.title}", formats["title"])
        index.write_string(1, 0, f"Format version {FORMAT_VERSION}. Each chart is drawn from its sheet by make_charts.py.")
        _write_table(book, index, pd.DataFrame(rows, columns=["Chart id", "Slide", "Chart type", "Sheet", "Description"]),
                     formats, first_row=3)

        for chart in charts:
            frame = tables[chart.id]
            sheet = book.add_worksheet(chart.id)
            _write_table(book, sheet, frame, formats)
            drawings, reason = _excel_charts(book, chart.id, chart, frame, deck.theme, deck.language, group_colors)
            for place, drawing in enumerate(drawings):
                sheet.insert_chart(1 + place * _CHART_ROWS, len(frame.columns) + 1, drawing)
            if reason:
                notes.append(f"deck_data.xlsx: no Excel chart beside {chart.id}: {reason}")
        for scene in scenes:
            for name, frame in _scene_frames(scene).items():
                _write_table(book, book.add_worksheet(name), frame, formats)
            if scene.basis:
                _write_table(book, book.add_worksheet(f"{scene.id}_basis"), _basis_frame(scene), formats)
        if ledger is not None:
            _write_table(book, book.add_worksheet(FACTS_SHEET), _facts_frame(ledger), formats)
    finally:
        book.close()
    return notes
