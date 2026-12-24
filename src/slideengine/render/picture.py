"""What the outputs need to know about a picture before make_charts.py draws it.

`align_compared` makes the bars of charts that stand side by side comparable by eye. An equal axis range alone does
not: the plot widths and the room for the value labels still differ. It also stands the plots of side-by-side charts
between the same two heights, whatever their axis titles take. The result is written into the options of each chart, so
make_charts.py draws the same picture from the workbook alone.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator

from .. import draw
from ..draw.basic import _bar_collide
from ..specs import ChartSpec, DeckSpec, FigureElement, Size, SpecError
from .style import make_style

# Charts whose marks start at zero and are read by their length -> orientation when the options give none.
LENGTH_CHARTS = {"bar": "h", "grouped_bar": "v", "diverging_bar": "h", "lollipop": "h"}
PX_PER_INCH = draw._base.PX_PER_INCH
VISIBLE_PX = 0.25           # a quarter of a slide pixel is not visible
LEVEL_ATTEMPTS = 4          # the first redraw levels the plots; more are for labels that settle anew in the room left (engine choice)


def chart_options(chart: ChartSpec) -> dict[str, Any]:
    """The options of a chart as its drawing function takes them."""
    options = dict(chart.options)
    if chart.emphasis.targets:
        options["emphasis"] = list(chart.emphasis.targets)
    return options


def draw_chart(chart: ChartSpec, table: pd.DataFrame, theme: str, language: str,
               group_colors: dict[str, dict[str, str]] | None = None):
    """The matplotlib figure of a chart. The caller closes it."""
    style = make_style(theme, language, chart.size.width, chart.size.height, group_colors)
    try:
        return draw.draw(chart.draw_function, table.copy(), dict(chart.fields), chart_options(chart), style)
    except (KeyError, ValueError) as exc:
        plt.close("all")
        raise SpecError(f"chart {chart.id!r} cannot be drawn: {exc}") from exc


def line_looks(chart: ChartSpec, table: pd.DataFrame, theme: str, language: str,
               group_colors: dict[str, dict[str, str]] | None = None) -> tuple[dict[str, str], list[str]]:
    """({series: color} in the picture of a line chart, the series that a second panel draws on an enlarged scale)."""
    fig = draw_chart(chart, table, theme, language, group_colors)
    names = {str(name) for name in table[chart.fields["series"]].dropna()}
    panels = [{line.get_label(): line.get_color() for line in ax.lines if line.get_label() in names} for ax in fig.axes]
    plt.close(fig)
    return panels[0], [name for panel in panels[1:] for name in panel]


def sized_to_slots(deck: DeckSpec, charts: list[ChartSpec]) -> list[ChartSpec]:
    """The charts at the size of their boxes on the fitted deck, which gives a long source line room (render/textfit.py)."""
    boxes = {e.figure_id: e.box for slide in deck.slides for e in slide.elements if isinstance(e, FigureElement)}
    sized = []
    for chart in charts:
        width, height = round(boxes[chart.id].width), round(boxes[chart.id].height)
        same = (width, height) == (chart.size.width, chart.size.height)
        sized.append(chart if same else chart.model_copy(update={"size": Size(width=width, height=height)}))
    return sized


def align_compared(deck: DeckSpec, charts: list[ChartSpec], tables: dict[str, pd.DataFrame],
                   group_colors: dict[str, dict[str, str]] | None = None) -> list[ChartSpec]:
    """Charts on one slide that carry options["value_axis_range"] are compared: the range is equally long in all of them,
    from the same start, and categories they have in common come in one order. The ranges are equal, or in proportion:
    counts out of 300 and out of 400 rows then show the same share by the same length.
    Charts of one kind, or over the same items, that stand side by side get plots of one height without that option too;
    each keeps its own value axis."""
    known = {chart.id: chart for chart in charts}
    for slide in deck.slides:
        together: dict[tuple, list[ChartSpec]] = {}
        for element in slide.elements:
            chart = known.get(element.figure_id) if isinstance(element, FigureElement) else None
            if chart is None or chart.draw_function not in LENGTH_CHARTS or not chart.options.get("value_axis_range"):
                continue
            across = chart.options.get("orientation", LENGTH_CHARTS[chart.draw_function])
            zero_at = round(-chart.options["value_axis_range"][0] / _span(chart), 6)      # where zero lies in the range
            together.setdefault((across, zero_at), []).append(chart)
        for (across, _zero_at), group in together.items():
            if len({chart.id for chart in group}) > 1:
                for chart in _framed(_ordered(group, tables), tables, across == "h", deck, group_colors):
                    known[chart.id] = chart
        for row in _side_by_side(slide, known):
            for chart in _levelled(row, tables, deck, group_colors):
                known[chart.id] = chart
    return [known[chart.id] for chart in charts]


def _side_by_side(slide, known: dict[str, ChartSpec]) -> list[list[ChartSpec]]:
    """The charts of a slide whose boxes stand at one height, row by row, where there are at least two."""
    rows: dict[tuple, dict[str, ChartSpec]] = {}
    for element in slide.elements:
        if isinstance(element, FigureElement) and element.figure_id in known:
            row = rows.setdefault((round(element.box.y), round(element.box.height)), {})
            row[element.figure_id] = known[element.figure_id]
    return [list(row.values()) for row in rows.values() if len(row) > 1]


def _plot_rows(chart: ChartSpec, table: pd.DataFrame, deck: DeckSpec, group_colors) -> dict[str, Any] | None:
    """Where the plot of a drawn chart stands (slide pixels from the lower edge), the items named along its side, and the
    texts it shows. None for a picture of several plots, which has no one floor."""
    fig = draw_chart(chart, table, deck.theme, deck.language, group_colors)
    fig.draw_without_rendering()
    px, frames = fig.dpi / PX_PER_INCH, [ax.get_window_extent() for ax in fig.axes]
    found = None
    if frames and all(abs(frame.y0 - frames[0].y0) + abs(frame.y1 - frames[0].y1) < VISIBLE_PX * px for frame in frames):
        side = fig.axes[0].yaxis
        named = isinstance(side.get_major_locator(), FixedLocator)      # names are put at places of their own
        items = [" ".join(label.get_text().split()) for label in side.get_ticklabels()] if named else []
        texts = sorted(" ".join(text.split()) for text in draw.drawn_texts(fig, include_ticks=False))
        found = {"floor": float(frames[0].y0 / px), "top": float(frames[0].y1 / px), "items": items, "texts": texts}
    plt.close(fig)
    return found


def _levelled(row: list[ChartSpec], tables: dict[str, pd.DataFrame], deck: DeckSpec, group_colors) -> list[ChartSpec]:
    """The charts of a row with their plots between the same two heights, so that an item they share is read straight
    across. Charts belong together when they are of one kind or name the same items. Their value axes stay their own."""
    def seen(charts):
        return [_plot_rows(chart, tables[chart.id], deck, group_colors) for chart in charts]

    together: list[list[tuple[ChartSpec, dict[str, Any]]]] = []
    for chart, plot in zip(row, seen(row)):
        if plot is None:
            continue
        for group in together:
            if any(chart.draw_function == other.draw_function or (plot["items"] and set(plot["items"]) == set(beside["items"]))
                   for other, beside in group):
                group.append((chart, plot))
                break
        else:
            together.append([(chart, plot)])
    levelled = []
    for group in together:
        if len(group) > 1:
            charts, plots = map(list, zip(*group))
            ordered = _ordered(charts, tables)
            if ordered is not charts:
                moved = seen(ordered)
                if (all(moved) and moved[0]["items"] == plots[0]["items"]
                        and any(new["items"] != old["items"] for new, old in zip(moved, plots))):
                    charts, plots = ordered, moved
            levelled += _with_equal_rows(charts, plots, seen)
    return levelled


def _with_equal_rows(charts: list[ChartSpec], plots: list[dict[str, Any]], seen) -> list[ChartSpec]:
    """The charts with room left under and over the plots that reach further than the others. The charts as they came when
    a plot would lose a name or a label by it."""
    below, above = [0.0] * len(charts), [0.0] * len(charts)
    drawn, now = charts, plots
    for _attempt in range(LEVEL_ATTEMPTS):
        floor, top = max(plot["floor"] for plot in now), min(plot["top"] for plot in now)
        if all(floor - plot["floor"] < VISIBLE_PX and plot["top"] - top < VISIBLE_PX for plot in now):
            return drawn
        if top <= floor:
            break
        below = [room + floor - plot["floor"] for room, plot in zip(below, now)]
        above = [room + plot["top"] - top for room, plot in zip(above, now)]
        drawn = [_with(chart, shared_rows={"below_px": round(under, 3), "above_px": round(over, 3)})
                 if max(under, over) >= VISIBLE_PX else chart for chart, under, over in zip(charts, below, above)]
        now = seen(drawn)
        if any(new is None or new["items"] != old["items"] or new["texts"] != old["texts"] for new, old in zip(now, plots)):
            break
    return charts


def _span(chart: ChartSpec) -> float:
    low, high = map(float, chart.options["value_axis_range"])
    if not low < high:
        raise SpecError(f"chart {chart.id!r}: value_axis_range must be [low, high] with low below high, got {[low, high]}")
    return high - low


def _with(chart: ChartSpec, **options: Any) -> ChartSpec:
    return chart.model_copy(update={"options": {**chart.options, **options}})


def _ordered(group: list[ChartSpec], tables: dict[str, pd.DataFrame]) -> list[ChartSpec]:
    """Sorted charts over the same categories take the order of the first one."""
    first = group[0]
    category, sort = first.fields.get("category"), first.options.get("sort")
    value = first.fields.get("value") or first.fields.get("estimate")
    if sort not in ("asc", "desc") or not isinstance(category, str) or not isinstance(value, str):
        return group
    names = set(tables[first.id][category].dropna().astype(str))
    for chart in group:
        plain = chart.options.get("sort") == sort and chart.options.get("sort_by", "value") in ("value", "estimate")
        own = chart.fields.get("category")
        if (not plain or chart.options.get("transform") == "top_n_other" or chart.fields.get("category2")
                or not isinstance(own, str) or set(tables[chart.id][own].dropna().astype(str)) != names):
            return group
    ranked = tables[first.id].dropna(subset=[category, value]).sort_values(value, ascending=sort == "asc", kind="stable")
    order = list(dict.fromkeys(ranked[category].astype(str)))
    return [_with(chart, category_order=order) for chart in group]


def _notes(fig, along: int) -> list:
    """The texts of a chart that move with its value axis."""
    def kept(note) -> bool:
        coords = getattr(note, "xycoords", None)
        return bool(note.get_text()) and (coords[along] if isinstance(coords, tuple) else coords) == "data"

    return [note for note in fig.axes[0].texts if kept(note)]


def _measured(fig, along: int) -> dict[str, Any]:
    """Where the value axis of a drawn chart runs (slide pixels), what it covers, and how far each text at a mark reaches
    before and beyond its value."""
    fig.draw_without_rendering()
    ax, px = fig.axes[0], fig.dpi / PX_PER_INCH
    frame = ax.get_window_extent()
    reach = []
    for note in _notes(fig, along):
        box = note.get_window_extent()
        at = ax.transData.transform([note.xy[0] if along == 0 else 0.0, note.xy[1] if along == 1 else 0.0])[along]
        near, far = (box.x0, box.x1) if along == 0 else (box.y0, box.y1)
        reach.append((float(note.xy[along]), (at - near) / px, (far - at) / px))
    start, end = (frame.x0, frame.x1) if along == 0 else (frame.y0, frame.y1)
    marks = ax.dataLim.intervalx if along == 0 else ax.dataLim.intervaly
    return {"start": start / px, "end": end / px, "marks": (float(marks[0]), float(marks[1])), "reach": reach}


def _limits(low: float, high: float, width: float, reach: list[tuple[float, float, float]]) -> tuple[float, float] | None:
    """The narrowest axis over low..high on which every text at a mark stays inside `width` pixels."""
    for _attempt in range(50):
        unit = width / (high - low)
        under = max([near - (value - low) * unit for value, near, _far in reach] + [0.0])
        over = max([(value - low) * unit + far - width for value, _near, far in reach] + [0.0])
        if under < VISIBLE_PX and over < VISIBLE_PX:
            return low, high
        low, high = low - under / unit, high + over / unit
    return None                                        # the texts are wider than the plot


def _framed(group: list[ChartSpec], tables: dict[str, pd.DataFrame], horizontal: bool, deck: DeckSpec,
            group_colors) -> list[ChartSpec]:
    """The charts with one common value axis: the same part of their range over the same pixels. The limits are worked out
    in shares of the range, which are the same for all of them."""
    along = 0 if horizontal else 1
    spans = [_span(chart) for chart in group]
    for chosen in (group, [_with(chart, value_labels=False) for chart in group]):
        figures = [draw_chart(chart, tables[chart.id], deck.theme, deck.language, group_colors) for chart in chosen]
        seen = [_measured(fig, along) for fig in figures]
        start, end = max(item["start"] for item in seen), min(item["end"] for item in seen)
        low, high = (float(edge) / spans[0] for edge in group[0].options["value_axis_range"])
        low = min([low] + [item["marks"][0] / span for item, span in zip(seen, spans)])
        high = max([high] + [item["marks"][1] / span for item, span in zip(seen, spans)])
        reach = [(value / span, near, far) for item, span in zip(seen, spans) for value, near, far in item["reach"]]
        limits = _limits(low, high, end - start, reach) if end > start else None
        for fig in figures:
            plt.close(fig)
        if limits is None:
            continue
        framed = [_with(chart, shared_frame={"axis": "x" if horizontal else "y",
                                             "limits": [float(edge) * span for edge in limits],
                                             "span_px": [round(float(start), 3), round(float(end), 3)]})
                  for chart, span in zip(chosen, spans)]
        clash = False
        for chart in framed:                           # labels of neighbouring columns can meet on the longer axis
            fig = draw_chart(chart, tables[chart.id], deck.theme, deck.language, group_colors)
            clash = clash or _bar_collide(fig, _notes(fig, along))
            plt.close(fig)
        if not clash:
            return framed
    raise SpecError("the charts " + ", ".join(chart.id for chart in group) + " cannot share one value axis at their size")
