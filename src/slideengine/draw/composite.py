"""Composite forms: composite_layout (charts side by side or stacked) and annotation_overlay
(shaded periods, a threshold line or difference arrows on top of a chart).

The generated script carries a copy of this source without the package around
it, next to the copies of the other drawing modules, all in one namespace. So
everything here uses only what `_base` provides, and every module-level name
starts with `_cp_` or `CP_`. A composite never imports another drawing module:
it calls the charts it holds by their archetype name through `ARCHETYPES`.

A held chart ("part") is written as a dict:

    {"draw_function": "line",            archetype name
     "fields": {"x": "month", ...},      as for that archetype
     "options": {...},                   as for that archetype
     "part": "trend",                    optional: this part reads only the rows whose `part` column says so
     "title": "Weekly orders"}           optional: small heading above the part (composite_layout)

The parts come in options["parts"] (composite_layout) or options["base"] (annotation_overlay);
the generated script copies the source of every archetype named there. Where options carry
none (the gallery passes only the registry item's options), fields["parts"] / fields["base"]
are read instead. All parts read the one sheet of the composite chart.
"""

from ._base import ARCHETYPES, PX_PER_INCH, archetype, format_number, matplotlib, new_figure, np, pd, plt

CP_HAIRLINE_PX = 1            # threshold lines and arrows
CP_LABEL_GAP_PX = 6           # between a mark and its label
CP_MARKER_PX = 9              # visible dot diameter: at least 8 px (dataviz skill)
CP_RING_PX = 2                # surface-coloured ring around a dot
CP_SPAN_ALPHA = 0.5           # shaded period: the grid gray, lighter (research doc 14, CMP-03: light gray)
CP_DASH = (0, (4, 3))         # dashed: threshold and summary lines (never the grid)
CP_WRAP_CHARS = 22            # a note breaks into lines of about this many characters (engine choice)
CP_COLUMN_SLOTS = {"table", "kpi_tiles"}        # slots that sit above or below their neighbour (doc 14: CMP-02, CMP-04)
# Share of the picture a slot takes; the other slots split the rest evenly (engine choice;
# options["shares"] replaces it). Doc 14 gives the arrangement (CMP-02, 04, 07, 15), not the sizes.
CP_SHARES = {"table": 0.35, "kpi_tiles": 0.30, "extension": 0.25, "zoom_panel": 0.40}


def _cp_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _cp_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _cp_wrap(text, width):
    """Break a text into lines of about `width` characters at its spaces."""
    lines, current = [], ""
    for word in str(text).split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = (current + " " + word).strip()
    return "\n".join(lines + [current])


def _cp_rows(data, fields, spec):
    """The rows of the sheet a part reads: those its `part` value names, else those that fill any of its columns."""
    column = fields.get("part")
    if isinstance(column, str) and spec.get("part") is not None:
        rows = data[data[column].astype(str) == str(spec["part"])]
    else:
        used = [name for value in spec.get("fields", {}).values()
                for name in ([value] if isinstance(value, str) else list(value)) if name in data.columns]
        rows = data.dropna(subset=used, how="all") if used else data
    if rows.empty:
        raise ValueError("part %r of the composite has no rows in the sheet" % (spec.get("part") or spec.get("draw_function"),))
    return rows.reset_index(drop=True)


def _cp_draw_into(host, spec, rows, style):
    """Draw one part with its own archetype so that its figure is `host`, a region of the composite."""
    name = spec.get("draw_function")
    if name not in ARCHETYPES:
        raise KeyError("composite part names the unknown drawing archetype %r (known: %s)"
                       % (name, ", ".join(sorted(ARCHETYPES))))
    missing = [column for column in spec.get("fields", {}).values()
               if isinstance(column, str) and column not in rows.columns]
    if missing:
        raise KeyError("composite part %r: chart data has no column(s) %s" % (name, missing))
    if host is not None:                               # a region stands in for the figure the archetype would open
        root = host.get_figure(root=True)
        host.draw_without_rendering = root.draw_without_rendering
        host.get_size_inches = lambda: np.array([host.bbox.width, host.bbox.height]) / root.dpi
        host.set_layout_engine = lambda *args, **kwargs: None     # a part that places its own axes keeps them as placed
        opener, plt.figure = plt.figure, lambda *args, **kwargs: host
        try:
            ARCHETYPES[name](rows, dict(spec.get("fields", {})), dict(spec.get("options") or {}), style)
        finally:
            plt.figure = opener
        return host
    return ARCHETYPES[name](rows, dict(spec.get("fields", {})), dict(spec.get("options") or {}), style)


def _cp_placer(ax, rows, part_fields, axis="x"):
    """place(value): where a category, number or date sits along an axis of a drawn chart."""
    which = ax.xaxis if axis == "x" else ax.yaxis
    ticks = {label.get_text().replace("\n", " "): float(position)
             for position, label in zip(which.get_ticklocs(), which.get_ticklabels()) if label.get_text()}
    fixed = isinstance(which.get_major_locator(), matplotlib.ticker.FixedLocator)
    order = []
    for role in ("x", "category", "time", "date", "row"):
        column = part_fields.get(role)
        if isinstance(column, str) and column in rows.columns:
            order = list(dict.fromkeys(rows[column].dropna().astype(str)))
            break

    def place(value):
        text = str(value)
        if fixed and text in ticks:
            return ticks[text]
        if fixed and text in order:
            return float(order.index(text))
        if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
            return float(value)
        try:
            return float(matplotlib.dates.date2num(pd.Timestamp(value).to_pydatetime()))
        except (ValueError, TypeError):
            raise ValueError("%r cannot be placed on the %s axis of the base chart" % (value, axis)) from None

    return place


def _cp_bars(ax):
    """The bars of a drawn chart (rectangles in data coordinates; a shaded span is not one)."""
    return [patch for patch in ax.patches
            if isinstance(patch, matplotlib.patches.Rectangle) and patch.get_data_transform() is ax.transData]


def _cp_mark_height(ax, low, high=None):
    """The highest top of the base chart's marks between two x positions (one position: the mark there).
    Bars count by their extent; on a chart without bars the points of its lines count."""
    high = low if high is None else high
    low, high = min(low, high), max(low, high)
    tops = [max(bar.get_y(), bar.get_y() + bar.get_height()) for bar in _cp_bars(ax)
            if bar.get_x() <= high and bar.get_x() + bar.get_width() >= low]
    if not tops:
        for line in ax.lines:
            xs, ys = np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)
            if len(xs) > 2 and len(xs) == len(ys) and not np.isnan(ys).all():
                inside = (xs >= low) & (xs <= high) & ~np.isnan(ys)
                if inside.any():
                    tops.append(ys[inside].max())
                elif low == high:
                    known = np.flatnonzero(~np.isnan(ys))
                    tops.append(ys[known[np.argmin(np.abs(xs[known] - low))]])
    if not tops:
        raise ValueError("no mark of the base chart sits at x position %r" % (low,))
    return float(max(tops))


def _cp_table_cells(rows, spec):
    """A table part as (row labels, column heads, {(row, head): value}), from its long or wide form."""
    part_fields = spec.get("fields", {})
    row_name, column_name, measures = part_fields.get("row"), part_fields.get("column"), part_fields.get("value")
    measures = [measures] if isinstance(measures, str) else list(measures or [])
    if not row_name or not measures:
        return [], [], {}
    rows = rows.dropna(subset=[row_name])
    if column_name:
        rows = rows.dropna(subset=[column_name])
        cells = {(str(row), str(head)): value for row, head, value in zip(rows[row_name], rows[column_name], rows[measures[0]])}
        heads = list(dict.fromkeys(rows[column_name].astype(str)))
    else:
        cells = {(str(row), str(head)): value for head in measures for row, value in zip(rows[row_name], rows[head])}
        heads = [str(head) for head in measures]
    return list(dict.fromkeys(rows[row_name].astype(str))), heads, cells


def _cp_chart_categories(rows, spec):
    part_fields = spec.get("fields", {})
    column = part_fields.get("category") or part_fields.get("x")
    return set(rows[column].dropna().astype(str)) if isinstance(column, str) and column in rows.columns else set()


def _cp_data_rows(fig, ax, labels, heads, cells, options, style):
    """A table as data rows under a chart: one line of text per table row, each cell centred under
    the chart's mark of the same name (research doc 14, CMP-02: the data row sits directly under the bars)."""
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    size, color = style["font_size_min_pt"], style["colors"]["text_primary"]
    fig.draw_without_rendering()
    ticks = {label.get_text().replace("\n", " "): position
             for position, label in zip(ax.get_xticks(), ax.get_xticklabels()) if label.get_text()}
    missing = [head for head in heads if head not in ticks]
    if missing:
        raise ValueError("the table's columns %s are not categories along the chart's x axis" % missing)
    frame = ax.get_window_extent()
    lowest = min([label.get_window_extent().y0 for label in ax.get_xticklabels() if label.get_text()] + [frame.y0])
    first = (frame.y0 - lowest) * 72.0 / fig.dpi + _cp_pt(CP_LABEL_GAP_PX) + size * 0.7
    for line, name in enumerate(labels):
        # Each row is a measure. Keep its precision consistent across
        # categories, independently of the measures above and below it.
        row_decimals = decimals
        if row_decimals is None:
            numbers = [cells.get((name, head)) for head in heads]
            row_decimals = max((len(_cp_number(v).partition(".")[2]) for v in numbers
                                if isinstance(v, (int, float, np.number)) and np.isfinite(v)), default=0)
        drop = -(first + line * size * 1.5)
        ax.annotate(name, (0.0, 0.0), xycoords="axes fraction", xytext=(-_cp_pt(CP_LABEL_GAP_PX), drop),
                    textcoords="offset points", ha="right", va="center", annotation_clip=False, fontsize=size,
                    color=style["colors"]["text_secondary"])
        for head in heads:
            value = cells.get((name, head))
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            text = _cp_number(value, row_decimals, unit) if isinstance(value, (int, float, np.number)) else str(value)
            ax.annotate(text, (ticks[head], 0.0), xycoords=("data", "axes fraction"), xytext=(0, drop),
                        textcoords="offset points", ha="center", va="center", annotation_clip=False,
                        fontsize=size, color=color)


@archetype("composite_layout")
def draw_composite_layout(data, fields, options, style):
    """Two or more charts in the slots of one picture.

    fields   part (optional: the column that says which part a row belongs to),
             parts (only when options carry none; see the module text)
    options  slots      names of the slots in order (chart, table, kpi_tiles, extension, zoom_panel, ...)
             parts      one part per slot, in the same order (see the module text)
             direction  "row" (side by side) or "column" (stacked). Default: "column" when a slot is a
                        table or kpi_tiles (the table under the chart, the tiles above it), else "row"
             shares     share of the picture per slot (default: see CP_SHARES)
             share_value_axis  False (default); True gives every part the same y range and keeps the
                        tick labels on the first part only
             relation   "none" or "stated": how the charts relate is written on the slide, not in the picture
    With a zoom_panel slot the x range of that panel is shaded on the first chart.
    With a choropleth slot the bars of the other parts take the map's colour for their value (one
    colour scale for both), and a bar emphasised in its part gets the dark outline the map gives
    its emphasised region.
    A table slot right after a chart whose categories are the table's columns is not a separate
    region: its rows are written under that chart, each cell under the mark of the same name.
    Any other table is drawn by the table archetype in its own region.
    """
    parts = list(options.get("parts") or fields.get("parts") or [])
    slots = list(options.get("slots") or ["chart"] * len(parts))
    if len(parts) < 2 or len(parts) != len(slots):
        raise ValueError("composite_layout needs one part per slot and at least two (slots: %s, parts: %d)"
                         % (slots, len(parts)))
    under = {}                                         # index of a chart part -> the table written under it
    for index in range(1, len(parts)):
        if slots[index] == "table" and index - 1 not in under and slots[index - 1] != "table":
            labels, heads, cells = _cp_table_cells(_cp_rows(data, fields, parts[index]), parts[index])
            if heads and set(heads) <= _cp_chart_categories(_cp_rows(data, fields, parts[index - 1]), parts[index - 1]):
                under[index - 1] = (labels, heads, cells, parts[index].get("options") or {})
    if under:
        kept = [index for index in range(len(parts)) if index - 1 not in under]
        given = options.get("shares")
        options = dict(options, shares=[given[index] for index in kept] if given else None)
        tables = {kept.index(index): table for index, table in under.items()}
        parts, slots = [parts[index] for index in kept], [slots[index] for index in kept]
    else:
        tables = {}
    direction = options.get("direction") or ("column" if CP_COLUMN_SLOTS & set(slots) else "row")
    shares = options.get("shares")
    if not shares:
        fixed = {index: CP_SHARES[slot] for index, slot in enumerate(slots) if slot in CP_SHARES}
        if len(fixed) == len(slots):
            fixed = {}
        rest = (1.0 - sum(fixed.values())) / (len(slots) - len(fixed))
        shares = [fixed.get(index, rest) for index in range(len(slots))]
    if len(slots) == 1:
        shares = [1.0]
    if len(shares) != len(slots) or min(shares) <= 0:
        raise ValueError("shares must give one positive number per slot")
    total = float(sum(shares))

    fig = new_figure(style)
    if direction == "column":
        hosts = fig.subfigures(len(slots), 1, height_ratios=shares, squeeze=False)[:, 0]
    else:
        hosts = fig.subfigures(1, len(slots), width_ratios=shares, squeeze=False)[0]
    drawn = []
    for number, (host, spec, share) in enumerate(zip(hosts, parts, shares)):
        wide = style["width_px"] * (share / total if direction == "row" else 1.0)
        high = style["height_px"] * (share / total if direction == "column" else 1.0)
        rows = _cp_rows(data, fields, spec)
        _cp_draw_into(host, spec, rows, dict(style, width_px=int(round(wide)), height_px=int(round(high))))
        if spec.get("title"):
            host.suptitle(str(spec["title"]), x=0.02, ha="left", fontsize=style["font_size_min_pt"],
                          color=style["colors"]["text_secondary"])
        if number in tables:
            _cp_data_rows(fig, host.axes[0], *tables[number], style)
        drawn.append((host, spec, rows))

    if options.get("share_value_axis"):
        axes = [host.axes[0] for host, _spec, _rows in drawn if host.axes]
        low = min(ax.get_ylim()[0] for ax in axes)
        high = max(ax.get_ylim()[1] for ax in axes)
        for number, ax in enumerate(axes):
            ax.set_ylim(low, high)
            if number:
                ax.tick_params(labelleft=False)
    if "choropleth" in slots:                          # bars beside a map take the map's colour for their value
        scales = [mesh for ax in drawn[slots.index("choropleth")][0].axes for mesh in ax.collections
                  if isinstance(mesh, matplotlib.collections.QuadMesh)]             # the map's colour key
        for slot, (host, spec, _rows) in zip(slots, drawn):
            if slot == "choropleth" or not scales or not host.axes:
                continue
            ax, part_options = host.axes[0], spec.get("options") or {}
            along_x = part_options.get("orientation", "h") == "h"
            names = (ax.yaxis if along_x else ax.xaxis).get_ticklabels()
            spots = (ax.yaxis if along_x else ax.xaxis).get_ticklocs()
            chosen = [spot for spot, name in zip(spots, names) if name.get_text() in set(map(str, part_options.get("emphasis") or []))]
            for bar in _cp_bars(ax):
                bar.set_facecolor(scales[0].to_rgba(bar.get_width() if along_x else bar.get_height()))
                low = bar.get_y() if along_x else bar.get_x()
                if any(low <= spot <= low + (bar.get_height() if along_x else bar.get_width()) for spot in chosen):
                    bar.set_edgecolor(style["colors"]["text_primary"])              # the highlighted region, as on the map
                    bar.set_linewidth(_cp_pt(CP_RING_PX))
    if "zoom_panel" in slots:
        (first, first_spec, first_rows), (zoom, zoom_spec, zoom_rows) = drawn[0], drawn[slots.index("zoom_panel")]
        if first.axes and zoom.axes:
            main = first.axes[0]
            if isinstance(main.xaxis.get_major_locator(), matplotlib.ticker.FixedLocator):
                place = _cp_placer(main, first_rows, first_spec.get("fields", {}))
                column = zoom_spec.get("fields", {}).get("x") or zoom_spec.get("fields", {}).get("category")
                spots = [place(value) for value in zoom_rows[column].dropna()]
                low, high = min(spots) - 0.5, max(spots) + 0.5
            else:
                low, high = zoom.axes[0].get_xlim()
            main.axvspan(low, high, color=style["colors"]["grid"], alpha=CP_SPAN_ALPHA, linewidth=0, zorder=0.5)
    return fig


@archetype("annotation_overlay")
def draw_annotation_overlay(data, fields, options, style):
    """A chart with one layer of notes on top: shaded periods, a threshold line, or difference arrows.

    fields   base (only when options carry none): the chart underneath (see the module text),
             part (optional: the column that says which rows are the base chart's),
             and per kind, columns of the same sheet (the rows that fill them are the notes):
               period_shading_and_event_labels   span_start, span_end, span_label; note_x, note_y, note_text
               summary_or_threshold_line         level, level_label (optional)
               difference_or_growth_arrow        arrow_from, arrow_to, arrow_label
    options  kind       which of the three layers to draw (default summary_or_threshold_line)
             base       the chart underneath (see the module text)
             beyond     for a threshold line: "above" (default), "below" or "none": the base chart's bars and
                        dots on that side of the line take the accent colour, the others turn gray; on a
                        line chart the points on that side get an accent dot
             value_axis "y" (default) or "x": the axis the threshold is a level of
    Every number written by the layer is read from the sheet: a level's label and an arrow's
    label are columns, not results worked out here.
    """
    kind = options.get("kind", "summary_or_threshold_line")
    spec = options.get("base") or fields.get("base")
    if not isinstance(spec, dict):
        raise ValueError("annotation_overlay needs the chart underneath in options['base']")
    palette = style["colors"]
    small, gap = style["font_size_min_pt"], _cp_pt(CP_LABEL_GAP_PX)
    rows = _cp_rows(data, fields, spec)
    fig = _cp_draw_into(None, spec, rows, style)
    ax = fig.axes[0]
    fig.draw_without_rendering()                       # tick labels and limits of the base chart are settled
    place = _cp_placer(ax, rows, spec.get("fields", {}))

    def column(role):
        name = fields.get(role)
        if name and name not in data.columns:
            raise KeyError("chart data has no column %r (field %s)" % (name, role))
        return name

    if kind == "period_shading_and_event_labels":
        start, end, label = column("span_start"), column("span_end"), column("span_label")
        note_x, note_y, note_text = column("note_x"), column("note_y"), column("note_text")
        if not (start and end) and not (note_x and note_y and note_text):
            raise ValueError("period shading needs the fields span_start and span_end, or note_x, note_y and note_text")
        if start and end:
            for _index, row in data.dropna(subset=[start, end]).iterrows():
                left, right = place(row[start]), place(row[end])
                ax.axvspan(left, right, color=palette["grid"], alpha=CP_SPAN_ALPHA, linewidth=0, zorder=0.5)
                if label and pd.notna(row[label]):
                    ax.annotate(str(row[label]), ((left + right) / 2, 1.0), xycoords=("data", "axes fraction"),
                                xytext=(0, -gap), textcoords="offset points", ha="center", va="top",
                                fontsize=small, color=palette["text_secondary"])
        if note_x and note_y and note_text:
            ring = {"edgecolors": palette["surface"], "linewidths": _cp_pt(CP_RING_PX),
                    "s": _cp_pt(CP_MARKER_PX + CP_RING_PX) ** 2}
            for _index, row in data.dropna(subset=[note_x, note_y, note_text]).iterrows():
                spot = (place(row[note_x]), float(row[note_y]))
                ax.scatter([spot[0]], [spot[1]], color=palette["text_primary"], zorder=5, **ring)
                ax.annotate(_cp_wrap(row[note_text], CP_WRAP_CHARS), spot,
                            xytext=(_cp_pt(CP_MARKER_PX / 2 + CP_LABEL_GAP_PX), _cp_pt(CP_MARKER_PX / 2 + CP_LABEL_GAP_PX)),
                            textcoords="offset points", ha="left", va="bottom", fontsize=small)
    elif kind == "summary_or_threshold_line":
        level_name, label_name = column("level"), column("level_label")
        if not level_name:
            raise ValueError("a summary or threshold line needs the field level")
        along_x = options.get("value_axis", "x" if (spec.get("options") or {}).get("orientation") == "h" else "y") == "x"
        beyond = options.get("beyond", "above")
        levels = data.dropna(subset=[level_name]).drop_duplicates(subset=[level_name])
        for _index, row in levels.iterrows():
            level = float(row[level_name])
            look = {"color": palette["axis"], "linewidth": _cp_pt(CP_HAIRLINE_PX), "linestyle": CP_DASH, "zorder": 4}
            text = str(row[label_name]) if label_name and pd.notna(row[label_name]) else ""
            if along_x:
                ax.axvline(level, **look)
                where = {"xy": (level, 1.0), "xycoords": ("data", "axes fraction"), "xytext": (gap, -gap),
                         "ha": "left", "va": "top"}
            else:
                ax.axhline(level, **look)
                where = {"xy": (1.0, level), "xycoords": ("axes fraction", "data"), "xytext": (-gap, gap / 3),
                         "ha": "right", "va": "bottom"}
            if text:
                ax.annotate(text, textcoords="offset points", fontsize=small, color=palette["text_secondary"], **where)
        if beyond in ("above", "below") and len(levels):
            level = float(levels[level_name].iloc[0])

            def past(value):
                return value > level if beyond == "above" else value < level

            for patch in _cp_bars(ax):
                reach = (patch.get_x() + patch.get_width()) if along_x else (patch.get_y() + patch.get_height())
                patch.set_facecolor(palette["accent"] if past(reach) else palette["context"])
            for dots in ax.collections:
                spots = np.asarray(dots.get_offsets(), dtype=float)
                if len(spots) > 1:
                    dots.set_facecolor([palette["accent"] if past(value) else palette["context"]
                                        for value in spots[:, 0 if along_x else 1]])
            if not _cp_bars(ax):
                ring = {"edgecolors": palette["surface"], "linewidths": _cp_pt(CP_RING_PX),
                        "s": _cp_pt(CP_MARKER_PX + CP_RING_PX) ** 2}
                for line in list(ax.lines):
                    xs, ys = np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)
                    if len(xs) > 2 and len(xs) == len(ys):
                        chosen = past(xs if along_x else ys)
                        ax.scatter(xs[chosen], ys[chosen], color=palette["accent"], zorder=5, **ring)
    elif kind == "difference_or_growth_arrow":
        start, end, label = column("arrow_from"), column("arrow_to"), column("arrow_label")
        if not (start and end and label):
            raise ValueError("difference arrows need the fields arrow_from, arrow_to and arrow_label")
        arrows = data.dropna(subset=[start, end])
        low, high = ax.get_ylim()
        # Reserve an arrow band above the base labels and measure their
        # rendered tops after the new limits have settled.
        step = (high - low) * 0.12
        ax.set_ylim(low, high + step * (len(arrows) + 1))
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        air = CP_LABEL_GAP_PX * fig.dpi / PX_PER_INCH
        boxes = [t.get_window_extent(renderer) for t in ax.texts if t.get_visible() and t.get_text()]

        def clear_top(x):
            px, py = ax.transData.transform((x, _cp_mark_height(ax, x)))
            top = max([py] + [b.y1 for b in boxes if b.x0 - air <= px <= b.x1 + air])
            return ax.transData.inverted().transform((px, top + air))[1]
        for number, (_index, row) in enumerate(arrows.iterrows()):
            left, right = place(row[start]), place(row[end])
            tops = clear_top(left), clear_top(right)
            rail = max(high, *tops) + step * (number + 0.5)
            look = {"color": palette["text_primary"], "linewidth": _cp_pt(CP_HAIRLINE_PX), "zorder": 5}
            ax.plot([left, left, right], [tops[0], rail, rail], solid_joinstyle="miter", **look)
            ax.annotate("", (right, tops[1]), xytext=(right, rail),
                        arrowprops={"arrowstyle": "-|>", "color": palette["text_primary"], "shrinkA": 0, "shrinkB": 0,
                                    "linewidth": _cp_pt(CP_HAIRLINE_PX), "mutation_scale": _cp_pt(10)})
            if pd.notna(row[label]):
                ax.annotate(str(row[label]), ((left + right) / 2, rail), xytext=(0, gap / 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=style["font_size_pt"])

    else:
        raise ValueError("annotation_overlay kind %r is not one of period_shading_and_event_labels, "
                         "summary_or_threshold_line, difference_or_growth_arrow" % (kind,))
    return fig
