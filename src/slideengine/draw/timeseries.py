"""Change over time: step_line, area, stacked_area, line_band, combo_bar_line.

The generated script carries a copy of this source without the package around
it, next to the copies of the other drawing modules, all in one namespace. So
everything here uses only what `_base` provides, and every module-level name
starts with `_ts_` or `TS_` so that it cannot replace a name of another module.

Shared rules (dataviz skill; research doc 08 section 4; D001 plan): no title
inside the picture, direct labels before a legend, one accent plus context gray
when something is emphasised, text in the text colours, bars and areas from zero,
x values placed at their real distance, no rotated text.

How the pieces of a chart spec reach these functions (the registry names the
options; these forms are this module's reading of "the chart spec resolves it"):

    a field that takes several columns   fields["lower"], fields["lower2"], fields["lower3"] (or one list)
    reference_lines / x_reference_lines  each entry a number (or date / category for x), a
                                         {"label": ..., "value": ...} pair, or the name of a
                                         column of the sheet that holds that one value
    shaded_spans                         options["spans"] = [{"start", "end", "label"}], or rows of the
                                         sheet under fields span_start, span_end, span_label
    a gap                                a row whose value is empty; rows that are simply absent are not seen
"""

from ._base import (
    place_annotations,
    PX_PER_INCH,
    archetype,
    date_ticks,
    chart_number,
    currency_apart,
    pick_scale,
    scale_decimals,
    short_ticks,
    emphasis_colors,
    format_number,
    math,
    matplotlib,
    money_title,
    new_axes,
    np,
    pd,
    series_colors,
)

# Mark sizes in slide pixels (dataviz skill, references/marks-and-anatomy.md).
TS_MARKER_PX = 9              # visible dot diameter: at least 8 px
TS_RING_PX = 2                # surface-coloured ring around a dot; also the gap between touching fills
TS_LABEL_GAP_PX = 6           # between a mark and its direct label
TS_HAIRLINE_PX = 1            # reference lines, dividers, connectors
TS_BAR_MAX_PX = 44            # a bar is at most this thick
TS_BAR_SLOT_SHARE = 0.64      # and never fills its slot
TS_WASH_ALPHA = 0.10          # area fill: the series hue at about 10 % opacity
TS_BAND_ALPHA = 0.16          # one interval band; nested bands add up, so the inner level is darker (engine choice)
TS_STACK_ALPHA = 0.60         # stacked bands: softened so a large block is not a saturated fill (engine choice)
TS_PLOT_SHARE = 0.8           # width of the plot in shares of the picture, for texts broken before the layout is known
TS_SPAN_ALPHA = 0.5           # shaded period: the grid gray, lighter (research doc 14, CMP-03: light gray)
TS_MAX_AXIS_LABELS = 8        # labels shown along the x axis (same as the line chart)
TS_DASH = (0, (4, 3))         # dashed: reference, forecast and boundary lines (never the grid)
TS_ISO_DATE = r"\d{4}-\d{2}(-\d{2})?([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?"
TS_GAP_NOTE = "No data"       # written at a gap when annotate_gaps is on (options["gap_label"] replaces it)
TS_LOG_NOTE = "log scale"     # added to the title of a logarithmic axis (research doc 08, R-AX5)


def _ts_display(options, column):
    return options.get("display_names", {}).get(column, str(column).replace("_", " "))


def _ts_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _ts_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _ts_columns(fields, role):
    """Columns of a role that may take several: one list, or role, role2, role3, ..."""
    first = fields.get(role)
    if not first:
        return []
    if isinstance(first, (list, tuple)):
        return list(first)
    found, number = [first], 2
    while fields.get(role + str(number)):
        found.append(fields[role + str(number)])
        number += 1
    return found


def _ts_truthy(column):
    """Rows a flag column marks: true, a non-zero number, or the words true / yes / y / 1."""
    if pd.api.types.is_bool_dtype(column.dtype):
        return column.fillna(False).to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(column.dtype):
        return (column.fillna(0) != 0).to_numpy(dtype=bool)
    return column.astype(str).str.strip().str.lower().isin(["true", "yes", "y", "1"]).to_numpy(dtype=bool)


def _ts_decimals(value):
    """Decimal places needed to print a number given in the options as it was given (at most 6)."""
    return len(("%.6f" % abs(float(value))).rstrip("0").split(".")[1])


def _ts_number_formatter(decimals, unit, style):
    return short_ticks(lambda value: _ts_number(value, max(decimals or 0, _ts_decimals(value)), unit), unit, style)


def _ts_positions(column):
    """Where each x value sits: (kind, positions, place).

    kind is "number", "date" or "text". Numbers and dates sit at their value, so uneven
    steps keep their real distance; text keeps the sheet's order, one step apart. Text
    that is ISO dates all through (2024-03 or 2024-03-15) is read as dates.
    place(value) gives the position of any further value on the same axis.
    """
    if pd.api.types.is_numeric_dtype(column.dtype) and not pd.api.types.is_bool_dtype(column.dtype):
        return "number", column.astype(float).to_numpy(), float
    if pd.api.types.is_datetime64_any_dtype(column.dtype):
        dated = column
    else:
        texts = column.astype(str)
        if len(texts) == 0 or not texts.str.fullmatch(TS_ISO_DATE).all():
            order = {item: float(index) for index, item in enumerate(dict.fromkeys(texts))}

            def place_text(value):
                if str(value) not in order:
                    raise ValueError("%r is not one of the x values of the chart" % (value,))
                return order[str(value)]

            return "text", texts.map(order).to_numpy(dtype=float), place_text
        dated = pd.to_datetime(texts, format="ISO8601")
    positions = np.asarray(matplotlib.dates.date2num(dated.to_numpy()), dtype=float)
    return "date", positions, lambda value: float(matplotlib.dates.date2num(pd.Timestamp(value).to_pydatetime()))


def _ts_label_budget(style, characters):
    """How many x labels of that many characters fit side by side in the picture: at most
    TS_MAX_AXIS_LABELS, at least 2. A character is taken as half the text size wide (a Korean one as
    two), plus 0.6 of the text size between labels; about 80 % of the picture's width is the axis."""
    width = (characters * 0.5 + 0.6) * style["font_size_min_pt"] * PX_PER_INCH / 72
    return int(max(2, min(TS_MAX_AXIS_LABELS, style["width_px"] * 0.8 // width)))


def _ts_ticks(ax, kind, positions, column, style, log=False, name="", log_note=TS_LOG_NOTE):
    """Tick labels of the x axis for the kind of x. Dates are printed as numbers (2024-03), in any language."""
    if log:
        if kind != "number" or (positions <= 0).any():
            raise ValueError("a logarithmic x axis needs positive numbers")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda value, _position: _ts_number(value, _ts_decimals(value))))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("%s (%s)" % (name, log_note) if name else log_note)
    elif kind == "text":
        labels = list(dict.fromkeys(column.astype(str)))
        widest = max(sum(2 if ord(letter) > 0x2E7F else 1 for letter in label) for label in labels)
        step = max(1, math.ceil(len(labels) / _ts_label_budget(style, widest)))
        ax.set_xticks(range(0, len(labels), step), labels[::step])
    elif kind == "date":
        locator = matplotlib.dates.AutoDateLocator(minticks=2, maxticks=_ts_label_budget(style, 7))
        date_ticks(ax.xaxis, locator, numeric=True, show_offset=False)
    elif len(positions) and np.all(positions == np.round(positions)):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=_ts_label_budget(style, 6), integer=True))


def _ts_label_above_axis(ax, text, style, side="left"):
    """The value axis title, horizontal above the axis: readable without turning the head."""
    if text:
        ax.annotate(text, (0.0 if side == "left" else 1.0, 1.0), xycoords="axes fraction",
                    xytext=(0, _ts_pt(TS_LABEL_GAP_PX)), textcoords="offset points", ha=side, va="bottom",
                    annotation_clip=False, fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])


def _ts_dot_style(style):
    diameter = _ts_pt(TS_MARKER_PX + TS_RING_PX)
    return {"edgecolors": style["colors"]["surface"], "linewidths": _ts_pt(TS_RING_PX), "s": diameter ** 2}


def _ts_colors(names, options, style, identity, column=None, lines=True):
    """(colours, emphasised names): accent and gray when something is emphasised, else the
    categorical colours when the series need telling apart, else the accent."""
    emphasis = [str(item) for item in options.get("emphasis") or []]
    if not emphasis and options.get("highlight") == "latest" and len(names) > 1:
        emphasis = [str(names[-1])]
    if emphasis:
        return emphasis_colors(names, emphasis, style, column=column, lines=lines, by_color=identity), emphasis
    if identity:
        return series_colors(style, names, column), []
    return [style["colors"]["accent"]] * len(names), []


def _ts_resolve(item, data, text_is_value):
    """One reference entry as a list of (label or None, value). A column name gives one line per
    distinct value of the column, the first one carrying the name. See the accepted forms above."""
    if isinstance(item, dict):
        return [(str(item.get("label", "")), item["value"])]
    if isinstance(item, str) and item in data.columns:
        values = list(dict.fromkeys(data[item].dropna()))
        if not values:
            raise ValueError("reference %r: its column is empty" % item)
        return [(item if index == 0 else "", value) for index, value in enumerate(values)]
    if isinstance(item, str) and not text_is_value:
        raise ValueError("reference %r is a name, not a value: give a number, a {label, value} pair, "
                         "or a column of that name holding the value" % item)
    return [(None, item)]


def _ts_levels(ax, data, options, style, decimals, unit):
    """reference_lines: dashed hairlines across the plot, each named at its left end."""
    colors, gap = style["colors"], _ts_pt(TS_LABEL_GAP_PX)
    found = [entry for item in options.get("reference_lines") or [] for entry in _ts_resolve(item, data, False)]
    levels = [float(value) for _label, value in found]
    # The same scale as the ticks of this axis.
    scale = None if unit == "%" or ax.get_yscale() != "linear" else pick_scale(ax.get_ylim(), style.get("language", "en"))
    for (label, _value), value in zip(found, levels):
        ax.axhline(value, color=colors["axis"], linewidth=_ts_pt(TS_HAIRLINE_PX), linestyle=TS_DASH, zorder=1.5)
        if label is not None:
            text = _ts_display(options, label)
        elif scale:
            text = chart_number(value, scale_decimals(levels, scale), "" if currency_apart(unit, scale) else unit, scale=scale)
        else:
            text = _ts_number(value, max(decimals or 0, _ts_decimals(value)), unit)
        if text:
            ax.annotate(text, (0.0, value), xycoords=("axes fraction", "data"), xytext=(gap, gap / 3),
                        textcoords="offset points", ha="left", va="bottom", fontsize=style["font_size_min_pt"],
                        color=colors["text_secondary"])


def _ts_x_notes(ax, data, fields, options, place, style, rows_taken=0):
    """Shaded spans and x_reference_lines, with their names along the top of the plot (one row each
    for the lines, so that names of neighbouring lines cannot run into each other). The first
    `rows_taken` text rows are left to names the caller writes there. Returns where the lines stand."""
    colors, gap, size = style["colors"], _ts_pt(TS_LABEL_GAP_PX), style["font_size_min_pt"]
    spans = list(options.get("spans") or [])
    if not spans and fields.get("span_start") and fields.get("span_end"):
        rows = data.dropna(subset=[fields["span_start"], fields["span_end"]])
        name = fields.get("span_label")
        spans = [{"start": row[fields["span_start"]], "end": row[fields["span_end"]],
                  "label": row[name] if name else ""} for _index, row in rows.iterrows()]
    if options.get("shaded_spans") and not spans:
        raise ValueError("shaded_spans is on but no span was given (options['spans'] or fields span_start, span_end)")
    for span in spans:
        start, end = place(span["start"]), place(span["end"])
        ax.axvspan(start, end, color=colors["grid"], alpha=TS_SPAN_ALPHA, linewidth=0, zorder=0.5)
        if span.get("label"):
            ax.annotate(str(span["label"]), ((start + end) / 2, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, -gap), textcoords="offset points", ha="center", va="top", fontsize=size,
                        color=colors["text_secondary"])
    first_row = max(rows_taken, 1 if any(span.get("label") for span in spans) else 0)
    marks = [found for item in options.get("x_reference_lines") or [] for found in _ts_resolve(item, data, True)]
    for row, (label, value) in enumerate(marks, start=first_row):
        position = place(value)
        ax.axvline(position, color=colors["axis"], linewidth=_ts_pt(TS_HAIRLINE_PX), linestyle=TS_DASH, zorder=1.5)
        text = str(value) if label is None else _ts_display(options, label)
        if text:
            ax.annotate(text, (position, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(gap, -gap - row * 1.3 * size), textcoords="offset points", ha="left", va="top",
                        fontsize=size, color=colors["text_secondary"])
    return [place(value) for _label, value in marks]


def _ts_stretch_names(curves, breaks, options, style):
    """The name of each stretch of a line that is drawn in parts, on as many text rows as the width between its two
    breaks asks for: a name never reaches into the time of the next stretch."""
    size = style["font_size_min_pt"] * PX_PER_INCH / 72
    first, last = curves[0][1].min(), curves[-1][1].max()
    scale = TS_PLOT_SHARE * style["width_px"] / (last - first or 1)
    names = []
    for (name, xs, *_rest), start, end in zip(curves, [first, *breaks], [*breaks, last]):
        middle = (xs.min() + xs.max()) / 2
        room, lines = 2 * min(middle - start, end - middle) * scale - 2 * TS_LABEL_GAP_PX, []
        for word in _ts_display(options, name).split():
            wide = sum(1.0 if ord(letter) > 0x2E7F else 0.55 for letter in " ".join([*lines[-1:], word])) * size
            if lines and wide <= room:
                lines[-1] += " " + word
            else:
                lines.append(word)
        names.append((middle, "\n".join(lines)))
    return names


def _ts_gap_notes(ax, xs, ys, options, style):
    """annotate_gaps: a short note under each run of empty values that has values on both sides."""
    if not options.get("annotate_gaps"):
        return
    empty = np.isnan(ys)
    index = 1
    while index < len(ys) - 1:
        if empty[index] and not empty[index - 1]:
            stop = index
            while stop < len(ys) and empty[stop]:
                stop += 1
            if stop < len(ys):
                ax.annotate(str(options.get("gap_label", TS_GAP_NOTE)), ((xs[index - 1] + xs[stop]) / 2, 0.0),
                            xycoords=("data", "axes fraction"), xytext=(0, _ts_pt(TS_LABEL_GAP_PX)),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])
            index = stop
        index += 1


def _ts_legend(fig, handles, labels):
    """A legend above the plot, in as many columns as fit the picture's width."""
    for columns in range(len(labels), 0, -1):
        legend = fig.legend(handles, labels, loc="outside upper left", ncols=columns)
        fig.draw_without_rendering()
        if columns == 1 or legend.get_window_extent().x1 <= fig.bbox.x1:
            return legend
        legend.remove()


def _ts_end_labels(fig, ax, ends, style, offset_px=TS_MARKER_PX + TS_LABEL_GAP_PX):
    """Name each mark at its right end: ends = [(x, y, text, legend handle)].

    Labels that would overlap are moved apart vertically and tied back to their end with a
    hairline. When two ends sit closer than one dot, or the labels do not fit the plot's
    height, the names go to a legend above the plot instead.
    """
    if not ends:
        return
    shift = _ts_pt(offset_px)
    texts = [ax.annotate(label, (x, y), xytext=(shift, 0), textcoords="offset points", va="center", ha="left",
                         fontsize=style["font_size_pt"]) for x, y, label, _handle in ends]
    fig.draw_without_rendering()                       # settle the layout, then look for label overlaps
    boxes = [text.get_window_extent() for text in texts]
    points = ax.transData.transform([(x, y) for x, y, _label, _handle in ends])
    device = fig.dpi / PX_PER_INCH                     # device pixels per slide pixel
    frame = ax.get_window_extent()
    order = sorted(range(len(ends)), key=lambda index: (points[index][1], index))
    centers = [box.y0 + box.height / 2 for box in boxes]
    halves = [box.height / 2 + device for box in boxes]             # 1 px of air around each label

    def beside(a, b):
        return boxes[a].x0 < boxes[b].x1 and boxes[b].x0 < boxes[a].x1

    def sweep(sequence, direction):
        placed = []
        for index in sequence:
            moved = True
            while moved:
                moved = False
                for other in placed:
                    need = halves[index] + halves[other]
                    if beside(index, other) and abs(centers[index] - centers[other]) < need - 1e-6:
                        centers[index] = centers[other] + direction * need
                        moved = True
            placed.append(index)

    merged = any(beside(a, b) and math.hypot(*(points[a] - points[b])) < TS_MARKER_PX * device
                 for position, a in enumerate(order) for b in order[position + 1:])
    if not merged:
        sweep(order, +1)
        if max(centers[i] + halves[i] for i in order) > frame.y1:
            for index in order:
                centers[index] = min(centers[index], frame.y1 - halves[index])
            sweep(order[::-1], -1)
    if merged or min(centers[i] - halves[i] for i in order) < frame.y0 - 1e-6:
        for text in texts:
            text.remove()
        _ts_legend(fig, [handle for _x, _y, _label, handle in ends], [label for _x, _y, label, _handle in ends])
        return
    for index, text in enumerate(texts):
        moved = (centers[index] - (boxes[index].y0 + boxes[index].height / 2)) * 72.0 / fig.dpi
        if abs(moved) > 0.5:
            text.xyann = (shift, moved)
            x, y = ends[index][0], ends[index][1]
            ax.annotate("", (x, y), xytext=(shift - _ts_pt(2), moved), textcoords="offset points",
                        arrowprops={"arrowstyle": "-", "color": style["colors"]["axis"], "shrinkA": 0,
                                    "linewidth": _ts_pt(TS_HAIRLINE_PX), "shrinkB": _ts_pt(TS_MARKER_PX / 2 + TS_RING_PX)})


def _ts_series(table, positions, kind, series_name, y_name, connect_gaps):
    """The rows of each line as (name, xs, ys), in x order for numbers and dates. Empty values stay
    in place (they break the line) unless connect_gaps is on."""
    names = list(dict.fromkeys(table[series_name].dropna())) if series_name else [y_name]
    lines = []
    for name in names:
        chosen = (table[series_name] == name).to_numpy() if series_name else np.ones(len(table), dtype=bool)
        xs, rows = positions[chosen], table[chosen]
        if kind != "text":
            order = np.argsort(xs, kind="stable")
            xs, rows = xs[order], rows.iloc[order]
        if connect_gaps:
            kept = rows[y_name].notna().to_numpy()
            xs, rows = xs[kept], rows[kept]
        lines.append((name, xs, rows))
    return lines


def _ts_flush_x(ax, style):
    """An area runs from the first x to the last with no side margin; the x labels then sit a little
    lower, clear of the value label at the corner."""
    ax.margins(x=0)
    ax.tick_params(axis="x", pad=style["font_size_min_pt"] * 0.75)


def _ts_last(ys):
    """Index of the last value that is not empty, or None."""
    found = np.flatnonzero(~np.isnan(ys))
    return int(found[-1]) if len(found) else None


def _ts_table(data, x_name):
    table = data.dropna(subset=[x_name])
    if table.empty:
        raise ValueError("no rows to draw: column %r is empty" % x_name)
    return table


@archetype("step_line")
def draw_step_line(data, fields, options, style):
    """A line that holds its value until the next change, with a dot where the value changes.

    fields   x, y, series (optional), lower and upper (optional: an interval around the line)
    options  band           "none" (default) or "confidence": shade lower..upper
             markers        dot at each change; default True for a single line without a band
             connect_gaps   False (default): an empty value breaks the line
             annotate_gaps  False (default); True writes a note at each gap
             y_from_zero    False (default)
             x_scale        "linear" (default) or "log"
             emphasis, highlight ("latest"), reference_lines, x_reference_lines, shaded_spans
             y_label, x_label, value_decimals, value_unit
    """
    x_name, y_name, series_name = fields["x"], fields["y"], fields.get("series")
    lower_name, upper_name = fields.get("lower"), fields.get("upper")
    banded = options.get("band", "none") != "none" and lower_name and upper_name
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    table = _ts_table(data, x_name)
    kind, positions, place = _ts_positions(table[x_name])
    lines = _ts_series(table, positions, kind, series_name, y_name, options.get("connect_gaps", False))
    colors, emphasis = _ts_colors([name for name, _xs, _rows in lines], options, style, bool(series_name), series_name)
    marked = options.get("markers", not series_name and not banded)

    fig, ax = new_axes(style, grid="y")
    _ts_x_notes(ax, data, fields, options, place, style)
    ends = []
    for (name, xs, rows), color in zip(lines, colors):
        ys = rows[y_name].astype(float).to_numpy()
        front = 3 if str(name) in emphasis else 2
        ax.step(xs, ys, where="post", color=color, solid_joinstyle="round", solid_capstyle="round", zorder=front)
        if banded:
            ax.fill_between(xs, rows[lower_name].astype(float).to_numpy(), rows[upper_name].astype(float).to_numpy(),
                            step="post", color=color, alpha=TS_BAND_ALPHA, linewidth=0, zorder=front - 0.5)
        if marked and len(ys) > 1:
            changed = np.flatnonzero(~np.isnan(ys[1:]) & (ys[1:] != ys[:-1])) + 1
            ax.scatter(xs[changed], ys[changed], color=color, zorder=front + 0.5, **_ts_dot_style(style))
        _ts_gap_notes(ax, xs, ys, options, style)
        last = _ts_last(ys)
        if last is not None:
            ends.append((xs[last], ys[last], _ts_display(options, name), matplotlib.lines.Line2D([], [], color=color)))

    _ts_ticks(ax, kind, positions, table[x_name], style, options.get("x_scale") == "log", options.get("x_label") or _ts_display(options, x_name), options.get("words", {}).get("log", TS_LOG_NOTE))
    if options.get("x_label") and options.get("x_scale") != "log":
        ax.set_xlabel(options["x_label"], fontsize=style["font_size_min_pt"])
    if options.get("y_from_zero"):
        ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(_ts_number_formatter(decimals, unit, style))
    _ts_levels(ax, data, options, style, decimals, unit)
    _ts_label_above_axis(ax, options.get("y_label") or _ts_display(options, y_name), style)
    if series_name:
        _ts_end_labels(fig, ax, ends, style)
    return fig


@archetype("area")
def draw_area(data, fields, options, style):
    """The region between a line and the zero line: a light wash under a line.

    fields   x, y, series (optional; several areas overlap, so keep them few)
    options  zero_baseline  True; False is refused (an area is read from zero)
             log_scale      False; True is refused
             connect_gaps   False (default): an empty value breaks the area
             annotate_gaps  False (default); True writes a note at each gap
             emphasis, highlight ("latest"), reference_lines, x_reference_lines, shaded_spans
             y_label, x_label, value_decimals, value_unit
    Values below zero hang from the zero line (a drawdown has its zero line at the top).
    """
    if options.get("zero_baseline", True) is False:
        raise ValueError("an area is read from the zero line: zero_baseline cannot be off (use a line instead)")
    if options.get("log_scale"):
        raise ValueError("an area cannot have a logarithmic value axis (use a line instead)")
    x_name, y_name, series_name = fields["x"], fields["y"], fields.get("series")
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    table = _ts_table(data, x_name)
    kind, positions, place = _ts_positions(table[x_name])
    lines = _ts_series(table, positions, kind, series_name, y_name, options.get("connect_gaps", False))
    colors, emphasis = _ts_colors([name for name, _xs, _rows in lines], options, style, bool(series_name), series_name)

    fig, ax = new_axes(style, grid="y")
    _ts_x_notes(ax, data, fields, options, place, style)
    ends, low, high = [], 0.0, 0.0
    for (name, xs, rows), color in zip(lines, colors):
        ys = rows[y_name].astype(float).to_numpy()
        front = 3 if str(name) in emphasis else 2
        ax.fill_between(xs, 0, ys, color=color, alpha=TS_WASH_ALPHA, linewidth=0, zorder=front - 0.5)
        ax.plot(xs, ys, color=color, solid_capstyle="round", solid_joinstyle="round", zorder=front)
        _ts_gap_notes(ax, xs, ys, options, style)
        last = _ts_last(ys)
        if last is not None:
            low, high = min(low, float(np.nanmin(ys))), max(high, float(np.nanmax(ys)))
            ends.append((xs[last], ys[last], _ts_display(options, name), matplotlib.lines.Line2D([], [], color=color)))

    ax.axhline(0, color=style["colors"]["axis"], linewidth=_ts_pt(TS_HAIRLINE_PX), zorder=1)
    _ts_ticks(ax, kind, positions, table[x_name], style)
    if options.get("x_label"):
        ax.set_xlabel(options["x_label"], fontsize=style["font_size_min_pt"])
    if low >= 0:
        ax.set_ylim(bottom=0)
    elif high <= 0:
        ax.set_ylim(top=0)
    _ts_flush_x(ax, style)
    ax.yaxis.set_major_formatter(_ts_number_formatter(decimals, unit, style))
    _ts_levels(ax, data, options, style, decimals, unit)
    _ts_label_above_axis(ax, options.get("y_label") or _ts_display(options, y_name), style)
    if series_name:
        _ts_end_labels(fig, ax, ends, style, offset_px=TS_LABEL_GAP_PX)
    notes = []
    for column in options.get("mark_points") or []:
        for _, row in table.dropna(subset=[column, y_name]).iterrows():
            xy = (place(row[x_name]), row[y_name])
            ax.scatter(*xy, color=style["colors"]["accent"], clip_on=False, zorder=4, **_ts_dot_style(style))
            notes.append(ax.annotate(str(row[column]), xy, xytext=(0, _ts_pt(TS_LABEL_GAP_PX)),
                                     textcoords="offset points", ha="center", fontsize=style["font_size_min_pt"]))
    place_annotations(ax, notes, TS_LABEL_GAP_PX)
    return fig


@archetype("stacked_area")
def draw_stacked_area(data, fields, options, style):
    """Series stacked as bands over x; the first series of the sheet lies at the bottom.

    fields   x, series, y (one row per x and series)
    options  stack          "stacked" (default: summed), "percent" (each x scaled to 100 %) or
                            "centered" (stream around a middle line; no value axis)
             zero_baseline  True; False is refused
             log_scale      False; True is refused
             connect_gaps   False (default): a missing value stops the drawing with the reason;
                            True fills it on a straight line between its neighbours
             emphasis, highlight ("latest"), x_reference_lines, shaded_spans
             y_label, x_label, value_decimals, value_unit
    Each band is named at its right end. Negative values are refused (use a waterfall or lines).
    """
    if options.get("zero_baseline", True) is False:
        raise ValueError("stacked bands are read from the zero line: zero_baseline cannot be off")
    if options.get("log_scale"):
        raise ValueError("stacked bands cannot have a logarithmic value axis")
    stack = options.get("stack", "stacked")
    if stack not in ("stacked", "percent", "centered"):
        raise ValueError("stack must be 'stacked', 'percent' or 'centered', not %r" % (stack,))
    x_name, series_name, y_name = fields["x"], fields["series"], fields["y"]
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    table = _ts_table(data, x_name).dropna(subset=[series_name])
    kind, positions, place = _ts_positions(table[x_name])
    names = list(dict.fromkeys(table[series_name]))
    frame = pd.DataFrame({"position": positions, "series": table[series_name].to_numpy(),
                          "value": table[y_name].astype(float).to_numpy()})
    if frame.duplicated(["position", "series"]).any():
        raise ValueError("stacked area needs one row per x and series; some appear more than once")
    wide = frame.pivot(index="position", columns="series", values="value").reindex(columns=names).sort_index()
    if wide.isna().any().any():
        if not options.get("connect_gaps"):
            missing = [str(name) for name in names if wide[name].isna().any()]
            raise ValueError("stacked area needs a value for every series at every x; missing in: %s "
                             "(fill them, or set connect_gaps to join across)" % ", ".join(missing))
        wide = wide.interpolate(method="index", limit_direction="both")
    if (wide < 0).any().any():
        raise ValueError("stacked area cannot show negative values (use lines or a waterfall)")
    total = wide.sum(axis=1)
    if stack == "percent":
        if (total <= 0).any():
            raise ValueError("percent stacking needs a positive total at every x")
        wide = wide.div(total, axis=0) * 100
        total = wide.sum(axis=1)
    colors, _emphasis = _ts_colors(names, options, style, True, fields.get("series"), lines=False)
    surface = style["colors"]["surface"]

    fig, ax = new_axes(style, grid=None if stack == "centered" else "y")
    _ts_x_notes(ax, data, fields, options, place, style)
    xs = wide.index.to_numpy(dtype=float)
    floor = (-total / 2).to_numpy() if stack == "centered" else np.zeros(len(wide))
    ends = []
    for name, color in zip(names, colors):
        top = floor + wide[name].to_numpy()
        ax.fill_between(xs, floor, top, color=color, alpha=TS_STACK_ALPHA, linewidth=0, zorder=2)
        if name != names[-1]:                          # a surface-coloured gap between touching bands
            ax.plot(xs, top, color=surface, linewidth=_ts_pt(TS_RING_PX), zorder=2.5)
        ends.append((xs[-1], (floor[-1] + top[-1]) / 2, str(name),
                     matplotlib.patches.Patch(facecolor=color, alpha=TS_STACK_ALPHA)))
        floor = top

    _ts_ticks(ax, kind, positions, table[x_name], style)
    if options.get("x_label"):
        ax.set_xlabel(options["x_label"], fontsize=style["font_size_min_pt"])
    _ts_flush_x(ax, style)
    if stack == "centered":
        ax.yaxis.set_visible(False)
        ax.spines["left"].set_visible(False)
    else:
        ax.set_ylim(0, 100) if stack == "percent" else ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(_ts_number_formatter(0, "%", style) if stack == "percent"
                                     else _ts_number_formatter(decimals, unit, style))
        _ts_label_above_axis(ax, options.get("y_label") or _ts_display(options, y_name), style)
    _ts_end_labels(fig, ax, ends, style, offset_px=TS_LABEL_GAP_PX)
    return fig


@archetype("line_band")
def draw_line_band(data, fields, options, style):
    """A line with a band or boundary lines around it: interval, forecast fan, spread or envelope.

    fields   x, y (and y2: a second curve), lower and upper (up to lower3 / upper3), series (optional)
             One curve: several lower/upper pairs are nested levels, the innermost darkest.
             Two curves (y, y2) or series: pair k belongs to curve k; with series the pair is read per row.
    options  band            "confidence" (default), "prediction", "quantile", "spread", "envelope": the bands
                             are drawn; "none": they are not
             band_style      "fill" (default) or "lines" (the bounds as two dashed boundary lines)
             band_labels     names of the bands, one per pair (default: the name of each upper column)
             forecast_style  "dashed" (default) or "solid": the forecast part of the line. With one curve
                             the forecast part is the rows that have a band after rows that have none;
                             with series and forecast_divider every series after the first is a forecast
             forecast_divider  False (default); True draws a line where the actuals end
             flag_points     False (default); True marks the points outside the band
             rug             False (default); True ticks the x axis where the data are
             connect_gaps    False (default): an empty value breaks the line
             emphasis, highlight ("latest"), reference_lines, x_reference_lines, shaded_spans
             y_label, x_label, value_decimals, value_unit
    """
    x_name, series_name = fields["x"], fields.get("series")
    y_names = _ts_columns(fields, "y")
    lowers, uppers = _ts_columns(fields, "lower"), _ts_columns(fields, "upper")
    if not y_names:
        raise ValueError("line_band needs the field y")
    if series_name and len(y_names) > 1:
        raise ValueError("line_band takes either two y columns or a series column, not both")
    band_kind = options.get("band", "confidence")
    as_lines = options.get("band_style", "fill") == "lines"
    dashed = options.get("forecast_style", "dashed") == "dashed"
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    palette = style["colors"]
    table = _ts_table(data, x_name)
    kind, positions, place = _ts_positions(table[x_name])
    connect = options.get("connect_gaps", False)

    curves = []                                        # (name, xs, ys, rows, [(lower column, upper column)])
    if series_name:
        for name, xs, rows in _ts_series(table, positions, kind, series_name, y_names[0], connect):
            curves.append((name, xs, rows[y_names[0]].astype(float).to_numpy(), rows, list(zip(lowers[:1], uppers[:1]))))
    else:
        nested = len(y_names) == 1
        for number, y_name in enumerate(y_names):
            (_name, xs, rows), = _ts_series(table, positions, kind, None, y_name, connect)
            pairs = list(zip(lowers, uppers)) if nested else list(zip(lowers[number:number + 1], uppers[number:number + 1]))
            curves.append((y_name, xs, rows[y_name].astype(float).to_numpy(), rows, pairs))
    if band_kind == "none":
        curves = [(name, xs, ys, rows, []) for name, xs, ys, rows, _pairs in curves]
    several = len(curves) > 1
    colors, emphasis = _ts_colors([curve[0] for curve in curves], options, style, several, series_name)
    labels = list(options.get("band_labels") or [])

    fig, ax = new_axes(style, grid="y")
    # Curves that follow each other in time are stretches of one line: it breaks where one ends and the next begins.
    follow = (several and series_name and kind == "date" and not options.get("forecast_divider")
              and all(before[1].max() < after[1].min() for before, after in zip(curves, curves[1:])))
    stretches, breaks = [], []
    if follow:
        marks = [place(value) for item in options.get("x_reference_lines") or [] for _label, value in _ts_resolve(item, data, True)]
        for before, after in zip(curves, curves[1:]):  # a line the caller drew between the two is their break
            ends, starts = before[1].max(), after[1].min()
            breaks.append(next((mark for mark in marks if ends <= mark <= starts), (ends + starts) / 2))
        stretches = _ts_stretch_names(curves, breaks, options, style)
    name_rows = max((text.count("\n") + 1 for _middle, text in stretches), default=0)
    lines_at = _ts_x_notes(ax, data, fields, options, place, style, name_rows)
    notes = list(ax.texts)
    if follow:
        for at in breaks:
            if at not in lines_at:
                ax.axvline(at, color=palette["axis"], linewidth=_ts_pt(TS_HAIRLINE_PX), linestyle=TS_DASH, zorder=1.5)
        for middle, text in stretches:                 # each stretch is named above itself and stays there
            ax.annotate(text, (middle, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, -_ts_pt(TS_LABEL_GAP_PX)), textcoords="offset points", ha="center", va="top",
                        fontsize=style["font_size_min_pt"], color=palette["text_secondary"])
        if sum(map(bool, labels)) == 1:                # one name for all bands stands at the last one
            labels = [""] * (len(curves) - 1) + [next(filter(None, labels))]
    if follow or options.get("shaded_spans") and notes:
        # Leave the label rows above the highest flagged point.
        rows = max(1, name_rows)
        ax.margins(y=((1 + 1.3 * (rows - 1)) * style["font_size_min_pt"] * PX_PER_INCH / 72 + 4 * TS_LABEL_GAP_PX) / style["height_px"])
    ends, divider = [], None
    for number, ((name, xs, ys, rows, pairs), color) in enumerate(zip(curves, colors)):
        front = 3 if str(name) in emphasis else 2
        forecast_from = None                           # index of the last actual point of this curve
        if series_name and options.get("forecast_divider"):
            if number == 0 and _ts_last(ys) is not None:
                divider = xs[_ts_last(ys)]
            forecast_from = 0 if number > 0 else None
        elif not several and pairs:
            has_band = rows[pairs[0][1]].notna().to_numpy()
            first = int(np.argmax(has_band)) if has_band.any() else 0
            if first > 0 and has_band[first:].all():
                forecast_from = first - 1
                divider = xs[forecast_from]
        for level, (lower_name, upper_name) in enumerate(pairs):
            low, high = rows[lower_name].astype(float).to_numpy(), rows[upper_name].astype(float).to_numpy()
            if as_lines:
                for bound in (low, high):
                    ax.plot(xs, bound, color=palette["axis"], linewidth=_ts_pt(TS_HAIRLINE_PX), linestyle=TS_DASH,
                            zorder=front - 0.5)
            else:
                ax.fill_between(xs, low, high, color=color, alpha=TS_BAND_ALPHA, linewidth=0, zorder=front - 0.5)
            last = _ts_last(high)
            position = level if not several else number
            text = labels[position] if position < len(labels) else _ts_display(options, upper_name)
            if last is not None and text:
                handle = (matplotlib.lines.Line2D([], [], color=palette["axis"], linestyle=TS_DASH) if as_lines
                          else matplotlib.patches.Patch(facecolor=color, alpha=TS_BAND_ALPHA * (level + 1)))
                ends.append((xs[last], high[last], text, handle))
            if options.get("flag_points") and level == 0:
                outside = (ys < low) | (ys > high)
                ax.scatter(xs[outside], ys[outside], color=palette["accent"], zorder=front + 1, **_ts_dot_style(style))
        line = {"color": color, "solid_capstyle": "round", "solid_joinstyle": "round", "zorder": front}
        if forecast_from is None:
            ax.plot(xs, ys, **line)
        else:
            ax.plot(xs[:forecast_from + 1], ys[:forecast_from + 1], **line)
            ax.plot(xs[forecast_from:], ys[forecast_from:], linestyle=TS_DASH if dashed else "-", **line)
        last = _ts_last(ys)
        if last is not None:
            ax.scatter([xs[last]], [ys[last]], color=color, zorder=front + 0.5, **_ts_dot_style(style))
            if several and not follow:                 # one curve is named by the axis title above
                ends.append((xs[last], ys[last], _ts_display(options, name), matplotlib.lines.Line2D([], [], color=color)))
        if options.get("rug"):
            # Interpolated points on a fitted curve are not observed exposures.
            rug = xs[rows[fields["observed"]].astype(bool).to_numpy()] if "observed" in fields else xs
            ax.plot(rug, np.zeros(len(rug)), "|", transform=ax.get_xaxis_transform(), color=palette["axis"],
                    markersize=_ts_pt(TS_MARKER_PX), markeredgewidth=_ts_pt(TS_HAIRLINE_PX), clip_on=False, zorder=4)
    if fields.get("context"):
        context = fields["context"]
        vals = table[context].astype(float).to_numpy()
        ax.plot(positions, vals, color=palette["context_line"], linewidth=_ts_pt(TS_HAIRLINE_PX))
        last = _ts_last(vals)
        if last is not None:
            ends.append((positions[last], vals[last], _ts_display(options, context), matplotlib.lines.Line2D([], [], color=palette["axis"])))
    if options.get("forecast_divider") and divider is not None:
        ax.axvline(divider, color=palette["axis"], linewidth=_ts_pt(TS_HAIRLINE_PX), zorder=1.5)

    _ts_ticks(ax, kind, positions, table[x_name], style)
    if options.get("x_label"):
        ax.set_xlabel(options["x_label"], fontsize=style["font_size_min_pt"])
    ax.yaxis.set_major_formatter(_ts_number_formatter(decimals, unit, style))
    _ts_levels(ax, data, options, style, decimals, unit)
    title = options.get("y_label") or (_ts_display(options, y_names[0]) if not several or series_name else "")
    _ts_label_above_axis(ax, money_title(title, unit, ax.get_ylim(), style), style)
    _ts_end_labels(fig, ax, ends, style)
    place_annotations(ax, notes, TS_LABEL_GAP_PX)
    return fig


@archetype("combo_bar_line")
def draw_combo_bar_line(data, fields, options, style):
    """Bars for an amount and a line for another measure over one shared x.

    fields   category, bar_value (and bar_value2: a second bar per slot), line_value,
             flag (optional: rows to accent when highlight is "flagged")
    options  dual_axis      False (default): the line is read on the bars' axis (same unit).
                            True: the line has its own scale on the right. This is the one allowed
                            second scale (amount bars + rate line; registry hard rule HR-16)
             zero_baseline  True; False is refused (bars start at zero)
             log_scale      False; True is refused
             emphasis       categories whose bars take the accent colour (the rest turn gray)
             highlight      "flagged": accent the rows the flag field marks
             value_labels   False (default); True prints each bar's value on its cap
             value_decimals, value_unit   how bar values are printed
             line_decimals, line_unit     how line values are printed (default: as the bars)
             x_label
    Each axis is titled above itself with the colour key and name of what it measures.
    """
    if options.get("zero_baseline", True) is False:
        raise ValueError("bars are read from the zero line: zero_baseline cannot be off")
    if options.get("log_scale"):
        raise ValueError("bars cannot have a logarithmic value axis")
    x_name, line_name = fields["category"], fields["line_value"]
    bar_names = _ts_columns(fields, "bar_value")
    if not bar_names:
        raise ValueError("combo_bar_line needs the field bar_value")
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    line_decimals, line_unit = options.get("line_decimals", decimals), options.get("line_unit", unit)
    dual = bool(options.get("dual_axis", False))
    palette = style["colors"]
    table = _ts_table(data, x_name)
    kind, positions, _place = _ts_positions(table[x_name])
    if kind != "text":
        order = np.argsort(positions, kind="stable")
        positions, table = positions[order], table.iloc[order]
    labels = [str(item) for item in table[x_name]]

    emphasis = [str(item) for item in options.get("emphasis") or []]
    if not emphasis and options.get("highlight") == "flagged" and fields.get("flag"):
        emphasis = [label for label, flagged in zip(labels, _ts_truthy(table[fields["flag"]])) if flagged]
    flagged = options.get("highlight") == "flagged" and fields.get("flag")
    if emphasis or flagged:
        bar_colors = [emphasis_colors(labels, emphasis, style) if emphasis else [palette["context"]] * len(labels)]
        key_colors = [palette["context"]]
        line_color = palette["axis"]
    else:
        key_colors = series_colors(style, len(bar_names) + 1)
        bar_colors, line_color = [[color] * len(labels) for color in key_colors[:-1]], key_colors[-1]
    if (emphasis or flagged) and len(bar_names) > 1:
        raise ValueError("emphasis needs a single bar series")

    fig, ax = new_axes(style, grid="y")
    steps = np.diff(np.unique(positions))
    slot = float(steps.min()) if len(steps) else 1.0
    span = (positions.max() - positions.min()) + slot
    thick = min(TS_BAR_SLOT_SHARE * slot, TS_BAR_MAX_PX * len(bar_names) * span / style["width_px"]) / len(bar_names)
    for number, (bar_name, colors) in enumerate(zip(bar_names, bar_colors)):
        values = table[bar_name].astype(float).to_numpy()
        centers = positions + (number - (len(bar_names) - 1) / 2) * thick
        ax.bar(centers, values, width=thick * (0.92 if len(bar_names) > 1 else 1.0), color=colors, zorder=2)
        if options.get("value_labels", False):
            for center, value in zip(centers, values):
                if not np.isnan(value):
                    away = _ts_pt(TS_LABEL_GAP_PX) if value >= 0 else -_ts_pt(TS_LABEL_GAP_PX)
                    ax.annotate(_ts_number(value, decimals, unit), (center, value), xytext=(0, away),
                                textcoords="offset points", ha="center", va="bottom" if value >= 0 else "top",
                                fontsize=style["font_size_min_pt"])
    ax.axhline(0, color=palette["axis"], linewidth=_ts_pt(TS_HAIRLINE_PX), zorder=2.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(positions.min() - slot / 2, positions.max() + slot / 2)
    ax.yaxis.set_major_formatter(_ts_number_formatter(decimals, unit, style))

    line_ax = ax
    if options.get("split_panels"):
        if dual:
            raise ValueError("split panels already have separate scales")
        grid = fig.add_gridspec(2, 1)
        ax.set_subplotspec(grid[0])
        line_ax = fig.add_subplot(grid[1], sharex=ax)
        ax.tick_params(labelbottom=False)
        line_ax.grid(axis="y")
        line_ax.axhline(0, color=palette["axis"], linewidth=_ts_pt(TS_HAIRLINE_PX))
        line_ax.yaxis.set_major_formatter(_ts_number_formatter(line_decimals, line_unit, style))
    if dual:
        line_ax = ax.twinx()
        for side in ("top", "left", "bottom"):
            line_ax.spines[side].set_visible(False)
        line_ax.tick_params(length=0)
        line_ax.grid(False)
        line_ax.yaxis.set_major_formatter(_ts_number_formatter(line_decimals, line_unit, style))
    line_values = table[line_name].astype(float).to_numpy()
    line_ax.plot(positions, line_values, color=line_color, solid_capstyle="round", solid_joinstyle="round", zorder=3)
    line_ax.scatter(positions, line_values, color=line_color, zorder=3.5, **_ts_dot_style(style))
    if dual and np.nanmin(line_values) >= 0:
        line_ax.set_ylim(bottom=0)

    _ts_ticks(ax, kind, positions, table[x_name], style)
    if options.get("x_label"):
        ax.set_xlabel(options["x_label"], fontsize=style["font_size_min_pt"])
    key = {"frameon": False, "borderaxespad": 0.0, "borderpad": 0.0, "handlelength": 1.0, "handletextpad": 0.4,
           "columnspacing": 1.0, "fontsize": style["font_size_min_pt"], "labelcolor": palette["text_secondary"]}
    bar_keys = [matplotlib.patches.Patch(facecolor=color) for color in key_colors[:len(bar_names)]]
    bar_labels = [_ts_display(options, name) for name in bar_names]
    if emphasis or flagged:
        bar_keys.append(matplotlib.patches.Patch(facecolor=palette["accent"]))
        bar_labels.append(_ts_display(options, fields["flag"]) if flagged else "Highlighted")
    line_key = matplotlib.lines.Line2D([], [], color=line_color, marker="o", markersize=_ts_pt(TS_MARKER_PX) * 0.75)
    lift = (0.0, 1.0 + TS_LABEL_GAP_PX / (style["height_px"] * 0.8))
    if dual:
        ax.legend(bar_keys, bar_labels, loc="lower left", bbox_to_anchor=lift,
                  ncols=len(bar_keys), **key)
        line_ax.legend([line_key], [_ts_display(options, line_name)], loc="lower right", bbox_to_anchor=(1.0, lift[1]), **key)
    else:
        ax.legend(bar_keys + [line_key], bar_labels + [_ts_display(options, line_name)], loc="lower left",
                  bbox_to_anchor=lift, ncols=len(bar_keys) + 1, **key)
    return fig


# ---------------------------------------------------------------- calendar, candles, spans, events

TS_CALENDAR_MAX_WEEKS = 54    # one row of weeks holds at most a year; longer data is split by calendar year
TS_CALENDAR_MAX_YEARS = 4     # 4 years of 7 rows each is what a slide slot can still show (engine choice)
TS_CALENDAR_GAP = 0.08        # share of a day cell left as a surface-coloured gap on each side
TS_WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]     # options["weekday_labels"] replaces them
TS_UP_DOWN = ["Up", "Down"]   # candlestick colour key (options["up_label"], options["down_label"] replace them)
TS_MARKERS = ["o", "D", "s", "^", "v", "X", "P", "*"]               # one shape per marker kind, in this order
TS_LINE_PITCH = 1.25          # distance between text lines, in font sizes
TS_WRAP_CHARS = 18            # an event label breaks into lines of about this many characters (engine choice)


def _ts_scale(column, kind):
    """A further column on an axis of the given kind, as positions (empty values stay empty)."""
    if kind == "number":
        return column.astype(float).to_numpy()
    dated = pd.to_datetime(column.astype(str).where(column.notna()), format="ISO8601") \
        if not pd.api.types.is_datetime64_any_dtype(column.dtype) else column
    positions = np.full(len(dated), np.nan)
    known = dated.notna().to_numpy()
    positions[known] = matplotlib.dates.date2num(dated[known].to_numpy())
    return positions


def _ts_wrap(text, width):
    """Break a text into lines of about `width` characters at its spaces."""
    lines, current = [], ""
    for word in str(text).split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = (current + " " + word).strip()
    return "\n".join(lines + [current])


@archetype("calendar_heatmap")
def draw_calendar_heatmap(data, fields, options, style):
    """One cell per day, weeks left to right and weekdays top to bottom, coloured by value.

    fields   date, value (one row per day)
    options  weekday_labels   seven texts, Monday first (default Mon ... Sun)
             value_decimals, value_unit   how the two ends of the colour key are printed
    Light to dark is low to high; the colour key shows the smallest and the largest value.
    A day without a value is an empty outlined cell. A line marks each month boundary.
    More than about a year of days is split into one band of weeks per calendar year.
    """
    date_name, value_name = fields["date"], fields["value"]
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    table = data.dropna(subset=[date_name])
    if table.empty:
        raise ValueError("no rows to draw: column %r is empty" % date_name)
    days = pd.to_datetime(table[date_name]).dt.normalize()
    if days.duplicated().any():
        raise ValueError("calendar heatmap needs one row per day; some days appear more than once")
    values = pd.Series(table[value_name].astype(float).to_numpy(), index=pd.DatetimeIndex(days)).sort_index().dropna()
    if values.empty:
        raise ValueError("no values to draw in %r" % value_name)
    first, last = values.index[0], values.index[-1]
    if ((last - first).days + first.weekday()) // 7 + 1 <= TS_CALENDAR_MAX_WEEKS:
        blocks = [(first, last)]
    else:
        blocks = [(max(first, pd.Timestamp(year, 1, 1)), min(last, pd.Timestamp(year, 12, 31)))
                  for year in range(first.year, last.year + 1)]
    if len(blocks) > TS_CALENDAR_MAX_YEARS:
        raise ValueError("calendar heatmap shows at most %d years (%d given): aggregate to weeks or months"
                         % (TS_CALENDAR_MAX_YEARS, len(blocks)))
    palette = style["colors"]
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("ts_sequential", palette["sequential"])
    low, high = float(values.min()), float(values.max())
    scale = matplotlib.colors.Normalize(low, high if high > low else low + 1.0)
    names = list(options.get("weekday_labels") or TS_WEEKDAYS)
    size, gap = style["font_size_min_pt"], TS_CALENDAR_GAP

    fig, ax = new_axes(style, grid=None)
    widest = 0
    for number, (start, end) in enumerate(blocks):
        top = number * 9                               # 7 weekday rows, 2 rows of air for the month names
        origin = start - pd.Timedelta(days=start.weekday())
        labels = []
        for day in pd.date_range(start, end, freq="D"):
            week, weekday = (day - origin).days // 7, day.weekday()
            known = day in values.index
            ax.add_patch(matplotlib.patches.Rectangle(
                (week + gap, top + weekday + gap), 1 - 2 * gap, 1 - 2 * gap,
                facecolor=ramp(scale(values[day])) if known else palette["surface"],
                edgecolor="none" if known else palette["grid"], linewidth=_ts_pt(TS_HAIRLINE_PX)))
            widest = max(widest, week + 1)
            if day.day == 1 or day == start:
                column = week + (1 if weekday and day != start else 0)
                labels.append((column, day))
                if day != start:                       # month boundary: a stepped line between the two months
                    path = [(week + 1, top), (week + 1, top + weekday), (week, top + weekday), (week, top + 7)]
                    ax.plot(*zip(*(path if weekday else path[2:])), color=palette["axis"],
                            linewidth=_ts_pt(TS_HAIRLINE_PX), solid_joinstyle="miter", zorder=3)
        kept = [item for index, item in enumerate(labels)
                if index + 1 == len(labels) or labels[index + 1][0] - item[0] >= 4]   # a short first month gets no name
        for index, (column, day) in enumerate(kept):
            ax.annotate(day.strftime("%Y-%m" if index == 0 or day.month == 1 else "%m"), (column, top),
                        xytext=(0, _ts_pt(TS_LABEL_GAP_PX / 2)), textcoords="offset points", ha="left", va="bottom",
                        fontsize=size, color=palette["text_secondary"])
        for weekday in (0, 2, 4, 6):
            ax.annotate(str(names[weekday]), (0, top + weekday + 0.5), xytext=(-_ts_pt(TS_LABEL_GAP_PX), 0),
                        textcoords="offset points", ha="right", va="center", fontsize=size,
                        color=palette["text_secondary"])
    ax.set_xlim(0, widest)
    ax.set_ylim(len(blocks) * 9 - 2, 0)
    # The calendar encodes dates by row and column, not by physical distance.
    ax.set_aspect("auto")
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    key = fig.colorbar(matplotlib.cm.ScalarMappable(norm=scale, cmap=ramp), ax=ax, location="bottom",
                       shrink=0.25, aspect=14, anchor=(0.0, 1.0), pad=0.03)
    key.outline.set_visible(False)
    key.set_ticks([scale.vmin, scale.vmax], labels=[_ts_number(low, decimals, unit),
                                                    _ts_number(high, decimals, unit)], fontsize=size)
    key.ax.tick_params(length=0)
    key.set_label(str(value_name), fontsize=size, color=palette["text_secondary"])
    return fig


@archetype("candlestick")
def draw_candlestick(data, fields, options, style):
    """Open, high, low and close per period: a body from open to close with wicks to high and low.

    fields   time, high, low, close, open (optional), volume (optional),
             moving_average (optional: a column with the average to draw over the candles)
    options  volume_panel    False (default); True adds volume bars in a panel below (needs the field volume)
             moving_average  False (default); True draws the moving_average column as a line
             rise_color      "positive" (default: a rise takes the theme's positive colour) or "negative"
                             (the other way round, as on Korean price charts)
             up_label, down_label   texts of the colour key (default Up, Down)
             y_label, value_decimals, value_unit
    Periods sit at their real time, so days without trading stay empty. Without an open
    column each period is a high-low line with a tick at the close, in one colour.
    """
    time_name, high_name, low_name, close_name = fields["time"], fields["high"], fields["low"], fields["close"]
    open_name, volume_name, average_name = fields.get("open"), fields.get("volume"), fields.get("moving_average")
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    palette = style["colors"]
    table = _ts_table(data, time_name).dropna(subset=[high_name, low_name, close_name])
    kind, positions, _place = _ts_positions(table[time_name])
    if kind == "text":
        raise ValueError("candlestick needs dates or numbers in %r" % time_name)
    order = np.argsort(positions, kind="stable")
    positions, table = positions[order], table.iloc[order]
    high, low, close = (table[name].astype(float).to_numpy() for name in (high_name, low_name, close_name))
    steps = np.diff(np.unique(positions))
    slot = float(steps.min()) if len(steps) else 1.0
    span = (positions.max() - positions.min()) + slot
    thick = min(TS_BAR_SLOT_SHARE * slot, TS_BAR_MAX_PX * span / style["width_px"])
    hair = _ts_pt(TS_HAIRLINE_PX)

    fig, ax = new_axes(style, grid="y")
    panel = None
    if options.get("volume_panel"):
        if not volume_name:
            raise ValueError("volume_panel needs the field volume")
        grid = fig.add_gridspec(2, 1, height_ratios=[3, 1])
        ax.set_subplotspec(grid[0])
        panel = fig.add_subplot(grid[1], sharex=ax)
        for side in ("top", "right"):
            panel.spines[side].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(True, axis="y")
        panel.tick_params(length=0)
        ax.tick_params(labelbottom=False)
        panel.bar(positions, table[volume_name].astype(float).to_numpy(), width=thick, color=palette["context"])
        panel.set_ylim(bottom=0)
        panel.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=3))
        panel.yaxis.set_major_formatter(_ts_number_formatter(0, "", style))
        _ts_label_above_axis(panel, str(volume_name), style)

    handles, names = [], []
    if open_name:
        opened = table[open_name].astype(float).to_numpy()
        rise, fall = palette["diverging"]["positive"], palette["diverging"]["negative"]
        if options.get("rise_color", "positive") == "negative":
            rise, fall = fall, rise
        up = close >= opened
        for chosen, color in ((up, rise), (~up, fall)):
            ax.vlines(positions[chosen], low[chosen], high[chosen], color=color, linewidth=hair, zorder=2)
            ax.bar(positions[chosen], (close - opened)[chosen], bottom=opened[chosen], width=thick, color=color, zorder=3)
            flat = chosen & (close == opened)          # no body: a tick at the price
            ax.hlines(close[flat], positions[flat] - thick / 2, positions[flat] + thick / 2, color=color,
                      linewidth=hair, zorder=3)
        handles = [matplotlib.patches.Patch(facecolor=rise), matplotlib.patches.Patch(facecolor=fall)]
        names = [str(options.get("up_label", TS_UP_DOWN[0])), str(options.get("down_label", TS_UP_DOWN[1]))]
    else:
        ax.vlines(positions, low, high, color=palette["accent"], linewidth=_ts_pt(TS_RING_PX), zorder=2)
        ax.hlines(close, positions, positions + thick / 2, color=palette["accent"], linewidth=_ts_pt(TS_RING_PX), zorder=3)
    if options.get("moving_average"):
        if not average_name:
            raise ValueError("moving_average needs the field moving_average (a column with the average; "
                             "the drawing does not choose a window)")
        look = {"color": palette["axis"], "solid_capstyle": "round", "solid_joinstyle": "round"}
        ax.plot(positions, table[average_name].astype(float).to_numpy(), zorder=4, **look)
        handles.append(matplotlib.lines.Line2D([], [], **look))
        names.append(str(average_name))

    _ts_ticks(panel or ax, kind, positions, table[time_name], style)
    (panel or ax).tick_params(axis="x", pad=style["font_size_min_pt"] * 0.75)    # clear of the corner value label
    ax.set_xlim(positions.min() - slot, positions.max() + slot)
    ax.yaxis.set_major_formatter(_ts_number_formatter(decimals, unit, style))
    _ts_label_above_axis(ax, options.get("y_label") or _ts_display(options, close_name), style)
    if handles:
        _ts_legend(fig, handles, names)
    return fig


@archetype("gantt")
def draw_gantt(data, fields, options, style):
    """One row per task or unit with a bar from start to end, and optional marks along it.

    fields   row, end, start (optional for numbers: the bar then starts at 0), color (optional: a group
             per row, shown by colour with a key), marker_at (optional: where a mark sits on the row),
             marker_kind (optional: what the mark is; one shape per kind, with a key)
    options  bar_style   "bar" (default) or "line" (a thin line per row)
             emphasis    rows drawn in the accent colour (the rest turn gray)
             x_reference_lines, shaded_spans   e.g. a today line (forms: see the module text)
             x_label
    A task may take several sheet rows (more spans, or one row per mark). A row with an end
    but no start, or with start equal to end, is a milestone (a diamond). With marker_kind
    but no marker_at, the mark sits at the end of the row. Ongoing arrows always sit at the end.
    """
    row_name, end_name = fields["row"], fields["end"]
    start_name, color_name = fields.get("start"), fields.get("color")
    at_name, kind_name = fields.get("marker_at"), fields.get("marker_kind")
    palette = style["colors"]
    table = data.dropna(subset=[row_name])
    if table.empty:
        raise ValueError("no rows to draw: column %r is empty" % row_name)
    scale_from = table[end_name].dropna()
    kind, _positions, place = _ts_positions(scale_from)
    if kind == "text":
        raise ValueError("gantt needs dates or numbers in %r" % end_name)
    ends = _ts_scale(table[end_name], kind)
    if start_name:
        starts = _ts_scale(table[start_name], kind)
    elif kind == "number":
        starts = np.zeros(len(table))
    else:
        raise ValueError("gantt with dates needs the field start")
    rows = list(dict.fromkeys(table[row_name].astype(str)))
    line_of = table[row_name].astype(str).map({name: index for index, name in enumerate(rows)}).to_numpy(dtype=float)
    pitch = style["height_px"] * 0.8 / len(rows)       # about 80 % of the picture's height holds the rows
    size = style["font_size_pt"] if pitch >= style["font_size_pt"] * TS_LINE_PITCH * PX_PER_INCH / 72 \
        else style["font_size_min_pt"]
    if pitch < size * 1.1 * PX_PER_INCH / 72:
        raise ValueError("%d rows do not fit a picture %d px high at the smallest text size: show fewer rows"
                         % (len(rows), style["height_px"]))

    handles, names = [], []
    emphasis = [str(item) for item in options.get("emphasis") or []]
    if emphasis:
        colors = np.array(emphasis_colors(list(table[row_name].astype(str)), emphasis, style))
    elif color_name:
        groups = list(dict.fromkeys(table[color_name].dropna().astype(str)))
        shade = dict(zip(groups, series_colors(style, len(groups))))
        colors = np.array([shade.get(str(item), palette["context"]) for item in table[color_name]])
        handles = [matplotlib.patches.Patch(facecolor=shade[group]) for group in groups]
        names = groups
    else:
        colors = np.array([palette["accent"]] * len(table))

    fig, ax = new_axes(style, grid="x")
    _ts_x_notes(ax, data, fields, options, place, style)
    spans = ~np.isnan(ends) & ~np.isnan(starts) & (ends != starts)
    if kind_name or at_name:
        # Repeated rows can place multiple markers on one participant's span.
        spans &= ~table.duplicated([row_name, end_name] + ([start_name] if start_name else [])).to_numpy()
    if options.get("bar_style", "bar") == "line":
        ax.hlines(line_of[spans], starts[spans], ends[spans], colors=list(colors[spans]),
                  linewidth=_ts_pt(TS_RING_PX), zorder=2)
    else:
        thick = min(TS_BAR_SLOT_SHARE, TS_BAR_MAX_PX * len(rows) / style["height_px"])
        ax.barh(line_of[spans], (ends - starts)[spans], left=starts[spans], height=thick, color=list(colors[spans]),
                zorder=2)
    dots = _ts_dot_style(style)
    points = ~np.isnan(ends) & (np.isnan(starts) | (ends == starts)) & bool(start_name)
    if points.any():                                   # milestones
        ax.scatter(ends[points], line_of[points], marker="D", color=palette["text_primary"], zorder=4, **dots)
    if kind_name or at_name:
        where = _ts_scale(table[at_name], kind) if at_name else ends
        kinds = table[kind_name].astype(str).where(table[kind_name].notna()) if kind_name else pd.Series("", index=table.index)
        ongoing = kinds.str.strip().str.casefold().eq("ongoing").fillna(False).to_numpy(dtype=bool)
        where = np.where(ongoing, ends, where)
        marked = ~np.isnan(where) & kinds.notna().to_numpy()
        for number, name in enumerate(dict.fromkeys(kinds[marked])):
            if number >= len(TS_MARKERS):
                raise ValueError("more than %d kinds of marks: fold some together" % len(TS_MARKERS))
            chosen = marked & (kinds == name).to_numpy()
            marker = ">" if ongoing[chosen].all() else TS_MARKERS[number]
            ax.scatter(where[chosen], line_of[chosen], marker=marker, color=palette["text_primary"],
                       zorder=4, **dots)
            if name:
                handles.append(matplotlib.lines.Line2D([], [], linestyle="none", marker=marker,
                                                       color=palette["text_primary"], markersize=_ts_pt(TS_MARKER_PX)))
                names.append(name)

    ax.set_yticks(range(len(rows)), rows, fontsize=size)
    ax.set_ylim(len(rows) - 0.5, -0.5)                 # first row of the sheet on top
    ax.spines["left"].set_visible(False)
    if kind == "date":
        ax.xaxis.axis_date()
        _ts_ticks(ax, kind, ends, table[end_name], style)
    if options.get("x_label"):
        ax.set_xlabel(options["x_label"], fontsize=style["font_size_min_pt"])
    if handles:
        _ts_legend(fig, handles, names)
    return fig


@archetype("timeline")
def draw_timeline(data, fields, options, style):
    """Events as dots on a time line, each with a short label, alternately above and below.

    fields   time, event
    options  emphasis   events drawn in the accent colour (the rest turn gray)
             x_label
    Events sit at their real time. Labels that would run into each other move one level
    further from the line; a long label breaks into lines. When the labels do not fit even
    at the smallest text size, the drawing stops and says so.
    """
    time_name, event_name = fields["time"], fields["event"]
    palette = style["colors"]
    table = _ts_table(data, time_name).dropna(subset=[event_name])
    kind, positions, _place = _ts_positions(table[time_name])
    if kind == "text":
        raise ValueError("timeline needs dates or numbers in %r" % time_name)
    order = np.argsort(positions, kind="stable")
    positions = positions[order]
    events = [str(item) for item in table[event_name].iloc[order]]
    colors = emphasis_colors(events, options.get("emphasis"), style)

    fig, ax = new_axes(style, grid=None)
    ax.axhline(0, color=palette["axis"], linewidth=_ts_pt(TS_HAIRLINE_PX), zorder=1)
    ax.scatter(positions, np.zeros(len(positions)), color=colors, zorder=3, **_ts_dot_style(style))
    ax.set_ylim(-1, 1)
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    pad = (positions.max() - positions.min()) * 0.04 or 1.0
    ax.set_xlim(positions.min() - pad, positions.max() + pad)
    if kind == "date":
        ax.xaxis.axis_date()
    _ts_ticks(ax, kind, positions, table[time_name], style)
    if options.get("x_label"):
        ax.set_xlabel(options["x_label"], fontsize=style["font_size_min_pt"])

    device = fig.dpi / PX_PER_INCH
    for size in (style["font_size_pt"], style["font_size_min_pt"]):
        texts = [ax.annotate(_ts_wrap(event, TS_WRAP_CHARS), (x, 0), xytext=(0, 0), textcoords="offset points",
                             ha="center", fontsize=size) for x, event in zip(positions, events)]
        fig.draw_without_rendering()
        frame = ax.get_window_extent()
        boxes = [text.get_window_extent() for text in texts]
        pitch = max(box.height for box in boxes) + TS_LABEL_GAP_PX * device
        base = (TS_MARKER_PX / 2 + TS_LABEL_GAP_PX) * device
        placed, plan = {}, []                          # (side, level) -> [(left, right)]
        for index, box in enumerate(boxes):
            center = ax.transData.transform((positions[index], 0))[0]
            left = min(max(center - box.width / 2, frame.x0), frame.x1 - box.width)
            side, level = (1 if index % 2 == 0 else -1), 1
            while any(left < right + TS_LABEL_GAP_PX * device and other < left + box.width + TS_LABEL_GAP_PX * device
                      for other, right in placed.get((side, level), [])):
                level += 1
            placed.setdefault((side, level), []).append((left, left + box.width))
            plan.append((side, level, left + box.width / 2 - center))
        deepest = max(level for _side, level, _shift in plan)
        if base + deepest * pitch <= frame.height / 2:
            break
        for text in texts:
            text.remove()
    else:
        raise ValueError("%d event labels do not fit the picture without overlapping: show fewer events "
                         "or shorter labels" % len(events))
    for text, (side, level, shift) in zip(texts, plan):
        away = side * (base + (level - 1) * pitch) * 72.0 / fig.dpi
        text.set_va("bottom" if side > 0 else "top")
        text.xyann = (shift * 72.0 / fig.dpi, away)
        ax.annotate("", text.xy, xytext=(0, away), textcoords="offset points",
                    arrowprops={"arrowstyle": "-", "color": palette["grid"], "linewidth": _ts_pt(TS_HAIRLINE_PX),
                                "shrinkA": 0, "shrinkB": _ts_pt(TS_MARKER_PX / 2 + TS_RING_PX)})
    return fig
