"""The small_multiples archetype: the same small chart repeated in a grid, in tiers or as a matrix.

The generated script carries a copy of this source without the package around it, next to
the copies of other drawing modules. A drawing module may not call another one, so the small
bar, line and scatter panels are drawn here. Every module-level name starts with `pan`/`PAN`
so that it cannot collide with a helper of another module in the same script.

Rules for panels (research doc 08, R-SM2, R-SM3; dataviz skill): every panel has the same
chart type; panels of one measure share one value scale; axis texts only on the outer edge;
each panel is named; no second value scale inside a panel; horizontal text only.
"""

import textwrap

from ._base import (
    PX_PER_INCH,
    archetype,
    date_locator,
    date_ticks,
    emphasis_colors,
    format_number,
    math,
    matplotlib,
    new_figure,
    np,
    pd,
    series_colors,
    style_axes,
)

PAN_BAR_MAX_PX = 36         # a bar is at most this thick (dataviz skill)
PAN_SLOT_SHARE = 0.64       # and never fills its slot
PAN_MARKER_PX = 6           # dots in small panels (doc 08, section 4.13: ordinary marker 6)
PAN_LINE_PX = 2
PAN_GAP_PX = 6              # between a mark and its direct label
PAN_TICKS = 3               # value ticks per small panel (builder's choice: small panels, few ticks)
PAN_X_LABELS = 4            # category labels kept along the x axis of a small panel (builder's choice)
PAN_BINS = 10               # histogram bars on the diagonal of a matrix (builder's choice)
PAN_LABEL_CHARS = 22        # a label wraps after this many characters (builder's choice)
PAN_MAX_PANELS = 25         # registry default of options["max_panels"]


def _pan_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _pan_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _pan_columns(fields, role):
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


def _pan_wrap(label):
    """A long label on several lines; line breaks already in the label are kept."""
    return "\n".join("\n".join(textwrap.wrap(line, PAN_LABEL_CHARS)) or line for line in str(label).split("\n"))


def _pan_is_text(values):
    kind = pd.Series(values).dtype
    return not (pd.api.types.is_numeric_dtype(kind) or pd.api.types.is_datetime64_any_dtype(kind))


def _pan_collide(fig, texts):
    """True when two of the texts overlap or one leaves the figure (measured after the layout settles)."""
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    air = fig.dpi / PX_PER_INCH                              # one slide pixel of air around every text
    boxes = [text.get_window_extent(renderer).padded(air) for text in texts]
    edge = fig.bbox.padded(air)
    for index, box in enumerate(boxes):
        if box.x0 < edge.x0 or box.x1 > edge.x1 or box.y0 < edge.y0 or box.y1 > edge.y1:
            return True
        for other in boxes[index + 1:]:
            if box.x0 < other.x1 and other.x0 < box.x1 and box.y0 < other.y1 and other.y0 < box.y1:
                return True
    return False


def _pan_shown_ticks(axis):
    """The tick labels of an axis that are really drawn: visible, not empty, inside the view."""
    if not axis.get_visible():
        return []
    low, high = sorted(axis.get_view_interval())
    slack = (high - low) * 1e-6
    return [tick.label1 for tick in axis.get_major_ticks()
            if low - slack <= tick.get_loc() <= high + slack and tick.label1.get_visible() and tick.label1.get_text()]


def _pan_make_room(fig, panels, horizontal):
    """Widen each panel's value axis until its value labels sit inside the plot area.

    panels: (axes, texts) pairs. Panels that share a scale are widened together by the caller
    passing the same limits afterwards.
    """
    for _attempt in range(4):
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        changed = False
        for ax, texts in panels:
            frame = ax.get_window_extent(renderer)
            low, high = ax.get_xlim() if horizontal else ax.get_ylim()
            start, size = (frame.x0, frame.width) if horizontal else (frame.y0, frame.height)
            grow_low = grow_high = 0.0
            for text in texts:
                box = text.get_window_extent(renderer)
                near, far = (box.x0, box.x1) if horizontal else (box.y0, box.y1)
                anchor = ax.transData.transform(text.xy)[0 if horizontal else 1]
                under, over = start - near, far - (start + size)
                if under > 0.5 and size > anchor - near:
                    grow_low = max(grow_low, (high - low) * under / (size - (anchor - near)))
                if over > 0.5 and size > far - anchor:
                    grow_high = max(grow_high, (high - low) * over / (size - (far - anchor)))
            if grow_low or grow_high:
                (ax.set_xlim if horizontal else ax.set_ylim)(low - grow_low, high + grow_high)
                changed = True
        if not changed:
            return


def _pan_tick_formatter(axis, options):
    """Tick texts with the asked decimals, or as many as the tick step needs when none were asked."""
    unit = options.get("value_unit", "")

    def text(value, _position):
        places = axis.get_majorticklocs()
        step = float(np.min(np.diff(places))) if len(places) > 1 else 1.0
        needed = max(0, -int(math.floor(math.log10(step) + 1e-9))) if step > 0 else 0
        return _pan_number(value, max(options.get("value_decimals", 0), needed), unit)

    return matplotlib.ticker.FuncFormatter(text)


def _pan_title(ax, text, style):
    """The name of a panel, top left, in the small text size."""
    ax.set_title(_pan_wrap(text), loc="left", fontsize=style["font_size_min_pt"], color=style["colors"]["text_primary"],
                 pad=_pan_pt(PAN_GAP_PX))


def _pan_value_ticks(ax, along_x, shown, options, style):
    axis = ax.xaxis if along_x else ax.yaxis
    axis.set_major_locator(matplotlib.ticker.MaxNLocator(PAN_TICKS))
    axis.set_major_formatter(_pan_tick_formatter(axis, options))
    ax.grid(True, axis="x" if along_x else "y")
    ax.tick_params(axis="x" if along_x else "y", labelsize=style["font_size_min_pt"],
                   **({"labelbottom": shown} if along_x else {"labelleft": shown}))


def _pan_x_ticks(ax, xs, text_x, shown, style):
    """A few x tick labels on the outer edge only."""
    if text_x:
        step = max(1, math.ceil(len(xs) / PAN_X_LABELS))
        kept = list(xs)[::step]
        ax.set_xticks(range(0, len(xs), step), [str(item) if shown else "" for item in kept])
    else:
        if pd.api.types.is_datetime64_any_dtype(pd.Series(xs).dtype):
            date_ticks(ax.xaxis, date_locator(ax.xaxis, style, PAN_X_LABELS), show_offset=False)
        else:
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(PAN_X_LABELS, integer=True))
        ax.tick_params(axis="x", labelbottom=shown)
    ax.tick_params(axis="x", labelsize=style["font_size_min_pt"])


def _pan_refuse(options):
    if options.get("three_d"):
        raise ValueError("small_multiples: three_d is not drawn (hard rule: no 3-D)")
    if options.get("dual_axis"):
        raise ValueError("small_multiples: dual_axis is not drawn (hard rule: one value scale per panel)")
    if options.get("diagonal", "none") == "density":
        raise ValueError("small_multiples: diagonal density is not built; use diagonal histogram")
    if options.get("value_axes", "shared") == "independent" and options.get("panel_measure", "same") == "same":
        raise ValueError("small_multiples: independent value scales for one measure are not drawn "
                         "(hard rule: panels of the same measure share one scale)")


def _pan_violins(ax, xs, ys, groups, style):
    """Scott's one-dimensional Gaussian KDE. Scale each silhouette to its own peak."""
    for slot, (group, color) in enumerate(zip(groups, series_colors(style, groups))):
        values = ys[(xs == group).to_numpy() & np.isfinite(ys)]
        if not len(values):
            continue
        if np.ptp(values) > 0:
            bandwidth = values.std(ddof=1) * len(values) ** (-1 / 5)
            # Limit the working array to one panel-height column, even for large groups.
            grid = np.linspace(values.min(), values.max(), style["height_px"])
            density = np.array([np.exp(-.5 * ((values - y) / bandwidth) ** 2).sum() for y in grid])
            half = density / density.max() * PAN_SLOT_SHARE / 2
            ax.fill_betweenx(grid, slot - half, slot + half, color=color, alpha=.8)
        ax.plot(slot, np.median(values), "o", color=style["colors"]["text_primary"],
                markeredgecolor=style["colors"]["surface"], zorder=3)
    ax.set_xlim(-.5, len(groups) - .5)


@archetype("small_multiples")
def draw_small_multiples(data, fields, options, style):
    """One small chart per group or per measure, laid out in a grid, in tiers, on a geo grid or as a matrix.

    The registry gives this composite no field names; the roles below are this function's.
    fields   x        the shared category or x column ("category" and "time" are read as the same role)
             y        the measure: one column with `panel` (long form), or several columns, one panel per
                      column (wide form) ("value" is read as the same role)
             panel    the column whose values make the panels (long form)
             color    layout "matrix": the column that groups the points by colour
             grid_row, grid_column   layout "geo_grid": the cell of each panel (whole numbers from 0)
    options  layout   "grid" (default), "tiers" or "rows" (panels stacked on one shared x axis), "matrix"
                      (every pair of the y columns as a scatter), "geo_grid"
             panel    "any" (default: bars for a text x, lines otherwise), "bar", "line", "scatter", "violin"
             orientation          bars: "h" (default) or "v"; tiers and rows always run along a shared x axis
             share_category_axis  horizontal bars: one row of panels that share the category labels
             panel_measure, value_axes   "same" + "shared" (default): one value scale for all panels;
                                  "different" + "independent": each panel its own zero-based or fitted scale
             by       "position_in_cycle": one narrow panel per position in the cycle (cycle plot); `panel`
                      names the position, or the month of a date x is used
             mean_line   a line at the mean of each panel's values (the registry names this conversion)
             diagonal    layout "matrix": "none" (default) or "histogram"
             max_panels  25 (default): more panels stop the function
             emphasis (panel names), value_labels, value_decimals, value_unit, x_reference_lines (numbers or dates)
    Not built: diagonal "density".
    """
    _pan_refuse(options)
    x_name = fields.get("x") or fields.get("category") or fields.get("time")
    measures = _pan_columns(fields, "y") or _pan_columns(fields, "value")
    panel_name = fields.get("panel")
    if not measures:
        raise ValueError("small_multiples: needs a y (or value) column")
    layout = options.get("layout", "grid")
    if layout == "matrix":
        return _pan_matrix(data, measures, fields.get("color"), options, style)
    if not x_name:
        raise ValueError("small_multiples: needs an x (or category, or time) column")
    if options.get("by") == "position_in_cycle":
        return _pan_cycle(data, x_name, measures[0], panel_name, options, style)

    if panel_name:
        rows = data.dropna(subset=[panel_name, x_name])
        panels = [(str(name), rows[rows[panel_name] == name]) for name in dict.fromkeys(rows[panel_name])]
        panels = [(name, part[x_name], part[measures[0]].astype(float), part) for name, part in panels]
    else:
        rows = data.dropna(subset=[x_name])
        panels = [(str(name), rows[x_name], rows[name].astype(float), rows) for name in measures]
    count = len(panels)
    if not count:
        raise ValueError("small_multiples: no panel to draw")
    most = int(options.get("max_panels", PAN_MAX_PANELS))
    if count > most:
        raise ValueError("small_multiples: %d panels, at most %d on one slide; show fewer groups" % (count, most))
    text_x = _pan_is_text(rows[x_name])
    kind = options.get("panel", "any")
    if kind == "any":
        kind = "bar" if text_x else "line"
    stacked = layout in ("tiers", "rows")
    horizontal = kind == "bar" and not stacked and options.get("orientation", "h") == "h"
    shared = options.get("value_axes", "shared") == "shared"
    colors = style["colors"]
    small = style["font_size_min_pt"]
    names = [name for name, *_rest in panels]
    shades = emphasis_colors(names, options.get("emphasis"), style, lines=kind == "line")
    printer = lambda number: _pan_number(number, options.get("value_decimals"), options.get("value_unit", ""))

    fig = new_figure(style)
    if layout == "geo_grid":
        row_name, column_name = fields.get("grid_row"), fields.get("grid_column")
        if not (row_name and column_name):
            raise ValueError("small_multiples: layout geo_grid needs the grid_row and grid_column fields")
        cells = [(int(part[row_name].iloc[0]), int(part[column_name].iloc[0])) for _n, _x, _y, part in panels]
        grid = fig.add_gridspec(max(row for row, _c in cells) + 1, max(column for _r, column in cells) + 1)
        axes = [fig.add_subplot(grid[row, column]) for row, column in cells]
        lines, columns = grid.nrows, grid.ncols
        places = cells
    else:
        if stacked:
            lines, columns = count, 1
        elif horizontal and options.get("share_category_axis"):
            lines, columns = 1, count
        else:
            columns = min(count, max(1, math.ceil(math.sqrt(count * style["width_px"] / style["height_px"]))))
            lines = math.ceil(count / columns)
        grid = fig.add_gridspec(lines, columns)
        places = [(index // columns, index % columns) for index in range(count)]
        axes = [fig.add_subplot(grid[row, column]) for row, column in places]
    last_in_column = {}
    for index, (row, column) in enumerate(places):
        last_in_column[column] = max(last_in_column.get(column, -1), row)
    first_in_row = {}
    for index, (row, column) in enumerate(places):
        first_in_row[row] = min(first_in_row.get(row, column), column)

    # Row names repeated in every panel are written once, at the left; column names once, at the bottom.
    first_names = [str(item) for item in panels[0][1]]
    same_names = all([str(item) for item in xs] == first_names for _n, xs, _y, _p in panels)
    labelled = []                                              # (axes, value label texts) of the bar panels
    low = min(float(np.nanmin(ys)) for _n, _x, ys, _p in panels)
    high = max(float(np.nanmax(ys)) for _n, _x, ys, _p in panels)
    for ax, (name, xs, ys, _part), shade, (row, column) in zip(axes, panels, shades, places):
        style_axes(ax, style, grid=None)
        _pan_title(ax, options.get("display_names", {}).get(name, name.replace("_", " ")), style)
        outer_x, outer_y = row == last_in_column[column], column == first_in_row[row]
        ys = ys.to_numpy()
        slots = np.arange(len(xs))
        if kind == "violin":
            groups = list(rows[x_name].unique())
            _pan_violins(ax, xs, ys, groups, style)
            if shared:
                span = (high - low) or 1.0
                ax.set_ylim(low - .06 * span, high + .06 * span)
            _pan_value_ticks(ax, False, outer_y or not shared, options, style)
            ax.set_xticks(range(len(groups)),
                          [options.get("display_names", {}).get(str(g), str(g).replace("_", " ")) for g in groups],
                          fontsize=small)
            ax.tick_params(axis="x", labelbottom=outer_x)
        elif kind == "bar":
            fills = shade
            if not horizontal and np.nanmin(ys) < 0:           # a tier of differences: two colours around zero
                fills = [colors["diverging"]["positive" if number >= 0 else "negative"] for number in ys]
            if horizontal:
                thick = min(PAN_SLOT_SHARE, PAN_BAR_MAX_PX * max(len(slots), 1) * lines / style["height_px"])
                ax.barh(slots, np.nan_to_num(ys), height=thick, color=fills, zorder=2)
                share_labels = same_names and layout != "geo_grid" or bool(options.get("share_category_axis"))
                ax.set_yticks(slots, [_pan_wrap(item) for item in xs] if (outer_y or not share_labels) else [""] * len(slots),
                              fontsize=small)
                ax.set_ylim(len(slots) - 0.5, -0.5)
                ax.spines["left"].set_visible(False)
                ax.axvline(0, color=colors["axis"], linewidth=0.8, zorder=2.5)
            else:
                thick = min(PAN_SLOT_SHARE, PAN_BAR_MAX_PX * max(len(slots), 1) * columns / style["width_px"])
                ax.bar(slots, np.nan_to_num(ys), width=thick, color=fills, zorder=2)
                ax.set_xlim(-0.5, len(slots) - 0.5)
                _pan_x_ticks(ax, xs, True, outer_x or not same_names, style)
                ax.spines["bottom"].set_visible(False)
                ax.axhline(0, color=colors["axis"], linewidth=0.8, zorder=2.5)
            texts = []
            if options.get("value_labels", True):
                gap = _pan_pt(PAN_GAP_PX * 0.67)
                for slot, number in zip(slots, ys):
                    if math.isnan(number):
                        continue
                    side = 1 if number >= 0 else -1
                    if horizontal:
                        texts.append(ax.annotate(printer(number), (number, slot), xytext=(side * gap, 0),
                                                 textcoords="offset points", va="center",
                                                 ha="left" if side > 0 else "right", fontsize=small))
                    else:
                        texts.append(ax.annotate(printer(number), (slot, number), xytext=(0, side * gap),
                                                 textcoords="offset points", ha="center",
                                                 va="bottom" if side > 0 else "top", fontsize=small))
            labelled.append((ax, texts))
            if shared:
                (ax.set_xlim if horizontal else ax.set_ylim)(min(low, 0.0), max(high, 0.0))
        else:
            places_x = slots if text_x else xs.to_numpy()
            if kind == "scatter":
                ax.scatter(places_x, ys, color=shade, s=_pan_pt(PAN_MARKER_PX) ** 2, zorder=2)
            else:
                ax.plot(places_x, ys, color=shade, linewidth=_pan_pt(PAN_LINE_PX), solid_capstyle="round",
                        solid_joinstyle="round", zorder=2)
            if options.get("mean_line") and len(ys):
                ax.axhline(float(np.nanmean(ys)), color=colors["context_line"], linewidth=_pan_pt(1), zorder=1.5)
            for mark in options.get("x_reference_lines") or []:
                levels = data[mark].dropna().unique() if isinstance(mark, str) else [
                    mark["value"] if isinstance(mark, dict) else mark]
                for level in levels:
                    ax.axvline(level, color=colors["text_secondary"], linewidth=_pan_pt(1), zorder=1.5)
            if shared:
                span = (high - low) or 1.0
                ax.set_ylim(low - 0.06 * span, high + 0.06 * span)
            _pan_value_ticks(ax, False, outer_y or not shared, options, style)
            _pan_x_ticks(ax, xs, text_x, outer_x, style)
            if outer_x and options.get("x_label"):
                if pd.api.types.is_datetime64_any_dtype(xs.dtype):
                    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y-%m-%d\n%H:%M"))
                ax.set_xlabel(options["x_label"], fontsize=small)

    if kind == "bar":
        _pan_make_room(fig, labelled, horizontal)
        if shared:                                             # one scale again after making room
            ends = [(ax.get_xlim() if horizontal else ax.get_ylim()) for ax, _texts in labelled]
            for ax, _texts in labelled:
                (ax.set_xlim if horizontal else ax.set_ylim)(min(end[0] for end in ends), max(end[1] for end in ends))
        every = [text for _ax, texts in labelled for text in texts]
        ticks = [tick for ax in axes for tick in _pan_shown_ticks(ax.yaxis if horizontal else ax.xaxis)]
        shown = not every or _pan_collide(fig, every + ticks)
        if shown and every:
            for text in every:
                text.remove()
        for (ax, _texts), (row, column) in zip(labelled, places):
            if shown:
                outer = (row == last_in_column[column]) if horizontal else (column == first_in_row[row])
                _pan_value_ticks(ax, horizontal, outer or not shared, options, style)
            else:
                (ax.xaxis if horizontal else ax.yaxis).set_visible(False)
                ax.spines["bottom" if horizontal else "left"].set_visible(False)
    titles = [ax._left_title for ax in axes]
    ticks = [tick for ax in axes for axis in (ax.xaxis, ax.yaxis) for tick in _pan_shown_ticks(axis)]
    if _pan_collide(fig, titles) or _pan_collide(fig, ticks):
        raise ValueError("small_multiples: the %d panels leave no room for their names and labels; show fewer "
                         "panels or shorter names" % count)
    return fig


def _pan_cycle(data, x_name, y_name, panel_name, options, style):
    """A cycle plot: one narrow panel per position in the cycle on one shared value scale."""
    rows = data.dropna(subset=[x_name, y_name])
    if panel_name:
        position = rows[panel_name]
    elif pd.api.types.is_datetime64_any_dtype(rows[x_name].dtype):
        position = rows[x_name].dt.month
    else:
        raise ValueError("small_multiples: by position_in_cycle needs a `panel` column that names the position, "
                         "or a date x column (its month is used)")
    names = list(dict.fromkeys(position)) if panel_name else sorted(set(position))
    most = int(options.get("max_panels", PAN_MAX_PANELS))
    if len(names) > most:
        raise ValueError("small_multiples: %d cycle positions, at most %d on one slide" % (len(names), most))
    values = rows[y_name].astype(float)
    low, high = float(values.min()), float(values.max())
    span = (high - low) or 1.0
    colors = style["colors"]
    shades = emphasis_colors([str(name) for name in names], options.get("emphasis"), style)
    fig = new_figure(style)
    fig.get_layout_engine().set(wspace=0.0, w_pad=0.0)
    axes = fig.subplots(1, len(names), sharey=True, squeeze=False)[0]
    for index, (ax, name, shade) in enumerate(zip(axes, names, shades)):
        style_axes(ax, style, grid="y")
        ys = values[(position == name).to_numpy()].to_numpy()
        ax.plot(np.arange(len(ys)), ys, color=shade, linewidth=_pan_pt(PAN_LINE_PX), solid_capstyle="round",
                solid_joinstyle="round", zorder=2)
        if options.get("mean_line") and len(ys):
            ax.axhline(float(np.mean(ys)), color=colors["text_secondary"], linewidth=_pan_pt(1), zorder=1.5)
        ax.set_xlim(-0.5, max(len(ys) - 0.5, 0.5))
        ax.set_xticks([(len(ys) - 1) / 2], [str(name)], fontsize=style["font_size_min_pt"])
        ax.set_ylim(low - 0.06 * span, high + 0.06 * span)
        if index:
            ax.spines["left"].set_visible(False)
        else:
            label = options.get("y_label") or options.get("display_names", {}).get(y_name, y_name.replace("_", " "))
            _pan_title(ax, label, style)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(PAN_TICKS + 1))
            ax.yaxis.set_major_formatter(_pan_tick_formatter(ax.yaxis, options))
    if _pan_collide(fig, [ax.get_xticklabels()[0] for ax in axes]):
        raise ValueError("small_multiples: the names of the %d cycle positions do not fit side by side; use shorter names"
                         % len(names))
    return fig


def _pan_matrix(data, measures, color_name, options, style):
    """Every pair of the measures as a small scatter; the diagonal names each measure."""
    count = len(measures)
    if count < 2:
        raise ValueError("small_multiples: layout matrix needs at least two y columns")
    if count * count > int(options.get("max_panels", PAN_MAX_PANELS)) and count > 6:
        raise ValueError("small_multiples: a matrix of %d measures has too many panels; choose the pairs that matter" % count)
    rows = data.dropna(subset=measures)
    colors = style["colors"]
    small = style["font_size_min_pt"]
    if color_name:
        groups = list(dict.fromkeys(rows[color_name]))
        key = dict(zip(groups, series_colors(style, len(groups))))
        shades = [key[group] for group in rows[color_name]]
    else:
        groups, shades = [], colors["accent"]
    fig = new_figure(style)
    axes = fig.subplots(count, count, squeeze=False)
    limits = []
    for name in measures:
        low, high = float(rows[name].min()), float(rows[name].max())
        span = (high - low) or 1.0
        limits.append((low - 0.08 * span, high + 0.08 * span))
    for line, y_name in enumerate(measures):
        for column, x_name in enumerate(measures):
            ax = axes[line][column]
            style_axes(ax, style, grid=None)
            ax.set_xlim(*limits[column])
            if line == column:
                ax.set_ylim(0, 1)
                if options.get("diagonal", "none") == "histogram":
                    heights, edges = np.histogram(rows[x_name].astype(float), bins=PAN_BINS, range=limits[column])
                    tallest = max(int(heights.max()), 1)
                    ax.bar(edges[:-1], heights / tallest * 0.62, width=np.diff(edges) * 0.9, align="edge",
                           color=colors["context"], zorder=2)
                ax.text(0.04, 0.94, _pan_wrap(options.get("display_names", {}).get(x_name, x_name.replace("_", " "))), transform=ax.transAxes, ha="left", va="top", fontsize=small)
                ax.yaxis.set_visible(False)
                ax.spines["left"].set_visible(False)
            else:
                ax.set_ylim(*limits[line])
                ax.scatter(rows[x_name], rows[y_name], c=shades, s=_pan_pt(PAN_MARKER_PX) ** 2, zorder=2,
                           edgecolors=colors["surface"], linewidths=_pan_pt(0.5))
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(PAN_TICKS))
                ax.yaxis.set_major_formatter(_pan_tick_formatter(ax.yaxis, options))
                first = 1 if line == 0 else 0                    # the leftmost scatter of a row carries its value texts
                ax.tick_params(axis="y", labelsize=small, labelleft=column == first)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(PAN_TICKS))
            ax.xaxis.set_major_formatter(_pan_tick_formatter(ax.xaxis, options))
            ax.tick_params(axis="x", labelsize=small, labelbottom=line == count - 1)
    if groups:
        handles = [matplotlib.lines.Line2D([], [], linestyle="", marker="o", markersize=_pan_pt(PAN_MARKER_PX), color=key[group])
                   for group in groups]
        fig.legend(handles, [str(group) for group in groups], loc="outside upper left", ncols=len(groups))
    return fig
