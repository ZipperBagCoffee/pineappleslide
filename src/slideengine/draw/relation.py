"""Relation archetypes: bubble, heatmap.

The generated script carries a copy of this source without the package around it,
so everything here uses only what `_base` provides and the module-level names
below. Those names start with `_rl_` / `RL_` so that they cannot collide with the
helpers of another drawing module inside one generated script.

Shared rules (dataviz skill; D001 plan): no title inside the picture, direct labels
before a legend, one accent plus context gray when something is emphasised, numbers
as colour only on the theme's one-hue ramp (or its two poles around neutral gray for
values with a centre), and every colour or size scale explained inside the picture.

What a chart spec would resolve by name arrives as data: a named reference line or
marked point is a column of the sheet with that name.
"""

from ._base import (
    place_annotations,
    PX_PER_INCH,
    archetype,
    date_locator,
    date_ticks,
    emphasis_colors,
    format_number,
    math,
    matplotlib,
    new_axes,
    new_figure,
    np,
    pd,
    series_colors,
    style_axes,
)

RL_MARKER_PX = 8            # dataviz skill: a dot is at least 8 px
RL_GAP_PX = 6               # between a mark and its label
RL_CELL_GAP_PX = 2          # surface gap between touching cells (dataviz skill)
RL_BUBBLE_MAX_PX = 48       # diameter of the largest bubble on measured axes (engine choice)
RL_BUBBLE_ALPHA = 0.6       # bubbles are see-through so that overlaps stay readable (doc 14, GEN-078)
RL_WORDS = {"no_data": "No data", "small_n": "Too few answers", "flow_sent": "Total sent", "flow_received": "Total received",
            "flow_net": "Net inflow (received − sent)"}


def _rl_display(options, column):
    return options.get("display_names", {}).get(column, str(column).replace("_", " "))


def _rl_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _rl_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _rl_ramp(style, palette="sequential"):
    """The theme's value ramp as a colormap: one hue light to dark, or two poles around neutral gray."""
    colors = style["colors"]
    if palette == "diverging":
        stops = [colors["diverging"]["negative"], colors["diverging"]["neutral"], colors["diverging"]["positive"]]
    else:
        stops = list(colors["sequential"])
    # an odd number of steps, so that the middle of a diverging ramp is exactly its neutral colour
    return matplotlib.colors.LinearSegmentedColormap.from_list("theme_" + palette, stops, N=257)


def _rl_ink(fill, style):
    """Text colour on a filled mark: near-black or the surface colour, whichever contrasts more (WCAG luminance)."""
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in matplotlib.colors.to_rgb(fill)]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return style["colors"]["text_primary"] if luminance > 0.179 else style["colors"]["surface"]


def _rl_auto_ticks(axis, unit=""):
    """Tick texts through format_number, with as many decimals as the tick step needs."""

    def text(value, _position):
        ticks = np.asarray(axis.get_majorticklocs(), dtype=float)
        step = abs(value) if axis.get_scale() == "log" else (float(np.min(np.diff(ticks))) if len(ticks) > 1 else 1.0)
        # Tick steps such as 2.5 and 0.025 need one more place than the exponent alone.
        decimals = len(("%.12f" % float("%.9g" % step)).rstrip("0").partition(".")[2]) if step > 0 else 0
        return _rl_number(value, decimals, unit)

    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(text))


def _rl_label_above(ax, text, style):
    """An axis label, horizontal at the top left: readable without turning the head."""
    if text:
        ax.annotate(text, (0.0, 1.0), xycoords="axes fraction", xytext=(0, _rl_pt(RL_GAP_PX)),
                    textcoords="offset points", ha="left", va="bottom", annotation_clip=False,
                    fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])


def _rl_texts(fig):
    """The texts that are really drawn: visible with every parent visible, tick labels only for ticks in view."""
    found = []

    def walk(artist):
        if not artist.get_visible():
            return
        if isinstance(artist, matplotlib.axis.Axis):
            low, high = sorted(artist.get_view_interval())
            slack = (high - low) * 1e-6
            for tick in artist.get_major_ticks() + artist.get_minor_ticks():
                if low - slack <= tick.get_loc() <= high + slack:
                    found.extend(label for label in (tick.label1, tick.label2)
                                 if label.get_visible() and label.get_text().strip())
            found.extend(item for item in (artist.label, artist.offsetText)
                         if item.get_visible() and item.get_text().strip())
        elif isinstance(artist, matplotlib.text.Text):
            if artist.get_text().strip():
                found.append(artist)
        else:
            for child in artist.get_children():
                walk(child)

    walk(fig)
    return found


def _rl_overlap(first, second, slack):
    """Do two text boxes share more than `slack` device pixels in both directions?"""
    wide = min(first.x1, second.x1) - max(first.x0, second.x0)
    high = min(first.y1, second.y1) - max(first.y0, second.y0)
    return wide > slack and high > slack


def _rl_keep_readable(fig, optional):
    """Hide each optional text that would leave the picture or run into a text already kept. Earlier entries win."""
    if not optional:
        return []
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    slack = fig.dpi / PX_PER_INCH                      # one slide pixel
    chosen = {id(text) for text in optional}
    kept = [text.get_window_extent(renderer) for text in _rl_texts(fig) if id(text) not in chosen]
    hidden = []
    for text in optional:
        box = text.get_window_extent(renderer)
        inside = box.x0 >= 0 and box.y0 >= 0 and box.x1 <= width and box.y1 <= height
        if inside and not any(_rl_overlap(box, other, slack) for other in kept):
            kept.append(box)
        else:
            text.set_visible(False)
            hidden.append(text)
    return hidden


def _rl_labels_collide(fig, axis):
    """Do the tick labels of this axis run into their neighbours or into any other text of the picture? Names side by side
    need a gap to be read apart. Names on lines of their own only must not overlap."""
    fig.draw_without_rendering()
    slack = fig.dpi / PX_PER_INCH
    labels = [label for label in axis.get_ticklabels() if label.get_visible() and label.get_text().strip()]
    mine = {id(label) for label in labels}
    boxes = [label.get_window_extent() for label in labels]
    others = [text.get_window_extent() for text in _rl_texts(fig) if id(text) not in mine]
    gap = 0 if isinstance(axis, matplotlib.axis.YAxis) else slack * RL_GAP_PX
    return (any(_rl_overlap(first, second, -gap) for first, second in zip(boxes, boxes[1:]))
            or any(_rl_overlap(box, other, slack) for box in boxes for other in others))


def _rl_legend(fig, handles, texts):
    """A legend above the plot, in as many columns (at most four) as fit the picture's width."""
    for columns in range(min(len(handles), 4), 0, -1):
        legend = fig.legend(handles, texts, loc="outside upper left", ncols=columns)
        fig.draw_without_rendering()
        if columns == 1 or legend.get_window_extent().x1 <= fig.bbox.x1:
            return legend
        legend.remove()


def _rl_fold(text, lines):
    """The text on about this many lines, broken only between words."""
    words, rows = str(text).split(), [""]
    for word in words:
        if rows[-1] and len(rows[-1]) + 1 + len(word) > max(len(str(text)) / lines, *map(len, words)):
            rows.append("")
        rows[-1] += (" " if rows[-1] else "") + word
    return "\n".join(rows)


def _rl_category_ticks(fig, axis, positions, labels, style, fold=False, thin=True):
    """Category names along an axis; while they collide, every 2nd, 4th, ... is kept. fold = first try long names on two and
    three lines. thin=False = no name is ever left out: the chart is not chosen where they do not fit."""
    for size in (style["font_size_pt"], style["font_size_min_pt"]):     # the smaller size before leaving names out
        axis.set_ticks(list(positions), list(labels), fontsize=size)
        if not _rl_labels_collide(fig, axis):
            return
    for lines in (2, 3) if fold else ():
        axis.set_ticks(list(positions), [_rl_fold(label, lines) for label in labels], fontsize=style["font_size_min_pt"])
        if not _rl_labels_collide(fig, axis):
            return
    step = 2
    while thin and step < 2 * len(labels):
        for start in (0, step // 2):                    # the first name may be the one that is in the way
            axis.set_ticks(list(positions[start::step]), list(labels[start::step]), fontsize=style["font_size_min_pt"])
            if not _rl_labels_collide(fig, axis):
                return
        step *= 2


def _rl_axis_px(fig, ax):
    """Width and height of the plot area in slide pixels, after the layout has settled."""
    fig.draw_without_rendering()
    box = ax.get_window_extent()
    scale = PX_PER_INCH / fig.dpi
    return box.width * scale, box.height * scale


def _rl_places(column):
    """Where the values of a column stand on an axis: (places, category names or None, is a date)."""
    kind = column.dtype
    if pd.api.types.is_datetime64_any_dtype(kind):
        return matplotlib.dates.date2num(column), None, True
    if pd.api.types.is_numeric_dtype(kind) and not pd.api.types.is_bool_dtype(kind):
        return column.astype(float).to_numpy(), None, False
    names = list(dict.fromkeys(column.astype(str)))
    index = {name: place for place, name in enumerate(names)}
    return column.astype(str).map(index).to_numpy(dtype=float), names, False


def _rl_number_texts(values):
    """Plain texts for numeric category values, all with the fewest decimals that keep them apart."""
    numbers = [float(value) for value in values]
    decimals = next((d for d in range(7) if all(abs(round(n, d) - n) < 1e-9 for n in numbers)), 6)
    return [_rl_number(number, decimals) for number in numbers]


def _rl_color_key(fig, axes, mappable, title, style, side="right"):
    """The meaning of the colour steps: a slim bar with its numbers and the measure's name. side="left" starts the name at
    the bar, for a plot with texts of its own on that line."""
    bar = fig.colorbar(mappable, ax=axes, shrink=0.7, aspect=18, pad=0.02, anchor=(0.0, 1.0))
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=style["font_size_min_pt"])
    _rl_auto_ticks(bar.ax.yaxis)
    bar.ax.set_title(title, fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"], loc=side,
                     pad=_rl_pt(RL_GAP_PX * 2))
    return bar


def _rl_fit_key_title(fig, bar):
    """Keep the name of a color key that starts at its bar inside the picture: on more lines first, then moved to the left.
    Runs last, when the layout has settled."""
    name = bar.ax.get_title(loc="left")
    for lines in (1, 2, 3):
        title = bar.ax.set_title(_rl_fold(name, lines), loc="left", fontsize=bar.ax._left_title.get_fontsize(),
                                 color=bar.ax._left_title.get_color(), pad=_rl_pt(RL_GAP_PX * 2))
        fig.draw_without_rendering()
        over = title.get_window_extent().x1 - fig.bbox.x1
        if over <= 0:
            return
    title.set_x(-over / bar.ax.bbox.width)


def _rl_reference_lines(ax, data, entries, along, style, options):
    """Labelled lines: along="y" at levels of the y axis, along="x" at positions of the x axis.

    An entry is a number, a {"value": ..., "label": ...} dict, or the name of a column of the
    sheet that holds the level (several distinct values give several lines). Returns the labels.
    """
    colors, labels = style["colors"], []
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    for entry in entries or []:
        if isinstance(entry, dict):
            levels = [(entry["value"], str(entry.get("label", "")))]
        elif isinstance(entry, str):
            if entry not in data.columns:
                raise ValueError("reference line %r is not a number and the chart data has no column of that name"
                                 % entry)
            label = _rl_display(options, entry)
            levels = [(level, label) for level in data[entry].dropna().unique()]
            if not levels:
                raise ValueError("empty reference column: " + entry)
        else:
            levels = [(entry, "")]
        for level, name in levels:
            shown = _rl_number(level, decimals, unit) if name or level != 0 else ""
            text = (name + " " + shown).strip()
            line = {"color": colors["text_secondary"], "linewidth": 1.0, "zorder": 1.6}
            if along == "y":
                ax.axhline(float(level), **line)
                where = {"xy": (1.0, float(level)), "xycoords": ("axes fraction", "data"), "xytext": (-2, 2),
                         "ha": "right", "va": "bottom"}
            else:
                ax.axvline(float(level), **line)
                where = {"xy": (float(level), 1.0), "xycoords": ("data", "axes fraction"), "xytext": (3, -2),
                         "ha": "left", "va": "top"}
            if text:
                labels.append(ax.annotate(text, textcoords="offset points", fontsize=style["font_size_min_pt"],
                                          color=colors["text_secondary"], **where))
    return labels


# ---------------------------------------------------------------- bubble


@archetype("bubble")
def draw_bubble(data, fields, options, style):
    """Circles whose area is a third quantity, on measured or category axes, with a size key.

    fields   x, y (numbers, dates or categories), size; group (optional: colour by group);
             color (optional: a fourth quantity on the sequential ramp); label (optional names)
    options  label_points   "none" (default: only emphasised rows are named), "all", "selected", "outliers"
                            (the last two name the emphasised rows)
             opacity        "reduced" makes the circles more see-through
             emphasis       labels or groups drawn in the accent colour (the rest turn gray)
             reference_lines, x_reference_lines   labelled lines on measured axes
             x_label, y_label, value_decimals, value_unit (how sizes are printed in the key)
    Area, not diameter, follows the value. Negative sizes are refused. Names that would collide are left out.
    """
    x_name, y_name, size_name = fields["x"], fields["y"], fields["size"]
    group_name, label_name, color_name = fields.get("group"), fields.get("label"), fields.get("color")
    table = data.dropna(subset=[x_name, y_name, size_name])
    if table.empty:
        raise ValueError("bubble: no rows to draw")
    sizes = table[size_name].astype(float).to_numpy()
    if (sizes < 0).any() or not sizes.max() > 0:
        raise ValueError("bubble: circle area cannot show negative values, and at least one size must be above zero")
    xs, x_names, x_dated = _rl_places(table[x_name])
    ys, y_names, _y_dated = _rl_places(table[y_name])
    order = np.argsort(-sizes, kind="stable")                           # small circles on top of large ones
    table, sizes, xs, ys = table.iloc[order], sizes[order], xs[order], ys[order]
    colors = style["colors"]
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")

    fig, ax = new_axes(style, grid="both")
    # ---- frame first, so that the circle size can follow the real plot area
    for names, places, lim, axis in ((x_names, xs, ax.set_xlim, ax.xaxis), (y_names, ys, ax.set_ylim, ax.yaxis)):
        if names is not None:
            lim(-0.5, len(names) - 0.5) if axis is ax.xaxis else lim(len(names) - 0.5, -0.5)
            _rl_category_ticks(fig, axis, np.arange(len(names)), names, style)
        else:
            pad = (places.max() - places.min()) * 0.08 or abs(places.max()) * 0.08 or 1.0
            lim(places.min() - pad, places.max() + pad)
            if axis is ax.xaxis and x_dated:
                date_ticks(axis, date_locator(axis, style))
            else:
                _rl_auto_ticks(axis)
    ax.set_xlabel(options.get("x_label") or _rl_display(options, x_name), fontsize=style["font_size_min_pt"])
    _rl_label_above(ax, options.get("y_label") or _rl_display(options, y_name), style)
    width_px, height_px = _rl_axis_px(fig, ax)
    largest_px = RL_BUBBLE_MAX_PX
    if x_names is not None:
        largest_px = min(largest_px, 0.9 * width_px / len(x_names))
    if y_names is not None:
        largest_px = min(largest_px, 0.9 * height_px / len(y_names))
    for names, places, lim, get, extent in ((x_names, xs, ax.set_xlim, ax.get_xlim, width_px),
                                            (y_names, ys, ax.set_ylim, ax.get_ylim, height_px)):
        if names is None:                                               # room for the circles at the edges
            low, high = get()
            room = (high - low) / extent * largest_px / 2.0
            lim(low - room, high + room)
    def bubble_area(values):
        scaled = _rl_pt(largest_px) ** 2 * values / sizes.max()
        floor = _rl_pt(min(RL_MARKER_PX, largest_px)) ** 2
        return np.where(values > 0, np.maximum(scaled, floor), 0)

    area = bubble_area(sizes)

    emphasis = {str(item) for item in options.get("emphasis") or []}
    chosen = np.zeros(len(table), dtype=bool)
    for name in (label_name, group_name):
        if name and emphasis:
            chosen |= table[name].astype(str).isin(emphasis).to_numpy()
    alpha = RL_BUBBLE_ALPHA * (0.6 if options.get("opacity", "full") == "reduced" else 1.0)
    ring = {"edgecolors": colors["surface"], "linewidths": _rl_pt(1), "alpha": alpha, "zorder": 2.5}
    key_shade = colors["accent"]
    if color_name:
        dots = ax.scatter(xs, ys, s=area, c=table[color_name].astype(float).to_numpy(), cmap=_rl_ramp(style), **ring)
        bar = _rl_color_key(fig, ax, dots, _rl_display(options, color_name), style)
        bar.solids.set_alpha(1.0)
        key_shade = colors["context"]
    elif emphasis:
        ax.scatter(xs, ys, s=area, c=[colors["accent"] if hit else colors["context"] for hit in chosen], **ring)
        key_shade = colors["context"]
    elif group_name:
        groups = list(dict.fromkeys(table[group_name].astype(str)))
        shades = dict(zip(groups, series_colors(style, len(groups))))
        ax.scatter(xs, ys, s=area, c=[shades[group] for group in table[group_name].astype(str)], **ring)
        handles = [matplotlib.lines.Line2D([], [], linestyle="", marker="o", markersize=_rl_pt(RL_MARKER_PX),
                                           color=shades[group]) for group in groups]
        _rl_legend(fig, handles, groups)
        key_shade = colors["context"]
    else:
        ax.scatter(xs, ys, s=area, color=colors["accent"], **ring)

    # ---- size key: the smallest and the largest value of the data, drawn at their real sizes
    ends = [float(sizes.max())] + ([float(sizes.min())] if sizes.min() < sizes.max() and sizes.min() > 0 else [])
    key = [matplotlib.lines.Line2D([], [], linestyle="", marker="o", color=key_shade, alpha=alpha,
                                   markeredgecolor=colors["surface"],
                                   markersize=math.sqrt(float(bubble_area(end))))
           for end in ends]
    row = _rl_pt(largest_px) / style["font_size_min_pt"]
    fig.legend(key, [_rl_number(end, decimals, unit) for end in ends], title=_rl_display(options, size_name),
               title_fontsize=style["font_size_min_pt"], loc="outside right upper", labelspacing=max(0.5, row * 0.7),
               handlelength=max(1.0, row), handleheight=max(1.0, row * 0.6), borderpad=0.8, alignment="left")

    for names, axis in ((x_names, ax.xaxis), (y_names, ax.yaxis)):      # again: the keys have taken their room
        if names is not None:
            _rl_category_ticks(fig, axis, np.arange(len(names)), names, style)
    optional = _rl_reference_lines(ax, data, options.get("reference_lines"), "y", style, options) \
        if y_names is None else []
    if x_names is None and not x_dated:
        optional += _rl_reference_lines(ax, data, options.get("x_reference_lines"), "x", style, options)
    if label_name:
        named = np.ones(len(table), dtype=bool) if options.get("label_points", "none") == "all" else chosen
        first = np.argsort(~chosen, kind="stable")                      # emphasised names first, then by size
        names = table[label_name].astype(str).to_numpy()
        labels = [ax.annotate(names[index], (xs[index], ys[index]),
                              xytext=(math.sqrt(area[index]) / 2.0 + _rl_pt(RL_GAP_PX / 2.0), 0),
                              textcoords="offset points", ha="left", va="center", fontsize=style["font_size_pt"])
                  for index in first if named[index]]
        optional = labels + optional
    place_annotations(ax, optional, RL_GAP_PX)
    _rl_keep_readable(fig, optional)
    return fig


# ---------------------------------------------------------------- heatmap


def _rl_axis_names(column):
    """Category order of a heatmap axis: numbers ascending, everything else as in the sheet."""
    kind = column.dtype
    if pd.api.types.is_numeric_dtype(kind) and not pd.api.types.is_bool_dtype(kind):
        values = sorted(dict.fromkeys(column.astype(float)))
        return values, _rl_number_texts(values), True
    if pd.api.types.is_datetime64_any_dtype(kind):
        values = sorted(dict.fromkeys(column))
        return values, [str(pd.Timestamp(value).date()) for value in values], True
    values = list(dict.fromkeys(column))
    return values, [str(value) for value in values], False


def _rl_level(data, given, what):
    """A number given directly, or by the name of a column of the sheet that holds it."""
    if given is None or isinstance(given, (int, float)):
        return given
    if given not in data.columns or data[given].dropna().empty:
        raise ValueError("heatmap: %s %r is not a number and the chart data has no column of that name"
                         % (what, given))
    return float(data[given].dropna().iloc[0])


def _rl_cluster_panels(fig, data, fields, options, style, columns, handles, labels):
    """Place both precomputed trees on the same leaf coordinates as the cells."""
    trees, group = options.get("dendrograms"), fields.get("column_group")
    heights = ([1] if trees else []) + ([.25] if group else []) + [4]
    grid = fig.add_gridspec(len(heights), 2 if trees else 1, height_ratios=heights,
                            width_ratios=[1, 5] if trees else [1])
    ax = fig.add_subplot(grid[-1, -1])
    aligned = [ax]
    if trees:
        for name, slot in [("row_tree", grid[-1, 0]), ("column_tree", grid[0, -1])]:
            tree = fig.add_subplot(slot)
            tree.set_axis_off()
            tree.set(xticks=[], yticks=[])
            links = data.loc[data["part"] == name, ["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
            if not np.isfinite(links).all():
                raise ValueError(f"heatmap: missing or non-finite coordinates in {name}")
            for x1, y1, x2, y2 in links:
                leaf, height = [x1, x2], [y1, y2]
                x, y = (height, leaf) if name == "row_tree" else (leaf, height)
                tree.plot(x, y, color=style["colors"]["axis"], lw=1.3)
            if name == "row_tree":
                tree.set_xlim(right=0, left=tree.get_xlim()[1])
                tree.sharey(ax)
                tree.tick_params(labelleft=False)
            else:
                tree.set_ylim(bottom=0)
                tree.sharex(ax)
                aligned.append(tree)
    if group:
        strata = data.groupby(fields["column"], sort=False)[group]
        if not strata.nunique().reindex(columns).eq(1).all():
            raise ValueError("heatmap: expected one group per column")
        values = strata.first().reindex(columns)
        colors = dict(zip(values.unique(), series_colors(style, values.nunique())))
        strip = fig.add_subplot(grid[-2, -1], sharex=ax)
        strip.bar(np.arange(len(columns)), np.ones(len(columns)), width=1, color=values.map(colors))
        strip.set(ylim=(0, 1), yticks=[])
        strip.set_axis_off()
        aligned.append(strip)
        for name, color in colors.items():
            handles.append(matplotlib.patches.Patch(facecolor=color))
            labels.append(_rl_display(options, name))
    for panel in aligned[1:]:
        panel.tick_params(labelbottom=False)
    return ax, aligned


@archetype("heatmap")
def draw_heatmap(data, fields, options, style):
    """A grid of cells coloured by value, with the colour scale explained beside it.

    fields   row, column; value (optional: a number, or a class name; without it a cell means "present");
             annotation (optional number printed in the cell instead of the value); n (optional: answers
             behind a cell); total (optional per-row number shown as an extra column); column_total and net
             (optional per-column numbers of flow_totals); top (optional per-column number drawn as a line above
             the grid)
    options  palette      "sequential" (default), "diverging" (two poles around `center`), "binary" (two
                          classes), "categorical" (class names in the categorical colours)
             center       middle of the diverging scale: a number or a column of the sheet (default 0)
             color_bins   anything but "none": the value is a class; classes get ordered steps of one hue
             annotate     True prints each cell's number when every number fits its cell
             triangle     "lower" or "upper" shows one half of a symmetric matrix
             same_order   rows and columns share one order (implied by triangle and highlight_diagonal)
             square       square cells
             highlight_diagonal   outline the cells where row = column
             color_scale  "all" (default) or "off_diagonal": the scale spans the cells where row and column
                          differ, and the diagonal keeps a neutral face
             mark_points  names of columns of the sheet that are true on the cells to outline
             total_column, top_line   show the `total` column and the `top` line (their fields are required)
             flow_totals  the rows send to the columns: `total` is what a row sent, `column_total` what a column
                          received, `net` the difference with its sign. The names of the columns stand on top. A
                          pair of places or a net without a record shows a dash, never a zero
             mask_small_n grey out cells whose n is below options["min_n"] (or a min_n column of the sheet)
             order        rows and columns stay in the sheet's order; ordering by cluster is done before drawing
             emphasis     with a categorical palette: the classes that keep a colour (the rest turn gray)
             x_label, y_label (category axes are named only when given), value_decimals, value_unit, words
    Clustered cells arrive in leaf order. Each row_tree or column_tree segment
    gives x1,y1,x2,y2 in zero-based leaf position and linkage distance.
    One row of data per cell: duplicates are refused, not added up.
    """
    colors, words = style["colors"], dict(RL_WORDS, **(options.get("words") or {}))
    row_name, column_name, value_name = fields["row"], fields["column"], fields.get("value")
    if options.get("dendrograms") and (not {"part", "x1", "y1", "x2", "y2"} <= set(data)
                                      or not {"row_tree", "column_tree"} <= set(data["part"])):
        raise ValueError("heatmap: dendrograms require precomputed tree segments for rows and columns")
    table = data.dropna(subset=[row_name, column_name])
    if table.empty:
        raise ValueError("heatmap: no cells to draw")
    if table.duplicated([row_name, column_name]).any():
        raise ValueError("heatmap: more than one row of data for a cell; aggregate the data before drawing")
    row_values, row_texts, row_measured = _rl_axis_names(table[row_name])
    column_values, column_texts, column_measured = _rl_axis_names(table[column_name])
    if options.get("order") == "cluster":
        row_values, column_values = list(table[row_name].unique()), list(table[column_name].unique())
        row_texts = [_rl_display(options, name) for name in row_values]
        row_measured = column_measured = False
    if not column_measured:
        column_texts = [_rl_display(options, name) for name in column_values]
    triangle = options.get("triangle", "full")
    if options.get("same_order") or options.get("color_bins") == "significance_levels" or triangle != "full" or options.get("highlight_diagonal"):
        shared = list(dict.fromkeys(list(row_values) + list(column_values)))
        row_values = column_values = shared
        row_texts = column_texts = [str(value) for value in shared] if not row_measured else _rl_number_texts(shared)
    row_at = {value: place for place, value in enumerate(row_values)}
    column_at = {value: place for place, value in enumerate(column_values)}
    shape = (len(row_values), len(column_values))
    at = (table[row_name].map(row_at).to_numpy(), table[column_name].map(column_at).to_numpy())
    shown = np.ones(len(table), dtype=bool)
    if triangle == "lower":
        shown = at[1] <= at[0]
    elif triangle == "upper":
        shown = at[1] >= at[0]

    # ---- colour of every cell
    palette = options.get("palette", "sequential")
    face = np.empty(shape + (4,))
    face[:] = matplotlib.colors.to_rgba(colors["surface"])
    raw = table[value_name] if value_name else pd.Series(True, index=table.index)
    classed = (palette in ("binary", "categorical") or options.get("color_bins", "none") != "none"
               or not pd.api.types.is_numeric_dtype(raw.dtype) or pd.api.types.is_bool_dtype(raw.dtype))
    mappable, handles, handle_texts = None, [], []
    filled = shown & raw.notna().to_numpy()
    if classed:
        classes = list(dict.fromkeys(raw[filled]))
        if options.get("class_order"):
            order = options["class_order"]
            if not set(classes).issubset(order):
                raise ValueError("class_order omits an observed class")
            classes = list(order)
        if palette == "binary":
            classes = sorted(classes, key=lambda item: (bool(item), str(item)))
            if len(classes) > 2:
                raise ValueError("heatmap: a binary palette shows two classes, the data has %d" % len(classes))
            shades = [colors["sequential"][0], colors["accent"]][-len(classes):] if classes else []
        elif palette == "categorical":
            emphasis = options.get("emphasis")
            shades = emphasis_colors(classes, emphasis, style, by_color=True) if emphasis else series_colors(style, len(classes))
            if emphasis:
                kept = series_colors(style, len(classes))
                shades = [kept[index] if str(classes[index]) in map(str, emphasis) else shade for index, shade in enumerate(shades)]
        else:
            ramp = _rl_ramp(style)
            shades = [ramp(index / max(len(classes) - 1, 1)) for index in range(len(classes))]
        shade_of = {item: matplotlib.colors.to_rgba(shade) for item, shade in zip(classes, shades)}
        for r, c, item, keep in zip(at[0], at[1], raw, filled):
            if keep:
                face[r, c] = shade_of[item]
        present = [item for item in classes if item in set(raw[filled])]
        handles = [matplotlib.patches.Patch(facecolor=shade_of[item], edgecolor="none") for item in present]
        handle_texts = [str(item) for item in present]
    else:
        numbers = raw.astype(float).to_numpy()
        if not filled.any():
            raise ValueError("heatmap: no values to colour")
        scaled = filled
        if options.get("color_scale") == "off_diagonal":
            # A dominant diagonal would leave every other cell in the palest step: it keeps a neutral face instead.
            diagonal = table[row_name].to_numpy() == table[column_name].to_numpy()
            if (filled & ~diagonal).any():
                scaled = filled & ~diagonal
        low, high = float(np.min(numbers[scaled])), float(np.max(numbers[scaled]))
        if palette == "diverging":
            centre = _rl_level(data, options.get("center"), "center") or 0.0
            half = max(abs(high - centre), abs(low - centre)) or 1.0
            norm = matplotlib.colors.Normalize(centre - half, centre + half)
        else:
            norm = matplotlib.colors.Normalize(low, high) if high > low else matplotlib.colors.Normalize(low - 1, high + 1)
        ramp = _rl_ramp(style, palette)
        colored = scaled
        if options.get("diagonal_fill") == "scale":
            # The title is about the diagonal: it takes the end color of the scale where it lies beyond it, and the
            # color key shows with a pointed end that values go on.
            colored = filled
            beyond = float(np.min(numbers[filled])) < low, float(np.max(numbers[filled])) > high
            ramp = ramp.copy()
            ramp.colorbar_extend = {(True, True): "both", (True, False): "min", (False, True): "max"}.get(beyond, "neither")
        mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=ramp)
        face[at[0][filled], at[1][filled]] = matplotlib.colors.to_rgba(colors["grid"])
        face[at[0][colored], at[1][colored]] = mappable.to_rgba(numbers[colored])
    masked = np.zeros(len(table), dtype=bool)
    if options.get("mask_small_n"):
        least = _rl_level(data, options.get("min_n", "min_n"), "min_n")
        if not fields.get("n"):
            raise ValueError("heatmap: mask_small_n needs the n column (fields['n'])")
        masked = shown & (table[fields["n"]].astype(float).to_numpy() < least)
        face[at[0][masked], at[1][masked]] = matplotlib.colors.to_rgba(colors["grid"])
        handles.append(matplotlib.patches.Patch(facecolor=colors["grid"], edgecolor="none"))
        handle_texts.append("%s (n < %s)" % (words["small_n"], _rl_number(least, 0)))

    # ---- frame
    top_name, total_name = fields.get("top"), fields.get("total")
    if options.get("top_line") and not top_name:
        raise ValueError("heatmap: top_line needs the per-column number to draw (fields['top'])")
    if options.get("total_column") and not total_name:
        raise ValueError("heatmap: total_column needs the per-row total (fields['total']); totals are not computed here")
    fig = new_figure(style)
    aligned = None
    if options.get("dendrograms") or fields.get("column_group"):
        top_ax = None
        ax, aligned = _rl_cluster_panels(fig, data, fields, options, style, column_values, handles, handle_texts)
        if "method" in data:
            method, = data["method"].dropna().unique()
            ax.set_xlabel(str(method), fontsize=style["font_size_min_pt"])
    elif top_name:
        top_ax, ax = fig.subplots(2, 1, sharex=True, height_ratios=[1, 4])
        style_axes(top_ax, style, grid="y")
    else:
        top_ax, ax = None, fig.add_subplot()
    style_axes(ax, style, grid=None)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    extra = 1.3 if total_name else 0.0
    flows = bool(options.get("flow_totals"))
    if flows and (row_measured or not total_name or not fields.get("column_total")):
        raise ValueError("heatmap: flow_totals needs named places and the fields total and column_total")
    under = {role: fields[role] for role in ("column_total", "net") if flows and fields.get(role)}      # rows below the grid
    extra_rows = len(under) + 0.3 if under else 0.0
    ax.set_xlim(-0.5, shape[1] - 0.5 + extra)
    ax.set_ylim((-0.5, shape[0] - 0.5) if row_measured else (shape[0] - 0.5 + extra_rows, -0.5))
    if options.get("square"):
        ax.set_aspect("equal", adjustable="box")
    column_ticks = list(range(shape[1])) + ([shape[1] + 0.3] if total_name else [])
    row_ticks = list(range(shape[0])) + [shape[0] + 0.3 + place for place in range(len(under))]
    total_text = words["flow_sent"] if flows else str(total_name)
    under_texts = [words["flow_received" if role == "column_total" else "flow_net"] for role in under]

    def name_cells():
        _rl_category_ticks(fig, ax.xaxis, np.array(column_ticks, dtype=float),
                           column_texts + ([total_text] if total_name else []), style, fold=flows, thin=not flows)
        _rl_category_ticks(fig, ax.yaxis, np.array(row_ticks, dtype=float), list(row_texts) + under_texts, style, thin=not flows)

    if flows:
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.tick_params(length=0)
    name_cells()
    if options.get("x_label") or column_measured:
        ax.set_xlabel(options.get("x_label") or _rl_display(options, column_name), fontsize=style["font_size_min_pt"])
        ax.xaxis.label.set_x(shape[1] / (shape[1] + extra) / 2)     # over the named columns, not over the totals beside them
    if flows and options.get("y_label"):
        # The head of the column of row names: the names of the columns stand on the same line.
        ax.annotate(options["y_label"], (0.0, 1.0), xycoords="axes fraction", xytext=(-_rl_pt(RL_GAP_PX), _rl_pt(RL_GAP_PX)),
                    textcoords="offset points", ha="right", va="bottom", annotation_clip=False,
                    fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])
    elif options.get("y_label") or row_measured:
        _rl_label_above(ax, options.get("y_label") or _rl_display(options, row_name), style)
    width_px, height_px = _rl_axis_px(fig, ax)
    cell_px = (width_px / (shape[1] + extra), height_px / (shape[0] + extra_rows))
    gap = _rl_pt(RL_CELL_GAP_PX) if min(cell_px) >= 4 * RL_CELL_GAP_PX else 0.0
    edges_x, edges_y = np.arange(shape[1] + 1) - 0.5, np.arange(shape[0] + 1) - 0.5
    ax.pcolormesh(edges_x, edges_y, face, edgecolors=colors["surface"] if gap else "none", linewidth=gap)

    key = None
    if mappable is not None:
        key = _rl_color_key(fig, aligned or ([top_ax, ax] if top_ax else ax), mappable, _rl_display(options, value_name), style,
                            side="left" if flows else "right")
    if handles:
        _rl_legend(fig, handles, handle_texts)
    if top_ax is not None:
        tops = table.dropna(subset=[top_name]).groupby(table[column_name].map(column_at))[top_name].first()
        top_ax.plot(tops.index.to_numpy(), tops.astype(float).to_numpy(), color=colors["accent"],
                    linewidth=_rl_pt(2))
        top_ax.tick_params(labelbottom=False)
        _rl_auto_ticks(top_ax.yaxis)
        _rl_label_above(top_ax, _rl_display(options, top_name), style)

    name_cells()                                        # again: the colour key and legend took their room

    # ---- outlines
    outline = np.zeros(len(table), dtype=bool)
    if options.get("highlight_diagonal"):
        outline |= at[0] == at[1]
    for name in options.get("mark_points") or []:
        if name not in table.columns:
            raise ValueError("heatmap: marked point %r is not a column of the chart data" % name)
        outline |= table[name].fillna(False).astype(bool).to_numpy()
    for r, c in zip(at[0][outline & shown], at[1][outline & shown]):
        ax.add_patch(matplotlib.patches.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, zorder=3,
                                                  edgecolor=colors["text_primary"], linewidth=_rl_pt(2)))

    # ---- numbers in the cells: all of them or none
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    note_name = fields.get("annotation")
    cells = []
    if options.get("annotate") and (note_name or not classed):
        source = table[note_name] if note_name else raw
        cell_decimals, cell_unit = ((0, "") if note_name and pd.api.types.is_integer_dtype(table[note_name])
                                    else (decimals, unit))
        if note_name and (options.get("show_count_and_share") or options.get("transform") == "abc_xyz_classes"):
            source = [f"{_rl_number(n, 0)} SKUs\n{_rl_number(share, decimals, '%')}"
                      for n, share in zip(source, raw)]
        cells = [(c, r, str(number) if isinstance(number, str) else _rl_number(number, cell_decimals, cell_unit), _rl_ink(face[r, c], style))
                 for r, c, number, keep in zip(at[0], at[1], source, filled & ~masked) if keep and pd.notna(number)]
    if total_name:
        totals = table.dropna(subset=[total_name]).groupby(table[row_name].map(row_at))[total_name].first()
        cells += [(shape[1] + 0.3, r, _rl_number(number, decimals, unit), colors["text_primary"])
                  for r, number in totals.items()]
    for place, (role, name) in zip(row_ticks[shape[0]:], under.items()):
        numbers = table.dropna(subset=[name]).groupby(table[column_name].map(column_at))[name].first()
        cells += [(c, place, ("+" if role == "net" and number > 0 else "") + _rl_number(number, decimals, unit), colors["text_primary"])
                  for c, number in numbers.items()]
    if flows:
        told = {(x, y) for x, y, _text, _ink in cells}
        cells += [(x, y, "–", colors["text_secondary"]) for y in row_ticks for x in column_ticks
                  if (x, y) not in told and x != y and not (x == column_ticks[-1] and y in row_ticks[shape[0]:])]
    for size in (style["font_size_pt"], style["font_size_min_pt"]):
        made = [ax.text(x, y, text, ha="center", va="center", fontsize=size, color=ink) for x, y, text, ink in cells]
        if not made:
            break
        fig.draw_without_rendering()                   # the colour key and legend have changed the plot area
        renderer = fig.canvas.get_renderer()
        area = ax.get_window_extent()
        room = (0.92 * area.width / (shape[1] + extra), 0.92 * area.height / (shape[0] + extra_rows))
        boxes = [item.get_window_extent(renderer) for item in made]
        if all(box.width <= room[0] and box.height <= room[1] for box in boxes):
            break
        for item in made:
            item.remove()
    if key is not None and flows:
        _rl_fit_key_title(fig, key)
    return fig
