"""Magnitude, ranking and deviation archetypes: grouped_bar, diverging_bar, lollipop, dot_plot,
dumbbell, slope, bullet, radar, funnel.

The generated script carries a copy of this source without the package around it, next to
the copies of other drawing modules. So everything here uses only what `_base` provides and
the module-level names below, and every module-level name starts with `mag`/`MAG` so that it
cannot collide with a helper of another module in the same script.

Shared rules (dataviz skill): no title inside the picture, one value scale,
direct labels before a legend, one accent plus context gray when something is emphasised,
text in the text colours, bars from a zero baseline, horizontal text only.

Conventions shared by the functions here
    reference_lines   each entry is a number, a {"value": number, "label": text} mapping, or the
                      name of a column of the sheet whose first value is the level (the line is
                      then labelled with that column name and value)
    value labels      printed when they fit; when they would overlap, the value axis is shown instead
    several columns   a role that takes several columns gets a list of column names, or the
                      columns one by one as role, role2, role3 (a chart spec maps a role to one column)
"""

import textwrap

from ._base import (
    place_annotations,
    PX_PER_INCH,
    archetype,
    chart_number,
    currency_apart,
    pick_scale,
    hold_range,
    scale_decimals,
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
    unit_note,
)

# Mark sizes in slide pixels (dataviz skill, references/marks-and-anatomy.md).
MAG_DOT_MAX_PX = 24         # keeps bubbles and target ticks independent of bar widths
MAG_RADAR_MIN_R_PX = 24
MAG_BAR_MAX_PX = 48         # a bar is at most this thick
MAG_SLOT_SHARE = 0.64       # and never fills its slot
MAG_MARKER_PX = 9           # visible dot diameter: at least 8 px
MAG_RING_PX = 2             # surface-coloured ring around a dot, and the gap between touching marks
MAG_LINE_PX = 2.5             # line and stem width
MAG_GAP_PX = 6              # between a mark and its direct label
MAG_LABEL_CHARS = 28        # a category label wraps after this many characters (builder's choice)
MAG_MAX_TICKS = 10          # tick labels kept along a crowded ordinal axis (doc 08 R-GR1: at most 10 gridlines)
MAG_SLOPE_POINTS = 3        # a slope chart joins two, at most three positions (registry: slope)
MAG_NAMED_AGAINST = 3       # so many units that went against the others are named beside a paired slope (as the analysis names them)


def _mag_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _mag_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _mag_columns(fields, role):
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


def _mag_refuse(name, options, bars=True):
    """Stop on options that a hard rule removes (research doc 08, R-AX1, R-AX4, R-AX6, L03)."""
    if options.get("three_d"):
        raise ValueError("%s: three_d is not drawn (hard rule: no 3-D)" % name)
    if options.get("dual_axis"):
        raise ValueError("%s: dual_axis is not drawn (hard rule: one value scale per panel)" % name)
    if bars and options.get("log_scale"):
        raise ValueError("%s: log_scale is not drawn on bars (hard rule: bars need a linear axis from zero)" % name)
    if bars and options.get("zero_baseline", True) is False:
        raise ValueError("%s: zero_baseline false is not drawn (hard rule: bars start at zero)" % name)


def _mag_need_rows(name, rows):
    """A picture of nothing is a mistake upstream: say so."""
    if not len(rows):
        raise ValueError("%s: no rows to draw (every row misses a category or a value)" % name)


def _mag_printer(options):
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    return lambda value: _mag_number(value, decimals, unit)


def _mag_signed(text, value):
    """A printed difference carries its sign."""
    return "+" + text if value > 0 else text


def _mag_wrap(label):
    """A long label on several lines; line breaks already in the label are kept."""
    return "\n".join("\n".join(textwrap.wrap(line, MAG_LABEL_CHARS)) or line for line in str(label).split("\n"))


def _mag_sorted(table, options, key, category=None):
    """Rows in the order options["sort"] asks for; `key` is the column to order by.

    "auto" sorts descending unless the category column is ordered by itself (dates, numbers
    or an ordered categorical): the function cannot know more about a text column.
    """
    order = options.get("sort", "none")
    if order == "auto":
        kind = table[category].dtype if category else None
        ordered = kind is not None and (
            pd.api.types.is_numeric_dtype(kind) or pd.api.types.is_datetime64_any_dtype(kind)
            or (isinstance(kind, pd.CategoricalDtype) and kind.ordered))
        order = "none" if ordered else "desc"
    if order in ("asc", "desc"):
        table = table.sort_values(key, ascending=order == "asc", kind="stable")
        if category and options.get("category_order"):         # the rows of the chart beside this one, in its order
            place = {str(name): index for index, name in enumerate(options["category_order"])}
            table = table.sort_values(category, key=lambda names: names.astype(str).map(place), kind="stable")
    return table


def _mag_levels(data, options, key="reference_lines"):
    """Reference levels as (value, label) pairs; see the module docstring for the accepted entries."""
    printer = _mag_printer(options)
    levels = []
    for entry in options.get(key) or []:
        if isinstance(entry, dict):
            levels.append((float(entry["value"]), str(entry.get("label", printer(entry["value"])))))
        elif isinstance(entry, str):
            if entry not in data.columns:
                raise KeyError("reference line %r is neither a number nor a column of the sheet (columns: %s)"
                               % (entry, list(data.columns)))
            found = data[entry].dropna().unique()
            if not len(found):
                raise ValueError("empty reference column: " + entry)
            name = options.get("display_names", {}).get(entry, entry.replace("_", " "))
            levels.extend((float(value), "%s %s" % (name, printer(value))) for value in found)
        else:
            levels.append((float(entry), printer(entry)))
    return levels


def _mag_reference_lines(ax, levels, along_x, style):
    """Labelled lines at levels of the value axis. along_x: the value axis is the x axis."""
    texts = []
    for value, label in levels:
        look = {"color": style["colors"]["text_secondary"], "linewidth": _mag_pt(1), "zorder": 1.5}
        note = {"fontsize": style["font_size_min_pt"], "color": style["colors"]["text_secondary"],
                "annotation_clip": False, "textcoords": "offset points"}
        if along_x:
            ax.axvline(value, **look)
            texts.append(ax.annotate(label, (value, 1.0), xycoords=("data", "axes fraction"),
                                     xytext=(0, _mag_pt(MAG_GAP_PX)), ha="center", va="bottom", **note))
        else:
            ax.axhline(value, **look)
            texts.append(ax.annotate(label, (1.0, value), xycoords=("axes fraction", "data"),
                                     xytext=(_mag_pt(MAG_GAP_PX), 0), ha="left", va="center", **note))
    return texts


def _mag_collide(fig, texts):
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


def _mag_frame(ax, labels, horizontal, style):
    """The category axis: one slot per category, the first row of the sheet on top (or left)."""
    positions = np.arange(len(labels))
    shown = [_mag_wrap(label) for label in labels]
    if horizontal:
        ax.set_yticks(positions, shown, fontsize=style["font_size_pt"])
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.spines["left"].set_visible(False)
    else:
        ax.set_xticks(positions, shown, fontsize=style["font_size_pt"])
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.spines["bottom"].set_visible(False)
    return positions


def _mag_thin_ticks(ax, labels, horizontal):
    """Along an ordered axis with many positions keep every k-th tick label."""
    step = max(1, math.ceil(len(labels) / MAG_MAX_TICKS))
    if step > 1:
        places = list(range(0, len(labels), step))
        shown = [str(labels[place]) for place in places]
        (ax.set_yticks if horizontal else ax.set_xticks)(places, shown)


def _mag_check_categories(fig, ax, horizontal, name):
    """Category labels must not overlap: say so instead of drawing an unreadable axis."""
    axis = ax.yaxis if horizontal else ax.xaxis
    labels = [label for label in axis.get_ticklabels() if label.get_text()]
    if _mag_collide(fig, labels):
        raise ValueError(
            "%s: the %d category labels do not fit %s; use fewer categories (top N plus Others), shorter "
            "labels%s" % (name, len(labels), "down the side" if horizontal else "along the bottom",
                          "" if horizontal else " or orientation h"))


def _mag_value_axis(ax, horizontal, shown, options, style, label=""):
    """Show the value axis with its grid, or hide it when every value is printed at its mark."""
    axis, spine, grid = (ax.xaxis, "bottom", "x") if horizontal else (ax.yaxis, "left", "y")
    axis.set_visible(shown)
    ax.spines[spine].set_visible(shown)
    ax.grid(False)
    if not shown:
        return
    ax.grid(True, axis=grid)
    axis.set_major_formatter(_mag_tick_formatter(axis, options))
    if label and horizontal:
        ax.set_xlabel(label, fontsize=style["font_size_min_pt"])
    elif label:
        ax.annotate(label, (0.0, 1.0), xycoords="axes fraction", xytext=(0, _mag_pt(MAG_GAP_PX)),
                    textcoords="offset points", ha="left", va="bottom", annotation_clip=False,
                    fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])


def _mag_tick_formatter(axis, options):
    """Tick texts with the asked decimals, or as many as the tick step needs when none were asked."""
    unit = options.get("value_unit", "")

    def text(value, _position):
        places = axis.get_majorticklocs()
        step = float(np.min(np.diff(places))) if len(places) > 1 else 1.0
        needed = max(0, -int(math.floor(math.log10(step) + 1e-9))) if step > 0 else 0
        return _mag_number(value, max(options.get("value_decimals", 0), needed), unit)

    return matplotlib.ticker.FuncFormatter(text)


def _mag_zero_line(ax, horizontal, style, at=0.0):
    (ax.axvline if horizontal else ax.axhline)(at, color=style["colors"]["axis"], linewidth=0.8, zorder=2.5)


def _mag_thickness(count, per_slot, horizontal, style):
    """Bar thickness in category units: at most MAG_BAR_MAX_PX and never the whole slot."""
    along_px = style["height_px"] if horizontal else style["width_px"]
    return min(MAG_SLOT_SHARE / per_slot, MAG_BAR_MAX_PX * max(count, 1) / along_px)


def _mag_bars(ax, horizontal, positions, lengths, thickness, start=0.0, **look):
    if horizontal:
        return ax.barh(positions, lengths, height=thickness, left=start, **look)
    return ax.bar(positions, lengths, width=thickness, bottom=start, **look)


def _mag_weight(label, options):
    return "bold" if str(label) in map(str, options.get("emphasis") or []) else "normal"


def _mag_tip(ax, horizontal, position, value, text, style, outward=None, extra_px=0, **look):
    """A text just beyond the end of a mark. outward: +1 or -1; default follows the sign of the value."""
    side = outward if outward is not None else (1 if value >= 0 else -1)
    away = side * _mag_pt(MAG_GAP_PX + extra_px)
    look.setdefault("fontsize", style["font_size_pt"])
    if horizontal:
        return ax.annotate(text, (value, position), xytext=(away, 0), textcoords="offset points",
                           va="center", ha="left" if side > 0 else "right", **look)
    return ax.annotate(text, (position, value), xytext=(0, away), textcoords="offset points",
                       ha="center", va="bottom" if side > 0 else "top", **look)


def _mag_dots(style, diameter_px=MAG_MARKER_PX):
    return {"edgecolors": style["colors"]["surface"], "linewidths": _mag_pt(MAG_RING_PX),
            "s": _mag_pt(diameter_px + MAG_RING_PX) ** 2}


def _mag_legend(fig, handles, names):
    fig.legend(handles, [str(name) for name in names], loc="outside upper left", ncols=len(names))


def _mag_patch(color, **look):
    return matplotlib.patches.Patch(facecolor=color, **look)


def _mag_make_room(fig, ax, texts, horizontal):
    """Widen the value axis until the texts at the mark ends sit inside the plot area.

    A text that hangs over the low end would otherwise run into the category labels.
    """
    for _attempt in range(4):
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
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
        if not grow_low and not grow_high:
            return
        (ax.set_xlim if horizontal else ax.set_ylim)(low - grow_low, high + grow_high)


def _mag_labels_or_axis(fig, ax, texts, horizontal, options, style, label=""):
    """Keep the value labels when they fit; otherwise remove them and show the value axis."""
    wanted = options.get("value_labels", True)
    hold_range(ax, horizontal, options)
    limits = ax.get_xlim() if horizontal else ax.get_ylim()
    if wanted:
        _mag_value_axis(ax, horizontal, False, options, style)
        _mag_make_room(fig, ax, texts, horizontal)
        ticks = [tick for tick in (ax.yaxis if horizontal else ax.xaxis).get_ticklabels() if tick.get_text()]
        if not _mag_collide(fig, texts + ticks) or _mag_collide(fig, ticks):
            return True                                        # crowded category labels are reported by their own check
    for text in texts:
        text.remove()
    (ax.set_xlim if horizontal else ax.set_ylim)(limits)
    _mag_value_axis(ax, horizontal, True, options, style, label)
    return False


def _mag_favourable(table, fields, value):
    """True per row where the value is good news: the `favourable` column when given, else a value above zero."""
    column = fields.get("favourable")
    if column:
        return table[column].astype(bool).to_numpy()
    return table[value].astype(float).to_numpy() >= 0


# ------------------------------------------------------------------ grouped_bar

@archetype("grouped_bar")
def draw_grouped_bar(data, fields, options, style):
    """Bars of two to four series side by side in each category, or a reference bar behind the actual bar.

    fields   category
             value        one column; with two columns (wide form) each column is a series
             series       optional: the column that names the series (long form)
             reference    optional: a second measure drawn as the reference series (plan, previous year)
             difference   optional: printed above each group, named once on the first group
             n            optional: sample size, printed under the category label as "n = ..."
    options  orientation     "v" (default) or "h"
             arrangement     "side_by_side" (default) or "overlapped" (two series: the second half hidden behind the first)
             scenario_styles with "overlapped": the reference is an outline, the actual a solid bar
             emphasis        series drawn in the accent colour (the rest turn gray)
             value_labels, value_decimals, value_unit, value_axis_label, reference_lines
    Series keep the order of the sheet. More than eight series is an error (no ninth colour).
    """
    _mag_refuse("grouped_bar", options)
    category = fields["category"]
    series_name, reference = fields.get("series"), fields.get("reference")
    measures = _mag_columns(fields, "value") + ([reference] if reference else [])
    difference, sample = fields.get("difference"), fields.get("n")
    horizontal = options.get("orientation", "v") == "h"
    printer = _mag_printer(options)
    colors = style["colors"]

    if series_name:
        rows = data.dropna(subset=[category, series_name])
        names = list(dict.fromkeys(rows[series_name]))
        groups = list(dict.fromkeys(rows[category]))
        wide = rows.pivot_table(index=category, columns=series_name, values=measures[0], aggfunc="first", sort=False)
        heights = wide.reindex(index=groups, columns=names).to_numpy(dtype=float)
        first_rows = rows.drop_duplicates(category).set_index(category).reindex(groups)
    else:
        rows = data.dropna(subset=[category])
        names, groups = measures, list(rows[category])
        heights = rows[measures].to_numpy(dtype=float)
        first_rows = rows.set_index(category)
    count = len(names)
    _mag_need_rows("grouped_bar", groups)
    labels = [str(group) for group in groups]
    if sample:
        labels = ["%s\nn = %s" % (label, _mag_number(size, 0)) for label, size in zip(labels, first_rows[sample])]

    overlapped = options.get("arrangement", "side_by_side") == "overlapped"
    if overlapped and count != 2:
        raise ValueError("grouped_bar: arrangement overlapped needs exactly two series (actual and reference), got %d" % count)
    emphasis = options.get("emphasis")
    fills = emphasis_colors(names, emphasis, style, by_color=True) if emphasis else series_colors(style, count)

    fig, ax = new_axes(style, grid=None)
    positions = _mag_frame(ax, labels, horizontal, style)
    _mag_zero_line(ax, horizontal, style)
    along_px = style["height_px"] if horizontal else style["width_px"]
    unit_px = along_px / max(len(groups), 1)                # rough slot size, for pixel-sized marks
    gap = MAG_RING_PX / unit_px
    texts, handles = [], []

    if overlapped:
        thick = _mag_thickness(len(groups), 1.6, horizontal, style)
        back_at = positions - thick * 0.5 * (-1 if horizontal else 1)
        if options.get("scenario_styles"):
            back = {"facecolor": colors["surface"], "edgecolor": colors["text_secondary"], "linewidth": _mag_pt(1.5)}
        else:
            back = {"facecolor": colors["context"]}
        front_color = colors["accent"]
        _mag_bars(ax, horizontal, back_at, heights[:, 1], thick, zorder=2, **back)
        _mag_bars(ax, horizontal, positions, heights[:, 0], thick, zorder=3, color=front_color)
        handles = [_mag_patch(front_color), matplotlib.patches.Patch(**back)]
        for position, (number, behind) in zip(positions, heights):
            if not math.isnan(number):
                edge = (np.fmax if number >= 0 else np.fmin)(number, behind)
                texts.append(_mag_tip(ax, horizontal, position, edge, printer(number), style,
                                      fontweight=_mag_weight(names[0], options)))
    else:
        thick = min(_mag_thickness(len(groups), count, horizontal, style), (0.72 - gap * (count - 1)) / count)
        step = thick + gap
        for index, fill in enumerate(fills):
            shift = (index - (count - 1) / 2) * step
            at = positions + shift
            _mag_bars(ax, horizontal, at, np.nan_to_num(heights[:, index]), thick, color=fill, zorder=2)
            handles.append(_mag_patch(fill))
            for position, number in zip(at, heights[:, index]):
                if not math.isnan(number):
                    texts.append(_mag_tip(ax, horizontal, position, number, printer(number), style,
                                          fontweight=_mag_weight(names[index], options),
                                          fontsize=style["font_size_min_pt"]))
    display = options.get("display_names", {})
    if count > 1:
        _mag_legend(fig, handles, [display.get(name, name) for name in names])
    _mag_reference_lines(ax, _mag_levels(data, options), horizontal, style)

    labelled = _mag_labels_or_axis(fig, ax, texts, horizontal, options, style, options.get("value_axis_label", ""))
    if difference:
        tops = np.nanmax(np.where(np.isnan(heights), 0.0, heights), axis=1)
        lift = MAG_GAP_PX + (style["font_size_min_pt"] * PX_PER_INCH / 72.0 if labelled else 0)
        for index, (position, top, change) in enumerate(zip(positions, tops, first_rows[difference])):
            if pd.isna(change):
                continue
            text = _mag_signed(printer(change), change)
            if index == 0:
                text = "%s %s" % (display.get(difference, difference), text)
            _mag_tip(ax, horizontal, position, max(top, 0.0), text, style, outward=1, extra_px=lift,
                     fontsize=style["font_size_min_pt"], fontweight="bold")
    _mag_check_categories(fig, ax, horizontal, "grouped_bar")
    return fig


# ------------------------------------------------------------------ diverging_bar

@archetype("diverging_bar")
def draw_diverging_bar(data, fields, options, style):
    """Bars to both sides of a baseline.

    fields   category
             value        signed values (one column); two columns for back-to-back halves or for the
                          low and high end of a range around a reference
             series       optional: two groups (long form) for back-to-back halves, or the colour groups
             reference    with baseline "reference": the row's starting value
             favourable   optional (not in the registry's field list): true where the difference is good news
    options  layout       "signed" (default) or "back_to_back" (two mirrored halves, category labels in the middle)
             baseline     "zero" (default) or "reference" (bars run from the reference to each value column)
             color_by     "sign" (default), "favourable" or "series"
             orientation  "h" (default) or "v" (signed layout only)
             sort, sort_by ("value" or "range"), emphasis, value_labels, value_decimals, value_unit, value_axis_label
    The name of the value column (or value_axis_label) is printed at the baseline, because a
    difference needs its reference named.
    """
    _mag_refuse("diverging_bar", options)
    if options.get("layout", "signed") == "back_to_back":
        return _mag_back_to_back(data, fields, options, style)
    if options.get("baseline", "zero") == "reference":
        return _mag_range_around_reference(data, fields, options, style)

    category, value, series_name = fields["category"], _mag_columns(fields, "value")[0], fields.get("series")
    table = _mag_sorted(data.dropna(subset=[category, value]), options, value, category)
    _mag_need_rows("diverging_bar", table)
    labels = [str(item) for item in table[category]]
    values = table[value].astype(float).to_numpy()
    horizontal = options.get("orientation", "h") == "h"
    printer = _mag_printer(options)
    palette = style["colors"]["diverging"]
    color_by = options.get("color_by", "sign")

    fig, ax = new_axes(style, grid=None)
    positions = _mag_frame(ax, labels, horizontal, style)
    if options.get("emphasis") and color_by != "favourable":     # good and bad keep their colors; the label turns bold
        fills = emphasis_colors(labels, options["emphasis"], style)
    elif color_by == "series" and series_name:
        groups = list(dict.fromkeys(table[series_name]))
        key = dict(zip(groups, series_colors(style, len(groups))))
        fills = [key[group] for group in table[series_name]]
        _mag_legend(fig, [_mag_patch(key[group]) for group in groups], groups)
    else:
        good = _mag_favourable(table, fields, value) if color_by == "favourable" else values >= 0
        fills = [palette["positive"] if flag else palette["negative"] for flag in good]
    thick = _mag_thickness(len(labels), 1, horizontal, style)
    _mag_bars(ax, horizontal, positions, values, thick, color=fills, zorder=2)
    if color_by == "favourable":
        words = options.get("words", {})
        _mag_legend(fig, [_mag_patch(style["colors"]["diverging"][sign]) for sign in ("positive", "negative")],
                    [words.get("favourable", "Favourable"), words.get("unfavourable", "Unfavourable")])
    _mag_zero_line(ax, horizontal, style)
    _mag_reference_lines(ax, _mag_levels(data, options), horizontal, style)
    unit = options.get("value_unit", "")
    scale = None if unit == "%" else pick_scale(values, style.get("language", "en"))
    if scale:
        places = scale_decimals(values, scale)
        printer = lambda number: chart_number(number, places, "" if currency_apart(unit, scale) else unit, scale=scale)
    texts = [_mag_tip(ax, horizontal, position, number, _mag_signed(printer(number), number), style,
                      fontweight=_mag_weight(label, options))
             for position, number, label in zip(positions, values, labels)]
    name = options.get("value_axis_label") or options.get("display_names", {}).get(value, value.replace("_", " "))
    if _mag_labels_or_axis(fig, ax, texts, horizontal, options, style, name):
        note = {"fontsize": style["font_size_min_pt"], "color": style["colors"]["text_secondary"],
                "textcoords": "offset points", "annotation_clip": False}
        if horizontal:
            ax.annotate(name, (0, 0), xycoords=("data", "axes fraction"), xytext=(0, -_mag_pt(MAG_GAP_PX)),
                        ha="center", va="top", **note)
        else:
            ax.annotate(name, (0, 1), xycoords="axes fraction", xytext=(0, _mag_pt(MAG_GAP_PX)),
                        ha="left", va="bottom", **note)
        if currency_apart(unit, scale) and unit not in name:
            ax.annotate(unit_note(unit, options), (1, 0 if horizontal else 1), xycoords="axes fraction",
                        xytext=(0, _mag_pt(MAG_GAP_PX) * (-1 if horizontal else 1)), ha="right",
                        va="top" if horizontal else "bottom", **note)
    _mag_check_categories(fig, ax, horizontal, "diverging_bar")
    return fig


def _mag_back_to_back(data, fields, options, style):
    """Two mirrored halves on the same scale with the category labels between them (butterfly, pyramid)."""
    category, measures, series_name = fields["category"], _mag_columns(fields, "value"), fields.get("series")
    if series_name:
        rows = data.dropna(subset=[category, series_name, measures[0]])
        names = list(dict.fromkeys(rows[series_name]))
        groups = list(dict.fromkeys(rows[category]))
        wide = rows.pivot_table(index=category, columns=series_name, values=measures[0], aggfunc="first", sort=False)
        halves = wide.reindex(index=groups, columns=names).to_numpy(dtype=float)
    else:
        rows = _mag_sorted(data.dropna(subset=[category]), options, measures[0], category)
        names, groups = measures, list(rows[category])
        halves = rows[measures].to_numpy(dtype=float)
    _mag_need_rows("diverging_bar", groups)
    if len(names) != 2:
        raise ValueError("diverging_bar: layout back_to_back needs exactly two groups, got %d" % len(names))
    if np.nanmin(halves) < 0:
        raise ValueError("diverging_bar: layout back_to_back needs values of zero or more in both groups")
    labels = [_mag_wrap(group) for group in groups]
    positions = np.arange(len(labels))
    printer = _mag_printer(options)
    limit = float(np.nanmax(halves)) or 1.0
    emphasis = options.get("emphasis")
    fills = emphasis_colors(names, emphasis, style, by_color=True) if emphasis else series_colors(style, 2)
    thick = _mag_thickness(len(labels), 1, True, style)

    fig = new_figure(style)
    left, right = fig.subplots(1, 2)
    texts = []
    for ax, column, fill, side in ((left, 0, fills[0], -1), (right, 1, fills[1], 1)):
        style_axes(ax, style, grid=None)
        ax.barh(positions, np.nan_to_num(halves[:, column]), height=thick, color=fill, zorder=2)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlim((limit, 0) if side < 0 else (0, limit))     # the same scale on both halves, mirrored
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color=style["colors"]["axis"], linewidth=0.8, zorder=2.5)
        ax.annotate(str(names[column]), (0.5, 1.0), xycoords="axes fraction", xytext=(0, _mag_pt(MAG_GAP_PX)),
                    textcoords="offset points", ha="center", va="bottom", annotation_clip=False,
                    fontsize=style["font_size_pt"])
        for position, number in zip(positions, halves[:, column]):
            if not math.isnan(number):
                texts.append(ax.annotate(printer(number), (number, position), xytext=(side * _mag_pt(MAG_GAP_PX), 0),
                                         textcoords="offset points", va="center", ha="left" if side > 0 else "right",
                                         fontweight=_mag_weight(names[column], options), fontsize=style["font_size_pt"]))
    left.set_yticks([])
    right.set_yticks(positions, labels, fontsize=style["font_size_pt"])
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    widest = max(label.get_window_extent(renderer).width for label in right.get_yticklabels())
    for label in right.get_yticklabels():                      # centred between the two halves
        label.set_horizontalalignment("center")
    right.tick_params(axis="y", pad=widest * 72.0 / fig.dpi / 2 + _mag_pt(MAG_GAP_PX))
    if options.get("value_labels", True) and not _mag_collide(fig, texts):
        shown = False
    else:
        for text in texts:
            text.remove()
        shown = True
    for ax in (left, right):
        _mag_value_axis(ax, True, shown, options, style, options.get("value_axis_label", ""))
    _mag_check_categories(fig, right, True, "diverging_bar")
    return fig


def _mag_range_around_reference(data, fields, options, style):
    """One bar per value column from the row's reference to that value (sensitivity ranges, tornado)."""
    category, measures, reference = fields["category"], _mag_columns(fields, "value"), fields.get("reference")
    if len(measures) != 2 or not reference:
        raise ValueError("diverging_bar: baseline reference needs two value columns (low and high) and a reference column")
    rows = data.dropna(subset=[category, reference] + measures)
    _mag_need_rows("diverging_bar", rows)
    if options.get("sort_by") == "range":
        rows = rows.assign(_range=(rows[measures[1]] - rows[measures[0]]).abs())
        rows = _mag_sorted(rows, options, "_range", category)
    else:
        rows = _mag_sorted(rows, options, measures[0], category)
    labels = [str(item) for item in rows[category]]
    base = rows[reference].astype(float).to_numpy()
    ends = rows[measures].to_numpy(dtype=float)
    printer = _mag_printer(options)
    emphasis = options.get("emphasis")
    fills = emphasis_colors(measures, emphasis, style, by_color=True) if emphasis else series_colors(style, 2)

    fig, ax = new_axes(style, grid=None)
    positions = _mag_frame(ax, labels, True, style)
    thick = _mag_thickness(len(labels), 1, True, style)
    texts = []
    for column, fill in enumerate(fills):
        ax.barh(positions, ends[:, column] - base, left=base, height=thick, color=fill, zorder=2)
        for position, start, number in zip(positions, base, ends[:, column]):
            texts.append(_mag_tip(ax, True, position, number, printer(number), style,
                                  outward=1 if number >= start else -1, fontweight=_mag_weight(measures[column], options)))
    _mag_legend(fig, [_mag_patch(fill) for fill in fills], measures)
    if len(set(base)) == 1:
        _mag_reference_lines(ax, [(base[0], "%s %s" % (reference, printer(base[0])))], True, style)
    else:
        ax.scatter(base, positions, marker="|", color=style["colors"]["text_primary"], zorder=3,
                   s=_mag_pt(MAG_DOT_MAX_PX) ** 2)
    _mag_labels_or_axis(fig, ax, texts, True, options, style, options.get("value_axis_label", ""))
    _mag_check_categories(fig, ax, True, "diverging_bar")
    return fig


# ------------------------------------------------------------------ lollipop

@archetype("lollipop")
def draw_lollipop(data, fields, options, style):
    """A thin stem from zero with a dot at the value, one per category.

    fields   category, value
             favourable   optional (not in the registry's field list): true where the value is good news
    options  orientation  "h" (default) or "v"
             sort         "none" (default), "asc", "desc", "auto"
             color_by     "none" (default) or "favourable" (two colours: good and bad news)
             emphasis, value_labels, value_decimals, value_unit, value_axis_label, reference_lines
    With more values than labels fit, the value axis is shown and only the emphasised
    categories keep their value label. An unsorted vertical axis keeps every k-th tick label.
    """
    _mag_refuse("lollipop", options, bars=False)
    category, value = fields["category"], fields["value"]
    table = _mag_sorted(data.dropna(subset=[category, value]), options, value, category)
    _mag_need_rows("lollipop", table)
    labels = [str(item) for item in table[category]]
    values = table[value].astype(float).to_numpy()
    horizontal = options.get("orientation", "h") == "h"
    printer = _mag_printer(options)
    palette = style["colors"]["diverging"]

    fig, ax = new_axes(style, grid=None)
    positions = _mag_frame(ax, labels, horizontal, style)
    if not horizontal and options.get("sort", "none") == "none":
        _mag_thin_ticks(ax, labels, horizontal)
    if options.get("emphasis"):
        fills = emphasis_colors(labels, options["emphasis"], style)
    elif options.get("color_by", "none") == "favourable":
        fills = [palette["positive"] if flag else palette["negative"] for flag in _mag_favourable(table, fields, value)]
    else:
        fills = [style["colors"]["accent"]] * len(labels)
    stems = {"colors": fills, "linewidth": _mag_pt(MAG_LINE_PX), "zorder": 2}
    if horizontal:
        ax.hlines(positions, 0, values, **stems)
        ax.scatter(values, positions, c=fills, zorder=3, **_mag_dots(style))
    else:
        ax.vlines(positions, 0, values, **stems)
        ax.scatter(positions, values, c=fills, zorder=3, **_mag_dots(style))
    if options.get("color_by") == "favourable" and not options.get("emphasis"):
        words = options.get("words", {})
        _mag_legend(fig, [_mag_patch(style["colors"]["diverging"][sign]) for sign in ("positive", "negative")],
                    [words.get("favourable", "Favourable"), words.get("unfavourable", "Unfavourable")])
    _mag_zero_line(ax, horizontal, style)
    levels = _mag_levels(data, options)
    _mag_reference_lines(ax, levels, horizontal, style)
    signed = options.get("transform") in ("difference_to_reference", "percent_difference_to_reference")
    texts = [_mag_tip(ax, horizontal, position, number, _mag_signed(printer(number), number) if signed else printer(number),
                      style, extra_px=MAG_MARKER_PX / 2)
             for position, number in zip(positions, values)]
    if not _mag_labels_or_axis(fig, ax, texts, horizontal, options, style, options.get("value_axis_label", "")):
        wanted = {str(item) for item in options.get("emphasis") or []}
        for label, position, number in zip(labels, positions, values):
            if label in wanted and options.get("value_labels", True):
                _mag_tip(ax, horizontal, position, number, "%s  %s" % (label, printer(number)), style,
                         extra_px=MAG_MARKER_PX / 2)
    if not horizontal and levels and options.get("value_labels", True):
        # Dense observation plots retain case IDs even when every value cannot fit.
        limit = max(level for level, _ in levels)
        tips = [_mag_tip(ax, False, p, v, label, style, extra_px=MAG_MARKER_PX / 2)
                for p, v, label in zip(positions, values, labels) if v > limit]
        if tips:
            ax.margins(y=0.15)
            place_annotations(ax, tips, MAG_GAP_PX)
    _mag_check_categories(fig, ax, horizontal, "lollipop")
    return fig


# ------------------------------------------------------------------ dot_plot

@archetype("dot_plot")
def draw_dot_plot(data, fields, options, style):
    """Dots on one value scale, a row per category with a light guide line, up to four values per row.

    fields   category
             value   one column, or up to four columns (one dot colour per column, named in a legend)
             size    optional: dot area follows this column (its smallest and largest value are shown in a key)
             color   optional: dot colour follows this quantity on the sequential ramp (with a colour scale)
    options  sort           "none" (default), "asc", "desc", "auto"; orders by the first value column
             zero_baseline  False (default): the value axis need not start at zero
             log_scale      False (default); a log axis says so in its title
             emphasis, value_labels (one value column only), value_decimals, value_unit, x_label, reference_lines
    The value axis always stays, because without a zero start the reader needs the scale.
    """
    _mag_refuse("dot_plot", options, bars=False)
    category, measures = fields["category"], _mag_columns(fields, "value")
    size_name, color_name = fields.get("size"), fields.get("color")
    table = _mag_sorted(data.dropna(subset=[category, measures[0]]), options, measures[0], category)
    _mag_need_rows("dot_plot", table)
    labels = [str(item) for item in table[category]]
    printer = _mag_printer(options)
    colors = style["colors"]

    fig, ax = new_axes(style, grid="both")
    positions = _mag_frame(ax, labels, True, style)
    ax.xaxis.set_major_formatter(_mag_tick_formatter(ax.xaxis, options))
    _mag_reference_lines(ax, _mag_levels(data, options), True, style)
    emphasis = options.get("emphasis")
    if len(measures) > 1:
        fills = series_colors(style, len(measures))
        for name, fill in zip(measures, fills):
            ax.scatter(table[name].astype(float), positions, color=fill, zorder=3, **_mag_dots(style))
        handles = [matplotlib.lines.Line2D([], [], linestyle="", marker="o", color=fill,
                                           markersize=_mag_pt(MAG_MARKER_PX)) for fill in fills]
        _mag_legend(fig, handles, measures)
    else:
        values = table[measures[0]].astype(float).to_numpy()
        look = _mag_dots(style)
        if size_name:
            sizes = table[size_name].astype(float).to_numpy()
            if np.nanmin(sizes) < 0:
                raise ValueError("dot_plot: the size column %r has negative values; area cannot show them" % size_name)
            largest = float(np.nanmax(sizes)) or 1.0
            look["s"] = _mag_pt(MAG_DOT_MAX_PX) ** 2 * sizes / largest       # area follows the value
        if color_name:
            ramp = matplotlib.colors.LinearSegmentedColormap.from_list("mag_sequential", colors["sequential"])
            if options.get("reverse_color"):
                ramp = ramp.reversed()
            marks = ax.scatter(values, positions, c=table[color_name].astype(float), cmap=ramp, zorder=3, **look)
            bar = fig.colorbar(marks, ax=ax, shrink=0.5, aspect=12)
            bar.outline.set_visible(False)
            bar.ax.tick_params(length=0, labelsize=style["font_size_min_pt"])
            title = options.get("display_names", {}).get(color_name, str(color_name).replace("_", " "))
            bar.ax.xaxis.set_label_position("top")
            bar.ax.set_xlabel(title, fontsize=style["font_size_min_pt"], color=colors["text_secondary"],
                              ha="right", x=1.0)
        else:
            ax.scatter(values, positions, c=emphasis_colors(labels, emphasis, style), zorder=3, **look)
        if size_name:
            ends = [float(np.nanmin(sizes)), largest]
            handles = [matplotlib.lines.Line2D([], [], linestyle="", marker="o", color=colors["context"],
                                               markersize=max(_mag_pt(MAG_DOT_MAX_PX) * math.sqrt(end / largest), 1.0))
                       for end in ends]
            size_label = options.get("display_names", {}).get(size_name, size_name)
            fig.legend(handles, ["%s %s" % (size_label, _mag_number(end, 0)) for end in ends],
                       loc="outside upper left", ncols=2)
        elif options.get("value_labels", True):
            texts = [_mag_tip(ax, True, position, number, printer(number), style, outward=1, extra_px=MAG_MARKER_PX / 2)
                     for position, number in zip(positions, values)]
            if _mag_collide(fig, texts):
                for text in texts:
                    text.remove()
    if options.get("log_scale"):
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda value, _position: _mag_number(value, max(0, -int(math.floor(math.log10(value)))) if value > 0 else 0,
                                                   options.get("value_unit", ""))))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    elif options.get("zero_baseline", False):
        ax.set_xlim(left=0)
    title = options.get("x_label") or (measures[0] if len(measures) == 1 else "")
    if options.get("log_scale"):
        title = (title + " (" + options.get("words", {}).get("log", "log scale") + ")").strip()
    ax.set_xlabel(options.get("display_names", {}).get(title, title.replace("_", " ")), fontsize=style["font_size_min_pt"])
    _mag_check_categories(fig, ax, True, "dot_plot")
    return fig


# ------------------------------------------------------------------ dumbbell

@archetype("dumbbell")
def draw_dumbbell(data, fields, options, style):
    """Two values per category on one scale, joined by a line or an arrow.

    fields   category, value_a, value_b
    options  sort      "none" (default), "asc", "desc", "auto"
             sort_by   "value_a" (default), "value_b" or "difference" (value_b minus value_a)
             arrow     False (default); True draws an arrow from value_a to value_b, coloured by direction
             connect   True (default); False draws two distinct markers without a line
             emphasis, value_labels, value_decimals, value_unit, x_label
             reference_lines   levels of the value axis (for example a threshold)
    The two columns are named above the dots of the first row, or in a legend when those names
    would overlap. Values are printed outside each pair.
    """
    _mag_refuse("dumbbell", options, bars=False)
    category, first, second = fields["category"], fields["value_a"], fields["value_b"]
    rows = data.dropna(subset=[category, first, second])
    _mag_need_rows("dumbbell", rows)
    key = options.get("sort_by", "value_a")
    if key == "difference":
        rows = _mag_sorted(rows.assign(_difference=rows[second] - rows[first]), options, "_difference", category)
    else:
        rows = _mag_sorted(rows, options, {"value_a": first, "value_b": second}.get(key, key), category)
    labels = [str(item) for item in rows[category]]
    start = rows[first].astype(float).to_numpy()
    end = rows[second].astype(float).to_numpy()
    printer = _mag_printer(options)
    colors = style["colors"]
    arrow, connect = bool(options.get("arrow")), options.get("connect", True)

    fig, ax = new_axes(style, grid=None)
    positions = _mag_frame(ax, labels, True, style)
    ax.grid(True, axis="y")                                   # a light guide line per row
    chosen = {str(item) for item in options.get("emphasis") or []}
    pair = series_colors(style, 2)
    handles = []
    if arrow:
        for position, low, high, label in zip(positions, start, end, labels):
            shade = colors["diverging"]["positive" if high >= low else "negative"]
            if chosen and label not in chosen:
                shade = colors["context"]
            ax.annotate("", (high, position), (low, position), zorder=3,
                        arrowprops={"arrowstyle": "-|>", "color": shade, "linewidth": _mag_pt(MAG_LINE_PX),
                                    "shrinkA": 0, "shrinkB": 0, "mutation_scale": _mag_pt(MAG_MARKER_PX * 1.5)})
        ax.scatter(np.concatenate([start, end]), np.concatenate([positions, positions]), s=0)   # sets the data range
    else:
        if connect:
            ax.hlines(positions, start, end, color=colors["context"], linewidth=_mag_pt(MAG_LINE_PX), zorder=2)
        faded = [colors["context"] if chosen and label not in chosen else None for label in labels]
        look = _mag_dots(style)
        if connect:
            ax.scatter(start, positions, c=[fade or pair[0] for fade in faded], zorder=3, **look)
        else:                                                  # distinct markers: hollow before, filled after
            ax.scatter(start, positions, facecolors=colors["surface"], edgecolors=[fade or pair[0] for fade in faded],
                       linewidths=_mag_pt(MAG_LINE_PX), s=_mag_pt(MAG_MARKER_PX) ** 2, zorder=3)
        ax.scatter(end, positions, c=[fade or pair[1] for fade in faded], zorder=3.5, **look)
        handles = [matplotlib.lines.Line2D([], [], linestyle="", marker="o", markersize=_mag_pt(MAG_MARKER_PX),
                                           color=pair[0], markerfacecolor=pair[0] if connect else colors["surface"]),
                   matplotlib.lines.Line2D([], [], linestyle="", marker="o", markersize=_mag_pt(MAG_MARKER_PX), color=pair[1])]

    references = _mag_reference_lines(ax, _mag_levels(data, options), True, style)
    texts = []
    reach = MAG_MARKER_PX / 2
    for position, low, high in zip(positions, start, end):
        left_is_start = low <= high
        texts.append(_mag_tip(ax, True, position, low, printer(low), style, outward=-1 if left_is_start else 1, extra_px=reach))
        texts.append(_mag_tip(ax, True, position, high, printer(high), style, outward=1 if left_is_start else -1, extra_px=reach))
    labelled = _mag_labels_or_axis(fig, ax, texts, True, options, style, options.get("x_label", ""))
    ax.grid(True, axis="y")
    if arrow:
        names = [ax.annotate("%s → %s" % (first, second), (0.0, 1.0), xycoords="axes fraction",
                             xytext=(0, _mag_pt(MAG_GAP_PX)), textcoords="offset points", ha="left", va="bottom",
                             annotation_clip=False, fontsize=style["font_size_min_pt"], color=colors["text_secondary"])]
    else:
        above = {"xytext": (0, _mag_pt(MAG_MARKER_PX / 2 + MAG_GAP_PX)), "textcoords": "offset points", "va": "bottom",
                 "ha": "center", "fontsize": style["font_size_min_pt"], "color": colors["text_secondary"],
                 "annotation_clip": False}
        display = options.get("display_names", {})
        keys = [display.get(column, column) for column in (first, second)]
        names = [ax.annotate(str(key), (x, positions[0]), **above)
                 for key, x in zip(keys, (start[0], end[0]))] if len(labels) else []
        if names and _mag_collide(fig, names + references + (texts[:2] if labelled else [])):
            for name in names:
                name.remove()
            _mag_legend(fig, handles, keys)
    _mag_check_categories(fig, ax, True, "dumbbell")
    return fig


# ------------------------------------------------------------------ slope

def _mag_spread(wanted, room, low, high):
    """Places as near to the wanted ones as possible, at least `room` apart, inside [low, high]."""
    order = np.argsort(wanted, kind="stable")
    places = np.asarray(wanted, dtype=float)[order]
    for index in range(1, len(places)):
        places[index] = max(places[index], places[index - 1] + room)
    if len(places):
        places[-1] = min(places[-1], high)
    for index in range(len(places) - 2, -1, -1):
        places[index] = min(places[index], places[index + 1] - room)
    if len(places) and places[0] < low:
        raise ValueError("slope: the %d end labels do not fit in the height of the picture; use fewer lines" % len(places))
    result = np.empty(len(places))
    result[order] = places
    return result


def _mag_paired(wide, data, options, style):
    """Unit trajectories beside a separately scaled Student interval for the difference."""
    columns = ["difference", "lower", "upper", "interval_level"]
    if not set(columns).issubset(data):
        raise ValueError("slope: supply the paired difference, lower, upper and interval_level columns")
    summary = data[columns].dropna().drop_duplicates()
    if len(summary) != 1 or wide.shape[1] != 2 or not wide.index.is_unique:
        raise ValueError("slope: expected two observations per unit and one interval")
    mean, low, high, level = summary.iloc[0].to_numpy(float)
    if not (np.isfinite([mean, low, high, level]).all() and low <= mean <= high and 0 < level < 1):
        raise ValueError("slope: invalid paired difference interval")
    colors = style["colors"]
    fig = new_figure(style)
    units, change = fig.subplots(1, 2, width_ratios=[2, 1])
    for panel in (units, change):
        style_axes(panel, style)
        panel.margins(y=.12)
    readings = wide.to_numpy(float)
    moved = np.sign(readings[:, 1] - readings[:, 0])
    # The side that fewer units took stands out against the others, by name while the names of so few fit beside the lines.
    up, down = int((moved > 0).sum()), int((moved < 0).sum())
    against = moved == (1 if up < down else -1) if up != down and min(up, down) else np.zeros(len(moved), bool)
    line = {"marker": "o", "linewidth": _mag_pt(MAG_LINE_PX)}
    if against.any():
        units.plot([0, 1], readings[~against].T, color=colors["context_line"], alpha=.75, **line)
        units.plot([0, 1], readings[against].T, color=colors["accent"], zorder=3, **line)
    else:
        units.plot([0, 1], readings.T, color=colors["accent"], alpha=.55, **line)
    units.set_xticks([0, 1], [str(name).replace("_", " ") for name in wide.columns])
    units.set_xlim(-.2, 1.2)
    units.set_xlabel(options.get("x_label") or "Paired observations")
    change.axhline(0, color=colors["axis"], linestyle="--")
    change.plot([0, 0], [low, high], color=colors["accent"], lw=3, marker="_", markersize=14)
    change.scatter([0], [mean], color=colors["text_primary"], zorder=3, **_mag_dots(style))
    change.set_xticks([])
    change.set_xlabel(f"Mean change\n{level:.0%} confidence interval")
    if 0 < against.sum() <= MAG_NAMED_AGAINST:
        names = [str(name) for name in wide.index[against]]
        units.set_xlim(-.2, 1.45)
        fig.draw_without_rendering()
        low, high = units.get_ylim()
        room = 1.3 * style["font_size_pt"] / 72 * fig.dpi / units.get_window_extent().height * (high - low)
        for name, at in zip(names, _mag_spread(readings[against, 1], room, low + room / 2, high - room / 2)):
            units.annotate(name, (1, at), xytext=(_mag_pt(MAG_MARKER_PX / 2 + MAG_GAP_PX), 0), textcoords="offset points",
                           va="center", fontsize=style["font_size_pt"], color=colors["text_primary"], annotation_clip=False)
    return fig


@archetype("slope")
def draw_slope(data, fields, options, style):
    """A line per category between two (at most three) positions, named and valued at both ends.

    fields   category
             value   one column with `time` (long form), or two to three columns (wide form: one position per column)
             time    optional: the column that names the positions (long form; order of the sheet)
    options  emphasis   categories drawn in the accent colour (the rest turn gray)
             value_decimals, value_unit
    End labels that would overlap are moved apart; when they cannot fit, the function stops and says so.
    summary="difference_with_ci" uses the sheet's difference, lower, upper and interval_level.
    """
    _mag_refuse("slope", options, bars=False)
    summary = options.get("summary", "none")
    if summary not in ("none", "difference_with_ci"):
        raise ValueError("slope: unknown summary %r" % summary)
    category, measures, time = fields["category"], _mag_columns(fields, "value"), fields.get("time")
    if time:
        rows = data.dropna(subset=[category, time, measures[0]])
        stops = list(dict.fromkeys(rows[time]))
        wide = rows.pivot_table(index=category, columns=time, values=measures[0], aggfunc="first", sort=False)
        wide = wide.reindex(index=list(dict.fromkeys(rows[category])), columns=stops)
    else:
        stops = measures
        wide = data.dropna(subset=[category]).set_index(category)[measures]
    if not 2 <= len(stops) <= MAG_SLOPE_POINTS:
        raise ValueError("slope: needs two or three positions, got %d; use a line chart for more" % len(stops))
    wide = wide.dropna(subset=[stops[0], stops[-1]])
    _mag_need_rows("slope", wide)
    if summary == "difference_with_ci":
        return _mag_paired(wide, data, options, style)
    names = [str(item) for item in wide.index]
    heights = wide.to_numpy(dtype=float)
    printer = _mag_printer(options)
    colors = style["colors"]
    emphasis = [str(item) for item in options.get("emphasis") or []]
    shades = emphasis_colors(names, emphasis, style, lines=True, by_color=True)

    fig, ax = new_axes(style, grid=None)
    xs = np.arange(len(stops))
    for name, row, shade in zip(names, heights, shades):
        front = 3 if name in emphasis else 2
        ax.plot(xs, row, color=shade, linewidth=_mag_pt(MAG_LINE_PX), solid_capstyle="round", zorder=front)
        ax.scatter(xs, row, color=shade, zorder=front + 0.5, **_mag_dots(style))
    for x in xs:
        ax.axvline(x, color=colors["grid"], linewidth=0.8, zorder=1)
    ax.set_xticks(xs, [str(stop) for stop in stops], fontsize=style["font_size_pt"])
    ax.set_xlim(0, len(stops) - 1)
    ax.yaxis.set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    span = float(np.nanmax(heights) - np.nanmin(heights)) or 1.0
    ax.set_ylim(np.nanmin(heights) - 0.08 * span, np.nanmax(heights) + 0.08 * span)

    reach = _mag_pt(MAG_MARKER_PX / 2 + MAG_GAP_PX)
    ends = []
    for x, column, align, offset in ((0, 0, "right", -reach), (xs[-1], -1, "left", reach)):
        side = []
        for name, row in zip(names, heights):
            text = "%s  %s" % (name, printer(row[column])) if align == "right" else "%s  %s" % (printer(row[column]), name)
            side.append(ax.annotate(text, (x, row[column]), xytext=(offset, 0), textcoords="offset points",
                                    ha=align, va="center", fontsize=style["font_size_pt"], annotation_clip=False))
        ends.append((column, side))
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    low, high = ax.get_ylim()
    for column, side in ends:
        if not side:
            continue
        tallest = max(text.get_window_extent(renderer).height for text in side) + 3 * fig.dpi / PX_PER_INCH
        room = abs(to_data.transform((0, tallest))[1] - to_data.transform((0, 0))[1])    # a label plus 3 px of air
        places = _mag_spread(heights[:, column], room, low + room / 2, high - room / 2)
        for text, row, place in zip(side, heights, places):
            text.xy = (text.xy[0], place)
    if _mag_collide(fig, [text for _column, side in ends for text in side]):
        raise ValueError("slope: the end labels overlap or leave the picture; use shorter names or fewer lines")
    return fig


# ------------------------------------------------------------------ bullet

@archetype("bullet")
def draw_bullet(data, fields, options, style):
    """A bar against a target marker, a row per measure; qualitative ranges behind it, or a progress track.

    fields   value
             category     optional: the row labels
             target       optional: a marker line per row
             band_limit   optional: one to three columns, the upper ends of the qualitative ranges
    options  mode    "bullet" (default) or "progress" (a full-length track from 0 to 100 with its fill)
             bands   True (default): draw the ranges behind the bar
             emphasis, value_decimals, value_unit
    All rows share one scale from zero, so the rows must be in one unit. In progress mode the
    value is a percentage of the track; a value above 100 runs past the end of the track and
    is printed in full, never cut.
    """
    _mag_refuse("bullet", options)
    value, category, target = fields["value"], fields.get("category"), fields.get("target")
    limits = _mag_columns(fields, "band_limit") if options.get("bands", True) else []
    rows = data.dropna(subset=[value])
    _mag_need_rows("bullet", rows)
    labels = [str(item) for item in rows[category]] if category else [str(value)] * len(rows)
    values = rows[value].astype(float).to_numpy()
    progress = options.get("mode", "bullet") == "progress"
    colors = style["colors"]
    decimals = options.get("value_decimals")
    unit = options.get("value_unit", "") or ("%" if progress else "")

    fig, ax = new_axes(style, grid=None)
    positions = _mag_frame(ax, labels, True, style)
    thick = _mag_thickness(len(labels), 1, True, style)
    reach = [values]
    if progress:
        if np.nanmin(values) < 0:
            raise ValueError("bullet: progress mode needs values of zero or more")
        ax.barh(positions, np.full(len(labels), 100.0), height=thick, color=colors["sequential"][0], zorder=1)
        reach.append(np.full(len(labels), 100.0))
    elif limits:
        ramp = [colors["axis"], colors["context"], colors["grid"]]                  # shades of one hue, the darkest range first
        ordered = np.sort(rows[limits].to_numpy(dtype=float), axis=1)
        for index in range(ordered.shape[1] - 1, -1, -1):      # widest range first, narrower ones on top
            ax.barh(positions, ordered[:, index], height=thick * 1.6, color=ramp[min(index, len(ramp) - 1)], zorder=1)
        reach.append(np.nanmax(ordered, axis=1))
    fills = emphasis_colors(labels, options.get("emphasis"), style)
    if not options.get("emphasis") and not progress and limits:
        fills = [colors["sequential"][-1]] * len(labels)       # the darkest step reads against the ranges
    ax.barh(positions, values, height=thick * (1.0 if progress else 0.6), color=fills, zorder=2)
    if target:
        goals = rows[target].astype(float).to_numpy()
        half = thick * 0.8
        ax.vlines(goals, positions - half, positions + half, color=colors["text_primary"],
                  linewidth=_mag_pt(MAG_LINE_PX + 1), zorder=3)
        reach.append(np.nan_to_num(goals))
        handle = matplotlib.lines.Line2D([], [], linestyle="", marker="|", color=colors["text_primary"],
                                         markersize=_mag_pt(14), markeredgewidth=_mag_pt(MAG_LINE_PX + 1))
        _mag_legend(fig, [handle], [target])
    furthest = np.nanmax(np.vstack(reach), axis=0)
    for position, number, edge, label in zip(positions, values, furthest, labels):
        text = _mag_number(number, decimals, unit)
        if not progress:
            text = options.get("display_names", {}).get(value, value.replace("_", " ")) + " " + text
        _mag_tip(ax, True, position, max(edge, 0.0), text, style, outward=1, fontweight=_mag_weight(label, options))
    ax.set_xlim(left=min(0.0, float(np.nanmin(values))))
    _mag_zero_line(ax, True, style)
    _mag_value_axis(ax, True, not progress, options, style)
    _mag_check_categories(fig, ax, True, "bullet")
    return fig


# ------------------------------------------------------------------ funnel

@archetype("funnel")
def draw_funnel(data, fields, options, style):
    """Bars of ordered stages from a common zero line, in the order of the sheet.

    fields   stage, value
             rate   optional (not in the registry's field list): the conversion from the previous stage,
                    printed after the stage value; the column name is spelled out on the first row that has one
    options  emphasis, value_decimals, value_unit
    The bars are left-aligned (not centred) so that their lengths compare from one baseline.
    """
    _mag_refuse("funnel", options)
    stage, value, rate = fields["stage"], fields["value"], fields.get("rate")
    rows = data.dropna(subset=[stage, value])
    _mag_need_rows("funnel", rows)
    labels = [str(item) for item in rows[stage]]
    values = rows[value].astype(float).to_numpy()
    if len(values) and values.min() < 0:
        raise ValueError("funnel: stage values must be zero or more")
    printer = _mag_printer(options)

    fig, ax = new_axes(style, grid=None)
    positions = _mag_frame(ax, labels, True, style)
    thick = _mag_thickness(len(labels), 1, True, style)
    ax.barh(positions, values, height=thick, color=emphasis_colors(labels, options.get("emphasis"), style), zorder=2)
    _mag_zero_line(ax, True, style)
    named = False
    for position, number, (_index, row) in zip(positions, values, rows.iterrows()):
        text = printer(number)
        if rate and not pd.isna(row[rate]):
            share = _mag_number(row[rate], options.get("value_decimals"), "%")
            text += "   %s%s" % ("" if named else options.get("display_names", {}).get(rate, str(rate).replace("_", " ")) + " ", share)
            named = True
        _mag_tip(ax, True, position, number, text, style, fontweight=_mag_weight(row[stage], options))
    _mag_value_axis(ax, True, False, options, style)
    _mag_check_categories(fig, ax, True, "funnel")
    return fig


# ------------------------------------------------------------------ radar

MAG_RADAR_RINGS = 4         # grid rings of a radar (builder's choice; doc 08 R-GR1 allows up to 10)
MAG_RADAR_MIN_AXES = 3      # fewer measures do not make a polygon


def _mag_canvas(style):
    """An axes that covers the whole figure, in slide pixels with the origin at the top left."""
    fig = new_figure(style)
    fig.set_layout_engine("none")                              # everything on a canvas is placed in pixels
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, style["width_px"])
    ax.set_ylim(style["height_px"], 0)
    ax.axis("off")
    return fig, ax


def _mag_text_px(fig, text, size_pt):
    """Width and height of a text in slide pixels, measured with the figure's renderer."""
    probe = fig.text(0, 0, text, fontsize=size_pt)
    box = probe.get_window_extent(fig.canvas.get_renderer())
    probe.remove()
    return box.width * PX_PER_INCH / fig.dpi, box.height * PX_PER_INCH / fig.dpi


def _mag_star(ax, centre, radius, measures, rows, shades, top, style, fill, label_axes, ring_label):
    """One radar: rings, an axis per measure, a closed polygon per row."""
    colors = style["colors"]
    count = len(measures)
    angles = [math.pi / 2 - 2 * math.pi * index / count for index in range(count)]     # first axis at 12 o'clock, clockwise
    cx, cy = centre

    def point(angle, share):
        return cx + radius * share * math.cos(angle), cy - radius * share * math.sin(angle)

    for ring in range(1, MAG_RADAR_RINGS + 1):
        outline = [point(angle, ring / MAG_RADAR_RINGS) for angle in angles]
        ax.add_patch(matplotlib.patches.Polygon(outline, closed=True, fill=False, edgecolor=colors["grid"],
                                                linewidth=0.8, zorder=1))
    for angle in angles:
        ax.plot(*zip(point(angle, 0), point(angle, 1)), color=colors["grid"], linewidth=0.8, zorder=1)
    for row, shade in zip(rows, shades):
        outline = [point(angle, max(number, 0.0) / top) for angle, number in zip(angles, row)]
        if fill:
            ax.add_patch(matplotlib.patches.Polygon(outline, closed=True, facecolor=shade, alpha=0.1, edgecolor="none", zorder=2))
        ax.add_patch(matplotlib.patches.Polygon(outline, closed=True, fill=False, edgecolor=shade,
                                                linewidth=_mag_pt(MAG_LINE_PX), joinstyle="round", zorder=3))
    if label_axes:
        for angle, name in zip(angles, measures):
            x, y = point(angle, 1.0)
            dx, dy = math.cos(angle), -math.sin(angle)
            ax.annotate(_mag_wrap(name), (x, y), xytext=(dx * _mag_pt(MAG_GAP_PX), -dy * _mag_pt(MAG_GAP_PX)),
                        textcoords="offset points", fontsize=style["font_size_min_pt"], color=colors["text_secondary"],
                        ha="center" if abs(dx) < 0.3 else ("left" if dx > 0 else "right"),
                        va="center" if abs(dy) < 0.3 else ("bottom" if dy < 0 else "top"))
    if ring_label:
        x, y = point(angles[0], 1.0)
        ax.annotate(ring_label, (x, y), xytext=(_mag_pt(MAG_GAP_PX), -_mag_pt(MAG_GAP_PX)), textcoords="offset points",
                    ha="left", va="top", fontsize=style["font_size_min_pt"], color=colors["text_secondary"])


@archetype("radar")
def draw_radar(data, fields, options, style):
    """Several measures on axes that radiate from one centre, a polygon per series.

    fields   series   the column that names each polygon
             value    three to nine columns on one common scale (normalise them before drawing)
    options  fill              True (default): a light wash inside each polygon
             small_multiples   False (default); True draws one star per series with a shared axis key
             emphasis, value_decimals, value_unit
    Every axis runs from zero at the centre to the largest value in the sheet. The scale
    appears at the outer ring or beside each model name in a grid. Negative values cannot be shown and stop the function.
    """
    _mag_refuse("radar", options, bars=False)
    series_name, measures = fields["series"], _mag_columns(fields, "value")
    if len(measures) < MAG_RADAR_MIN_AXES:
        raise ValueError("radar: needs at least %d value columns, got %d" % (MAG_RADAR_MIN_AXES, len(measures)))
    rows = data.dropna(subset=[series_name] + measures)
    names = [str(item) for item in rows[series_name]]
    numbers = rows[measures].to_numpy(dtype=float)
    if not len(names):
        raise ValueError("radar: no complete row to draw")
    if numbers.min() < 0:
        raise ValueError("radar: negative values cannot be shown on axes that start at the centre")
    top = float(numbers.max()) or 1.0
    printer = _mag_printer(options)
    emphasis = options.get("emphasis")
    fill = options.get("fill", True)
    width, height = style["width_px"], style["height_px"]
    line_px = style["font_size_min_pt"] * PX_PER_INCH / 72.0

    fig, ax = _mag_canvas(style)
    label_w = max(_mag_text_px(fig, _mag_wrap(name), style["font_size_min_pt"])[0] for name in measures)
    label_h = max(_mag_text_px(fig, _mag_wrap(name), style["font_size_min_pt"])[1] for name in measures)
    if options.get("small_multiples"):
        # A common clockwise key leaves room for full-size polygons in every cell.
        small = style["font_size_min_pt"]
        key = ["Clockwise from top"] + measures
        widths = [_mag_text_px(fig, name, small)[0] for name in key]
        x = MAG_GAP_PX
        for name, span in zip(key, widths):
            ax.text(x, MAG_GAP_PX, name, fontsize=small, va="top", color=style["colors"]["text_secondary"])
            x += span + (width - sum(widths) - 2 * MAG_GAP_PX) / len(measures)
        header = line_px + 3 * MAG_GAP_PX

        def radius_for(cols):
            return min(width / cols, (height - header) / math.ceil(len(names) / cols) - 2 * line_px) / 2 - MAG_GAP_PX

        columns = max(range(1, len(names) + 1), key=radius_for)
        lines = math.ceil(len(names) / columns)
        cell_w, cell_h = width / columns, (height - header) / lines
        radius = radius_for(columns)
        if radius < MAG_RADAR_MIN_R_PX:
            raise ValueError("radar: %d small stars with these measure names do not fit; use fewer series or shorter names"
                             % len(names))
        shades = emphasis_colors(names, emphasis, style)
        for index, (name, row, shade) in enumerate(zip(names, numbers, shades)):
            cx = (index % columns + 0.5) * cell_w
            bottom = header + (index // columns + 1) * cell_h
            cy = bottom - cell_h / 2 - line_px
            _mag_star(ax, (cx, cy), radius, measures, [row], [shade], top, style, fill, False, "")
            ax.text(cx - MAG_GAP_PX, bottom - line_px / 2, name, ha="right", va="bottom", fontsize=small)
            ax.text(cx + MAG_GAP_PX, bottom - line_px / 2, "0–" + printer(top), ha="left", va="bottom",
                    fontsize=small, color=style["colors"]["text_secondary"])
        if _mag_collide(fig, list(ax.texts)):
            raise ValueError("radar: the names of the small stars overlap or leave the picture; use shorter names")
        return fig
    shades = emphasis_colors(names, emphasis, style, by_color=True) if emphasis else series_colors(style, len(names))
    legend_px = line_px * 2 if len(names) > 1 else 0
    radius = min(width / 2 - label_w - 2 * MAG_GAP_PX, (height - legend_px) / 2 - label_h - 2 * MAG_GAP_PX)
    if radius < MAG_RADAR_MIN_R_PX * 2:
        raise ValueError("radar: the measure names leave no room for the axes; use shorter names")
    _mag_star(ax, (width / 2, legend_px + (height - legend_px) / 2), radius, measures, numbers, shades, top, style,
              fill, True, printer(top))
    if len(names) > 1:
        handles = [matplotlib.lines.Line2D([], [], color=shade, linewidth=_mag_pt(MAG_LINE_PX)) for shade in shades]
        legend = fig.legend(handles, names, loc="upper left", ncols=len(names), borderaxespad=0.2)
        if _mag_collide(fig, list(legend.get_texts())):
            raise ValueError("radar: the series names do not fit in one line above the picture; use shorter names")
    return fig
