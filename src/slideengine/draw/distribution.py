"""Distribution archetypes: histogram, density, box, strip, interval_plot, pareto.

The generated script carries a copy of this source without the package around it,
so everything here uses only what `_base` provides and the module-level names
below. Those names start with `_ds_` / `DS_` so that they cannot collide with the
helpers of another drawing module inside one generated script.

Shared rules (dataviz skill; D001 plan): no title inside the picture, one value
scale, direct labels before a legend, one accent plus context gray when something
is emphasised, text in the text colours, no rotated text.

What a chart spec would resolve by name arrives as data: a named reference line
(`reference_lines: [target]`) is a column of the sheet with that name holding the
level; a note, an interval kind or a marked row is a column named through `fields`.

The only statistics computed here are the ones that define an archetype: binning
(histogram, stacked dots), kernel density, quartiles and letter values, cumulative
share, and the mean with its standard deviation when `summary` asks for it.
"""

from ._base import (
    CURRENCY_SIGNS,
    MONEY_BINS_FROM,
    place_annotations,
    PX_PER_INCH,
    archetype,
    date_locator,
    date_ticks,
    chart_number,
    count_axis,
    decimals_apart,
    emphasis_colors,
    format_number,
    reference_decimals,
    math,
    matplotlib,
    new_axes,
    np,
    pd,
    pick_scale,
    plt,
    scale_decimals,
    series_colors,
    short_ticks,
    style_axes,
)

# Mark sizes in slide pixels (dataviz skill, references/marks-and-anatomy.md).
DS_MARKER_PX = 9            # visible dot diameter: at least 8 px
DS_RING_PX = 2              # surface-coloured ring around a dot
DS_LINE_PX = 2.5              # data line
DS_REFERENCE_ZORDER = 1.6    # a reference line lies over the grid and under the marks
DS_BOX_MAX_PX = 48          # retain the previous box width (two 24px bars)
DS_BAR_MAX_PX = 48          # a bar is at most this thick
DS_BAR_SLOT_SHARE = 0.64    # and never fills its slot (same share as draw_bar)
DS_GAP_PX = 6               # between a mark and its label
DS_GRADED_PX = (2.0, 4.5, 7.0)   # interval line widths, widest interval first (engine choice)
DS_WHISKER_IQR = 1.5        # Tukey (1977): whiskers reach the furthest value within 1.5 IQR of the box
DS_BIN_TICKS = 8            # at most this many tick steps along a histogram (engine choice)
DS_KDE_POINTS = 256         # points of a density curve (engine choice: smooth at slide size)
DS_KDE_CHUNK = 2000         # values per step of the kernel sum: memory stays at 2000 x 256 floats
DS_MIN_BAR_PX = 3           # a histogram with thinner bars than this is refused (engine choice)
DS_WASH = 0.10              # area fill opacity (dataviz skill: a wash, never a saturated block)

# Words the functions print when the data gives none. options["words"] replaces any of them
# (the report language is not known here).
DS_WORDS = {
    "count": "Count",
    "density": "Density",
    "bin_width": "bin width",
    "bandwidth": "bandwidth",
    "bandwidth_rule": "Gaussian kernel, Scott's rule",
    "normal_curve": "Normal curve",
    "overlap": "Overlap",
    "box_note": f"Box: quartiles and median. Whiskers: furthest value within {DS_WHISKER_IQR:g} x IQR. Dots: outliers",
    "letter_note": "Boxes from the middle hold 50%, 75%, 87.5%, ... of the values. Line: median",
    "mean_sd": "Mean and 1 standard deviation",
    "mean": "Mean",
    "median": "Median",
    "cumulative": "Cumulative share",
    "of_total": "of total",
    "other": "Other",
    "n": "n",
}


def _ds_display(options, column):
    return options.get("display_names", {}).get(column, str(column).replace("_", " "))


def _ds_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _ds_words(options):
    return dict(DS_WORDS, **(options.get("words") or {}))


def _ds_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _ds_columns(data, fields, role):
    """Columns of a role that may take several: a list, one name, or numbered keys role, role2, ..."""
    given = fields.get(role)
    names = [str(name) for name in given] if isinstance(given, (list, tuple)) else ([given] if given else [])
    index = 2
    while fields.get(role + str(index)):
        names.append(fields[role + str(index)])
        index += 1
    # Older sheets used underscore numbering from one.
    index = 1
    while fields.get("%s_%d" % (role, index)):
        names.append(fields["%s_%d" % (role, index)])
        index += 1
    missing = [name for name in names if name not in data.columns]
    if missing:
        raise KeyError("chart data has no column(s) %s (columns: %s)" % (missing, list(data.columns)))
    return names


def _ds_first_texts(data, fields, role):
    """The distinct non-empty texts of an optional text column, in sheet order."""
    name = fields.get(role)
    return list(dict.fromkeys(str(item) for item in data[name].dropna())) if name else []


def _ds_ramp(style, palette="sequential"):
    """The theme's value ramp as a colormap: one hue light to dark, or two poles around neutral gray."""
    colors = style["colors"]
    if palette == "diverging":
        stops = [colors["diverging"]["negative"], colors["diverging"]["neutral"], colors["diverging"]["positive"]]
    else:
        stops = list(colors["sequential"])
    # an odd number of steps, so that the middle of a diverging ramp is exactly its neutral colour
    return matplotlib.colors.LinearSegmentedColormap.from_list("theme_" + palette, stops, N=257)


def _ds_auto_ticks(axis, unit="", absolute=False, style=None, scale=None):
    """Tick texts through format_number, with as many decimals as the tick step needs."""

    def text(value, _position):
        ticks = np.asarray(axis.get_majorticklocs(), dtype=float)
        if axis.get_scale() == "log":
            step = abs(value)
        else:
            step = float(np.min(np.diff(ticks))) if len(ticks) > 1 else 1.0
        # Tick steps such as 2.5 and 0.025 need one more place than the exponent alone.
        decimals = len(("%.12f" % float("%.9g" % step)).rstrip("0").partition(".")[2]) if step > 0 else 0
        return _ds_number(abs(value) if absolute else value, decimals, unit)

    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(text) if style is None or absolute
                             else short_ticks(lambda value: text(value, None), unit, style, scale))


def _ds_label_above(ax, text, style):
    """The value axis label, horizontal at the top left: readable without turning the head."""
    if text:
        ax.annotate(text, (0.0, 1.0), xycoords="axes fraction", xytext=(0, _ds_pt(DS_GAP_PX)),
                    textcoords="offset points", ha="left", va="bottom", annotation_clip=False,
                    fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"])


def _ds_note(ax, text, style, below):
    """A line that says how to read the marks: under the plot, or above it at the right."""
    if not text:
        return
    small, ink = style["font_size_min_pt"], style["colors"]["text_secondary"]
    if below:
        ax.set_xlabel(text, loc="left", fontsize=small, color=ink)
    else:
        ax.annotate(text, (1.0, 1.0), xycoords="axes fraction", xytext=(0, _ds_pt(DS_GAP_PX)),
                    textcoords="offset points", ha="right", va="bottom", annotation_clip=False,
                    fontsize=small, color=ink)


def _ds_texts(fig):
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


def _ds_overlap(first, second, slack):
    """Do two text boxes share more than `slack` device pixels in both directions?"""
    wide = min(first.x1, second.x1) - max(first.x0, second.x0)
    high = min(first.y1, second.y1) - max(first.y0, second.y0)
    return wide > slack and high > slack


def _ds_keep_readable(fig, optional, steps=0):
    """Hide each optional text that would leave the picture or run into a text already kept.

    Earlier entries win. With steps > 0 an annotation is first moved down by its own height,
    up to `steps` times, before it is given up.
    """
    if not optional:
        return []
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    slack = fig.dpi / PX_PER_INCH                      # one slide pixel
    chosen = {id(text) for text in optional}
    kept = [text.get_window_extent(renderer) for text in _ds_texts(fig) if id(text) not in chosen]
    hidden = []
    for text in optional:
        home = getattr(text, "xyann", None)
        for step in range(steps + 1 if home is not None else 1):
            box = text.get_window_extent(renderer)
            if step:
                text.xyann = (home[0], home[1] - step * box.height * 72.0 / fig.dpi)
                box = text.get_window_extent(renderer)
            inside = box.x0 >= 0 and box.y0 >= 0 and box.x1 <= width and box.y1 <= height
            if inside and not any(_ds_overlap(box, other, slack) for other in kept):
                kept.append(box)
                break
        else:
            text.set_visible(False)
            hidden.append(text)
    return hidden


def _ds_lift_off_lines(ax, texts, xs, ys, style):
    """Put the surface colour behind each text that a reference line at one of the x or y places runs through.

    The patch lies over the reference lines and under the marks, so it never covers data.
    """
    ax.figure.draw_without_rendering()
    for text in texts:
        if not text.get_visible():
            continue
        box = text.get_window_extent()
        across = any(box.x0 <= ax.transData.transform((x, ax.get_ylim()[0]))[0] <= box.x1 for x in xs)
        along = any(box.y0 <= ax.transData.transform((ax.get_xlim()[0], y))[1] <= box.y1 for y in ys)
        if across or along:
            text.set(zorder=DS_REFERENCE_ZORDER + 0.1,
                     bbox={"facecolor": style["colors"]["surface"], "edgecolor": "none", "pad": 1.0})


def _ds_labels_collide(fig, axis):
    """Do the tick labels of this axis run into their neighbours or into any other text of the picture?"""
    fig.draw_without_rendering()
    slack = fig.dpi / PX_PER_INCH
    labels = [label for label in axis.get_ticklabels() if label.get_visible() and label.get_text().strip()]
    mine = {id(label) for label in labels}
    boxes = [label.get_window_extent() for label in labels]
    others = [text.get_window_extent() for text in _ds_texts(fig) if id(text) not in mine]
    return (any(_ds_overlap(first, second, slack) for first, second in zip(boxes, boxes[1:]))
            or any(_ds_overlap(box, other, slack) for box in boxes for other in others))


def _ds_legend(fig, handles, texts):
    """A legend above the plot, in as many columns (at most four) as fit the picture's width."""
    for columns in range(min(len(handles), 4), 0, -1):
        legend = fig.legend(handles, texts, loc="outside upper left", ncols=columns)
        fig.draw_without_rendering()
        if columns == 1 or legend.get_window_extent().x1 <= fig.bbox.x1:
            return legend
        legend.remove()


def _ds_category_ticks(fig, ax, positions, labels, horizontal, style, thin=None):
    """Category names along the band axis.

    Sideways bands (and thin=True) keep every 2nd, 4th, ... name while the names still collide.
    Upright bands keep them all: their caller turns the chart sideways when they collide.
    """
    axis = ax.yaxis if horizontal else ax.xaxis
    texts = [str(label) for label in labels]
    for size in (style["font_size_pt"], style["font_size_min_pt"]):     # the smaller size before anything else
        axis.set_ticks(list(positions), texts, fontsize=size)
        if not _ds_labels_collide(fig, axis):
            return
    step = 2
    while (horizontal if thin is None else thin) and step < 2 * len(labels):
        for start in (0, step // 2):                    # the first name may be the one that is in the way
            axis.set_ticks(list(positions[start::step]), texts[start::step], fontsize=style["font_size_min_pt"])
            if not _ds_labels_collide(fig, axis):
                return
        step *= 2


def _ds_room_for_levels(fig, ax, labels, horizontal):
    """Extend the value axis just enough for the names of reference lines that would run past its upper end."""
    if not labels:
        return
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    axis = ax.xaxis if horizontal else ax.yaxis
    start, end = (ax.bbox.x0, ax.bbox.x1) if horizontal else (ax.bbox.y0, ax.bbox.y1)
    scale = axis.get_transform()
    low, high = scale.transform(np.array(axis.get_view_interval(), dtype=float))
    wanted = 1.0
    for label in labels:
        box = label.get_window_extent(renderer)
        reach = box.x1 if horizontal else box.y1
        place = label.get_transform().transform((0, 0))[0 if horizontal else 1]     # the line itself
        room = (end - start) - (reach - place)
        if reach > end and room > 0:
            wanted = max(wanted, (place - start) / room)
    if wanted > 1.0:
        top = scale.inverted().transform(np.array([low + (high - low) * wanted]))[0]
        if horizontal:
            ax.set_xlim(right=top)
        else:
            ax.set_ylim(top=top)


def _ds_fit_x_titles(fig):
    """Break an x axis title over lines when it runs past the picture: it is centred on a plot that long row names
    may have pushed to one side."""
    titles = [(ax, ax.xaxis.label) for ax in fig.axes if ax.xaxis.label.get_text()]
    if not titles:
        return
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    for ax, title in titles:
        box = title.get_window_extent(renderer)
        if box.x0 >= fig.bbox.x0 and box.x1 <= fig.bbox.x1:
            continue
        room, words = ax.bbox.width, title.get_text().split()

        def width(text):
            title.set_text(text)
            return title.get_window_extent(renderer).width

        lines = words[:1]
        for word in words[1:]:
            joined = lines[-1] + " " + word
            if width(joined) <= room:
                lines[-1] = joined
            else:
                lines.append(word)
        title.set_text("\n".join(lines))


def _ds_axis_px(fig, ax):
    """Width and height of the plot area in slide pixels, after the layout has settled."""
    fig.draw_without_rendering()
    box = ax.get_window_extent()
    scale = PX_PER_INCH / fig.dpi
    return box.width * scale, box.height * scale


def _ds_levels(data, entries):
    """The numbers at which reference lines stand."""
    found = []
    for entry in entries or []:
        found += list(data[entry].dropna().unique()) if isinstance(entry, str) and entry in data else \
            [entry["value"] if isinstance(entry, dict) else entry]
    return [float(level) for level in found if isinstance(level, (int, float, np.integer, np.floating))]


def _ds_reference_lines(ax, data, entries, along, style, options, *, histogram=False, scale=None):
    """Labelled lines: along="y" at levels of the y axis, along="x" at positions of the x axis.

    An entry is a number, a {"value": ..., "label": ...} dict, or the name of a column of the
    sheet that holds the level (several distinct values give several lines). A column whose display
    name is empty gets its lines without a label: the picture names them elsewhere. Returns the label
    texts, which the caller hands to _ds_keep_readable, and the places of the lines. With a `scale`
    the levels are shortened like the ticks of the axis, whose title names the unit.
    """
    colors, labels, places = style["colors"], [], []
    decimals = reference_decimals(data, entries, options.get("value_decimals"))
    unit = options.get("value_unit", "")
    places_apart = scale_decimals(_ds_levels(data, entries), scale) if scale else None
    for entry in entries or []:
        if isinstance(entry, dict):
            levels = [(entry["value"], str(entry.get("label", "")))]
        elif isinstance(entry, str):
            if entry not in data.columns:
                raise ValueError("reference line %r is not a number and the chart data has no column of that name"
                                 % entry)
            label = _ds_display(options, entry)
            levels = [(level, label) for level in data[entry].dropna().unique()]
            if not levels:
                raise ValueError("empty reference column: " + entry)
        else:
            levels = [(entry, "")]
        for level, name in levels:
            is_number = isinstance(level, (int, float, np.integer, np.floating)) and not isinstance(level, bool)
            place = float(level) if is_number else matplotlib.dates.date2num(pd.Timestamp(level))
            unnamed = isinstance(entry, str) and not name
            shown = ("" if unnamed or not is_number or not (name or level != 0) else
                     chart_number(level, places_apart, scale=scale) if scale else _ds_number(level, decimals, unit))
            text = (name + " " + shown).strip()
            line = {"color": colors["text_secondary"], "linewidth": 1.0, "zorder": DS_REFERENCE_ZORDER}
            if histogram:
                line.update(linestyle=(0, (4, 3)), linewidth=_ds_pt(1.2))
            places.append(place)
            if along == "y":
                ax.axhline(place, **line)
                where = {"xy": (1.0, place), "xycoords": ("axes fraction", "data"), "xytext": (-2, 2),
                         "ha": "right", "va": "bottom"}
            else:
                ax.axvline(place, **line)
                where = {"xy": (place, 1.0), "xycoords": ("data", "axes fraction"), "xytext": (3, -2),
                         "ha": "left", "va": "top"}
            if text:
                labels.append(ax.annotate(text, textcoords="offset points", fontsize=style["font_size_min_pt"],
                                          color=colors["text_secondary"], **where))
    return labels, places


def _ds_stated_interval(data, entries, options):
    """(low, middle, high) when two lines without a name of their own stand on either side of one named line: they are the
    ends of its interval, whose kind and numbers the axis title gives. Else None."""
    ends, named = [], []
    for entry in entries or []:
        if isinstance(entry, str) and entry in data:
            (named if _ds_display(options, entry) else ends).extend(_ds_levels(data, [entry]))
    inside = [level for level in named if len(ends) == 2 and min(ends) <= level <= max(ends)]
    return (min(ends), inside[0], max(ends)) if len(inside) == 1 else None


def _ds_style_histogram_lines(ax, lines, places, entries, interval, style):
    """Tell the lines over the bars apart: the mean of an interval solid and heavy, a plain level such as zero solid and
    thin, all others dashed. A rim in the surface colour keeps them readable inside a dark bar."""
    plain = [float(entry) for entry in entries or [] if isinstance(entry, (int, float, np.integer, np.floating))]
    for line, place in zip(lines, places):
        if interval and place == interval[1]:
            line.set(linestyle="-", linewidth=_ds_pt(DS_LINE_PX), color=style["colors"]["text_primary"])
        elif place in plain:
            line.set(linestyle="-")
    if places:
        ax.vlines(places, 0, 1, transform=ax.get_xaxis_transform(), colors=style["colors"]["surface"],
                  linewidths=[line.get_linewidth() + 2 * _ds_pt(DS_RING_PX) for line in lines], zorder=DS_REFERENCE_ZORDER - 0.05)


def _ds_interval_mark(ax, interval, down, style):
    """The interval as a bar with end caps and a dot at its mean, `down` device pixels under the top of the plot."""
    fig, ink = ax.figure, style["colors"]["text_primary"]
    level, cap = -down / fig.dpi, DS_GAP_PX / PX_PER_INCH                    # inches: they hold at any resolution
    from_top = fig.dpi_scale_trans + matplotlib.transforms.ScaledTranslation(0, 1, ax.transAxes)
    place = matplotlib.transforms.blended_transform_factory(ax.transData, from_top)
    low, middle, high = interval
    ax.add_collection(matplotlib.collections.LineCollection(
        [[(low, level), (high, level)], *([(end, level - cap), (end, level + cap)] for end in (low, high))],
        colors=ink, linewidths=_ds_pt(DS_LINE_PX), transform=place, zorder=3), autolim=False)
    ax.scatter([middle], [level], transform=place, color=ink, zorder=3.1, **_ds_dots(style))


def _ds_names_over_bars(ax, notes, places, style, interval=None):
    """Put the names of vertical lines in a band that is kept free above the tallest mark, each beside its own line.

    A name that would run into another one, or into a text fixed in a corner, goes to the other side of its line or one row
    down; the side where no other line runs through it comes first. A corner text of many lines is passed underneath. The
    name of a mean with an `interval` stands beyond the end of the interval, which is drawn in the same row, or in the row
    above it when there is no room at the ends. The value axis reaches higher by as much as the rows need, at most half of
    the plot; a name under a corner text needs none where no mark stands in its way.
    """
    if not notes:
        return
    fig, frame = ax.figure, ax.bbox
    for note in notes:
        note.set_in_layout(False)
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    pt, gap = fig.dpi / 72, DS_GAP_PX * fig.dpi / PX_PER_INCH
    sizes = [note.get_window_extent(renderer) for note in notes]
    high = max(size.height for size in sizes) + gap / 2
    taken = [text.get_window_extent(renderer) for text in ax.texts
             if text not in notes and text.get_visible() and text.get_text() and getattr(text, "xycoords", "") == "axes fraction"]

    def across(value):
        return ax.transData.transform((value, ax.get_ylim()[0]))[0]

    def is_mean(note):
        return interval is not None and note.xy[0] == interval[1]

    def on_a_mark(box):
        return any(bar.get_window_extent(renderer).overlaps(box) for bar in ax.patches) or any(
            line.get_transform().transform_path(line.get_path()).intersects_bbox(box, filled=False)
            for line in ax.lines if len(line.get_xdata()) > 2)

    beside = len(notes) + 1                                 # rows that pass the other names; below them only a corner text is passed
    under = [(frame.y1 - text.y0 + gap / 2) / high for text in taken]
    tried = [*range(beside), *(row for row in under if row > beside - 1)]
    rules, used = [across(place) for place in places], 0
    for note, size in sorted(zip(notes, sizes), key=lambda pair: (not is_mean(pair[0]), pair[0].xy[0])):
        line, spots = across(note.xy[0]), []
        start, end = (across(interval[0]), across(interval[2])) if is_mean(note) else (line, line)
        for row in tried:
            lefts = [(end + gap, 0), (start - gap - size.width, 0)]
            if is_mean(note):                               # or in this row, with the interval one row below it
                lefts += [(line + gap, 1), (line - gap - size.width, 1)]
            for left, below in lefts:
                inside = min(max(left, frame.x0), max(frame.x0, frame.x1 - size.width))
                top = frame.y1 - gap / 2 - row * high
                box = matplotlib.transforms.Bbox.from_extents(inside, top - size.height, inside + size.width, top)
                boxes = [box]
                if is_mean(note):
                    boxes.append(matplotlib.transforms.Bbox.from_extents(start, box.y0 - below * high, end, box.y1 - below * high))
                hits = sum(one.count_overlaps([other.padded(gap / 2) for other in taken]) for one in boxes)
                hits += len(boxes) > 1 and box.overlaps(boxes[1])
                crossed = sum(box.x0 <= rule <= box.x1 for rule in rules)
                spots.append((hits, row + below, crossed, abs(inside - left) > 1, boxes))
        _hits, row, _crossed, _pushed, boxes = min(spots, key=lambda spot: spot[:4])
        taken += boxes
        if row < beside or any(map(on_a_mark, boxes)):
            used = max(used, row + 1)
        note.set(ha="left", va="top")
        note.xyann = ((boxes[0].x0 - line) / pt, (boxes[0].y1 - frame.y1) / pt)
        if is_mean(note):
            _ds_interval_mark(ax, interval, frame.y1 - (boxes[1].y0 + boxes[1].y1) / 2, style)
    low, top = ax.get_ylim()
    band = min(used * high + gap, frame.height / 2)
    ax.set_ylim(low, max(top, low + (ax.dataLim.y1 - low) * frame.height / (frame.height - band)))
    _ds_lift_off_lines(ax, notes, places, [], style)


def _ds_kde(values, grid, bandwidth=None):
    """Gaussian kernel density of the values on the grid, and the bandwidth used.

    Default bandwidth: Scott's rule, standard deviation x n ** (-1/5) (Scott 1992; scipy's default).
    """
    values = np.asarray(values, dtype=float)
    spread = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    width = float(bandwidth) if bandwidth else spread * len(values) ** (-0.2)
    if not width > 0:
        raise ValueError("density: the values do not vary, so there is no curve to draw")
    total = np.zeros(len(grid))
    for start in range(0, len(values), DS_KDE_CHUNK):
        chunk = values[start:start + DS_KDE_CHUNK]
        total += np.exp(-0.5 * ((grid[None, :] - chunk[:, None]) / width) ** 2).sum(axis=0)
    return total / (len(values) * width * math.sqrt(2 * math.pi)), width


def _ds_golden(count):
    """Offsets in [-0.5, 0.5) that fill a band evenly without a random draw (golden-ratio sequence)."""
    return (np.arange(1, count + 1) * 0.6180339887498949) % 1.0 - 0.5


def _ds_dots(style, marker_px=DS_MARKER_PX):
    ring = min(DS_RING_PX, marker_px / 4.0)
    return {"edgecolors": style["colors"]["surface"], "linewidths": _ds_pt(ring),
            "s": _ds_pt(marker_px + ring) ** 2}


def _ds_no_scale_tricks(name, options):
    if options.get("log_scale"):
        raise ValueError("%s: bars are not drawn on a log scale (hard rule: bar length needs a zero baseline)" % name)
    if options.get("zero_baseline", True) is False:
        raise ValueError("%s: the count axis starts at zero; zero_baseline cannot be switched off" % name)


# ---------------------------------------------------------------- histogram


def _ds_bin_edges(values, bin_width, most):
    """Equal-width bin edges on multiples of a round width, and that width."""
    low, high = float(np.min(values)), float(np.max(values))
    if bin_width:
        width = float(bin_width)
    else:
        edges = np.histogram_bin_edges(values, bins="auto")    # numpy: the finer of the Sturges and Freedman-Diaconis rules
        raw = (edges[-1] - edges[0]) / max(len(edges) - 1, 1)
        power = 10.0 ** math.floor(math.log10(raw))
        width = next(step * power for step in (1, 2, 2.5, 5, 10) if step * power >= raw * (1 - 1e-9))
    first = math.floor(low / width + 1e-9) * width
    count = int(math.floor((high - first) / width + 1e-9)) + 1
    if count > most:
        raise ValueError("histogram: bin width %s gives %d bins, more than this picture can show (%d)"
                         % (_ds_number(width, 6).rstrip("0").rstrip("."), count, most))
    return first + width * np.arange(count + 1), width


def _ds_bin_ticks(axis, edges, width):
    """Put the ticks on bin edges, every 1st, 2nd, 5th, ... one. Edges that are not round keep the automatic ticks."""
    places = len(("%.12f" % float("%.4g" % width)).rstrip("0").partition(".")[2])
    if not np.allclose(edges, np.round(edges, places), rtol=0, atol=width * 1e-6):
        return
    step = next(k for k in (1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000, 5000) if (len(edges) - 1) / k <= DS_BIN_TICKS)
    whole = np.round(edges / (width * step), 6)
    start = int(np.argmax(whole == np.round(whole)))     # begin at a multiple of the tick step when an edge is one
    axis.set_major_locator(matplotlib.ticker.FixedLocator(edges[start::step]))


def _ds_histogram_edges(data, places, options, most):
    """Align local density bins to the running-variable cutoff in both drawing and audit."""
    if options.get("density_fit") == "each_side" and "bin_width" in data:
        bin_width = data["bin_width"].dropna().iat[0]
        origin = data["cutoff"].dropna().iat[0]
        edges, width = _ds_bin_edges(places - origin, bin_width, most)
        return edges + origin, width
    return _ds_bin_edges(places, options.get("bin_width"), most)


@archetype("histogram")
def draw_histogram(data, fields, options, style):
    """Bars of counts per equal-width bin of one quantity.

    fields   value; group (optional); count (optional: the sheet is already binned, value = bin position);
             note (optional text column: the lines of the stats box)
    options  bin_width      width of a bin; empty picks a round width near numpy's "auto" rule
             density        False; True makes the bar height a density
             mark           "bar" (default) or "polygon" (a line through the bin tops)
             overlay_groups groups as outlines over each other (also the default when a group is given)
             stack          "stacked" stacks the groups in each bin
             mirrored       two groups back to back, the second one downwards
             overlay_curve  "normal": the normal curve with the sample's mean and standard deviation
             density_fit    "each_side": a density curve on each side of the first x reference line
             stats_box      True prints the lines of the note column in a corner
             reference_lines, x_reference_lines   see _ds_reference_lines. Two unnamed columns on either side of a named one
                            are the ends of its interval, which is drawn as a bar above the counts
             x_label, y_label, value_decimals, value_unit, words
    Text values are counted per category. A log count axis is refused.
    """
    _ds_no_scale_tricks("histogram", options)
    words, colors = _ds_words(options), style["colors"]
    value_name, group_name, count_name = fields["value"], fields.get("group"), fields.get("count")
    table = data.dropna(subset=[value_name] + ([count_name] if count_name else []))
    if table.empty:
        raise ValueError("histogram: no values to draw")
    kind = table[value_name].dtype
    dated = pd.api.types.is_datetime64_any_dtype(kind)
    numeric = pd.api.types.is_numeric_dtype(kind) and not pd.api.types.is_bool_dtype(kind)
    groups = list(dict.fromkeys(table[group_name].dropna())) if group_name else [None]
    most = int(style["width_px"] / DS_MIN_BAR_PX)
    categories = []

    # ---- bins and heights, one height array per group
    if numeric or dated:
        places = matplotlib.dates.date2num(table[value_name]) if dated else table[value_name].astype(float).to_numpy()
        if count_name:
            centres = np.unique(places)
            width = float(options.get("bin_width") or (np.min(np.diff(centres)) if len(centres) > 1 else 1.0))
            edges = np.append(centres - width / 2.0, centres[-1] + width / 2.0)
            if len(centres) > most:
                raise ValueError("histogram: %d bins are more than this picture can show (%d)" % (len(centres), most))
        else:
            edges, width = _ds_histogram_edges(data, places, options, most)
    else:
        categories = list(dict.fromkeys(table[value_name].astype(str)))
        index = {name: place for place, name in enumerate(categories)}
        places = table[value_name].astype(str).map(index).to_numpy(dtype=float)
        edges, width = np.arange(len(categories) + 1) - 0.5, 1.0
    heights = []
    for group in groups:
        rows = (table[group_name] == group).to_numpy() if group_name else np.ones(len(table), dtype=bool)
        weights = table[count_name].astype(float).to_numpy()[rows] if count_name else None
        counts = np.histogram(places[rows], bins=edges, weights=weights)[0].astype(float)
        total = counts.sum()
        heights.append(counts / (total * width) if options.get("density") and total else counts)

    fig, ax = new_axes(style, grid="y")
    centres = (edges[:-1] + edges[1:]) / 2.0
    gap = _ds_pt(1.2)
    mirrored = bool(options.get("mirrored"))
    if mirrored and len(groups) != 2:
        raise ValueError("histogram: mirrored needs exactly two groups, the data has %d" % len(groups))
    if len(groups) == 1:
        shades = [colors["accent"]]
    elif mirrored:
        shades = [colors["accent"], colors["context"]]
    else:
        shades = series_colors(style, groups, group_name)
    polygon = options.get("mark", "bar") == "polygon"

    if polygon:
        for group, tops, shade in zip(groups, heights, shades):
            ax.plot(centres, tops, color=shade, linewidth=_ds_pt(DS_LINE_PX), label=None if group is None else str(group))
    elif mirrored:
        for tops, shade, sign in zip(heights, shades, (1, -1)):
            ax.bar(edges[:-1], sign * tops, width=width, align="edge", color=shade,
                   edgecolor=colors["surface"], linewidth=gap)
        ax.axhline(0, color=colors["axis"], linewidth=0.8)
        for group, spot, side in zip(groups, (0.97, 0.03), ("top", "bottom")):
            ax.annotate(str(group), (0.01, spot), xycoords="axes fraction", ha="left", va=side,
                        fontsize=style["font_size_pt"])
    elif options.get("stack") == "stacked" and len(groups) > 1:
        base = np.zeros(len(centres))
        for group, tops, shade in zip(groups, heights, shades):
            ax.bar(edges[:-1], tops, width=width, bottom=base, align="edge", color=shade,
                   edgecolor=colors["surface"], linewidth=gap, label=str(group))
            base = base + tops
    elif len(groups) > 1:
        for group, tops, shade in zip(groups, heights, shades):
            ax.stairs(tops, edges, color=shade, fill=True, alpha=DS_WASH)
            ax.stairs(tops, edges, color=shade, linewidth=_ds_pt(DS_LINE_PX), label=str(group))
    else:
        ax.bar(edges[:-1], heights[0], width=width, align="edge", color=shades[0],
               edgecolor=colors["surface"], linewidth=gap)
    optional = []
    if len(groups) > 1 and not mirrored:
        if options.get("direct_labels") and options.get("overlay_groups"):
            ax.margins(y=0.20)  # room for two rows of peak labels
            for group, tops, shade in zip(groups, heights, shades):
                peak = int(np.argmax(tops))
                optional.append(ax.annotate(_ds_display(options, group), (centres[peak], tops[peak]),
                                            xytext=(0, _ds_pt(DS_GAP_PX)), textcoords="offset points",
                                            ha="center", va="bottom", color=shade, fontsize=style["font_size_pt"]))
        else:
            _ds_legend(fig, *ax.get_legend_handles_labels())
    bin_notes = count_name and fields.get("note") and words.get("bin_note")
    if bin_notes:
        notes = table.dropna(subset=[fields["note"]]).groupby(value_name)[fields["note"]].first()
        ax.set_xticks(centres, [f"{lo:g}–{hi:g}\n{notes.at[mid]}"
                                for lo, hi, mid in zip(edges, edges[1:], centres)])

    everything = np.sum(heights, axis=0)
    curve_scale = 1.0 if options.get("density") else float(everything.sum()) * width
    if options.get("overlay_curve", "none") == "normal":
        if categories:
            raise ValueError("histogram: a normal curve needs a numeric value")
        mean = float(np.average(centres, weights=everything)) if count_name else float(places.mean())
        spread = (math.sqrt(float(np.average((centres - mean) ** 2, weights=everything))) if count_name
                  else float(places.std(ddof=1)) if len(places) > 1 else 0.0)
        if not spread > 0:
            raise ValueError("histogram: the values do not vary, so there is no normal curve to draw")
        grid = np.linspace(edges[0], edges[-1], DS_KDE_POINTS)
        curve = np.exp(-0.5 * ((grid - mean) / spread) ** 2) / (spread * math.sqrt(2 * math.pi)) * curve_scale
        ax.plot(grid, curve, color=colors["text_primary"], linewidth=_ds_pt(DS_LINE_PX))
        shoulder = int(np.argmin(np.abs(grid - (mean + spread))))
        optional.append(ax.annotate(words["normal_curve"], (grid[shoulder], curve[shoulder]),
                                    xytext=(_ds_pt(DS_GAP_PX), _ds_pt(DS_GAP_PX)), textcoords="offset points",
                                    ha="left", va="bottom", fontsize=style["font_size_min_pt"]))
    elif options.get("overlay_curve", "none") != "none":
        raise ValueError("histogram: overlay_curve %r is not built (only 'normal')" % options["overlay_curve"])

    # Amounts of money along the axis, at its lines and in the bin width are shortened alike; the axis title names the currency.
    unit, x_lines = options.get("value_unit", ""), options.get("x_reference_lines")
    scale = (pick_scale([edges[0], edges[-1], *_ds_levels(data, x_lines)], style.get("language", "en"), MONEY_BINS_FROM)
             if unit in CURRENCY_SIGNS and numeric else None)
    interval, drawn = _ds_stated_interval(data, x_lines, options), len(ax.lines)
    marks, cuts = _ds_reference_lines(ax, data, x_lines, "x", style, options, histogram=True, scale=scale)
    _ds_style_histogram_lines(ax, ax.lines[drawn:], cuts, x_lines, interval, style)
    levels, _places = _ds_reference_lines(ax, data, options.get("reference_lines"), "y", style, options, histogram=True)
    if options.get("density_fit", "none") == "each_side":
        if not cuts or categories or count_name:
            raise ValueError("histogram: density_fit each_side needs raw numeric values and an x reference line")
        if "fit_side" in data:
            for side in ("left", "right"):
                fit = data.loc[data["fit_side"] == side].sort_values("fit_x")
                if fit.empty:
                    raise ValueError("Missing density fit on the " + side)
                ax.fill_between(fit["fit_x"], fit["fit_lower"] * curve_scale, fit["fit_upper"] * curve_scale,
                                color=colors["text_primary"], alpha=.18)
                ax.plot(fit["fit_x"], fit["fit_density"] * curve_scale,
                        color=colors["text_primary"], linewidth=_ds_pt(DS_LINE_PX))
        else:
            for side in (places[places < cuts[0]], places[places >= cuts[0]]):
                if len(side) > 1:
                    grid = np.linspace(side.min(), side.max(), DS_KDE_POINTS)
                    curve = _ds_kde(side, grid, options.get("bandwidth"))[0] * curve_scale * len(side) / len(places)
                    ax.plot(grid, curve, color=colors["text_primary"], linewidth=_ds_pt(DS_LINE_PX))

    if categories:
        ax.set_xlim(-0.5, len(categories) - 0.5)
        _ds_category_ticks(fig, ax, np.arange(len(categories)), categories, False, style, thin=True)
        ax.set_xlabel(options.get("x_label") or _ds_display(options, value_name), fontsize=style["font_size_min_pt"])
    else:
        if dated:
            date_ticks(ax.xaxis, date_locator(ax.xaxis, style))
            stated = ""
        else:
            if not bin_notes:
                _ds_bin_ticks(ax.xaxis, edges, width)
                _ds_auto_ticks(ax.xaxis, style=style if scale else None, scale=scale)
            wide = _ds_number(width, 6).rstrip("0").rstrip(".") if not scale or width < scale[0] / 10 else \
                _ds_number(width / scale[0], 6).rstrip("0").rstrip(".") + scale[1]
            stated = " (%s %s)" % (words["bin_width"], wide)
        if words.get("bin_note"):
            stated += "   •   " + words["bin_note"]
        named = options.get("x_label") or _ds_display(options, value_name)
        if unit and not dated and unit not in named:
            named = "%s (%s)" % (named, unit)
        ax.set_xlabel(named + stated, fontsize=style["font_size_min_pt"])
    if options.get("density"):
        _ds_auto_ticks(ax.yaxis, absolute=mirrored)
    elif mirrored:
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, integer=True))
        _ds_auto_ticks(ax.yaxis, absolute=True)
    else:
        count_axis(ax.yaxis)
    if not mirrored:
        ax.set_ylim(bottom=0)
    counted = count_name or words["count"]
    _ds_label_above(ax, options.get("y_label") or (words["density"] if options.get("density") else counted), style)
    if options.get("stats_box"):
        lines = _ds_first_texts(data, fields, "note")
        if not lines:
            raise ValueError("histogram: stats_box needs the lines to print in a note column (fields['note'])")
        ax.annotate("\n".join(lines), (1.0, 1.0), xycoords="axes fraction", xytext=(-_ds_pt(DS_GAP_PX),) * 2,
                    textcoords="offset points", ha="right", va="top", fontsize=style["font_size_min_pt"],
                    color=colors["text_secondary"],
                    bbox={"facecolor": colors["surface"], "edgecolor": "none", "alpha": 0.85})
    for note in levels:
        note.xy = (1.0, note.xy[1])
        note.set_ha("left")
        note.set_position((3, 0))
    _ds_fit_x_titles(fig)
    _ds_names_over_bars(ax, marks, cuts, style, interval)
    place_annotations(ax, optional, DS_GAP_PX)
    _ds_keep_readable(fig, levels + optional)
    return fig


# ---------------------------------------------------------------- density


@archetype("density")
def draw_density(data, fields, options, style):
    """A smooth density curve of one quantity, one curve per group, from a zero baseline.

    fields   value (two columns give two curves named after the columns); group (optional);
             draw (optional: several draws inside one group become a bundle of faint curves)
    options  bandwidth      kernel width in data units; empty uses Scott's rule per curve
             bundle         "predictive_draws": a group with several draws is drawn as faint curves
             shade_overlap  shade the area under both of two curves
             overlay_groups accepted; the groups always share one axis
             rug            True adds a tick per value under the curve
             emphasis       groups drawn in the accent colour (the rest turn gray)
             x_label, y_label, words
    Refuses values that do not vary: they have no density curve.
    """
    words, colors = _ds_words(options), style["colors"]
    value_names = _ds_columns(data, fields, "value")
    group_name, draw_name = fields.get("group"), fields.get("draw")
    series = []                                         # (name, [value arrays]): several arrays = a bundle
    if len(value_names) > 1:
        series = [(name, [data[name].dropna().astype(float).to_numpy()]) for name in value_names]
    else:
        table = data.dropna(subset=value_names)
        for group in (list(dict.fromkeys(table[group_name].dropna())) if group_name else [None]):
            rows = table[table[group_name] == group] if group_name else table
            parts = [rows[value_names[0]].astype(float).to_numpy()]
            if draw_name and options.get("bundle", "none") == "predictive_draws" and rows[draw_name].nunique() > 1:
                parts = [part[value_names[0]].astype(float).to_numpy()
                         for _draw, part in rows.groupby(draw_name, sort=False)]
            series.append((value_names[0] if group is None else str(group), parts))
    series = [(name, [part for part in parts if len(part)]) for name, parts in series]
    series = [(name, parts) for name, parts in series if parts]
    if not series:
        raise ValueError("density: no values to draw")

    everything = np.concatenate([part for _name, parts in series for part in parts])
    reach = float(options.get("bandwidth") or everything.std(ddof=1) * len(everything) ** (-0.2)
                  if len(everything) > 1 else 0.0)
    if not reach > 0:
        raise ValueError("density: the values do not vary, so there is no curve to draw")
    grid = np.linspace(everything.min() - 3 * reach, everything.max() + 3 * reach, DS_KDE_POINTS)
    names = [name for name, _parts in series]
    emphasis = options.get("emphasis")
    if emphasis:
        shades = emphasis_colors(names, emphasis, style, column=fields.get("group"), lines=True, by_color=True)
    else:
        shades = series_colors(style, names, fields.get("group")) if len(series) > 1 else [colors["accent"]]

    fig, ax = new_axes(style, grid="y")
    curves, peaks = [], []
    for (name, parts), shade in zip(series, shades):
        if len(parts) > 1:                              # a bundle: thin, faint, never labelled one by one
            envelope = np.zeros_like(grid)
            for part in parts:
                curve = _ds_kde(part, grid, options.get("bandwidth"))[0]
                envelope = np.maximum(envelope, curve)
                ax.plot(grid, curve, color=colors["context_line"], linewidth=0.8, alpha=0.6, zorder=1.8)
            top = int(np.argmax(envelope))
            peaks.append((grid[top], envelope[top], name, colors["context"]))
            continue
        curve = _ds_kde(parts[0], grid, options.get("bandwidth"))[0]
        ax.fill_between(grid, curve, color=shade, alpha=DS_WASH, linewidth=0)
        ax.plot(grid, curve, color=shade, linewidth=_ds_pt(DS_LINE_PX), zorder=2.5)
        curves.append(curve)
        top = int(np.argmax(curve))
        peaks.append((grid[top], curve[top], name, shade))
    optional = []
    if options.get("shade_overlap"):
        if len(curves) != 2:
            raise ValueError("density: shade_overlap needs exactly two curves, the data gives %d" % len(curves))
        shared = np.minimum(curves[0], curves[1])
        ax.fill_between(grid, shared, color=colors["text_secondary"], alpha=0.35, linewidth=0)
        # A narrow intersection has no clear interior for a word.
        swatch = matplotlib.patches.Patch(facecolor=colors["text_secondary"], alpha=0.35)
        _ds_legend(fig, [swatch], [words["overlap"]])
    if options.get("rug"):
        ax.plot(everything, np.zeros(len(everything)), "|", color=colors["text_secondary"],
                markersize=_ds_pt(DS_MARKER_PX), markeredgewidth=0.8, alpha=0.5, clip_on=False)

    ax.set_ylim(bottom=0)
    _ds_auto_ticks(ax.xaxis)
    _ds_auto_ticks(ax.yaxis)
    kernel = ("%s %s" % (words["bandwidth"], _ds_number(options["bandwidth"], 6).rstrip("0").rstrip("."))
              if options.get("bandwidth") else words["bandwidth_rule"])
    ax.set_xlabel("%s (%s)" % (options.get("x_label") or value_names[0], kernel), fontsize=style["font_size_min_pt"])
    _ds_label_above(ax, options.get("y_label") or words["density"], style)
    _ds_fit_x_titles(fig)
    if len(series) > 1:
        ax.set_ylim(0, ax.dataLim.ymax * 1.2)
        for x, y, name, shade in peaks:
            ink = colors["text_secondary"] if shade in (colors["context"], colors["context_line"]) else shade
            optional.append(ax.annotate(name, (x, y), xytext=(0, _ds_pt(DS_GAP_PX)), textcoords="offset points",
                                        ha="center", va="bottom", color=ink, fontsize=style["font_size_pt"]))
        place_annotations(ax, optional, DS_GAP_PX)
    return fig


# ---------------------------------------------------------------- box


def _ds_sorted_groups(names, keys, options, column):
    """Group order: the sheet's, or by the key. "auto" sorts descending unless the groups have an order of their own."""
    how = options.get("sort", "none")
    if how == "auto":
        ordered = (pd.api.types.is_numeric_dtype(column) or pd.api.types.is_datetime64_any_dtype(column)
                   or (isinstance(column.dtype, pd.CategoricalDtype) and column.dtype.ordered))
        how = "none" if ordered else "desc"
    if how not in ("asc", "desc"):
        return list(range(len(names)))
    return sorted(range(len(names)), key=lambda index: keys[index], reverse=how == "desc")


def _ds_box_figure(data, fields, options, style, horizontal):
    words, colors = _ds_words(options), style["colors"]
    value_name, group_name = fields["value"], fields.get("group")
    table = data.dropna(subset=[value_name])
    names = list(dict.fromkeys(table[group_name].dropna())) if group_name else [value_name]
    samples = [table.loc[table[group_name] == name, value_name].astype(float).to_numpy() if group_name
               else table[value_name].astype(float).to_numpy() for name in names]
    if not names or not any(len(sample) for sample in samples):
        raise ValueError("box: no values to draw")
    order = _ds_sorted_groups(names, [float(np.median(sample)) for sample in samples], options,
                              table[group_name] if group_name else table[value_name])
    names, samples = [names[index] for index in order], [samples[index] for index in order]
    letter = options.get("kind", "box") == "letter_value"
    emphasis = {str(item) for item in options.get("emphasis") or []}

    fig, ax = new_axes(style, grid="x" if horizontal else "y")
    band = ax.set_ylim if horizontal else ax.set_xlim
    band(len(names) - 0.5, -0.5) if horizontal else band(-0.5, len(names) - 0.5)
    ax.spines["left" if horizontal else "bottom"].set_visible(False)
    _ds_category_ticks(fig, ax, np.arange(len(names)), names, horizontal, style)
    slot_px = (style["height_px"] if horizontal else style["width_px"]) / len(names)
    half = min(0.3, DS_BOX_MAX_PX / slot_px / 2.0)

    def put(place, level):
        return (level, place) if horizontal else (place, level)

    def block(place, low, high, thick, shade, zorder):
        corner = (low, place - thick) if horizontal else (place - thick, low)
        size = (high - low, 2 * thick) if horizontal else (2 * thick, high - low)
        ax.add_patch(matplotlib.patches.Rectangle(corner, *size, facecolor=shade, edgecolor="none", zorder=zorder))

    def stroke(first, second, shade, width, zorder=2.6):
        (x0, y0), (x1, y1) = first, second
        ax.plot([x0, x1], [y0, y1], color=shade, linewidth=width, solid_capstyle="butt", zorder=zorder)

    ramp = _ds_ramp(style)
    for place, (name, sample) in enumerate(zip(names, samples)):
        if not len(sample):
            continue
        strong = not emphasis or str(name) in emphasis
        fill = colors["sequential"][1] if strong else colors["grid"]
        ink = colors["accent"] if strong else colors["text_secondary"]
        q1, median, q3 = (float(q) for q in np.percentile(sample, [25, 50, 75]))
        if letter:
            # Letter-value plot (Hofmann, Wickham, Kafadar 2017). Number of boxes: log2(n) - 3, at least 1
            # (seaborn's "tukey" depth rule), so the outermost box still rests on a handful of values.
            depth = max(1, int(math.log2(len(sample))) - 3) if len(sample) > 1 else 1
            for level in range(depth, 0, -1):
                tail = 0.5 ** (level + 1) * 100.0
                low, high = (float(q) for q in np.percentile(sample, [tail, 100.0 - tail]))
                shade = ramp(0.75 - 0.6 * (level - 1) / max(depth - 1, 1)) if strong else colors["grid"]
                block(place, low, high, half * (1.0 - 0.6 * (level - 1) / max(depth, 1)), shade, 2.0 + 0.01 * (depth - level))
            outer = 0.5 ** (depth + 1) * 100.0
            low, high = (float(q) for q in np.percentile(sample, [outer, 100.0 - outer]))
            stray = sample[(sample < low) | (sample > high)]
            ink = colors["text_primary"] if strong else colors["text_secondary"]
        else:
            reach = DS_WHISKER_IQR * (q3 - q1)
            inside = sample[(sample >= q1 - reach) & (sample <= q3 + reach)]
            low, high = float(inside.min()), float(inside.max())
            stray = sample[(sample < q1 - reach) | (sample > q3 + reach)]
            block(place, q1, q3, half, fill, 2.0)
            stroke(put(place, low), put(place, q1), colors["axis"], 1.0)
            stroke(put(place, q3), put(place, high), colors["axis"], 1.0)
        stroke(put(place - half, median), put(place + half, median), ink, _ds_pt(DS_LINE_PX), 3.0)
        if len(stray):
            xs, ys = put(np.full(len(stray), float(place)), stray)
            ax.scatter(xs, ys, color=colors["text_secondary"], zorder=2.8, **_ds_dots(style, DS_MARKER_PX - 3))
        if options.get("overlay_points"):
            xs, ys = put(place + _ds_golden(len(sample)) * half * 1.4, sample)
            ax.scatter(xs, ys, color=colors["text_primary"], alpha=0.35, zorder=2.9, linewidths=0,
                       s=_ds_pt(DS_MARKER_PX / 2.0) ** 2)
    everything = np.concatenate(samples)
    pad = (everything.max() - everything.min()) * 0.05 or abs(everything.max()) * 0.05 or 1.0
    (ax.set_xlim if horizontal else ax.set_ylim)(everything.min() - pad, everything.max() + pad)
    value_axis = ax.xaxis if horizontal else ax.yaxis
    _ds_auto_ticks(value_axis, options.get("value_unit", ""), style=style)
    label = options.get("value_axis_label") or options.get("x_label" if horizontal else "y_label") or _ds_display(options, value_name)
    note = words["letter_note"] if letter else words["box_note"]
    if horizontal:
        ax.set_xlabel(label, fontsize=style["font_size_min_pt"])
        _ds_label_above(ax, note, style)
    else:
        _ds_label_above(ax, label, style)
        _ds_note(ax, note, style, below=True)
    refs, positions = _ds_reference_lines(ax, data, options.get("reference_lines"),
                                          "x" if horizontal else "y", style, options)
    if positions:
        lo, hi = sorted(value_axis.get_view_interval())
        value_axis.set_view_interval(min(lo, *positions), max(hi, *positions))
    _ds_fit_x_titles(fig)
    _ds_keep_readable(fig, refs)
    return fig


@archetype("box")
def draw_box(data, fields, options, style):
    """Median, quartiles and whiskers of a quantity per group, with the reading rule written on the picture.

    fields   value; group (optional: without it the sheet is one box)
    options  orientation     "v" (default) or "h"; "v" turns into "h" when the group names would collide
             sort            "none" (default), "asc", "desc" or "auto", by the group median
             kind            "box" (default) or "letter_value" (nested boxes for 50%, 75%, 87.5%, ...)
             overlay_points  True draws every value over its box, spread without randomness
             emphasis        groups drawn in the accent colour (the rest turn gray)
             value_axis_label, value_unit, words
    Whiskers reach the furthest value within 1.5 x IQR of the box (Tukey); values beyond are dots.
    """
    horizontal = options.get("orientation", "v") == "h"
    fig = _ds_box_figure(data, fields, options, style, horizontal)
    if not horizontal and _ds_labels_collide(fig, fig.axes[0].xaxis):
        plt.close(fig)
        fig = _ds_box_figure(data, fields, options, style, True)
    return fig


# ---------------------------------------------------------------- strip


def _ds_strip_figure(data, fields, options, style, horizontal):
    words, colors = _ds_words(options), style["colors"]
    value_name, group_name = fields["value"], fields.get("group")
    color_name, unit_name = fields.get("color"), fields.get("unit")
    table = data.dropna(subset=[value_name] + ([group_name] if group_name else []))
    if table.empty:
        raise ValueError("strip: no values to draw")
    values = table[value_name].astype(float).to_numpy()
    names = list(dict.fromkeys(table[group_name].dropna())) if group_name else [None]
    typical = options.get("summary") if options.get("summary") in ("median", "mean") else None
    if typical and group_name:                          # the order of the marked values, from the first band on
        marked = [float(getattr(np, typical)(values[(table[group_name] == name).to_numpy()])) for name in names]
        names = [names[index] for index in _ds_sorted_groups(names, marked, options, table[group_name])]
    slot = (table[group_name].map({name: place for place, name in enumerate(names)}).fillna(0).to_numpy(dtype=float)
            if group_name else np.zeros(len(table)))
    layout = options.get("layout", "strip")
    paired = bool(options.get("paired_lines")) and unit_name and group_name
    if paired:
        layout = "strip"

    fig, ax = new_axes(style, grid="x" if horizontal else "y")
    low, high = float(values.min()), float(values.max())
    summary = options.get("summary", "none") == "mean_with_interval"
    levels = [float(getattr(np, typical)(values[slot == index])) for index in range(len(names))] if typical else []
    level_texts = [_ds_number(level, options.get("value_decimals")) for level in levels]
    intervals = []
    if summary:
        for index in range(len(names)):
            sample = values[slot == index]
            if len(sample) > 1:
                mean, spread = float(sample.mean()), float(sample.std(ddof=1))
                low, high = min(low, mean - spread), max(high, mean + spread)
                intervals.append((index, mean, spread))
    pad = (high - low) * 0.06 or abs(high) * 0.06 or 1.0
    if layout == "stacked" and options.get("bin_origin") is not None:
        # Include complete outer bins and the anchor before measuring the dots in pixels.
        origin, width = float(options["bin_origin"]), float(options["bin_width"])
        low = min(origin, origin + math.floor((low - origin) / width) * width)
        high = max(origin, origin + (math.floor((high - origin) / width) + 1) * width)
        pad = 0
    (ax.set_xlim if horizontal else ax.set_ylim)(low - pad, high + pad)
    if horizontal:
        ax.set_ylim(len(names) - 0.5, -0.5)
        ax.spines["left"].set_visible(False)
    else:
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.spines["bottom"].set_visible(False)
    band_axis = ax.yaxis if horizontal else ax.xaxis

    def name_bands():
        """The group names, each with the level of its line. The level moves beside the name before a name is left out."""
        forms = [["%s\n%s %s" % (name, words[typical], text) for name, text in zip(names, level_texts)],
                 ["%s  %s" % (name, text) for name, text in zip(names, level_texts)]] if typical else [names]
        for texts in forms:
            _ds_category_ticks(fig, ax, np.arange(len(names)), texts, horizontal, style)
            if len(band_axis.get_ticklocs()) == len(names):
                break

    note = words["mean_sd"] if summary else ""
    if typical:                                         # the stroke in the note runs the way the lines do
        note = " ".join(["|" if horizontal else "\u2014", words[typical], *([] if group_name else level_texts)])
    if group_name:
        name_bands()
    else:
        band_axis.set_ticks([])
    value_axis = ax.xaxis if horizontal else ax.yaxis
    _ds_auto_ticks(value_axis, options.get("value_unit", ""), style=style)
    label = options.get("value_axis_label") or options.get("x_label" if horizontal else "y_label") or _ds_display(options, value_name)
    if horizontal:
        ax.set_xlabel(label, fontsize=style["font_size_min_pt"])
        _ds_note(ax, note, style, below=False)
    else:
        _ds_label_above(ax, label, style)
        _ds_note(ax, note, style, below=True)

    # ---- spread the marks across their band (offsets in band units, positive = up or right on screen)
    width_px, height_px = _ds_axis_px(fig, ax)
    along_px, band_px = (width_px, height_px) if horizontal else (height_px, width_px)
    band_px = band_px / len(names)
    per_px = (high - low + 2 * pad) / along_px                     # value units per slide pixel
    marker_px, dot_px = DS_MARKER_PX, DS_MARKER_PX + DS_RING_PX
    if layout == "stacked" and options.get("bin_width"):
        dot_px = min(float(options["bin_width"]) / per_px, band_px)
    offsets = np.zeros(len(values))
    shown = values.copy()
    if layout == "jitter":
        for place in range(len(names)):
            rows = slot == place
            offsets[rows] = _ds_golden(int(rows.sum())) * 0.6
    elif layout == "density_jitter":
        for place in range(len(names)):
            rows = slot == place
            sample = values[rows]
            if len(sample) > 1 and sample.std() > 0:
                thickness = _ds_kde(sample, sample)[0]
                offsets[rows] = _ds_golden(len(sample)) * 0.8 * thickness / thickness.max()
    elif layout in ("swarm", "stacked"):
        # One column of dots per dot width along the value axis (the "square"/"centre" beeswarm of
        # R's beeswarm package; Wilkinson 1999 for the stacked form). A dot stands at its column's
        # centre, so dots never overlap and each is within half a dot of its true value.
        step = float(options.get("bin_width") or dot_px * per_px)
        column = np.floor((values - (low - pad)) / step + 1e-9)
        shown = (low - pad) + (column + 0.5) * step
        rank = pd.DataFrame({"slot": slot, "column": column}).groupby(["slot", "column"]).cumcount().to_numpy()
        tallest = int(rank.max()) + 1
        if layout == "stacked":
            rise = min(dot_px / band_px, 0.9 / tallest)
            offsets = -0.45 + (rank + 0.5) * rise
            marker_px = max(2.0, min(dot_px - DS_RING_PX, rise * band_px - DS_RING_PX))
        else:
            side = np.where(rank % 2 == 1, 1.0, -1.0) * ((rank + 1) // 2)
            rise = min(dot_px / band_px, 0.45 / max(1, tallest // 2))
            offsets = side * rise
    elif layout != "strip":
        raise ValueError("strip: unknown layout %r" % layout)
    place = slot - offsets if horizontal else slot + offsets

    def put(band, level):
        return (level, band) if horizontal else (band, level)

    # ---- colours: a third measure, or one accent with the emphasised marks picked out
    emphasis = {str(item) for item in options.get("emphasis") or []}
    chosen = np.zeros(len(values), dtype=bool)
    for name in (unit_name, group_name):
        if name and emphasis:
            chosen |= table[name].astype(str).isin(emphasis).to_numpy()
    alpha = 0.5 if options.get("opacity", "full") == "reduced" or layout == "jitter" else 1.0
    optional = []
    if paired:
        for _unit, rows in table.assign(_slot=slot).groupby(unit_name, sort=False):
            rows = rows.sort_values("_slot")
            xs, ys = put(rows["_slot"].to_numpy(), rows[value_name].astype(float).to_numpy())
            ax.plot(xs, ys, color=colors["context_line"], linewidth=1.0, zorder=1.8)
    if options.get("mark", "dot") == "tick":
        reach = 0.32
        for rows, shade, width in ((~chosen, colors["context"] if emphasis else colors["accent"], 1.0),
                                   (chosen, colors["accent"], _ds_pt(DS_LINE_PX + 1))):
            segments = [[put(band - reach, level), put(band + reach, level)]
                        for band, level in zip(slot[rows], values[rows])]
            ax.add_collection(matplotlib.collections.LineCollection(segments, colors=shade, linewidths=width,
                                                                    zorder=3 if width > 1 else 2))
    elif color_name:
        xs, ys = put(place, shown)
        dots = ax.scatter(xs, ys, c=table[color_name].astype(float).to_numpy(), cmap=_ds_ramp(style), alpha=alpha,
                          zorder=2.5, **_ds_dots(style, marker_px))
        bar = fig.colorbar(dots, ax=ax, shrink=0.7, aspect=18, pad=0.02, anchor=(0.0, 1.0))
        bar.outline.set_visible(False)
        bar.solids.set_alpha(1.0)
        bar.ax.tick_params(length=0, labelsize=style["font_size_min_pt"])
        _ds_auto_ticks(bar.ax.yaxis)
        bar.ax.set_title(_ds_display(options, color_name), fontsize=style["font_size_min_pt"], color=colors["text_secondary"],
                         loc="right", pad=_ds_pt(2 * DS_GAP_PX))
    else:
        for rows, shade, zorder in ((~chosen, colors["context"] if emphasis else colors["accent"], 2.5),
                                    (chosen, colors["accent"], 3.0)):
            xs, ys = put(place[rows], shown[rows])
            ax.scatter(xs, ys, color=shade, alpha=alpha if zorder < 3 else 1.0, zorder=zorder,
                       **_ds_dots(style, marker_px))
    if group_name:                                      # again: a colour key has changed the plot area
        name_bands()
    if unit_name and chosen.any():
        for band, level, name in zip(place[chosen], shown[chosen], table[unit_name].astype(str).to_numpy()[chosen]):
            optional.append(ax.annotate(name, put(band, level), xytext=(0, _ds_pt(DS_MARKER_PX / 2 + DS_GAP_PX)),
                                        textcoords="offset points", ha="center", va="bottom",
                                        fontsize=style["font_size_pt"]))
    for index, mean, spread in intervals:
        side = index + (-0.4 if horizontal else 0.4)
        (x0, y0), (x1, y1) = put(side, mean - spread), put(side, mean + spread)
        ax.plot([x0, x1], [y0, y1], color=colors["text_primary"], linewidth=_ds_pt(DS_LINE_PX), zorder=3.2)
        ax.scatter(*[[item] for item in put(side, mean)], color=colors["text_primary"], zorder=3.3,
                   **_ds_dots(style))
    for index, level in enumerate(levels):
        (x0, y0), (x1, y1) = put(index - 0.4, level), put(index + 0.4, level)
        ax.plot([x0, x1], [y0, y1], color=colors["text_primary"], linewidth=_ds_pt(DS_LINE_PX), zorder=3.2)
    _ds_fit_x_titles(fig)
    _ds_keep_readable(fig, optional)
    refs, positions = _ds_reference_lines(ax, data, options.get("reference_lines"),
                                          "x" if horizontal else "y", style, options)
    if positions:
        lo, hi = sorted(value_axis.get_view_interval())
        value_axis.set_view_interval(min(lo, *positions), max(hi, *positions))
    _ds_keep_readable(fig, refs)
    return fig


@archetype("strip")
def draw_strip(data, fields, options, style):
    """One dot or tick per observation along a value axis, one band per group.

    fields   value; group (optional); color (optional third measure); unit (optional name of each observation)
    options  orientation   "h" (default) or "v"; "v" turns into "h" when the group names would collide
             layout        "strip" (default, no spread), "jitter" (even spread, no random draw), "swarm"
                           (dots side by side), "stacked" (dots piled up from the band's base, Wilkinson),
                           "density_jitter" (spread as wide as the local density, sina)
             bin_width     value width of one dot column for "swarm" and "stacked" (default: one dot)
             bin_origin    optional fixed edge for those columns when stacking with bin_width
             mark          "dot" (default) or "tick"
             summary       "mean_with_interval": the mean and one standard deviation beside each band
                           "median" or "mean": a line across each band at that value, which stands with the group's name
             sort          "none" (default), "asc", "desc" or "auto": order of the groups by that median or mean
             value_decimals  decimals of that value
             paired_lines  True joins the points of the same unit across the groups
             opacity       "reduced" makes the dots see-through
             emphasis      units or groups drawn in the accent colour (the rest turn gray); units get their name
             value_axis_label, value_unit, words
    """
    horizontal = options.get("orientation", "h") == "h"
    fig = _ds_strip_figure(data, fields, options, style, horizontal)
    if not horizontal and _ds_labels_collide(fig, fig.axes[0].xaxis):
        plt.close(fig)
        fig = _ds_strip_figure(data, fields, options, style, True)
    return fig


# ---------------------------------------------------------------- interval_plot


def _ds_interval_figure(data, fields, options, style, horizontal):
    words, colors = _ds_words(options), style["colors"]
    category = fields["category"]
    lowers, uppers = _ds_columns(data, fields, "lower"), _ds_columns(data, fields, "upper")
    if not lowers or len(lowers) != len(uppers):
        raise ValueError("interval_plot: needs as many lower as upper columns (got %d and %d)"
                         % (len(lowers), len(uppers)))
    estimate, series_name = fields.get("estimate"), fields.get("series")
    text_name, section_name = fields.get("text"), fields.get("section")
    n_name, weight_name, overall_name = fields.get("n"), fields.get("weight"), fields.get("overall")
    bar = options.get("mark", "point") == "bar"
    kinds = options.get("interval_label") or _ds_first_texts(data, fields, "interval_label")
    kinds = [kinds] if isinstance(kinds, str) else [str(kind) for kind in kinds]
    if not bar and len(kinds) != len(lowers):
        raise ValueError(
            "interval_plot: an interval is drawn only with its kind written on the picture (for example "
            "'95%% confidence interval'): give one text per interval level in options['interval_label'] or in "
            "an interval_label column (%d level(s), %d text(s))" % (len(lowers), len(kinds)))
    table = data.dropna(subset=[category, lowers[0], uppers[0]])
    if table.empty:
        raise ValueError("interval_plot: no rows to draw")
    kind = table[category].dtype
    measured = not horizontal and (pd.api.types.is_numeric_dtype(kind) or pd.api.types.is_datetime64_any_dtype(kind))
    special = [name for name, on in (("sections", section_name), ("text_columns", options.get("text_columns")),
                                     ("an overall row", overall_name)) if on]
    if special and not horizontal:
        raise ValueError("interval_plot: %s are drawn only with orientation 'h'" % ", ".join(special))
    if (options.get("overall_row") or options.get("pooled_diamond")) and not overall_name:
        raise ValueError("interval_plot: overall_row and pooled_diamond need a column that marks the overall "
                         "row(s) (fields['overall'])")
    log_axis = bool(options.get("log_axis_for_ratios"))
    if log_axis and (table[lowers + uppers] <= 0).any().any():
        raise ValueError("interval_plot: a ratio axis is logarithmic and cannot show values at or below zero")

    # ---- order of the rows: sections in sheet order, sorted inside, overall rows last
    records = table.to_dict("records")
    middle = [float(row[estimate]) if estimate and pd.notna(row[estimate])
              else (float(row[lowers[0]]) + float(row[uppers[0]])) / 2.0 for row in records]
    by_category = options.get("sort_by", "estimate") == "category"
    order = _ds_sorted_groups(records, [row[category] for row in records] if by_category else middle,
                              options, table[category])
    if options.get("category_order"):                  # the rows of the chart beside this one, in its order
        place = {str(name): index for index, name in enumerate(options["category_order"])}
        order = sorted(order, key=lambda index: place.get(str(records[index][category]), len(place)))
    records = [records[index] for index in order]
    is_overall = [bool(overall_name and pd.notna(row[overall_name]) and row[overall_name]) for row in records]
    sections = list(dict.fromkeys(row[section_name] for row in records)) if section_name else [None]
    names = list(dict.fromkeys(row[series_name] for row in records)) if series_name else [None]
    emphasis = options.get("emphasis")
    if series_name:
        shades = (emphasis_colors(names, emphasis, style, column=series_name, lines=True, by_color=True) if emphasis
                  else series_colors(style, names, series_name))

    ticks, tick_texts, tick_bold, rows = [], [], [], []        # rows: (position, record, overall)
    cursor = 0.0
    if measured:
        places = matplotlib.dates.date2num(table[category]) if pd.api.types.is_datetime64_any_dtype(kind) \
            else table[category].astype(float).to_numpy()
        apart = np.diff(np.unique(places))
        nudge = (float(apart.min()) if len(apart) else 1.0) * 0.12
        for row in records:
            base = matplotlib.dates.date2num(pd.Timestamp(row[category])) if not isinstance(
                row[category], (int, float, np.integer, np.floating)) else float(row[category])
            shift = (names.index(row[series_name]) - (len(names) - 1) / 2.0) * nudge if series_name else 0.0
            rows.append((base + shift, row, False))
    else:
        for section in sections:
            members = [(row, last) for row, last in zip(records, is_overall)
                       if not last and (not section_name or row[section_name] == section)]
            if section_name and members:
                ticks.append(cursor)
                tick_texts.append(_ds_display(options, section))
                tick_bold.append(True)
                cursor += 1.0
            seen = {}
            for row, _last in members:
                key = row[category]
                if key not in seen:
                    seen[key] = cursor
                    count = (" (%s = %s)" % (words["n"], _ds_number(row[n_name], 0))
                             if n_name and not fields.get("events") and not options.get("text_columns") and not series_name
                             and pd.notna(row[n_name]) else "")
                    ticks.append(cursor)
                    tick_texts.append(_ds_display(options, key) + count)
                    tick_bold.append(False)
                    cursor += 1.0
                shift = (names.index(row[series_name]) - (len(names) - 1) / 2.0) * 0.7 / len(names) \
                    if series_name else 0.0
                rows.append((seen[key] + shift, row, False))
        first_overall = cursor
        for row, last in zip(records, is_overall):
            if last:
                ticks.append(cursor)
                tick_texts.append(_ds_display(options, row[category]))
                tick_bold.append(False)
                rows.append((cursor, row, True))
                cursor += 1.0

    fig, ax = new_axes(style, grid="x" if horizontal else "y")
    value_axis, band_axis = (ax.xaxis, ax.yaxis) if horizontal else (ax.yaxis, ax.xaxis)
    if log_axis:
        (ax.set_xscale if horizontal else ax.set_yscale)("log")
        value_axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    if not measured:
        (ax.set_ylim(cursor - 0.5, -0.5) if horizontal else ax.set_xlim(-0.5, cursor - 0.5))
        ax.spines["left" if horizontal else "bottom"].set_visible(False)

    def put(band, level):
        return (level, band) if horizontal else (band, level)

    # ---- reference level decides the colour when colour tells significance
    references = options.get("reference_lines")
    if log_axis and not references:
        references = [1]
    resolved, nulls = _ds_reference_lines(ax, data, references, "x" if horizontal else "y", style, options)
    marks, cuts = (_ds_reference_lines(ax, data, options.get("x_reference_lines"), "x", style, options)
                   if measured else ([], []))
    null_level = nulls[0] if nulls else None
    # A bound that differs from the level it is read against must not print as that level (1.043 is not 1.0).
    value_decimals = options.get("value_decimals")
    if nulls:
        bounds = table[lowers + uppers + ([estimate] if estimate else [])].astype(float).to_numpy().ravel()
        apart_at = decimals_apart(bounds, nulls, value_decimals if value_decimals is not None else 1)
        if value_decimals is not None or apart_at > 1:
            value_decimals = apart_at

    slot_px = (style["height_px"] if horizontal else style["width_px"]) / max(cursor, 1.0) if not measured \
        else DS_BAR_MAX_PX * 2
    marker_px = min(DS_MARKER_PX, max(3.0, slot_px * 0.5))
    widths = [DS_LINE_PX] if len(lowers) == 1 else list(DS_GRADED_PX[:len(lowers)])
    spans = [float(np.nanmean(table[upper].astype(float) - table[lower].astype(float)))
             for lower, upper in zip(lowers, uppers)]
    by_span = sorted(range(len(lowers)), key=lambda level: -spans[level])           # widest interval first
    level_width = {level: min(widths[rank], max(1.0, slot_px * 0.6)) for rank, level in enumerate(by_span)}
    cells, row_shades, optional = [], [], []
    for position, row, overall in rows:
        low, high = float(row[lowers[by_span[0]]]), float(row[uppers[by_span[0]]])
        point = float(row[estimate]) if estimate and pd.notna(row[estimate]) else None
        if series_name:
            shade = shades[names.index(row[series_name])]
        elif overall:
            shade = colors["text_primary"]
        elif options.get("color_by", "none") == "significance" and null_level is not None:
            shade = colors["context_line"] if low <= null_level <= high else colors["accent"]
        elif emphasis:
            shade = emphasis_colors([row[category]], emphasis, style, column=category, lines=not bar)[0]
        else:
            shade = colors["accent"]
        row_shades.append(shade)
        if overall and options.get("pooled_diamond") and point is not None:
            ax.add_patch(matplotlib.patches.Polygon(
                [put(position, low), put(position - 0.3, point), put(position, high), put(position + 0.3, point)],
                closed=True, facecolor=shade, edgecolor="none", zorder=3))
        elif bar:
            thick = min(DS_BAR_SLOT_SHARE, DS_BAR_MAX_PX / slot_px)
            corner = (low, position - thick / 2.0) if horizontal else (position - thick / 2.0, low)
            size = (high - low, thick) if horizontal else (thick, high - low)
            ax.add_patch(matplotlib.patches.Rectangle(corner, *size, facecolor=shade, edgecolor="none", zorder=2.5))
            if point is not None:
                (x0, y0), (x1, y1) = put(position - thick / 2.0, point), put(position + thick / 2.0, point)
                ax.plot([x0, x1], [y0, y1], color=colors["text_primary"], linewidth=_ds_pt(DS_LINE_PX), zorder=3)
            if options.get("value_labels", True):
                decimals, unit = value_decimals, options.get("value_unit", "")
                gap = _ds_pt(DS_GAP_PX)
                for level, away, side in ((low, -gap, 0), (high, gap, 1)):
                    shift = (away, 0) if horizontal else (0, away)
                    align = ({"ha": ("right", "left")[side], "va": "center"} if horizontal
                             else {"ha": "center", "va": ("top", "bottom")[side]})
                    optional.append(ax.annotate(_ds_number(level, decimals, unit), put(position, level),
                                                xytext=shift, textcoords="offset points",
                                                fontsize=style["font_size_min_pt"], **align))
        else:
            for level in by_span:
                (x0, y0), (x1, y1) = put(position, float(row[lowers[level]])), put(position, float(row[uppers[level]]))
                ax.plot([x0, x1], [y0, y1], color=shade, linewidth=_ds_pt(level_width[level]),
                        solid_capstyle="butt", zorder=2.5)
            if point is not None:
                size = _ds_dots(style, marker_px)
                if weight_name and pd.notna(row[weight_name]):
                    share = float(row[weight_name]) / float(table[weight_name].max())
                    size = dict(size, s=_ds_pt(2 * DS_MARKER_PX) ** 2 * max(share, 0.05), marker="s")
                ax.scatter(*[[item] for item in put(position, point)], color=shade, zorder=3, **size)
                if fields.get("events") and not options.get("text_columns") and options.get("value_labels", True):
                    text = "%s (%s/%s)" % (_ds_number(point, value_decimals, options.get("value_unit", "")),
                                           _ds_number(row[fields["events"]], 0), _ds_number(row[n_name], 0))
                    gap = _ds_pt(DS_MARKER_PX)
                    optional.append(ax.annotate(text, put(position, point), textcoords="offset points",
                                                xytext=(0, gap) if horizontal else (gap, 0),
                                                ha="center" if horizontal else "left", va="bottom" if horizontal else "center",
                                                fontsize=style["font_size_min_pt"]))
        cells.append((position, row, point))
    # The levels the intervals are read against belong to the range, with the same air beyond them.
    autoscale_low = min([float(table[lower].min()) for lower in lowers] + nulls)
    autoscale_high = max([float(table[upper].max()) for upper in uppers] + nulls)
    if log_axis:
        value_lim = (autoscale_low / 1.15, autoscale_high * 1.15)
    else:
        pad = (autoscale_high - autoscale_low) * 0.06 or abs(autoscale_high) * 0.06 or 1.0
        value_lim = (autoscale_low - pad, autoscale_high + pad)
    if log_axis:
        # Keep the logarithmic transform but label round ratios, including the null.
        lo, hi = value_lim
        if hi / lo < 10:
            locator = matplotlib.ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10])
            ratio_ticks = locator.tick_values(lo, hi)
        else:
            ratio_ticks = matplotlib.ticker.LogLocator(subs=(1, 2, 5)).tick_values(lo, hi)
        value_axis.set_major_locator(matplotlib.ticker.FixedLocator([t for t in ratio_ticks if lo <= t <= hi]))
        value_axis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:g}"))
    (ax.set_xlim if horizontal else ax.set_ylim)(*value_lim)
    if measured:
        ax.autoscale(axis="x")
        ax.margins(x=0.05)
        if pd.api.types.is_datetime64_any_dtype(kind):
            date_ticks(ax.xaxis, date_locator(ax.xaxis, style))
        else:
            _ds_auto_ticks(ax.xaxis)
        ax.set_xlabel(options.get("x_label") or _ds_display(options, category), fontsize=style["font_size_min_pt"])
    direct = measured and series_name and options.get("connect") and options.get("direct_labels")
    if options.get("connect") and estimate:
        for name in names:
            line = sorted((position, point) for position, row, point in cells
                          if point is not None and (not series_name or row[series_name] == name))
            shade = shades[names.index(name)] if series_name else colors["accent"]
            xs, ys = put(np.array([p for p, _v in line]), np.array([v for _p, v in line]))
            ax.plot(xs, ys, color=shade, linewidth=_ds_pt(DS_LINE_PX), zorder=2.4)
            if direct and len(xs):
                ax.annotate(str(name), (xs[-1], ys[-1]), xytext=(_ds_pt(2 * DS_GAP_PX), 0),
                            textcoords="offset points", va="center", color=shade, fontsize=style["font_size_pt"])
    if direct and text_name:
        # The input supplies the contrast per visit, including its direction.
        visits = table.groupby(category, sort=True)
        if (visits[text_name].nunique() > 1).any():
            raise ValueError("interval_plot: expected one contrast per visit")
        contrast = visits[text_name].first()
        grid = fig.add_gridspec(2, 1, height_ratios=[3, 1])
        ax.set_subplotspec(grid[0])
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
        panel = fig.add_subplot(grid[1], sharex=ax)
        style_axes(panel, style, grid="y")
        panel.axhline(0, color=colors["axis"], linewidth=1)
        panel.plot(contrast.index, contrast, marker="o", color=colors["accent"])
        _ds_label_above(panel, _ds_display(options, text_name), style)
        visit_labels = [str(x) for x in contrast.index]
        caption = _ds_display(options, category)
        if n_name:
            counts = table.pivot(index=category, columns=series_name, values=n_name).reindex(columns=names)
            visit_labels = [label + "\n" + " / ".join(_ds_number(n, 0) for n in row)
                            for label, row in zip(visit_labels, counts.to_numpy())]
            caption += "   •   n per visit (" + " / ".join(map(str, names)) + ")"
        panel.set_xticks(contrast.index, visit_labels)
        panel.set_xlabel(caption, fontsize=style["font_size_min_pt"])
    if any(overall for _p, _r, overall in rows) and not measured:
        ax.axhline(first_overall - 0.5, color=colors["grid"], linewidth=0.8)

    if not log_axis:
        _ds_auto_ticks(value_axis, options.get("value_unit", ""), style=style)
    label = options.get("value_axis_label") or options.get("x_label" if horizontal else "y_label") or _ds_display(options, estimate or "")
    if horizontal:
        ax.set_xlabel(label, fontsize=style["font_size_min_pt"])
    else:
        _ds_label_above(ax, label, style)

    def name_rows():
        if measured:
            return
        if not options.get("category_labels", True):
            band_axis.set_ticks([])
            return
        _ds_category_ticks(fig, ax, np.array(ticks), tick_texts, horizontal, style)
        bold_at = {place for place, bold in zip(ticks, tick_bold) if bold}
        for tick in band_axis.get_major_ticks():
            tick.label1.set_fontweight("bold" if tick.get_loc() in bold_at else "normal")

    name_rows()

    # ---- what the marks mean: the interval kind(s), and the series
    handles, texts = [], []
    if series_name and not direct:
        handles += [matplotlib.lines.Line2D([], [], color=shade, marker="o", linewidth=_ds_pt(DS_LINE_PX))
                    for shade in shades]
        texts += [str(name) for name in names]
    key_ink = colors["text_secondary"] if series_name else colors["accent"]
    for level in (by_span if not bar else []):
        handles.append(matplotlib.lines.Line2D([], [], color=key_ink, linewidth=_ds_pt(level_width[level]),
                                               solid_capstyle="butt"))
        texts.append(kinds[level])
    if bar and kinds:
        handles.append(matplotlib.patches.Patch(facecolor=key_ink, edgecolor="none"))
        texts.append(kinds[0])
    if handles:
        _ds_legend(fig, handles, texts)

    if options.get("text_columns"):
        decimals, unit = value_decimals, options.get("value_unit", "")
        columns = []
        if estimate:
            columns.append((estimate, ["%s [%s, %s]" % (_ds_number(point, decimals, unit),
                                                       _ds_number(row[lowers[by_span[0]]], decimals),
                                                       _ds_number(row[uppers[by_span[0]]], decimals))
                                       if point is not None else "" for _p, row, point in cells]))
        if n_name:
            columns.append((n_name, [_ds_number(row[n_name], 0) for _p, row, _v in cells]))
        if text_name:
            columns.append((text_name, [_ds_number(row[text_name], decimals) if isinstance(
                row[text_name], (int, float, np.integer, np.floating)) else ("" if pd.isna(row[text_name])
                                                                             else str(row[text_name]))
                                        for _p, row, _v in cells]))
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        small, offset = style["font_size_min_pt"], 2 * _ds_pt(DS_GAP_PX)
        for header, column in columns:
            made = [ax.annotate(cell, (1.0, position), xycoords=("axes fraction", "data"), xytext=(offset, 0),
                                textcoords="offset points", ha="right", va="center", fontsize=small,
                                annotation_clip=False)
                    for (position, _row, _v), cell in zip(cells, column) if cell]
            made.append(ax.annotate(_ds_display(options, header), (1.0, 1.0), xycoords="axes fraction",
                                    xytext=(offset, _ds_pt(DS_GAP_PX)), textcoords="offset points", ha="right",
                                    va="bottom", fontsize=small, color=colors["text_secondary"],
                                    annotation_clip=False))
            widest = max(item.get_window_extent(renderer).width for item in made) * 72.0 / fig.dpi
            for item in made:
                item.xyann = (offset + widest, item.xyann[1])
            offset += widest + 2 * _ds_pt(DS_GAP_PX)
    name_rows()                                         # again: the legend and text columns took their room
    _ds_room_for_levels(fig, ax, resolved, horizontal)
    _ds_fit_x_titles(fig)
    _ds_keep_readable(fig, marks, steps=3)
    _ds_keep_readable(fig, resolved + optional)
    _ds_lift_off_lines(ax, optional, nulls if horizontal else cuts, [] if horizontal else nulls, style)
    if (len(cells) == 1 and cells[0][2] is not None and not (bar or measured or optional or options.get("text_columns"))
            and options.get("value_labels", True)):
        # One estimate has no other row to be compared with: its size and its interval are what the picture is about.
        (position, row, point), = cells
        low, high = float(row[lowers[by_span[0]]]), float(row[uppers[by_span[0]]])
        decimals = decimals_apart([low, high], [point], 1 if value_decimals is None else value_decimals)
        text = "%s [%s, %s]" % (_ds_number(point, decimals, options.get("value_unit", "")),
                                _ds_number(low, decimals), _ds_number(high, decimals))
        place_annotations(ax, [ax.annotate(text, put(position, point), xytext=(0, 0), textcoords="offset points",
                                           fontsize=style["font_size_pt"])], DS_GAP_PX)
    return fig


@archetype("interval_plot")
def draw_interval_plot(data, fields, options, style):
    """A point with its interval, or a range bar, per row; with text columns and an overall row it is a forest plot.

    fields   category; lower, upper (one column each, or up to three for graded intervals);
             estimate (optional); series (optional: several marks per category, coloured by series);
             section (optional group headers); n, text (optional numbers printed per row); weight
             (optional: marker area); overall (optional column that is true on the overall row(s));
             interval_label (optional text column: what the interval is, one text per level);
             events (optional, with n: the count behind a percentage, printed as "62.5% (150/240)")
    options  interval_label  what the interval is, e.g. "95% confidence interval" (a list for graded levels).
                             Required for mark "point": an interval without its kind is not drawn
             orientation     "h" (default) or "v"; "v" turns into "h" when the category names would collide
             mark            "point" (default) or "bar" (a bar from lower to upper with both values printed)
             sort, sort_by   "none" (default), "asc", "desc", "auto"; by "estimate" (default) or "category"
             category_order  the order of the categories in the chart this one is compared with
             color_by        "significance": accent when the interval excludes the first reference level
             connect         True joins the estimates of a series with a line
             graded          accepted: several lower/upper columns are always drawn nested, thicker = narrower
             text_columns    True prints estimate [lower, upper], n and the text column beside each row. A chart with one
                             row prints estimate [lower, upper] at its mark, unless value_labels is False
             overall_row, pooled_diamond   the rows marked by `overall` go last; as a diamond when asked
             log_axis_for_ratios   log value axis with a reference line at 1
             category_labels False hides the category names
             reference_lines (value axis), x_reference_lines (numeric category axis), emphasis,
             value_axis_label, value_decimals, value_unit, value_labels, words
    """
    horizontal = options.get("orientation", "h") == "h"
    fig = _ds_interval_figure(data, fields, options, style, horizontal)
    kind = data[fields["category"]].dtype
    worded = not (pd.api.types.is_numeric_dtype(kind) or pd.api.types.is_datetime64_any_dtype(kind))
    if not horizontal and worded and _ds_labels_collide(fig, fig.axes[0].xaxis):
        plt.close(fig)
        fig = _ds_interval_figure(data, fields, options, style, True)
    return fig


# ---------------------------------------------------------------- pareto


def _ds_pareto_figure(labels, values, value_name, options, style, horizontal):
    words, colors = _ds_words(options), style["colors"]
    fig, ax = new_axes(style, grid="x" if horizontal else "y")
    positions = np.arange(len(labels))
    slot_px = (style["height_px"] if horizontal else style["width_px"]) / len(labels)
    thick = min(DS_BAR_SLOT_SHARE, DS_BAR_MAX_PX / slot_px)
    shades = emphasis_colors(labels, options.get("emphasis"), style)
    running, total = np.cumsum(values), float(np.sum(values))
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    scale = None if unit == "%" else pick_scale(values, style.get("language", "en"))
    line = options.get("cumulative_line", True)
    share = options.get("share_line", 80)
    optional = []
    if horizontal:
        ax.barh(positions, values, height=thick, color=shades)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.spines["left"].set_visible(False)
    else:
        ax.bar(positions, values, width=thick, color=shades)
        ax.set_xlim(-0.5, len(labels) - 0.5)
    if line:
        xs, ys = (running, positions) if horizontal else (positions, running)
        ax.plot(xs, ys, color=colors["text_secondary"], linewidth=_ds_pt(DS_LINE_PX), zorder=3)
        ax.scatter(xs, ys, color=colors["text_secondary"], zorder=3.2, **_ds_dots(style))
        end = (running[-1], positions[-1]) if horizontal else (positions[-1], running[-1])
        optional.append(ax.annotate("%s %s" % (words["cumulative"], _ds_number(100, 0, "%")), end,
                                    xytext=(-_ds_pt(DS_GAP_PX), _ds_pt(DS_MARKER_PX + DS_GAP_PX)) if not horizontal
                                    else (-_ds_pt(DS_MARKER_PX), _ds_pt(DS_MARKER_PX)),
                                    textcoords="offset points", ha="right", va="bottom",
                                    fontsize=style["font_size_min_pt"]))
        if share:
            level = total * float(share) / 100.0
            text = "%s %s" % (_ds_number(share, 0, "%"), words["of_total"])
            rule = {"color": colors["text_secondary"], "linewidth": 1.0, "zorder": 1.6}
            if horizontal:
                ax.axvline(level, **rule)
                optional.append(ax.annotate(text, (level, 0.0), xycoords=("data", "axes fraction"), xytext=(3, 2),
                                            textcoords="offset points", ha="left", va="bottom",
                                            fontsize=style["font_size_min_pt"], color=colors["text_secondary"]))
            else:
                ax.axhline(level, **rule)
                optional.append(ax.annotate(text, (0.0, level), xycoords=("axes fraction", "data"), xytext=(2, 2),
                                            textcoords="offset points", ha="left", va="bottom",
                                            fontsize=style["font_size_min_pt"], color=colors["text_secondary"]))
    value_axis = ax.xaxis if horizontal else ax.yaxis
    (ax.set_xlim if horizontal else ax.set_ylim)(0, (total if line else float(np.max(values))) * 1.04)
    _ds_auto_ticks(value_axis, options.get("value_unit", ""), style=style)
    label = options.get("value_axis_label") or _ds_display(options, value_name)
    if horizontal:
        ax.set_xlabel(label, fontsize=style["font_size_min_pt"])
    else:
        _ds_label_above(ax, label, style)
    _ds_category_ticks(fig, ax, positions, labels, horizontal, style)
    if options.get("value_labels", True):
        # Beyond the end of the bar. The running total starts at the end of the first bar, so that label steps aside.
        gap, dot = _ds_pt(DS_GAP_PX), _ds_pt(DS_MARKER_PX / 2)
        for place, value in zip(positions, values):
            text = (chart_number(value, scale_decimals(values, scale), unit, scale=scale) if scale
                    else _ds_number(value, decimals, unit))
            first = place == 0 and line
            if horizontal:
                spot = {"xytext": (gap + dot, gap) if first else (gap, 0), "ha": "left", "va": "bottom" if first else "center"}
            else:
                spot = {"xytext": (-dot, gap) if first else (0, gap), "ha": "right" if first else "center", "va": "bottom"}
            optional.append(ax.annotate(text, (value, place) if horizontal else (place, value), textcoords="offset points",
                                        fontsize=style["font_size_min_pt"], color=colors["text_primary"], zorder=4, **spot))
    _ds_fit_x_titles(fig)
    _ds_keep_readable(fig, optional)
    return fig


@archetype("pareto")
def draw_pareto(data, fields, options, style):
    """Bars in descending (or the given) order with their running total as a line on the same scale.

    fields   category, value
    options  sort             "desc" (default), "asc", "none" or "auto"
             cumulative_line  True (default): the running total, ending at 100% of the total
             share_line       80 (default): a labelled line at this percent of the total; None leaves it out
             other_last       True puts the category named options["other_label"] (default "Other") last
             emphasis         categories drawn in the accent colour (the rest turn gray)
             value_labels     True (default) prints each bar's value
             value_axis_label, value_decimals, value_unit, words
    The value axis runs from zero to the total, so bar height and running total share one scale: the
    100% and share levels are marked on that scale instead of on a second axis. Negative values are refused.
    When the category names would collide the bars are drawn sideways.
    """
    _ds_no_scale_tricks("pareto", options)
    category, value = fields["category"], fields["value"]
    table = data[[category, value]].dropna()
    if table.empty:
        raise ValueError("pareto: no rows to draw")
    if (table[value].astype(float) < 0).any() or float(table[value].astype(float).sum()) <= 0:
        raise ValueError("pareto: a running share needs values that are not negative and do not sum to zero")
    order = _ds_sorted_groups(list(table[category]), list(table[value].astype(float)),
                              dict(options, sort=options.get("sort", "desc")), table[category])
    table = table.iloc[order]
    if options.get("other_last"):
        other = table[category].astype(str) == str(options.get("other_label") or _ds_words(options)["other"])
        table = pd.concat([table[~other], table[other]])
    labels, values = [str(item) for item in table[category]], table[value].astype(float).to_numpy()
    fig = _ds_pareto_figure(labels, values, value, options, style, False)
    if _ds_labels_collide(fig, fig.axes[0].xaxis):
        plt.close(fig)
        fig = _ds_pareto_figure(labels, values, value, options, style, True)
    return fig
