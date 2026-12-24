"""Table and number archetypes: table, sparkline_table, kpi_tiles.

The generated script carries a copy of this source without the package around it, next to
the copies of other drawing modules. So everything here uses only what `_base` provides and
the module-level names below, and every module-level name starts with `tab`/`TAB` so that it
cannot collide with a helper of another module in the same script.

These pictures are laid out on a canvas in slide pixels: text is measured with the figure's
renderer before it is placed, and a table that cannot fit stops with the reason instead of
being cut or shrunk below the theme's text sizes.

Table rules (research doc 08, R-TB2; doc 14, GEN-112): numbers and their headers right-aligned,
text left-aligned, thin horizontal rules only, one precision per column.
"""

import textwrap

from ._base import (
    PX_PER_INCH,
    archetype,
    format_number,
    math,
    matplotlib,
    new_figure,
    np,
    pd,
)

TAB_MARGIN_PX = 12          # air kept free at the edge of the picture
TAB_STRIPE_PX = 3           # accent bar along the top edge of a number card (ticket D011_T002)
TAB_PAD_PX = 14             # air on each side of a cell's content
TAB_ROW_AIR = 0.6           # air above and below a row's text, as a share of the text size (12 rows fit a slide slot)
TAB_ROW_STRETCH = 1.5       # rows grow up to this much when the picture has spare height (builder's choice)
TAB_LABEL_CHARS = (32, 16)  # wrap width of a tile's name, and the narrowest one of a row label (builder's choice)
TAB_MARK_PX = 150           # width of an in-cell bar or sparkline; narrowed to TAB_MARK_MIN_PX when space is short
TAB_MARK_MIN_PX = 60
TAB_BAR_PX = 12             # thickness of an in-cell bar (dense rows: half the 24 px bar cap of the dataviz skill)
TAB_DOT_PX = 8              # end dot of a sparkline or pin: at least 8 px (dataviz skill)
TAB_LINE_PX = 2
TAB_ICON_PX = 18            # status symbol and Harvey ball diameter
TAB_BALL_LEVELS = 4         # a Harvey ball fills in quarters: levels 0 to 4 (research doc 14, GEN-121)
TAB_STATUS = ("good", "warning", "serious", "critical")    # status keys of the theme, best first
TAB_STATUS_SHAPES = {"good": "o", "warning": "^", "serious": "D", "critical": "s"}   # colour and shape both tell the status
TAB_BIG = (3.0, 2.5, 2.0, 1.5)   # the big number of a tile, as multiples of the chart text size, largest first
                                 # (builder's choice; the theme has no size for it)


def _tab_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _tab_display(options, column):
    return str(options.get("display_names", {}).get(column, str(column).replace("_", " ")))


def _tab_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _tab_px(points):
    return points * PX_PER_INCH / 72.0


def _tab_columns(fields, role):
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


def _tab_canvas(style):
    """An axes that covers the whole figure, in slide pixels with the origin at the top left."""
    fig = new_figure(style)
    fig.set_layout_engine("none")                              # everything on a canvas is placed in pixels
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, style["width_px"])
    ax.set_ylim(style["height_px"], 0)
    ax.axis("off")
    return fig, ax


def _tab_text_px(fig, text, size_pt, weight="normal"):
    """Width and height of a text in slide pixels, measured with the figure's renderer."""
    probe = fig.text(0, 0, text, fontsize=size_pt, fontweight=weight)
    box = probe.get_window_extent(fig.canvas.get_renderer())
    probe.remove()
    return box.width * PX_PER_INCH / fig.dpi, box.height * PX_PER_INCH / fig.dpi


def _tab_ink(fill, style):
    """White or near-black, whichever reads better on the fill (WCAG contrast ratio)."""
    def luminance(color):
        channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in matplotlib.colors.to_rgb(color)]
        return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]

    dark = style["colors"]["text_primary"]
    on_white = 1.05 / (luminance(fill) + 0.05)
    on_dark = (luminance(fill) + 0.05) / (luminance(dark) + 0.05)
    return "#FFFFFF" if on_white >= on_dark else dark


def _tab_is_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _tab_cell_printer(values, options):
    """How one column prints: numbers with one precision for the whole column, everything else as text.

    Without options["value_decimals"], a column of whole numbers prints without decimals and
    any other numeric column with one decimal.
    """
    numbers = [value for value in values if _tab_is_number(value) and not pd.isna(value)]
    numeric = bool(numbers) and all(_tab_is_number(value) or pd.isna(value) for value in values)
    if not numeric:
        return False, lambda value: "" if (value is None or (isinstance(value, float) and math.isnan(value))) else str(value)
    whole = all(float(value).is_integer() for value in numbers)
    decimals = options.get("value_decimals", 0 if whole else 1)
    unit = options.get("value_unit", "")
    return True, lambda value: _tab_number(value, decimals, unit)


def _tab_wrap(label, width):
    """A long label on several lines; line breaks already in the label are kept. A last line of one word takes words from
    the lines above it when that needs no further line and cuts no word."""
    def wrapped(line):
        found = textwrap.wrap(line, width)
        if len(found) > 1 and len(found[-1].split()) == 1:
            for narrower in range(width - 1, 0, -1):
                other = textwrap.wrap(line, narrower)
                if len(other) != len(found) or " ".join(other).split() != line.split():
                    break
                if len(other[-1].split()) > 1:
                    return other
        return found

    return "\n".join("\n".join(wrapped(line)) or line for line in str(label).split("\n"))


def _tab_rules(ax, left, right, edges, strong, style):
    """Thin horizontal rules only: under the header and above a total row in the axis colour, the rest light."""
    for index, y in enumerate(edges):
        heavy = index in strong
        ax.plot([left, right], [y, y], color=style["colors"]["axis" if heavy else "grid"],
                linewidth=0.8, zorder=1.5 if heavy else 1, solid_capstyle="butt")


def _tab_layout(fig, ax, labels, heads, widths, options, style, legend_px=0.0, name="table"):
    """Place the frame of a table: the row labels, the header texts and the rules.

    heads: (text, "left" or "right") per column after the label column; widths: content width of each.
    Returns (x ranges of the columns, y centres of the rows, row height).
    """
    size, small = style["font_size_pt"], style["font_size_min_pt"]
    colors = style["colors"]
    width, height = style["width_px"], style["height_px"]
    room = width - 2 * TAB_MARGIN_PX
    free = room - sum(widths) - 2 * TAB_PAD_PX * (len(widths) + 1)
    longest = max([len(line) for label in labels for line in str(label).split("\n")] + [0])
    measured = {}
    # A label is wrapped only when the columns need the room, and then in the longest lines that fit beside them.
    for chars in (None, *range(longest - 1, min(longest, TAB_LABEL_CHARS[-1]) - 1, -1)):
        shown = [_tab_wrap(label, chars) if chars else str(label) for label in labels]
        for text in shown:
            if text not in measured:
                measured[text] = _tab_text_px(fig, text, size, "bold")[0]
        label_w = max([measured[text] for text in shown] + [0.0])
        if label_w <= free:
            break
    else:
        raise ValueError("%s: %d columns do not fit across the picture; use fewer columns or shorter texts"
                         % (name, len(widths) + 1))
    lines = max(text.count("\n") + 1 for text in shown) if shown else 1
    row_h = _tab_px(size) * (1.25 * lines + TAB_ROW_AIR)
    head_h = _tab_px(small) * (1.25 * max(text.count("\n") + 1 for text, _align in heads) + TAB_ROW_AIR) if heads else 0.0
    top = TAB_MARGIN_PX + legend_px
    if top + head_h + row_h * len(labels) > height - TAB_MARGIN_PX:
        fits = int((height - TAB_MARGIN_PX - top - head_h) // row_h)
        raise ValueError("%s: %d rows do not fit in the picture (%d fit); show fewer rows or move the full table "
                         "to the appendix" % (name, len(labels), max(fits, 0)))
    row_h = min(row_h * TAB_ROW_STRETCH, (height - TAB_MARGIN_PX - top - head_h) / len(labels))   # use spare height, modestly
    spare = room - (label_w + sum(widths) + 2 * TAB_PAD_PX * (len(widths) + 1))
    extra = min(spare / max(len(widths), 1), TAB_PAD_PX * 3)      # a little more air, never a stretched table
    x = TAB_MARGIN_PX + label_w + 2 * TAB_PAD_PX
    spans = []
    for content in widths:
        spans.append((x + TAB_PAD_PX + extra, x + TAB_PAD_PX + extra + content))
        x += content + 2 * TAB_PAD_PX + extra
    right = x
    emphasis = {str(item) for item in options.get("emphasis") or []}
    totals = {str(item) for item in options.get("total_rows") or []}
    centres = [top + head_h + row_h * (index + 0.5) for index in range(len(labels))]
    for (text, align), (start, end) in zip(heads, spans):
        ax.text(end if align == "right" else start, top + head_h / 2, text, ha=align, va="center", fontsize=small,
                color=colors["text_secondary"], linespacing=1.15)
    for label, text, y in zip(labels, shown, centres):
        if str(label) in emphasis:
            ax.add_patch(matplotlib.patches.Rectangle((TAB_MARGIN_PX, y - row_h / 2), right - TAB_MARGIN_PX, row_h,
                                                      facecolor=colors["sequential"][0], edgecolor="none", zorder=0.5))
        heavy = str(label) in emphasis or str(label) in totals
        ax.text(TAB_MARGIN_PX + TAB_PAD_PX, y, text, ha="left", va="center", fontsize=size, linespacing=1.15,
                fontweight="bold" if heavy else "normal")
    edges = [top + head_h + row_h * index for index in range(len(labels) + 1)]
    strong = {0, len(labels)} | {index for index, label in enumerate(labels) if str(label) in totals}
    _tab_rules(ax, TAB_MARGIN_PX, right, edges, strong, style)
    return spans, centres, row_h


# ------------------------------------------------------------------ table

def _tab_status_key(value):
    """The theme status a cell value stands for: a status name, or a level from 1 (best) to 4."""
    if isinstance(value, str) and value.strip().lower() in TAB_STATUS:
        return value.strip().lower()
    if _tab_is_number(value) and float(value).is_integer() and 1 <= int(value) <= len(TAB_STATUS):
        return TAB_STATUS[int(value) - 1]
    raise ValueError("table: cell_icons status needs cells that are one of %s or a level from 1 (best) to %d, got %r"
                     % (", ".join(TAB_STATUS), len(TAB_STATUS), value))


def _tab_ball(ax, x, y, level, style):
    """A Harvey ball: a circle filled clockwise from 12 o'clock to level / TAB_BALL_LEVELS."""
    radius = TAB_ICON_PX / 2
    colors = style["colors"]
    ax.add_patch(matplotlib.patches.Circle((x, y), radius, facecolor=colors["surface"], edgecolor=colors["accent"],
                                           linewidth=_tab_pt(1.5), zorder=3))
    if level >= TAB_BALL_LEVELS:
        ax.add_patch(matplotlib.patches.Circle((x, y), radius, facecolor=colors["accent"], edgecolor="none", zorder=3.5))
    elif level > 0:                                            # the canvas runs downwards: -90 degrees is 12 o'clock
        ax.add_patch(matplotlib.patches.Wedge((x, y), radius, -90.0, -90.0 + 360.0 * level / TAB_BALL_LEVELS,
                                              facecolor=colors["accent"], edgecolor="none", zorder=3.5))


@archetype("table")
def draw_table(data, fields, options, style):
    """A plain table; cells may be shaded by value or replaced by status symbols or Harvey balls.

    fields   row      the column with the row labels
             value    up to six columns shown side by side (wide form); or one column together with `column`
             column   optional: the column whose values become the table's columns (long form)
    options  cell_shading   False (default); True shades every numeric cell on one scale (sequential, or
                            diverging around zero when the values have both signs) with a key above the table
             cell_icons     "none" (default); "status" draws a symbol per cell (a theme status name, or a level
                            1 = best to 4); "harvey_ball" draws a ball filled to level / 4 (levels 0 to 4)
             emphasis       row labels (the whole row is set apart), or "row label | column name" for one cell
             total_rows     row labels set apart as totals: bold with a rule above (not in the registry's option list)
             value_decimals, value_unit
    Rows and columns keep the order of the sheet. A table that does not fit stops the function.
    """
    row_name, measures, column_name = fields["row"], _tab_columns(fields, "value"), fields.get("column")
    if column_name:
        rows = data.dropna(subset=[row_name, column_name])
        labels = list(dict.fromkeys(rows[row_name]))
        heads = list(dict.fromkeys(rows[column_name]))
        wide = rows.pivot_table(index=row_name, columns=column_name, values=measures[0], aggfunc="first", sort=False)
        cells = wide.reindex(index=labels, columns=heads)
    else:
        rows = data.dropna(subset=[row_name])
        labels, heads = list(rows[row_name]), measures
        cells = rows[measures].reset_index(drop=True)
    if not len(labels) or not len(heads):
        raise ValueError("table: no rows or no columns to show")
    icons = options.get("cell_icons", "none")
    shading = bool(options.get("cell_shading"))
    size, small = style["font_size_pt"], style["font_size_min_pt"]
    colors = style["colors"]
    emphasis = {str(item) for item in options.get("emphasis") or []}

    fig, ax = _tab_canvas(style)
    printers, widths, aligns = [], [], []
    for position in range(len(heads)):
        column = list(cells.iloc[:, position])
        numeric, printer = _tab_cell_printer(column, options)
        head_w = _tab_text_px(fig, str(heads[position]), small)[0]
        if icons != "none":
            numeric, content = False, TAB_ICON_PX
        else:
            content = max(_tab_text_px(fig, printer(value), size, "bold")[0] for value in column)
        printers.append(printer)
        aligns.append("right" if numeric else "left")
        widths.append(max(content, head_w))

    # the key above the table: what the shades or symbols stand for
    legend_px = 0.0
    numbers = np.array([value for position in range(len(heads)) for value in cells.iloc[:, position]
                        if _tab_is_number(value) and not pd.isna(value)], dtype=float)
    if shading and len(numbers):
        low, high = float(numbers.min()), float(numbers.max())
        if low < 0 < high:
            ends = colors["diverging"]
            ramp = matplotlib.colors.LinearSegmentedColormap.from_list(
                "tab_diverging", [ends["negative"], ends["neutral"], ends["positive"]])
            reach = max(abs(low), abs(high))
            scale = matplotlib.colors.Normalize(-reach, reach)
        else:
            ramp = matplotlib.colors.LinearSegmentedColormap.from_list("tab_sequential", colors["sequential"])
            scale = matplotlib.colors.Normalize(low, high if high > low else low + 1.0)
        legend_px = _tab_px(small) * 2.2
        _numeric, plain = _tab_cell_printer(list(numbers), options)
        y = TAB_MARGIN_PX + legend_px / 2 - _tab_px(small) * 0.3
        x = TAB_MARGIN_PX + TAB_PAD_PX
        ax.text(x, y, plain(low), ha="left", va="center", fontsize=small, color=colors["text_secondary"])
        x += _tab_text_px(fig, plain(low), small)[0] + TAB_PAD_PX / 2
        steps = 24
        for step in range(steps):
            shade = ramp(scale(low + (high - low) * (step + 0.5) / steps))
            ax.add_patch(matplotlib.patches.Rectangle((x + step * TAB_MARK_PX / steps, y - TAB_BAR_PX / 2),
                                                      TAB_MARK_PX / steps + 0.5, TAB_BAR_PX, facecolor=shade, edgecolor="none"))
        ax.text(x + TAB_MARK_PX + TAB_PAD_PX / 2, y, plain(high), ha="left", va="center", fontsize=small,
                color=colors["text_secondary"])
    elif icons == "status":
        legend_px = _tab_px(small) * 2.2
        seen = list(dict.fromkeys(value for position in range(len(heads)) for value in cells.iloc[:, position]
                                  if not pd.isna(value)))
        seen.sort(key=lambda value: TAB_STATUS.index(_tab_status_key(value)))
        y = TAB_MARGIN_PX + legend_px / 2 - _tab_px(small) * 0.3
        x = TAB_MARGIN_PX + TAB_PAD_PX
        for value in seen:
            key = _tab_status_key(value)
            ax.scatter([x + TAB_ICON_PX / 2], [y], marker=TAB_STATUS_SHAPES[key], s=_tab_pt(TAB_ICON_PX * 0.8) ** 2,
                       color=colors["status"][key], zorder=3)
            text = str(int(value)) if _tab_is_number(value) else str(value)
            ax.text(x + TAB_ICON_PX + TAB_PAD_PX / 2, y, text, ha="left", va="center", fontsize=small,
                    color=colors["text_secondary"])
            x += TAB_ICON_PX + TAB_PAD_PX * 2 + _tab_text_px(fig, text, small)[0]
    elif icons == "harvey_ball":
        legend_px = _tab_px(small) * 2.2
        y = TAB_MARGIN_PX + legend_px / 2 - _tab_px(small) * 0.3
        x = TAB_MARGIN_PX + TAB_PAD_PX
        for level in range(TAB_BALL_LEVELS + 1):
            _tab_ball(ax, x + TAB_ICON_PX / 2, y, level, style)
            ax.text(x + TAB_ICON_PX + TAB_PAD_PX / 2, y, str(level), ha="left", va="center", fontsize=small,
                    color=colors["text_secondary"])
            x += TAB_ICON_PX + TAB_PAD_PX * 2 + _tab_text_px(fig, str(level), small)[0]

    head_cells = [(str(head), align) for head, align in zip(heads, aligns)]
    spans, centres, row_h = _tab_layout(fig, ax, labels, head_cells, widths, options, style, legend_px)
    totals = {str(item) for item in options.get("total_rows") or []}
    for position, (start, end) in enumerate(spans):
        for label, y, value in zip(labels, centres, cells.iloc[:, position]):
            if pd.isna(value):
                continue
            marked = "%s | %s" % (label, heads[position]) in emphasis
            if icons == "status":
                key = _tab_status_key(value)
                ax.scatter([start + TAB_ICON_PX / 2], [y], marker=TAB_STATUS_SHAPES[key],
                           s=_tab_pt(TAB_ICON_PX * 0.8) ** 2, color=colors["status"][key], zorder=3)
                continue
            if icons == "harvey_ball":
                if not (_tab_is_number(value) and 0 <= float(value) <= TAB_BALL_LEVELS):
                    raise ValueError("table: cell_icons harvey_ball needs levels from 0 to %d, got %r"
                                     % (TAB_BALL_LEVELS, value))
                _tab_ball(ax, start + TAB_ICON_PX / 2, y, float(value), style)
                continue
            ink, shade = colors["text_primary"], None
            if shading and _tab_is_number(value):
                shade = matplotlib.colors.to_hex(ramp(scale(float(value))))
                ink = _tab_ink(shade, style)
            elif marked:
                shade = colors["sequential"][0]
            if shade:
                ax.add_patch(matplotlib.patches.Rectangle(
                    (start - TAB_PAD_PX, y - row_h / 2 + 1), end - start + 2 * TAB_PAD_PX, row_h - 2,
                    facecolor=shade, edgecolor="none", zorder=0.6))
            heavy = marked or str(label) in emphasis or str(label) in totals
            right = aligns[position] == "right"
            ax.text(end if right else start, y, printers[position](value), ha="right" if right else "left",
                    va="center", fontsize=size, color=ink, fontweight="bold" if heavy else "normal", zorder=3)
    return fig


# ------------------------------------------------------------------ sparkline_table

def _tab_cell_plan(fields, options, data):
    """The table's columns in order as (kind, column of the sheet): kind is text, bar, pin or line."""
    wanted = options.get("columns") or []
    mark = options.get("cell_mark", "bar")
    if not wanted:
        return [("text", name) for name in _tab_columns(fields, "text")] + \
               [(mark, name) for name in _tab_columns(fields, "value")]
    plan = []
    for entry in wanted:
        if entry == "sparkline":
            kind, column = "line", fields.get("sparkline") or (_tab_columns(fields, "value") or [None])[0]
        elif entry.endswith("_bar"):
            kind, column = "bar", fields.get(entry) or fields.get(entry[:-4])
        elif entry.endswith("_pin"):
            kind, column = "pin", fields.get(entry) or fields.get(entry[:-4])
        else:
            kind, column = "text", fields.get(entry) or (entry if entry in data.columns else None)
        if not column:
            raise KeyError("sparkline_table: options.columns names %r but the chart's fields give no column for it "
                           "(fields: %s)" % (entry, sorted(fields)))
        plan.append((kind, column))
    return plan


@archetype("sparkline_table")
def draw_sparkline_table(data, fields, options, style):
    """A table whose cells hold small bars, pins or lines next to their numbers.

    fields   row     the column with the row labels; several sheet rows with the same label are that
                     row's points in time, in the order of the sheet
             value   one to three columns drawn with options["cell_mark"]
             text    optional: up to four columns printed as plain cells before the marks
             time    optional: names the time column of a long sheet (the order of the sheet is used)
             with options["columns"]: one role per entry, named like the entry ("actual", "reference",
             "absolute_variance", "relative_variance", "sparkline", ...)
    options  cell_mark   "bar" (default): the number and a bar from zero on one scale per column, two colours
                         around zero when the column has both signs; "line": a small line without axes, its
                         end point marked and its end value printed
             columns     the table's columns in order; an entry ending in "_bar" is a bar cell, in "_pin" a
                         pin cell, "sparkline" a line cell, anything else a plain cell
             emphasis    row labels set apart
             total_rows  row labels set apart as totals or subtotals (not in the registry's option list)
             value_decimals, value_unit
    Each sparkline uses its own row's range, so the lines compare shape, not level.
    """
    row_name = fields["row"]
    rows = data.dropna(subset=[row_name])
    labels = list(dict.fromkeys(rows[row_name]))
    groups = {label: rows[rows[row_name] == label] for label in labels}
    plan = _tab_cell_plan(fields, options, data)
    if not labels or not plan:
        raise ValueError("sparkline_table: no rows or no columns to show")
    size, small = style["font_size_pt"], style["font_size_min_pt"]
    colors = style["colors"]
    width = style["width_px"]

    def first(label, column):
        found = groups[label][column].dropna()
        return found.iloc[0] if len(found) else float("nan")

    def last(label, column):
        found = groups[label][column].dropna()
        return found.iloc[-1] if len(found) else float("nan")

    fig, ax = _tab_canvas(style)
    marks = sum(1 for kind, _column in plan if kind != "text")
    cells = []
    for kind, column in plan:
        shown = [last(label, column) if kind == "line" else first(label, column) for label in labels]
        numeric, printer = _tab_cell_printer(shown, options)
        text_w = max([_tab_text_px(fig, printer(value), size, "bold")[0] for value in shown] + [0.0])
        cells.append([kind, column, shown, numeric, printer, text_w])
    label_w = max(_tab_text_px(fig, _tab_wrap(label, TAB_LABEL_CHARS[-1]), size, "bold")[0] for label in labels)
    head_w = [_tab_text_px(fig, str(cell[1]), small)[0] for cell in cells]
    mark_w = float(TAB_MARK_PX)
    while True:                                                # the widest cell marks that still let the table fit
        widths = [max(cell[5] + (mark_w + TAB_PAD_PX if cell[0] != "text" else 0.0), head)
                  for cell, head in zip(cells, head_w)]
        if not marks or label_w + sum(widths) + 2 * TAB_PAD_PX * (len(cells) + 1) <= width - 2 * TAB_MARGIN_PX:
            break
        mark_w -= TAB_PAD_PX / 2
        if mark_w < TAB_MARK_MIN_PX:
            raise ValueError("sparkline_table: %d columns leave no room for the cell marks; use fewer columns" % len(cells))
    heads = [(str(cell[1]), "right" if (cell[3] and cell[0] == "text") else "left") for cell in cells]
    spans, centres, row_h = _tab_layout(fig, ax, labels, heads, widths, options, style, name="sparkline_table")
    heavy_rows = {str(item) for item in (options.get("emphasis") or []) + (options.get("total_rows") or [])}
    diverging = colors["diverging"]
    for (kind, column, shown, numeric, printer, text_w), (start, end) in zip(cells, spans):
        if kind == "text":
            for label, y, value in zip(labels, centres, shown):
                ax.text(end if numeric else start, y, printer(value), ha="right" if numeric else "left", va="center",
                        fontsize=size, fontweight="bold" if str(label) in heavy_rows else "normal")
            continue
        if kind == "line":
            for label, y, value in zip(labels, centres, shown):
                series = groups[label][column].dropna().astype(float).to_numpy()
                if len(series) >= 2:
                    low, high = float(series.min()), float(series.max())
                    reach = (high - low) or 1.0
                    half = min(row_h * 0.3, TAB_BAR_PX)
                    xs = start + TAB_DOT_PX / 2 + (mark_w - TAB_DOT_PX) * np.arange(len(series)) / (len(series) - 1)
                    ys = y + half - 2 * half * (series - low) / reach
                    ax.plot(xs, ys, color=colors["text_secondary"], linewidth=_tab_pt(TAB_LINE_PX * 0.75),
                            solid_capstyle="round", solid_joinstyle="round", zorder=2)
                    ax.scatter([xs[-1]], [ys[-1]], s=_tab_pt(TAB_DOT_PX) ** 2, color=colors["accent"],
                               edgecolors=colors["surface"], linewidths=_tab_pt(1), zorder=3)
                ax.text(end, y, printer(value), ha="right", va="center", fontsize=size,
                        fontweight="bold" if str(label) in heavy_rows else "normal")
            continue
        numbers = np.array([float(value) if _tab_is_number(value) else np.nan for value in shown])
        low, high = min(float(np.nanmin(numbers)), 0.0), max(float(np.nanmax(numbers)), 0.0)
        reach = (high - low) or 1.0
        zero = start + text_w + TAB_PAD_PX + mark_w * (0.0 - low) / reach
        both = low < 0 < high
        for label, y, value, number in zip(labels, centres, shown, numbers):
            ax.text(start + text_w, y, printer(value), ha="right", va="center", fontsize=size,
                    fontweight="bold" if str(label) in heavy_rows else "normal")
            if math.isnan(number):
                continue
            length = mark_w * number / reach
            shade = colors["accent"]
            if both or kind == "pin":                          # around zero: two colours
                shade = diverging["positive"] if number >= 0 else diverging["negative"]
            if kind == "pin":
                ax.plot([zero, zero + length], [y, y], color=shade, linewidth=_tab_pt(TAB_LINE_PX), zorder=2,
                        solid_capstyle="butt")
                ax.scatter([zero + length], [y], s=_tab_pt(TAB_DOT_PX) ** 2, color=shade, edgecolors=colors["surface"],
                           linewidths=_tab_pt(1), zorder=3)
            else:
                thick = min(TAB_BAR_PX, row_h * 0.5)
                ax.add_patch(matplotlib.patches.Rectangle((min(zero, zero + length), y - thick / 2), abs(length), thick,
                                                          facecolor=shade, edgecolor="none", zorder=2))
        if both or kind == "pin":
            ax.plot([zero, zero], [centres[0] - row_h / 2, centres[-1] + row_h / 2], color=colors["axis"],
                    linewidth=0.8, zorder=2.5)
    return fig


# ------------------------------------------------------------------ kpi_tiles

@archetype("kpi_tiles")
def draw_kpi_tiles(data, fields, options, style):
    """One or two big numbers, each named by its column, with an optional change and trend.

    fields   value        one or two columns; the number shown is the last value of the column
                          (the sheet's rows are periods in time order; one row is enough)
             comparison   optional: the value the first number is compared with (target, previous period)
             trend        optional: a column whose values over the rows are drawn as a small line under the
                          first number (often the value column itself)
    options  tiles   1 (default): with two value columns the second number sits smaller under the first;
                     2: the two numbers stand side by side
             delta   False (default); True prints the change against the comparison value: the difference
                     and its per cent, each with its sign, a direction mark, and the comparison column's name
             value_decimals, value_unit
    The column name is the line of context above each number. The change is the one number this
    picture works out itself (value minus comparison, and that as a share of the comparison).
    """
    measures = _tab_columns(fields, "value")
    comparison, trend = fields.get("comparison"), fields.get("trend")
    if not measures:
        raise ValueError("kpi_tiles: needs a value column")
    colors = style["colors"]
    size, small = style["font_size_pt"], style["font_size_min_pt"]
    width, height = style["width_px"], style["height_px"]
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")

    def current(column):
        found = data[column].dropna()
        if not len(found):
            raise ValueError("kpi_tiles: column %r has no value" % column)
        return float(found.iloc[-1])

    side_by_side = int(options.get("tiles", 1)) >= len(measures)
    tiles = len(measures) if side_by_side else 1
    single = tiles == 1
    # The cards fill the picture to its edges, so that they line up with the text beside them.
    tile_w = (width - (tiles - 1) * TAB_MARGIN_PX) / tiles
    tile_h = height
    room = tile_w - 2 * TAB_PAD_PX
    stripe = TAB_STRIPE_PX
    available = tile_h - 2 * TAB_PAD_PX - stripe
    top = stripe + TAB_PAD_PX
    fig, ax = _tab_canvas(style)
    panel = colors.get("panel", colors["surface"])
    border = colors.get("border", colors["grid"])
    for tile in range(tiles):
        x = tile * (tile_w + TAB_MARGIN_PX)
        ax.add_patch(matplotlib.patches.Rectangle((x, 0), tile_w, tile_h, facecolor=panel, edgecolor="none", zorder=0.5))
        ax.add_patch(matplotlib.patches.Rectangle((x + 0.5, 0.5), tile_w - 1, tile_h - 1, fill=False,
                                                  edgecolor=border, linewidth=_tab_pt(1), zorder=0.6))
        ax.add_patch(matplotlib.patches.Rectangle((x, 0), tile_w, stripe, facecolor=colors["accent"], edgecolor="none",
                                                  zorder=0.8))

    def big_size(text, free_height):
        width_px = _tab_text_px(fig, text, size, "bold")[0]
        limit = min(_tab_pt(free_height / 1.5), size * room / max(1, width_px))
        target = max(TAB_BIG[0] * size, _tab_pt(available * 0.30)) if single else TAB_BIG[0] * size
        fitted = min(limit, target)
        if fitted < small:
            raise ValueError("kpi_tiles: the number %s does not fit its tile; use fewer decimals or a unit prefix" % text)
        return fitted

    def line_height(text, points):
        return _tab_px(points) * 1.5 * (text.count("\n") + 1)

    stacked = not side_by_side and len(measures) > 1
    if stacked:
        second_label = _tab_wrap(_tab_display(options, measures[1]), TAB_LABEL_CHARS[0])
        second_height = line_height(second_label, small)

    for index, column in enumerate(measures):
        primary = side_by_side or index == 0
        tile = index if side_by_side else 0
        left = (tile_w + TAB_MARGIN_PX) * tile + TAB_PAD_PX
        if single:
            left = width / 2
        number = _tab_number(current(column), decimals, unit)
        if primary:
            # each line: text, size, weight, colour, direction mark (+1 up, -1 down, 0 none)
            name = _tab_display(options, column)
            if index == 0 and fields.get("events") and fields.get("n"):
                name += " (%s/%s)" % (_tab_number(current(fields["events"]), 0), _tab_number(current(fields["n"]), 0))
            lines = [(_tab_wrap(name, TAB_LABEL_CHARS[0]), size if single else small, "normal", colors["text_secondary"], 0)]
            if index == 0 and options.get("delta") and comparison:
                base = current(comparison)
                change = current(column) - base
                text = ("+" if change > 0 else "") + _tab_number(change, decimals, unit)
                if base != 0:
                    share = change * 100.0 / abs(base)
                    text += " (%s%s)" % ("+" if share > 0 else "", _tab_number(share, 1, "%"))
                lines.append(("%s  %s %s %s" % (text, options.get("words", {}).get("vs", "vs"), _tab_display(options, comparison), _tab_number(base, decimals, unit)), size, "normal",
                              colors["text_primary"], (change > 0) - (change < 0)))
            spark = index == 0 and trend and data[trend].dropna().shape[0] >= 2
            fixed = sum(line_height(text, points) for text, points, *_ in lines)
            if stacked:
                fixed += _tab_px(size) + second_height + line_height("", size)
            spark_h = available * 0.24 if spark else 0.0
            big = big_size(number, available - fixed - spark_h)
            lines.insert(1, (number, big, "bold", colors["accent"], 0))
            block = fixed + line_height(number, big) + spark_h
            y = top + (available - block) / 2
            for text, points, weight, ink, direction in lines:
                tall = line_height(text, points)
                middle = y + tall / 2
                start = left - _tab_text_px(fig, text, points, weight)[0] / 2 if single else left
                if direction and not single:
                    start += _tab_px(size) * 0.7 + TAB_PAD_PX / 2
                if direction:                                  # a direction mark: shape and sign both tell the direction
                    mark = _tab_px(size) * 0.7
                    tip, flat = middle - direction * mark / 2, middle + direction * mark / 2
                    ax.add_patch(matplotlib.patches.Polygon([(start - mark - TAB_PAD_PX / 2, flat), (start - TAB_PAD_PX / 2, flat),
                                                             (start - mark / 2 - TAB_PAD_PX / 2, tip)],
                                                            closed=True, facecolor=colors["text_secondary"], edgecolor="none"))
                ax.text(start, middle, text, ha="left", va="center", fontsize=points, fontweight=weight, color=ink)
                y += tall
            if spark:
                series = data[trend].dropna().astype(float).to_numpy()
                low, high = float(series.min()), float(series.max())
                reach = (high - low) or 1.0
                steps = np.arange(len(series)) / (len(series) - 1)
                xs = (width / 2 + room * (steps - 0.5) if single else
                      left + TAB_DOT_PX / 2 + (min(room, TAB_MARK_PX * 2) - TAB_DOT_PX) * steps)
                ys = y + spark_h * 0.85 - spark_h * 0.7 * (series - low) / reach
                ax.plot(xs, ys, color=colors["context_line"], linewidth=_tab_pt(TAB_LINE_PX), solid_capstyle="round",
                        solid_joinstyle="round", zorder=2)
                ax.scatter([xs[-1]], [ys[-1]], s=_tab_pt(TAB_DOT_PX + 2) ** 2, color=colors["accent"],
                           edgecolors=colors["surface"], linewidths=_tab_pt(2), zorder=3)
                y += spark_h
            below = y
        else:                                                  # the second number of a single tile
            y = below + _tab_px(size)
            ax.text(left, y + second_height / 2, second_label, ha="center", va="center",
                    fontsize=small, color=colors["text_secondary"])
            ax.text(left, y + second_height + _tab_px(size) * 0.75, number, ha="center", va="center",
                    fontsize=size, fontweight="bold", color=colors["text_primary"])
    return fig
