"""Map archetypes: choropleth (and tile grid), symbol_map, flow_map, surface_map.

The generated script carries a copy of this source without the package around it,
so everything here uses only what `_base` provides and the module-level names
below. Those names start with `_mp_` / `MP_` so that they cannot collide with the
helpers of another drawing module inside one generated script.

A map needs region outlines, and no map package is used: the outlines come as a
table of polygon corners, either

    options["boundary"]   a list of rows {"region": ..., "x": ..., "y": ..., "part": ...}, or
    columns of the sheet  boundary_region, boundary_x, boundary_y and (optional) boundary_part
                          (other names through fields["boundary_region"], ...). The rows that
                          carry a boundary_x are corners; the other rows are the chart's data.

Corners of one region (and part) are joined in sheet order. `part` tells islands of one
region apart. Without outlines a map function stops and says so. x and y are drawn as given,
to equal scale: project longitude and latitude before drawing when the shape matters.

Shared rules (dataviz skill; D001 plan): no title inside the picture, a quiet base map,
numbers as colour only on the theme's one-hue ramp (or its two poles around neutral gray),
every colour, size or width scale explained inside the picture, labels only where they fit.
"""

from ._base import (
    place_annotations,
    PX_PER_INCH,
    archetype,
    format_number,
    math,
    matplotlib,
    new_figure,
    np,
    pd,
    series_colors,
)

MP_MARKER_PX = 8            # dataviz skill: a dot is at least 8 px
MP_GAP_PX = 6               # between a mark and its label
MP_EDGE_PX = 1.5            # surface-coloured line between regions
MP_SYMBOL_MAX_PX = 40       # diameter of the largest sized circle (engine choice)
MP_SYMBOL_ALPHA = 0.6       # sized circles are see-through (doc 14, GEN-092)
MP_FLOW_MAX_PX = 10         # width of the largest flow line (engine choice)
MP_DENSITY_DOT_PX = 3       # a dot of a dot-density map (engine choice: many dots must stay apart)
MP_DENSITY_DOTS = 600       # about this many dots in a dot-density map when no dot_unit is given (engine choice)
MP_BAR_PX = (8, 36)         # width and largest height of a small bar on a map (engine choice)
MP_CLASSES = 5              # about this many colour classes (doc 14, GEN-091: 3 to 7 steps)
MP_CELLS = 24               # about this many density cells across the map (engine choice)
MP_WORDS = {"no_data": "No data", "one_dot": "1 dot =", "points_per_cell": "Points per cell, cell width",
            "points_per_hexagon": "Points per hexagon, width"}


def _mp_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _mp_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _mp_columns(data, fields, role):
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


def _mp_ramp(style, palette="sequential"):
    """The theme's value ramp as a colormap: one hue light to dark, or two poles around neutral gray."""
    colors = style["colors"]
    if palette == "diverging":
        stops = [colors["diverging"]["negative"], colors["diverging"]["neutral"], colors["diverging"]["positive"]]
    else:
        stops = list(colors["sequential"])
    # an odd number of steps, so that the middle of a diverging ramp is exactly its neutral colour
    return matplotlib.colors.LinearSegmentedColormap.from_list("theme_" + palette, stops, N=257)


def _mp_ink(fill, style):
    """Text colour on a filled mark: near-black or the surface colour, whichever contrasts more (WCAG luminance)."""
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in matplotlib.colors.to_rgb(fill)]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return style["colors"]["text_primary"] if luminance > 0.179 else style["colors"]["surface"]


def _mp_auto_ticks(axis, unit=""):
    """Tick texts through format_number, with as many decimals as the tick step needs."""

    def text(value, _position):
        ticks = np.asarray(axis.get_majorticklocs(), dtype=float)
        step = float(np.min(np.diff(ticks))) if len(ticks) > 1 else 1.0
        # Tick steps such as 2.5 and 0.025 need one more place than the exponent alone.
        decimals = len(("%.12f" % float("%.9g" % step)).rstrip("0").partition(".")[2]) if step > 0 else 0
        return _mp_number(value, decimals, unit)

    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(text))


def _mp_plain(number):
    """A number with only the decimals it needs."""
    return _mp_number(number, 6).rstrip("0").rstrip(".") if float(number) != int(float(number)) \
        else _mp_number(number, 0)


def _mp_texts(fig):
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


def _mp_keep_readable(fig, optional, inside=None):
    """Hide each optional text that would leave the picture or run into a text already kept. Earlier entries win.

    inside: optional {id(text): display box} the text must also stay within (a region's own box).
    """
    if not optional:
        return
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    slack = fig.dpi / PX_PER_INCH                      # one slide pixel
    chosen = {id(text) for text in optional}
    kept = [text.get_window_extent(renderer) for text in _mp_texts(fig) if id(text) not in chosen]
    for text in optional:
        box = text.get_window_extent(renderer)
        fine = box.x0 >= 0 and box.y0 >= 0 and box.x1 <= width and box.y1 <= height
        home = (inside or {}).get(id(text))
        if fine and home is not None:
            fine = box.x0 >= home.x0 and box.x1 <= home.x1 and box.y0 >= home.y0 and box.y1 <= home.y1
        for other in kept:
            if not fine:
                break
            fine = not (min(box.x1, other.x1) - max(box.x0, other.x0) > slack
                        and min(box.y1, other.y1) - max(box.y0, other.y0) > slack)
        if fine:
            kept.append(box)
        else:
            text.set_visible(False)


def _mp_legend(fig, handles, texts):
    """A legend above the plot, in as many columns (at most four) as fit the picture's width."""
    for columns in range(min(len(handles), 4), 0, -1):
        legend = fig.legend(handles, texts, loc="outside upper left", ncols=columns)
        fig.draw_without_rendering()
        if columns == 1 or legend.get_window_extent().x1 <= fig.bbox.x1:
            return legend
        legend.remove()


def _mp_boundary(data, fields, options, who):
    """Region outlines {name: [corner arrays, one per part]} and the rows of the sheet that are not corners."""
    given = options.get("boundary")
    if given is not None:
        outline, rest = pd.DataFrame(list(given)), data
        region, x, y, part = "region", "x", "y", "part"
    else:
        region, x, y, part = (fields.get("boundary_" + key, "boundary_" + key) for key in ("region", "x", "y", "part"))
        if any(name not in data.columns for name in (region, x, y)):
            raise ValueError(
                "%s: a map needs region outlines and none were given. Give the polygon corners in options['boundary'] "
                "(rows with region, x, y and optional part) or in the sheet's boundary_region, boundary_x, "
                "boundary_y columns; without them the map is not drawn" % who)
        corner = data[x].notna()
        outline, rest = data[corner], data[~corner]
    if any(name not in outline.columns for name in (region, x, y)) or outline.empty:
        raise ValueError("%s: the boundary table needs the columns region, x and y and at least one polygon" % who)
    keys = [region] + ([part] if part in outline.columns and outline[part].notna().any() else [])
    shapes = {}
    for key, corners in outline.groupby(keys, sort=False, dropna=False):
        name = key[0] if isinstance(key, tuple) else key
        points = corners[[x, y]].astype(float).to_numpy()
        if len(points) < 3:
            raise ValueError("%s: the outline of region %r has fewer than three corners" % (who, name))
        shapes.setdefault(str(name), []).append(points)
    return shapes, rest


def _mp_centre(parts):
    """Centre of area of a region's largest part (shoelace formula); the corner mean for a flat shape."""
    best, best_area = parts[0].mean(axis=0), 0.0
    for points in parts:
        x, y = points[:, 0], points[:, 1]
        cross = x * np.roll(y, -1) - np.roll(x, -1) * y
        area = cross.sum() / 2.0
        if abs(area) > best_area:
            best_area = abs(area)
            best = np.array([((x + np.roll(x, -1)) * cross).sum(), ((y + np.roll(y, -1)) * cross).sum()]) / (6 * area)
    return float(best[0]), float(best[1])


def _mp_frame(fig, shapes, points=None):
    """An axes without frame, to equal scale, that holds all outlines (and the given points)."""
    ax = fig.add_subplot()
    ax.axis("off")
    ax.set_aspect("equal")
    corners = np.vstack([part for parts in shapes.values() for part in parts] + ([points] if points is not None
                                                                                  and len(points) else []))
    low, high = corners.min(axis=0), corners.max(axis=0)
    pad = (high - low).max() * 0.03 or 1.0
    ax.set_xlim(low[0] - pad, high[0] + pad)
    ax.set_ylim(low[1] - pad, high[1] + pad)
    return ax


def _mp_draw_regions(ax, shapes, faces, style, outline_only=False):
    """The regions as polygons: filled with their colour and parted by surface-coloured lines, or outlines only."""
    colors = style["colors"]
    for name, parts in shapes.items():
        for points in parts:
            if outline_only:
                look = {"fill": False, "edgecolor": colors["axis"], "linewidth": 0.8, "zorder": 3}
            else:
                look = {"facecolor": faces[name], "edgecolor": colors["surface"], "linewidth": _mp_pt(MP_EDGE_PX),
                        "zorder": 1}
            ax.add_patch(matplotlib.patches.Polygon(points, closed=True, **look))


def _mp_region_box(ax, parts):
    """Display box of a region's largest part."""
    largest = max(parts, key=lambda points: np.ptp(points[:, 0]) * np.ptp(points[:, 1]))
    return matplotlib.transforms.Bbox(ax.transData.transform([largest.min(axis=0), largest.max(axis=0)]))


def _mp_color_key(fig, ax, mappable, title, style, ticks=None):
    """The meaning of the colour steps: a slim bar with its numbers and the measure's name."""
    bar = fig.colorbar(mappable, ax=ax, shrink=0.7, aspect=18, pad=0.02, anchor=(0.0, 1.0), ticks=ticks)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=style["font_size_min_pt"])
    _mp_auto_ticks(bar.ax.yaxis)
    bar.ax.set_title(title, fontsize=style["font_size_min_pt"], color=style["colors"]["text_secondary"], loc="right",
                     pad=_mp_pt(MP_GAP_PX * 2))
    return bar


def _mp_stepped(low, high, palette, centre, style):
    """Round class limits over [low, high] with one colour per class: (limits, colormap, norm)."""
    locator = matplotlib.ticker.MaxNLocator(nbins=MP_CLASSES, steps=[1, 2, 2.5, 5, 10])
    if palette == "diverging":
        half = max(abs(high - centre), abs(low - centre)) or 1.0
        limits = locator.tick_values(-half, half) + centre
    else:
        limits = locator.tick_values(low, high)
    limits = limits[(limits >= low - 1e-12).argmax() - 1 if (limits < low).any() else 0:]
    limits = limits[:(limits >= high).argmax() + 1] if (limits >= high).any() else limits
    count = len(limits) - 1
    ramp = _mp_ramp(style, palette)
    if palette == "diverging":
        middles = (limits[:-1] + limits[1:]) / 2.0
        half = max(abs(limits[0] - centre), abs(limits[-1] - centre))
        shades = [ramp(0.5 + 0.5 * (middle - centre) / half) for middle in middles]
    else:
        shades = [ramp((index + 0.5) / count) for index in range(count)]
    return limits, matplotlib.colors.ListedColormap(shades), matplotlib.colors.BoundaryNorm(limits, count)


def _mp_size_key(fig, title, ends, sizes_pt, shade, alpha, style, lines=False):
    """What a circle size or a line width means: the smallest and the largest value at their drawn sizes."""
    colors, small = style["colors"], style["font_size_min_pt"]
    if lines:
        handles = [matplotlib.lines.Line2D([], [], color=shade, linewidth=size, alpha=alpha) for size in sizes_pt]
        row = 0.5
    else:
        handles = [matplotlib.lines.Line2D([], [], linestyle="", marker="o", color=shade, alpha=alpha,
                                           markeredgecolor=colors["surface"], markersize=size) for size in sizes_pt]
        row = max(sizes_pt) / small
    fig.legend(handles, ends, title=title, title_fontsize=small, loc="outside right upper",
               labelspacing=max(0.5, row * 0.7), handlelength=max(1.5, row), handleheight=max(1.0, row * 0.6),
               borderpad=0.8, alignment="left")


# ---------------------------------------------------------------- choropleth


@archetype("choropleth")
def draw_choropleth(data, fields, options, style):
    """Regions coloured by value, on their outlines or as one equal tile per region.

    fields   region, value; for geometry "tile_grid": tile_x, tile_y (column and row of each region's tile,
             row 0 on top; default column names tile_x and tile_y). Outlines: see the module text.
    options  geometry    "boundary" (default) or "tile_grid"
             palette     "sequential" (default), "diverging" (two poles around `center`), "categorical" or
                         "binary" (the value is a class name)
             center      middle of the diverging scale (default 0)
             emphasis    regions outlined and named first; with class colours: the classes that keep a colour
             value_decimals, value_unit, words
    Numbers are shown in about five round classes with the limits on the colour key. A region without
    a value is gray and the key says so. A value for a region without an outline is refused.
    Region names are printed where they fit inside their region.
    """
    colors, words = style["colors"], dict(MP_WORDS, **(options.get("words") or {}))
    region_name, value_name = fields["region"], fields["value"]
    tiles = options.get("geometry", "boundary") == "tile_grid"
    if tiles:
        tile_x, tile_y = fields.get("tile_x", "tile_x"), fields.get("tile_y", "tile_y")
        if tile_x not in data.columns or tile_y not in data.columns:
            raise ValueError("choropleth: a tile grid needs each region's tile position (columns tile_x and tile_y); "
                             "the layout of the tiles is not invented here")
        rest = data.dropna(subset=[region_name, tile_x, tile_y])
        shapes = {str(name): [np.array([(x, -y), (x + 1, -y), (x + 1, -y - 1), (x, -y - 1)], dtype=float)]
                  for name, x, y in zip(rest[region_name], rest[tile_x], rest[tile_y])}
    else:
        shapes, rest = _mp_boundary(data, fields, options, "choropleth")
    rest = rest.dropna(subset=[region_name]).drop_duplicates(region_name)
    value_of = dict(zip(rest[region_name].astype(str), rest[value_name]))
    unknown = [name for name in value_of if name not in shapes]
    if unknown:
        raise ValueError("choropleth: no outline for region(s) %s" % ", ".join(unknown[:8]))
    known = {name: value for name, value in value_of.items() if pd.notna(value)}
    if not known:
        raise ValueError("choropleth: no values to colour")
    palette = options.get("palette", "sequential")
    emphasis = {str(item) for item in options.get("emphasis") or []}
    classed = palette in ("categorical", "binary") or not all(
        isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
        for value in known.values())

    fig = new_figure(style)
    faces = {name: colors["grid"] for name in shapes}
    handles, handle_texts, mappable, limits = [], [], None, None
    if classed:
        classes = list(dict.fromkeys(known.values()))
        shades = series_colors(style, len(classes))
        if emphasis:
            shades = [shade if str(item) in emphasis else colors["context"] for item, shade in zip(classes, shades)]
        if options.get("lisa_colors") or options.get("transform") == "lisa_clusters":
            # LISA convention: red/blue clusters and pale red/blue spatial outliers.
            lisa = {"High-High": colors["diverging"]["negative"], "Low-Low": colors["accent"],
                    "High-Low": colors["categorical"][4], "Low-High": colors["sequential"][1],
                    "Not significant": colors["context"]}
            shades = [lisa.get(str(item), shade) for item, shade in zip(classes, shades)]
        shade_of = dict(zip(classes, shades))
        faces.update({name: shade_of[value] for name, value in known.items()})
        handles = [matplotlib.patches.Patch(facecolor=shade, edgecolor="none") for shade in shades]
        handle_texts = [str(item) for item in classes]
    else:
        numbers = np.array([float(value) for value in known.values()])
        low, high = float(numbers.min()), float(numbers.max())
        if high > low:
            limits, ramp, norm = _mp_stepped(low, high, palette, float(options.get("center") or 0.0), style)
            mappable = matplotlib.cm.ScalarMappable(norm=norm, cmap=ramp)
            faces.update({name: mappable.to_rgba(float(value)) for name, value in known.items()})
        else:                                           # one value everywhere: one colour, named in the key
            shade = _mp_ramp(style, palette)(0.5)
            faces.update({name: shade for name in known})
            handles.append(matplotlib.patches.Patch(facecolor=shade, edgecolor="none"))
            handle_texts.append("%s %s" % (value_name, _mp_number(low, options.get("value_decimals"),
                                                                    options.get("value_unit", ""))))
    if len(known) < len(shapes):
        handles.append(matplotlib.patches.Patch(facecolor=colors["grid"], edgecolor="none"))
        handle_texts.append(words["no_data"])
    if handles:
        _mp_legend(fig, handles, handle_texts)
    ax = _mp_frame(fig, shapes)
    _mp_draw_regions(ax, shapes, faces, style)
    if mappable is not None:
        _mp_color_key(fig, ax, mappable, value_name, style, ticks=limits)
    for name in shapes:
        if name in emphasis and not classed:
            for points in shapes[name]:
                ax.add_patch(matplotlib.patches.Polygon(points, closed=True, fill=False, zorder=3,
                                                        edgecolor=colors["text_primary"], linewidth=_mp_pt(2)))
    fig.draw_without_rendering()
    order = sorted(shapes, key=lambda name: (name not in emphasis,
                                             -max(np.ptp(p[:, 0]) * np.ptp(p[:, 1]) for p in shapes[name])))
    labels, homes = [], {}
    for name in order:
        x, y = _mp_centre(shapes[name])
        label = ax.text(x, y, name, ha="center", va="center", zorder=4, color=_mp_ink(faces[name], style),
                        fontsize=style["font_size_pt"] if name in emphasis else style["font_size_min_pt"])
        labels.append(label)
        homes[id(label)] = _mp_region_box(ax, shapes[name])
    if options.get("x_label"):
        fig.supxlabel(options["x_label"], fontsize=style["font_size_min_pt"])
    _mp_keep_readable(fig, labels, homes)
    return fig


# ---------------------------------------------------------------- symbol_map


def _mp_dot_unit(amounts):
    """Round up the amount represented by a dot to keep the map near MP_DENSITY_DOTS."""
    raw = amounts.sum() / MP_DENSITY_DOTS
    power = 10.0 ** math.floor(math.log10(raw))
    return next(step * power for step in (1, 2, 5, 10) if step * power >= raw * (1 - 1e-9))


def _mp_spread(points, count):
    """`count` places inside a polygon, evenly spread without a random draw (Halton sequence, bases 2 and 3)."""

    def halton(index, base):
        share, result = 1.0, 0.0
        while index:
            share /= base
            result += share * (index % base)
            index //= base
        return result

    path = matplotlib.path.Path(points)
    low, span = points.min(axis=0), np.ptp(points, axis=0)
    found, index = [], 1
    while len(found) < count and index < 50 * count + 200:              # a sliver of a polygon gives up, not hangs
        spot = (low[0] + span[0] * halton(index, 2), low[1] + span[1] * halton(index, 3))
        if path.contains_point(spot):
            found.append(spot)
        index += 1
    return found


@archetype("symbol_map")
def draw_symbol_map(data, fields, options, style):
    """Symbols at places on a quiet base map: sized circles, plain dots, dots per amount, or small bars.

    fields   location (a region of the outlines: the symbol stands at its centre) or longitude and latitude;
             value (up to four columns for small bars: a list, or value, value2, ...); group (optional: dot colour);
             label (optional names; default: the location). Outlines: see the module text.
    options  symbol     "circle" (default), "dot_density" (dots spread inside each region, one per dot_unit)
                        or "mini_chart" (a small bar per value column, all on one scale)
             sized      True (default): circle area follows the value; False: plain dots
             dot_unit   amount one dot stands for (default: a round amount giving about 600 dots)
             emphasis   locations, labels or groups drawn in the accent colour (the rest turn gray)
             value_decimals, value_unit, words
    Names that would collide are left out, the largest values first. Negative sizes are refused.
    """
    colors, words = style["colors"], dict(MP_WORDS, **(options.get("words") or {}))
    shapes, rest = _mp_boundary(data, fields, options, "symbol_map")
    location, longitude, latitude = fields.get("location"), fields.get("longitude"), fields.get("latitude")
    group_name, label_name = fields.get("group"), fields.get("label") or fields.get("location")
    value_names = _mp_columns(rest, fields, "value")
    symbol = options.get("symbol", "circle")
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    if longitude and latitude:
        rest = rest.dropna(subset=[longitude, latitude])
        spots = rest[[longitude, latitude]].astype(float).to_numpy()
    elif location:
        rest = rest.dropna(subset=[location])
        unknown = [str(name) for name in rest[location] if str(name) not in shapes]
        if unknown:
            raise ValueError("symbol_map: no outline for location(s) %s" % ", ".join(unknown[:8]))
        spots = np.array([_mp_centre(shapes[str(name)]) for name in rest[location]], dtype=float).reshape(-1, 2)
    else:
        raise ValueError("symbol_map: needs a location column or longitude and latitude columns")
    if rest.empty:
        raise ValueError("symbol_map: no places to draw")
    emphasis = {str(item) for item in options.get("emphasis") or []}
    chosen = np.zeros(len(rest), dtype=bool)
    for name in (location, label_name, group_name):
        if name and emphasis:
            chosen |= rest[name].astype(str).isin(emphasis).to_numpy()
    plain = [colors["accent"] if hit or not emphasis else colors["context"] for hit in chosen]

    fig = new_figure(style)
    land = {name: colors["diverging"]["neutral"] for name in shapes}
    names = rest[label_name].astype(str).to_numpy() if label_name else None
    first = np.argsort(~chosen, kind="stable")
    away = MP_MARKER_PX / 2.0 + MP_GAP_PX / 2.0
    labels = []

    if symbol == "dot_density":
        if not location or not value_names:
            raise ValueError("symbol_map: a dot-density map needs a location (region) column and a value column")
        amounts = rest[value_names[0]].astype(float).fillna(0.0).to_numpy()
        if (amounts < 0).any() or not amounts.sum() > 0:
            raise ValueError("symbol_map: dots cannot show negative amounts, and the amounts must not sum to zero")
        per_dot = options.get("dot_unit") or _mp_dot_unit(amounts)
        handle = matplotlib.lines.Line2D([], [], linestyle="", marker="o", color=colors["accent"],
                                         markersize=_mp_pt(MP_DENSITY_DOT_PX))
        _mp_legend(fig, [handle], ["%s %s %s" % (words["one_dot"], _mp_plain(per_dot), value_names[0])])
        ax = _mp_frame(fig, shapes)
        _mp_draw_regions(ax, shapes, land, style)
        for name, amount, shade in zip(rest[location].astype(str), amounts, plain):
            parts = shapes[name]
            dots = _mp_spread(max(parts, key=len), int(round(amount / float(per_dot))))
            if dots:
                ax.scatter([x for x, _y in dots], [y for _x, y in dots], color=shade, linewidths=0, zorder=2,
                           s=_mp_pt(MP_DENSITY_DOT_PX) ** 2)
        return fig

    if symbol == "mini_chart":
        if not value_names:
            raise ValueError("symbol_map: small bars need at least one value column")
        amounts = rest[value_names].astype(float).to_numpy()
        if np.nanmin(amounts) < 0 or not np.nanmax(amounts) > 0:
            raise ValueError("symbol_map: small bars on a map start at zero and cannot show negative values")
        shades = series_colors(style, len(value_names)) if len(value_names) > 1 else [colors["accent"]]
        if len(value_names) > 1:
            _mp_legend(fig, [matplotlib.patches.Patch(facecolor=shade, edgecolor="none") for shade in shades],
                       value_names)
        ax = _mp_frame(fig, shapes, spots)
        _mp_draw_regions(ax, shapes, land, style)
        fig.draw_without_rendering()
        per_px = (ax.get_xlim()[1] - ax.get_xlim()[0]) / (ax.get_window_extent().width * PX_PER_INCH / fig.dpi)
        wide, tall = MP_BAR_PX[0] * per_px, MP_BAR_PX[1] * per_px
        font = matplotlib.font_manager.FontProperties(size=style["font_size_min_pt"])
        label_width = max(fig.canvas.get_renderer().get_text_width_height_descent(
            _mp_number(value, decimals, unit), font, False)[0] for value in amounts.ravel() if np.isfinite(value))
        wide = max(wide, label_width * PX_PER_INCH / fig.dpi * per_px)
        step = wide + MP_GAP_PX * per_px
        tall = max(tall, len(value_names) * wide)
        if location and names is None:
            names = rest[location].astype(str).to_numpy()
        values = []
        for row, (x, y) in enumerate(spots):
            y -= tall / 2
            left = x - (step * (len(value_names) - 1) + wide) / 2.0
            ax.plot([left - 2 * per_px, left + step * len(value_names)], [y, y], color=colors["axis"],
                    linewidth=0.8, zorder=3)
            for column, shade in enumerate(shades):
                amount = amounts[row, column]
                if np.isnan(amount):
                    continue
                high = tall * amount / np.nanmax(amounts)
                shade = shade if len(value_names) > 1 else plain[row]
                ax.add_patch(matplotlib.patches.Rectangle((left + column * step, y), wide, high, facecolor=shade,
                                                          edgecolor="none", zorder=3))
                values.append(ax.annotate(_mp_number(amount, decimals, unit),
                                          (left + column * step + wide / 2.0, y + high), xytext=(0, 2),
                                          textcoords="offset points", ha="center", va="bottom", zorder=4,
                                          fontsize=style["font_size_min_pt"]))
            if names is not None:
                labels.append(ax.annotate(names[row], (x, y), xytext=(0, -_mp_pt(MP_GAP_PX / 2.0)),
                                          textcoords="offset points", ha="center", va="top", zorder=4,
                                          fontsize=style["font_size_min_pt"]))
        _mp_keep_readable(fig, labels + values)
        return fig

    if symbol != "circle":
        raise ValueError("symbol_map: unknown symbol %r" % symbol)
    sized = options.get("sized", True) and value_names
    if sized:
        amounts = rest[value_names[0]].astype(float).fillna(0.0).to_numpy()
        if (amounts < 0).any() or not amounts.max() > 0:
            raise ValueError("symbol_map: circle area cannot show negative values, and one value must be above zero")
        ends = [float(amounts.max())] + ([float(amounts.min())] if 0 < amounts.min() < amounts.max() else [])
        _mp_size_key(fig, value_names[0], [_mp_number(end, decimals, unit) for end in ends],
                     [max(_mp_pt(MP_SYMBOL_MAX_PX) * math.sqrt(end / amounts.max()), 1.0) for end in ends],
                     colors["context"] if emphasis else colors["accent"], MP_SYMBOL_ALPHA, style)
        ax = _mp_frame(fig, shapes, spots)
        _mp_draw_regions(ax, shapes, land, style)
        area = _mp_pt(MP_SYMBOL_MAX_PX) ** 2 * amounts / amounts.max()
        big_first = np.argsort(-amounts, kind="stable")
        ax.scatter(spots[big_first, 0], spots[big_first, 1], s=area[big_first], c=[plain[i] for i in big_first],
                   alpha=MP_SYMBOL_ALPHA, edgecolors=colors["surface"], linewidths=_mp_pt(1), zorder=2)
        first = sorted(range(len(rest)), key=lambda index: (not chosen[index], -amounts[index]))
        reach = np.sqrt(area) / 2.0
    else:
        shades = plain
        if group_name and not emphasis:
            groups = list(dict.fromkeys(rest[group_name].astype(str)))
            shade_of = dict(zip(groups, series_colors(style, len(groups))))
            shades = [shade_of[group] for group in rest[group_name].astype(str)]
            _mp_legend(fig, [matplotlib.lines.Line2D([], [], linestyle="", marker="o", color=shade_of[group],
                                                    markersize=_mp_pt(MP_MARKER_PX)) for group in groups], groups)
        ax = _mp_frame(fig, shapes, spots)
        _mp_draw_regions(ax, shapes, land, style)
        ax.scatter(spots[:, 0], spots[:, 1], c=shades, alpha=0.75, edgecolors=colors["surface"],
                   linewidths=_mp_pt(1), s=_mp_pt(MP_MARKER_PX + 2) ** 2, zorder=2)
        reach = np.full(len(rest), _mp_pt(MP_MARKER_PX) / 2.0)
    if names is not None:
        labels = [ax.annotate(names[index], spots[index], xytext=(reach[index] + _mp_pt(MP_GAP_PX / 2.0), 0),
                              textcoords="offset points", ha="left", va="center", zorder=4,
                              fontsize=style["font_size_pt"] if chosen[index] else style["font_size_min_pt"])
                  for index in first]
    _mp_keep_readable(fig, labels)
    return fig


# ---------------------------------------------------------------- flow_map


@archetype("flow_map")
def draw_flow_map(data, fields, options, style):
    """Arrows between origins and destinations on a quiet base map; width tells the amount.

    fields   origin, destination (regions of the outlines: an arrow runs between their centres; or give
             origin_x, origin_y, destination_x, destination_y columns); value (optional)
             Outlines: see the module text.
    options  emphasis   origins or destinations whose flows are drawn in the accent colour (the rest turn gray)
             value_decimals, value_unit
    Every arrow bends to the same side, so the two directions between one pair of places stay apart, and
    its head marks the direction. Amounts are printed on the largest flows where they fit.
    """
    colors = style["colors"]
    shapes, rest = _mp_boundary(data, fields, options, "flow_map")
    origin, destination, value_name = fields["origin"], fields["destination"], fields.get("value")
    rest = rest.dropna(subset=[origin, destination])
    if rest.empty:
        raise ValueError("flow_map: no flows to draw")
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    spot_of = {}
    for name_column, prefix in ((origin, "origin"), (destination, "destination")):
        x_name, y_name = fields.get(prefix + "_x"), fields.get(prefix + "_y")
        for index, name in enumerate(rest[name_column].astype(str)):
            if x_name and y_name:
                spot_of[name] = (float(rest[x_name].iloc[index]), float(rest[y_name].iloc[index]))
            elif name in shapes:
                spot_of[name] = _mp_centre(shapes[name])
            else:
                raise ValueError("flow_map: no outline and no coordinates for place %r" % name)
    amounts = rest[value_name].astype(float).to_numpy() if value_name else np.ones(len(rest))
    if value_name and ((amounts < 0).any() or not np.nanmax(amounts) > 0):
        raise ValueError("flow_map: line width cannot show negative amounts, and one amount must be above zero")
    emphasis = {str(item) for item in options.get("emphasis") or []}
    starts, ends = rest[origin].astype(str).to_numpy(), rest[destination].astype(str).to_numpy()
    chosen = np.array([a in emphasis or b in emphasis for a, b in zip(starts, ends)])

    fig = new_figure(style)
    if value_name:
        known = amounts[~np.isnan(amounts)]
        limits = [float(known.max())] + ([float(known.min())] if 0 < known.min() < known.max() else [])
        _mp_size_key(fig, value_name, [_mp_number(limit, decimals, unit) for limit in limits],
                     [max(_mp_pt(MP_FLOW_MAX_PX) * limit / known.max(), 0.75) for limit in limits],
                     colors["context"] if emphasis else colors["accent"], 1.0, style, lines=True)
    ax = _mp_frame(fig, shapes, np.array(list(spot_of.values())))
    _mp_draw_regions(ax, shapes, {name: colors["diverging"]["neutral"] for name in shapes}, style)
    bend = 0.18
    order = np.argsort(-np.nan_to_num(amounts), kind="stable")
    labels = []
    for index in order:
        if np.isnan(amounts[index]) or starts[index] == ends[index]:
            continue
        (x0, y0), (x1, y1) = spot_of[starts[index]], spot_of[ends[index]]
        thick = max(_mp_pt(MP_FLOW_MAX_PX) * amounts[index] / np.nanmax(amounts), 0.75) if value_name else _mp_pt(2)
        shade = colors["accent"] if chosen[index] or not emphasis else colors["context"]
        ax.add_patch(matplotlib.patches.FancyArrowPatch(
            (x0, y0), (x1, y1), connectionstyle="arc3,rad=%s" % bend, arrowstyle="-|>", linewidth=thick,
            mutation_scale=max(2.5 * thick, _mp_pt(MP_MARKER_PX + 2)), color=shade, alpha=0.85,
            shrinkA=_mp_pt(MP_MARKER_PX / 2.0), shrinkB=_mp_pt(MP_MARKER_PX / 2.0), zorder=3 if chosen[index] else 2))
        if value_name:
            middle = ((x0 + x1) / 2.0 + bend * (y1 - y0) / 2.0, (y0 + y1) / 2.0 - bend * (x1 - x0) / 2.0)
            labels.append((not chosen[index], ax.annotate(
                _mp_number(amounts[index], decimals, unit), middle, ha="center", va="center", zorder=5,
                fontsize=style["font_size_min_pt"],
                bbox={"facecolor": colors["surface"], "edgecolor": "none", "pad": 1.0, "alpha": 0.8})))
    places = list(spot_of)
    ax.scatter([spot_of[name][0] for name in places], [spot_of[name][1] for name in places],
               color=colors["text_primary"], edgecolors=colors["surface"], linewidths=_mp_pt(1),
               s=_mp_pt(MP_MARKER_PX) ** 2, zorder=4)
    names = [ax.annotate(name, spot_of[name], xytext=(0, -_mp_pt(MP_MARKER_PX / 2.0 + 2)), textcoords="offset points",
                         ha="center", va="top", fontsize=style["font_size_min_pt"], zorder=5) for name in places]
    place_annotations(ax, names, MP_GAP_PX)
    _mp_keep_readable(fig, names + [label for _rank, label in sorted(labels, key=lambda pair: pair[0])])
    return fig


# ---------------------------------------------------------------- surface_map


def _mp_cell_size(span):
    """Round up the spacing to keep the long axis near MP_CELLS cells."""
    raw = span / MP_CELLS
    power = 10.0 ** math.floor(math.log10(raw))
    return next(step * power for step in (1, 2, 2.5, 5, 10) if step * power >= raw * (1 - 1e-9))


@archetype("surface_map")
def draw_surface_map(data, fields, options, style):
    """A continuous surface over a base map: how dense points are, or bands of gridded values.

    fields   longitude, latitude; value (for source "gridded_values"). Outlines: see the module text.
    options  source     "point_density" (default: count the points per cell) or "gridded_values" (the rows
                        are a full longitude x latitude grid of values)
             mark       "fill" (default: coloured cells), "hexbin" (hexagons, point_density only) or
                        "contour" (filled bands between round levels)
             cell_size  width of a density cell in map units (default: a round width, about 24 cells across)
             words
    The colour key names what a colour means, with the cell width for densities. Gridded values must
    fill the whole grid: values at scattered places have to be interpolated before drawing.
    """
    colors, words = style["colors"], dict(MP_WORDS, **(options.get("words") or {}))
    shapes, rest = _mp_boundary(data, fields, options, "surface_map")
    longitude, latitude, value_name = fields["longitude"], fields["latitude"], fields.get("value")
    source, mark = options.get("source", "point_density"), options.get("mark", "fill")
    rest = rest.dropna(subset=[longitude, latitude] + ([value_name] if source == "gridded_values" and value_name
                                                       else []))
    if rest.empty:
        raise ValueError("surface_map: no points to draw")
    xs, ys = rest[longitude].astype(float).to_numpy(), rest[latitude].astype(float).to_numpy()
    ramp = _mp_ramp(style)
    fig = new_figure(style)
    ax = _mp_frame(fig, shapes, np.column_stack([xs, ys]))
    _mp_draw_regions(ax, shapes, {name: colors["diverging"]["neutral"] for name in shapes}, style)
    levels = matplotlib.ticker.MaxNLocator(nbins=MP_CLASSES + 1, steps=[1, 2, 2.5, 5, 10])

    if source == "gridded_values":
        if not value_name:
            raise ValueError("surface_map: gridded values need a value column")
        grid = rest.pivot_table(index=latitude, columns=longitude, values=value_name, aggfunc="first")
        if grid.isna().any().any() or grid.shape[0] < 2 or grid.shape[1] < 2 or grid.size != len(rest):
            raise ValueError("surface_map: gridded values must fill a full longitude x latitude grid, one row per "
                             "cell; interpolate scattered values before drawing")
        heights = grid.to_numpy(dtype=float)
        if mark == "contour":
            if not heights.max() > heights.min():
                raise ValueError("surface_map: the values do not vary, so there are no bands to draw")
            steps = levels.tick_values(heights.min(), heights.max())
            drawn = ax.contourf(grid.columns.to_numpy(), grid.index.to_numpy(), heights, levels=steps, cmap=ramp,
                                zorder=2, alpha=0.9)
            ax.contour(grid.columns.to_numpy(), grid.index.to_numpy(), heights, levels=steps, zorder=2.1,
                       colors=[colors["surface"]], linewidths=0.6)
        elif mark == "fill":
            drawn = ax.pcolormesh(grid.columns.to_numpy(), grid.index.to_numpy(), heights, cmap=ramp,
                                  shading="nearest", zorder=2, alpha=0.9)
        else:
            raise ValueError("surface_map: mark %r is not drawn for gridded values (fill or contour)" % mark)
        title = value_name
    elif source == "point_density":
        span = max(np.ptp(xs), np.ptp(ys))
        if not span > 0:
            raise ValueError("surface_map: all points are at one place, so there is no density to draw")
        cell = float(options.get("cell_size") or _mp_cell_size(span))
        edges = [np.arange(math.floor(v.min() / cell), math.floor(v.max() / cell) + 2) * cell for v in (xs, ys)]
        if mark == "hexbin":
            across = max(1, int(round(np.ptp(xs) / cell)))
            down = max(1, int(round(np.ptp(ys) / cell / math.sqrt(3))))
            drawn = ax.hexbin(xs, ys, gridsize=(across, down), mincnt=1, cmap=ramp, linewidths=0.4,
                              edgecolors=colors["surface"], zorder=2, alpha=0.9)
            title = "%s %s" % (words["points_per_hexagon"], _mp_plain(cell))
        else:
            counts = np.histogram2d(ys, xs, bins=[edges[1], edges[0]])[0]
            title = "%s %s" % (words["points_per_cell"], _mp_plain(cell))
            if mark == "contour":
                steps = levels.tick_values(0, counts.max())
                steps = steps[steps > 0] if len(steps[steps > 0]) > 1 else np.array([0.5, counts.max()])
                drawn = ax.contourf((edges[0][:-1] + edges[0][1:]) / 2.0, (edges[1][:-1] + edges[1][1:]) / 2.0,
                                    counts, levels=steps, cmap=ramp, zorder=2, alpha=0.9, extend="max") \
                    if counts.shape[0] > 1 and counts.shape[1] > 1 else None
                if drawn is None:
                    raise ValueError("surface_map: too few cells for bands; use mark 'fill' or a smaller cell_size")
            elif mark == "fill":
                drawn = ax.pcolormesh(edges[0], edges[1], np.ma.masked_equal(counts, 0), cmap=ramp, zorder=2,
                                      alpha=0.9, edgecolors=colors["surface"], linewidth=0.3)
            else:
                raise ValueError("surface_map: unknown mark %r" % mark)
    else:
        raise ValueError("surface_map: unknown source %r" % source)
    _mp_draw_regions(ax, shapes, {}, style, outline_only=True)
    bar = _mp_color_key(fig, ax, drawn, title, style)
    bar.solids.set_alpha(1.0)
    return fig
