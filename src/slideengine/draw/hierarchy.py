"""Hierarchy archetypes: treemap, sunburst (and icicle), tree.

The generated script carries a copy of this source without the package around it,
so everything here uses only what `_base` provides and the module-level names
below. Those names start with `_hi_` / `HI_` so that they cannot collide with the
helpers of another drawing module inside one generated script.

Shared rules (dataviz skill; D001 plan): no title inside the picture, a surface gap
instead of a border between touching marks, colour for the top-level group only,
labels only where they fit (never clipped, never rotated), text on a fill in
near-black or the surface colour by the fill's luminance.

Parent totals are the sum of their children: that sum is what these archetypes show.
"""

from ._base import (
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

HI_GAP_PX = 2               # surface gap between touching cells (dataviz skill)
HI_PAD_PX = 4               # between a label and the edge of its cell or box
HI_HOLE = 0.22              # inner radius of a sunburst, as a share of the outer radius (engine choice)
HI_TINT = 0.22              # each deeper level is this much lighter than its parent (engine choice)
HI_MARKER_PX = 8            # dataviz skill: a dot is at least 8 px
HI_LINK_PX = 18             # least room for a link between two levels of a tree (engine choice)
HI_SIBLING_PX = 8           # least room between two neighbouring nodes of a tree (engine choice)


def _hi_number(value, decimals=None, unit=""):
    """Use whole numbers for counts. Preserve small nonzero fractions and explicit precision."""
    if decimals is None:
        magnitude = abs(float(value)) if value is not None else 0
        decimals = (0 if not magnitude or magnitude.is_integer() else
                    max(1, -int(np.floor(np.log10(magnitude)))) if np.isfinite(magnitude) else 1)
    return format_number(value, decimals, unit)


def _hi_pt(pixels):
    """Slide pixels to points (matplotlib sizes are in points)."""
    return pixels * 72.0 / PX_PER_INCH


def _hi_columns(data, fields, role):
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


def _hi_ink(fill, style):
    """Text colour on a filled mark: near-black or the surface colour, whichever contrasts more (WCAG luminance)."""
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in matplotlib.colors.to_rgb(fill)]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return style["colors"]["text_primary"] if luminance > 0.179 else style["colors"]["surface"]


def _hi_tint(shade, depth, style):
    """A colour mixed towards the surface, one step per level below the top."""
    mix = min(HI_TINT * depth, 0.7)
    top, ground = matplotlib.colors.to_rgb(shade), matplotlib.colors.to_rgb(style["colors"]["surface"])
    return tuple(a * (1 - mix) + b * mix for a, b in zip(top, ground))


def _hi_canvas(fig):
    """An axes without frame whose data units are slide pixels (y downwards): (ax, width, height)."""
    ax = fig.add_subplot()
    ax.axis("off")
    fig.draw_without_rendering()                       # legends are in place: the plot area is final
    box = ax.get_window_extent()
    scale = PX_PER_INCH / fig.dpi
    width, height = box.width * scale, box.height * scale
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    return ax, width, height


def _hi_group_shades(names, options, style):
    """One categorical colour per top-level group; with emphasis, accent for the chosen and gray for the rest."""
    colors = style["colors"]
    wanted = {str(item) for item in options.get("emphasis") or []}
    if wanted:
        return {name: colors["accent"] if str(name) in wanted else colors["context"] for name in names}
    return dict(zip(names, series_colors(style, len(names))))


def _hi_group_key(fig, shades):
    """Name the top-level groups beside their colours."""
    handles = [matplotlib.patches.Patch(facecolor=shade, edgecolor="none") for shade in shades.values()]
    for columns in range(min(len(handles), 4), 0, -1):                  # as many columns as fit the width
        legend = fig.legend(handles, [str(name) for name in shades], loc="outside upper left", ncols=columns)
        fig.draw_without_rendering()
        if columns == 1 or legend.get_window_extent().x1 <= fig.bbox.x1:
            return
        legend.remove()


def _hi_totals(data, fields, who):
    """The level columns, the value column and the rows with a positive value."""
    levels, value = _hi_columns(data, fields, "level"), fields["value"]
    if not levels:
        raise ValueError("%s: needs at least one level column" % who)
    table = data.dropna(subset=levels[:1] + [value])
    amounts = table[value].astype(float)
    if (amounts < 0).any():
        raise ValueError("%s: area cannot show negative values" % who)
    table = table[amounts > 0]
    if table.empty:
        raise ValueError("%s: no positive values to draw" % who)
    return levels, value, table


def _hi_fit_label(ax, renderer, spot, texts, sizes, ink, fits):
    """Put the first of the texts, at the largest of the sizes, that fits; nothing when none does."""
    for size in sizes:
        for text in texts:
            label = ax.text(spot[0], spot[1], text, ha="center", va="center", fontsize=size, color=ink,
                            linespacing=1.15)
            if fits(label.get_window_extent(renderer)):
                return label
            label.remove()
    return None


# ---------------------------------------------------------------- treemap


def _hi_squarify(sizes, x, y, width, height):
    """Rectangles (x, y, w, h) with areas in proportion to the sizes (largest first), as square as possible.

    Bruls, Huizing and van Wijk (2000), "Squarified treemaps".
    """
    scale = width * height / float(sum(sizes))
    waiting = [size * scale for size in sizes]
    rects = []

    def worst(row, short):
        total = sum(row)
        return max(max(row) * short ** 2 / total ** 2, total ** 2 / (min(row) * short ** 2))

    while waiting:
        short = min(width, height)
        count = 1
        while count < len(waiting) and worst(waiting[:count + 1], short) <= worst(waiting[:count], short):
            count += 1
        row, waiting = waiting[:count], waiting[count:]
        thick = sum(row) / short
        offset = 0.0
        for area in row:
            if width >= height:
                rects.append((x, y + offset, thick, area / thick))
            else:
                rects.append((x + offset, y, area / thick, thick))
            offset += area / thick
        if width >= height:
            x, width = x + thick, width - thick
        else:
            y, height = y + thick, height - thick
    return rects


def _hi_cells(table, levels, value, box, path, out):
    """Lay one level out inside `box` and go down; leaves are appended to `out` as (path, total, x, y, w, h)."""
    totals = table.groupby(levels[0], sort=False)[value].sum()
    totals = totals[totals > 0].sort_values(ascending=False, kind="stable")
    for (name, total), rect in zip(totals.items(), _hi_squarify(list(totals), *box)):
        inner = table[table[levels[0]] == name]
        if len(levels) > 1 and inner[levels[1]].notna().any():
            x, y, width, height = rect
            pad = min(HI_GAP_PX, width / 4.0, height / 4.0)
            _hi_cells(inner.dropna(subset=[levels[1]]), levels[1:], value,
                      (x + pad, y + pad, width - 2 * pad, height - 2 * pad), path + (name,), out)
        else:
            out.append((path + (name,), float(total)) + tuple(rect))


@archetype("treemap")
def draw_treemap(data, fields, options, style):
    """Nested rectangles whose area is the value; colour tells the top-level group.

    fields   level (one to three columns, outermost first: a list, or level, level2, ...), value
    options  emphasis        top-level groups (or, with one level, cells) drawn in the accent colour
             value_decimals, value_unit   how the value under a cell's name is printed
    A cell is labelled with its name and value when both fit, with its name when only that fits,
    and not at all otherwise. Negative values are refused; rows with value 0 take no area.
    """
    levels, value, table = _hi_totals(data, fields, "treemap")
    colors = style["colors"]
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    tops = list(table.groupby(levels[0], sort=False)[value].sum().sort_values(ascending=False, kind="stable").index)
    fig = new_figure(style)
    if len(levels) > 1:
        shades = _hi_group_shades(tops, options, style)
        _hi_group_key(fig, shades)
    else:
        wanted = {str(item) for item in options.get("emphasis") or []}
        shades = {name: colors["accent"] if not wanted or str(name) in wanted else colors["context"] for name in tops}
    ax, width, height = _hi_canvas(fig)
    cells = []
    _hi_cells(table, levels, value, (0.0, 0.0, width, height), (), cells)
    renderer = fig.canvas.get_renderer()
    pixel = fig.dpi / PX_PER_INCH
    for path, total, x, y, wide, high in cells:
        shade = shades[path[0]]
        ax.add_patch(matplotlib.patches.Rectangle((x, y), wide, high, facecolor=shade, edgecolor=colors["surface"],
                                                  linewidth=_hi_pt(HI_GAP_PX)))
        name = str(path[-1])
        room = ((wide - 2 * HI_PAD_PX) * pixel, (high - 2 * HI_PAD_PX) * pixel)
        _hi_fit_label(ax, renderer, (x + wide / 2.0, y + high / 2.0),
                      [name + "\n" + _hi_number(total, decimals, unit), name],
                      [style["font_size_pt"], style["font_size_min_pt"]], _hi_ink(shade, style),
                      lambda box: box.width <= room[0] and box.height <= room[1])
    return fig


# ---------------------------------------------------------------- sunburst


def _hi_partition(table, levels, value, start, end, path, depth, out):
    """Split [start, end) among the names of one level by their totals, largest first, and go down."""
    totals = table.groupby(levels[0], sort=False)[value].sum()
    totals = totals[totals > 0].sort_values(ascending=False, kind="stable")
    cursor, whole = start, float(totals.sum())
    for name, total in totals.items():
        span = (end - start) * float(total) / whole
        out.append((depth, path + (name,), float(total), cursor, cursor + span))
        inner = table[table[levels[0]] == name]
        if len(levels) > 1 and inner[levels[1]].notna().any():
            _hi_partition(inner.dropna(subset=[levels[1]]), levels[1:], value, cursor, cursor + span,
                          path + (name,), depth + 1, out)
        cursor += span


@archetype("sunburst")
def draw_sunburst(data, fields, options, style):
    """Hierarchy levels as rings around a centre (angle = value), or as stacked rows (icicle, width = value).

    fields   level (one to three columns, outermost first: a list, or level, level2, ...), value
    options  coordinates     "polar" (default: rings, the top level innermost) or "cartesian" (rows, the top
                             level on top)
             emphasis        top-level groups drawn in the accent colour (the rest turn gray)
             value_decimals, value_unit   how the value under a slice's name is printed
    Colour tells the top-level group; each level below is a lighter step of its parent's colour.
    Within a parent the slices run from the largest to the smallest, starting at 12 o'clock.
    A slice is labelled only when its text fits inside it. Negative values are refused.
    """
    levels, value, table = _hi_totals(data, fields, "sunburst")
    colors = style["colors"]
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    parts = []
    _hi_partition(table, levels, value, 0.0, 1.0, (), 0, parts)
    shades = _hi_group_shades(list(dict.fromkeys(path[0] for _d, path, _t, _s, _e in parts)), options, style)
    polar = options.get("coordinates", "polar") == "polar"
    fig = new_figure(style)
    _hi_group_key(fig, shades)
    ax = fig.add_subplot()
    ax.axis("off")
    depth_count = max(depth for depth, _p, _t, _s, _e in parts) + 1
    ring = (1.0 - HI_HOLE) / depth_count
    if polar:
        ax.set_aspect("equal")
        ax.set_xlim(-1.02, 1.02)
        ax.set_ylim(-1.02, 1.02)
    else:
        ax.set_xlim(0, 1)
        ax.set_ylim(depth_count, 0)
    for depth, path, _total, start, end in parts:
        shade = _hi_tint(shades[path[0]], depth, style)
        edge = {"facecolor": shade, "edgecolor": colors["surface"], "linewidth": _hi_pt(HI_GAP_PX)}
        if polar:
            inner = HI_HOLE + depth * ring
            ax.add_patch(matplotlib.patches.Wedge((0, 0), inner + ring, 90 - 360 * end, 90 - 360 * start,
                                                  width=ring, **edge))
        else:
            ax.add_patch(matplotlib.patches.Rectangle((start, depth), end - start, 1.0, **edge))
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    pad = HI_PAD_PX * fig.dpi / PX_PER_INCH

    for depth, path, total, start, end in parts:
        shade = _hi_tint(shades[path[0]], depth, style)
        name = str(path[-1])

        def fits(box, depth=depth, start=start, end=end):
            corners = to_data.transform([(box.x0 - pad, box.y0 - pad), (box.x0 - pad, box.y1 + pad),
                                         (box.x1 + pad, box.y0 - pad), (box.x1 + pad, box.y1 + pad)])
            if not polar:
                return all(start <= x <= end and depth <= y <= depth + 1 for x, y in corners)
            inner = HI_HOLE + depth * ring
            for x, y in corners:
                turn = ((90.0 - math.degrees(math.atan2(y, x))) % 360.0) / 360.0
                if not inner <= math.hypot(x, y) <= inner + ring:
                    return False
                if end - start < 0.999 and not start <= turn <= end:
                    return False
            return True

        if polar:
            angle = math.radians(90 - 360 * (start + end) / 2.0)
            middle = HI_HOLE + (depth + 0.5) * ring
            spot = (middle * math.cos(angle), middle * math.sin(angle))
        else:
            spot = ((start + end) / 2.0, depth + 0.5)
        _hi_fit_label(ax, renderer, spot, [name + "\n" + _hi_number(total, decimals, unit), name],
                      [style["font_size_pt"], style["font_size_min_pt"]], _hi_ink(shade, style), fits)
    return fig


# ---------------------------------------------------------------- tree


def _hi_read_tree(data, fields):
    """Nodes in sheet order: (names, parent of each, row of each or None, children of each, roots)."""
    child, parent = fields["child"], fields.get("parent")
    table = data.dropna(subset=[child])
    names = [str(item) for item in table[child]]
    if len(set(names)) != len(names):
        raise ValueError("tree: a node appears as child more than once; every node needs exactly one row")
    rows = dict(zip(names, table.to_dict("records")))
    parent_of = {name: (str(row[parent]) if parent and pd.notna(row[parent]) else None) for name, row in rows.items()}
    order = []
    for name in names:                                  # a parent that has no row of its own is a root
        above = parent_of[name]
        if above is not None and above not in rows and above not in order:
            order.append(above)
            parent_of[above] = None
    order += names
    children = {name: [] for name in order}
    for name in order:
        if parent_of[name] is not None:
            children[parent_of[name]].append(name)
    roots = [name for name in order if parent_of[name] is None]
    seen, queue = set(), list(roots)
    while queue:
        name = queue.pop()
        seen.add(name)
        queue.extend(children[name])
    if not roots or len(seen) != len(order):
        raise ValueError("tree: the parent links form a loop; a tree needs a root and no cycles")
    return order, parent_of, rows, children, roots


def _hi_layout(children, roots):
    """Slot (position among the leaves) and depth of every node: a parent sits over the middle of its children."""
    slot, depth, leaves = {}, {}, [0]

    def place(name, level):
        depth[name] = level
        for below in children[name]:
            place(below, level + 1)
        if children[name]:
            slot[name] = (slot[children[name][0]] + slot[children[name][-1]]) / 2.0
        else:
            slot[name] = float(leaves[0])
            leaves[0] += 1

    for root in roots:
        place(root, 0)
    return slot, depth, leaves[0], max(depth.values()) + 1


@archetype("tree")
def draw_tree(data, fields, options, style):
    """Nodes joined to their parents: tree diagram, organisation chart, decomposition tree, decision tree.

    fields   child (one row per node), parent (empty for a root); attribute (up to three columns printed
             under the name in a box: a list, or attribute, attribute2, ...); value, reference (numbers of a box);
             operator (optional text printed between a node and the sibling before it)
    options  node        "point" (default: a dot with its name), "box" (name, attributes, value) or
                         "metric_box" (name, value, reference and two small bars on one scale per box)
             links       "straight" (default) or "orthogonal"
             direction   "top_down" (default), "left_to_right" or "radial" (points only)
             operators   True prints the operator column between sibling nodes
             emphasis    nodes drawn in the accent colour
             value_decimals, value_unit
    Text is never shrunk below the minimum size, cut or turned. When the nodes do not fit top-down at
    either text size the tree is drawn left to right; when they do not fit that way either, the
    function stops and says so.
    """
    colors = style["colors"]
    order, parent_of, rows, children, roots = _hi_read_tree(data, fields)
    slot, depth, leaf_count, level_count = _hi_layout(children, roots)
    kind, direction = options.get("node", "point"), options.get("direction", "top_down")
    orthogonal = options.get("links", "straight") == "orthogonal"
    attributes = _hi_columns(data, fields, "attribute")
    value, reference = fields.get("value"), fields.get("reference")
    operator = fields.get("operator") if options.get("operators") else None
    if options.get("operators") and not fields.get("operator"):
        raise ValueError("tree: operators need the sign of each node in an operator column (fields['operator'])")
    decimals, unit = options.get("value_decimals"), options.get("value_unit", "")
    emphasis = {str(item) for item in options.get("emphasis") or []}
    boxed = kind in ("box", "metric_box")
    if direction == "radial" and boxed:
        raise ValueError("tree: the radial direction is drawn with point nodes only")

    def body_of(name):
        row = rows.get(name)
        if row is None or not boxed:
            return ""
        names = options.get("display_names") or {}
        lines = [str(row[column]) for column in attributes if pd.notna(row[column])] if kind == "box" else []
        if value and pd.notna(row[value]):
            shown = _hi_number(row[value], decimals, unit)
            lines.append(shown if kind == "metric_box" else "%s %s" % (names.get(value, value), shown))
        if reference and pd.notna(row[reference]):
            lines.append("%s %s" % (names.get(reference, reference), _hi_number(row[reference], decimals, unit)))
        return "\n".join(lines)

    fig = new_figure(style)
    ax, width, height = _hi_canvas(fig)
    renderer = fig.canvas.get_renderer()
    pixel = fig.dpi / PX_PER_INCH
    probe = ax.text(0, 0, "", linespacing=1.15)

    def measure(text, size, weight="normal"):
        if not text:
            return 0.0, 0.0
        probe.set_text(text)
        probe.set_fontsize(size)
        probe.set_fontweight(weight)
        box = probe.get_window_extent(renderer)
        return box.width / pixel, box.height / pixel

    small = style["font_size_min_pt"]
    bars = HI_PAD_PX + 2 * 4 + 2 if kind == "metric_box" and reference else 0       # two 4 px bars and their gap
    sign_wide, sign_high = max([measure(str(rows[name][operator]), style["font_size_pt"])
                                for name in order if operator and name in rows and pd.notna(rows[name][operator])]
                               or [(0.0, 0.0)])
    plan = None
    tried = [direction] + (["left_to_right"] if direction == "top_down" else [])
    for way in tried:
        for size in (style["font_size_pt"], small):
            heads = {name: measure(name, size, "bold" if boxed else "normal") for name in order}
            bodies = {name: measure(body_of(name), small) for name in order}
            pad = HI_PAD_PX if boxed else 1                 # a box has an inner margin, a bare name has none
            wide = max(max(heads[name][0], bodies[name][0]) for name in order) + 2 * pad
            high = max(heads[name][1] + bodies[name][1] + (2 if bodies[name][1] else 0) for name in order) \
                + 2 * pad + bars
            if way == "radial":
                plan = (way, size, wide, high)
                break
            across, along = (width, height) if way == "top_down" else (height, width)
            node_across, node_along = (wide, high) if way == "top_down" else (high, wide)
            if not boxed:                               # a dot with its label beside it
                node_along += HI_MARKER_PX + HI_PAD_PX
            sibling = (HI_SIBLING_PX if boxed else 2) + (sign_wide if way == "top_down" else sign_high)
            if node_across + sibling <= across / leaf_count and node_along + HI_LINK_PX <= along / level_count:
                plan = (way, size, wide, high)
                break
        if plan:
            break
    probe.remove()
    if plan is None:
        raise ValueError("tree: %d nodes on %d levels with names up to %d characters do not fit a %d x %d px picture "
                         "at the minimum text size; show fewer nodes or shorter names"
                         % (len(order), level_count, max(len(name) for name in order), style["width_px"],
                            style["height_px"]))
    way, size, wide, high = plan

    def centre(name):
        if way == "top_down":
            return (slot[name] + 0.5) * width / leaf_count, (depth[name] + 0.5) * height / level_count
        if way == "left_to_right":
            return (depth[name] + 0.5) * width / level_count, (slot[name] + 0.5) * height / leaf_count
        reach = min(width, height) / 2.0 - max(wide, high)
        ring = 1 if len(roots) > 1 else 0               # several roots share the first ring, not the centre
        radius = reach * (depth[name] + ring) / max(level_count - 1 + ring, 1)
        angle = 2 * math.pi * (slot[name] + 0.5) / leaf_count
        return width / 2.0 + radius * math.sin(angle), height / 2.0 - radius * math.cos(angle)

    half_wide, half_high = (wide / 2.0, high / 2.0) if boxed else (0.0, 0.0)
    link = {"color": colors["axis"], "linewidth": 1.0, "zorder": 1.5, "solid_capstyle": "round"}
    for name in order:
        above = parent_of[name]
        if above is None:
            continue
        (x0, y0), (x1, y1) = centre(above), centre(name)
        if way == "top_down":
            y0, y1 = y0 + half_high, y1 - half_high
            path = [(x0, y0), (x0, (y0 + y1) / 2.0), (x1, (y0 + y1) / 2.0), (x1, y1)] if orthogonal \
                else [(x0, y0), (x1, y1)]
        elif way == "left_to_right":
            x0, x1 = x0 + half_wide, x1 - half_wide
            path = [(x0, y0), ((x0 + x1) / 2.0, y0), ((x0 + x1) / 2.0, y1), (x1, y1)] if orthogonal \
                else [(x0, y0), (x1, y1)]
        else:
            path = [(x0, y0), (x1, y1)]
        ax.plot([x for x, _y in path], [y for _x, y in path], **link)

    for name in order:
        x, y = centre(name)
        strong = name in emphasis
        if boxed:
            fill = colors["accent"] if strong else (colors["grid"] if emphasis else colors["sequential"][0])
            ink = _hi_ink(fill, style)
            ax.add_patch(matplotlib.patches.Rectangle((x - half_wide, y - half_high), wide, high, facecolor=fill,
                                                      edgecolor="none", zorder=2))
            top = y - half_high + HI_PAD_PX
            ax.text(x, top, name, ha="center", va="top", fontsize=size, fontweight="bold", color=ink, zorder=3)
            body = body_of(name)
            if body:
                ax.text(x, top + heads[name][1] + 2, body, ha="center", va="top", fontsize=small,
                        color=ink, linespacing=1.15, zorder=3)
            row = rows.get(name)
            if bars and row is not None and pd.notna(row[value]) and pd.notna(row[reference]):
                full = max(abs(float(row[value])), abs(float(row[reference]))) or 1.0
                left, span = x - half_wide + HI_PAD_PX, wide - 2 * HI_PAD_PX
                base = y + half_high - HI_PAD_PX - 10
                for step, (number, shade) in enumerate(((row[value], colors["accent"] if not strong else ink),
                                                        (row[reference], colors["text_secondary"]
                                                         if not strong else ink))):
                    ax.add_patch(matplotlib.patches.Rectangle((left, base + step * 6), span * abs(float(number)) / full,
                                                              4, facecolor=shade, edgecolor="none", zorder=3))
        else:
            shade = colors["accent"] if strong or not emphasis else colors["context"]
            ax.scatter([x], [y], color=shade, zorder=3, edgecolors=colors["surface"], linewidths=_hi_pt(2),
                       s=_hi_pt(HI_MARKER_PX + 2) ** 2)
            away = HI_MARKER_PX / 2.0 + HI_PAD_PX
            leaf = not children[name]
            if way == "left_to_right":
                spot, align = ((x + away, y), {"ha": "left", "va": "center"}) if leaf \
                    else ((x - away, y), {"ha": "right", "va": "center"})
            elif way == "top_down":
                spot, align = ((x, y + away), {"ha": "center", "va": "top"}) if leaf \
                    else ((x, y - away), {"ha": "center", "va": "bottom"})
            else:
                spot, align = (x, y + away), {"ha": "center", "va": "top"}
            ax.text(spot[0], spot[1], name, fontsize=size, zorder=4,
                    bbox={"facecolor": colors["surface"], "edgecolor": "none", "pad": 1.0}, **align)

    if operator:
        for name in order:
            row, above = rows.get(name), parent_of[name]
            if row is None or above is None or pd.isna(row[operator]) or children[above][0] == name:
                continue
            before = children[above][children[above].index(name) - 1]
            (x0, y0), (x1, y1) = centre(before), centre(name)
            if way == "top_down":
                spot = ((x0 + half_wide + x1 - half_wide) / 2.0, (y0 + y1) / 2.0)
            else:
                spot = ((x0 + x1) / 2.0, (y0 + half_high + y1 - half_high) / 2.0)
            ax.text(spot[0], spot[1], str(row[operator]), ha="center", va="center", fontsize=style["font_size_pt"],
                    zorder=4)
    return fig

