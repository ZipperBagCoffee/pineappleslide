"""Weighted relationships, intersections and area-scaled maps.

Like the other drawing modules, this code is copied into make_charts.py.
"""

from ._base import (
    PX_PER_INCH, archetype, format_number, matplotlib, new_axes, new_figure,
    np, pd, place_annotations, style_axes, validate_options,
)


def _xf_label(value, options):
    return str(options.get("display_names", {}).get(str(value), value)).replace("_", " ")


def _xf_number(value, options):
    places = options.get("value_decimals")
    if places is None:
        # Keep significant digits without exposing binary rounding noise in summed flows.
        places = len(np.format_float_positional(float(value), precision=12, fractional=False,
                                                trim="-").partition(".")[2])
    return format_number(value, places, _xf_label(options.get("value_unit", ""), options))


def _xf_weights(frame, column):
    weights = frame[column].to_numpy(float) if column else np.ones(len(frame))
    if not np.isfinite(weights).all() or (weights < 0).any() or not weights.any():
        raise ValueError("mark widths need nonnegative finite values with a positive total")
    return weights


def _xf_canvas(style):
    fig, ax = new_axes(style, grid=None)
    ax.set(xticks=[], yticks=[])
    ax.axis("off")
    return fig, ax


@archetype("upset")
def draw_upset(data, fields, options, style):
    """Each column denotes one exact intersection. Its count contributes to every member's bar."""
    key, count = fields["set"], fields["count"]
    table = data.sort_values(count, ascending=False, kind="stable")
    sizes = _xf_weights(table, count)
    members = [tuple(s.strip() for s in str(cell).replace(",", "&").split("&"))
               for cell in table[key]]
    if table[key].isna().any() or any("" in row or len(set(row)) != len(row) for row in members):
        raise ValueError("upset requires distinct set names separated by & or comma")
    if len(set(map(frozenset, members))) != len(members):
        raise ValueError("upset needs one count per exact intersection")
    names = list(dict.fromkeys(name for row in members for name in row))
    mask = np.array([[name in row for row in members] for name in names])
    totals = mask @ sizes
    order = np.argsort(-totals, kind="stable")
    x, y = np.arange(len(sizes)), np.arange(len(names))
    colors = style["colors"]
    ink, pale = colors["accent"], colors["grid"]
    fig = new_figure(style)
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 3])
    bars = fig.add_subplot(grid[0, 1])
    side = fig.add_subplot(grid[1, 0])
    matrix = fig.add_subplot(grid[1, 1], sharex=bars, sharey=side)
    style_axes(bars, style, "y")
    style_axes(side, style, "x")
    words = options.get("words", {})
    bars.set(xlim=(-.5, len(x) - .5), xticks=[], ylim=(0, max(sizes) * 1.17))
    bars.bar(x, sizes, width=.65, color=ink)
    bars.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins="auto", integer=True, prune="upper"))
    bars.set_xlabel(words.get("intersections", "Exact intersections, largest first"))
    if options.get("value_labels", True):
        for col, size in enumerate(sizes):
            bars.annotate(_xf_number(size, options), (col, size), xytext=(0, 4), textcoords="offset points",
                          ha="center", va="bottom", fontsize=style["font_size_min_pt"])
    side.barh(y, totals[order], height=.56, color=colors["categorical"][2])
    side.set(ylim=(len(y) - .5, -.5), xlabel=words.get("set_size", "Set size"))
    side.set_yticks(y, [_xf_label(names[i], options) for i in order])
    side.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins="auto", integer=True, prune="upper"))
    matrix.axis("off")
    for col, column in enumerate(mask[order].T):
        selected = y[column]
        matrix.plot([col, col], [selected[0], selected[-1]], color=ink)
        matrix.scatter(np.full(len(y), col), y, s=90, color=np.where(column, ink, pale), zorder=3)
    return fig


def _xf_drawing_values(name, fields, frame, options):
    """Handover records both node totals on the same sheet and traces them to the edge amounts."""
    if name == "sankey" and options.get("mode", "sankey") == "sankey":
        for role in ("source", "target"):
            column, amount = fields[role], fields["value"]
            totals = frame.groupby(column, sort=False, observed=True)[amount].transform("sum")
            yield role + "_total", totals, f"sum of {amount} by {column}", options.get("value_unit", "")
    if name == "heatmap" and options.get("flow_totals"):
        source, target, amount, unit = fields["row"], fields["column"], fields["value"], options.get("value_unit", "")
        known = frame.dropna(subset=[amount])
        sent, received = (known.groupby(end, sort=False, observed=True)[amount].sum() for end in (source, target))
        lanes = known.loc[known[source] != known[target]]
        to = lanes.groupby(source, sort=False, observed=True)[target].agg(set)
        come = lanes.groupby(target, sort=False, observed=True)[source].agg(set)
        # A lane without a record is unknown, not zero: only a place with both directions for every partner has a net.
        net = {place: received[place] - sent[place] for place in come.index if place in to.index and to[place] == come[place]}
        yield "source_total", frame[source].astype(object).map(sent), f"sum of {amount} by {source}", unit
        yield "target_total", frame[target].astype(object).map(received), f"sum of {amount} by {target}", unit
        if net:
            yield ("target_net", frame[target].astype(object).map(net).astype(float),
                   f"sum of {amount} by {target} - sum of {amount} by {source}, for the same place", unit)
    if name == "sankey" and options.get("mode") == "alluvial":
        for role in ("stage", "stage2", "stage3", "stage4"):
            if isinstance(fields.get(role), str):
                column, amount = fields[role], fields["value"]
                totals = frame.groupby(column, sort=False, observed=True)[amount].transform("sum")
                yield role + "_total", totals, f"sum of {amount} by {column}", options.get("value_unit", "")
    if name == "sankey" and fields.get("direction"):
        # The legend states them. Dividing the sums last keeps the last digit of the analysis (21.25, not 21.250000000000004).
        column, amounts = fields["direction"], frame[fields["value"]].fillna(0)
        shares = 100 * amounts.groupby(frame[column], sort=False, observed=True).transform("sum") / amounts.sum()
        yield "direction_share_pct", shares, f"100 * sum of {fields['value']} by {column} / sum of {fields['value']}", "%"


def _xf_named(ends, options):
    """Which flows the emphasis names, for ends = one tuple of node names per flow: those that start or end at a named node.
    Where two named nodes are the ends of one flow, that flow alone is meant. Without an emphasis no flow stands out: the
    width already shows which one is the largest."""
    wanted = {str(name) for name in options.get("emphasis") or ()}
    hits = np.array([len(wanted & {str(end) for end in pair}) for pair in ends], dtype=int)
    return (hits > 0) & (hits == hits.max(initial=0))


def _xf_band(ax, x0, x1, y0, y1, height, color):
    """Two matching cubic curves keep the full width of the flow along the band."""
    path = matplotlib.path.Path
    mid = (x0 + x1) / 2
    points = [(x0, y0), (mid, y0), (mid, y1), (x1, y1), (x1, y1 + height),
              (mid, y1 + height), (mid, y0 + height), (x0, y0 + height), (x0, y0)]
    codes = [path.MOVETO] + [path.CURVE4] * 3 + [path.LINETO] + [path.CURVE4] * 3 + [path.CLOSEPOLY]
    ax.add_patch(matplotlib.patches.PathPatch(path(points, codes), facecolor=color, alpha=.62,
                                              edgecolor=ax.get_facecolor(), linewidth=.55))


def _xf_flow_amounts(fig, ax, flows, font, style):
    """Print the amount of each flow beside the block it starts from: flows = [(x, middle, height, text, color, end)].

    end is the name of the block the flow goes to, printed after the amount where the bands cross, or an empty text.
    An amount stands on its band. Where the band is thinner than the text, the text gets a plate outlined in the color of
    the band. Plates that would run into another amount move to a second column, apart from each other, each tied to its
    band by a line. An amount is left out only when that column is full, the smallest first; the sheet holds them all.
    """
    if not flows:
        return
    colors = style["colors"]
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    pixel = 1 / abs(ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 0))[1])      # one device pixel in data units
    wide = 1 / abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
    device = fig.dpi / PX_PER_INCH
    line = font * PX_PER_INCH / 72 * 1.1 * device * pixel
    plate, air = line + 2 * device * pixel, 2 * device * pixel

    def write(x, y, text, **look):
        return ax.text(x, y, text, fontsize=font, va="center", ha="left", color=colors["text_primary"], **look)

    def framed(color):
        return dict(facecolor=colors["surface"], edgecolor=color, linewidth=1.2, boxstyle="square,pad=0.12")

    def name_ends(amounts, ends):
        """The names stand in a column of their own, right of the widest amount."""
        if not any(ends):
            return []
        at = ax.transData.inverted().transform((max(text.get_window_extent(renderer).x1 for text in amounts) + 7 * device, 0))[0]
        plain = dict(facecolor=colors["surface"], edgecolor="none", alpha=.8, boxstyle="square,pad=0.06")
        return [write(at, text.get_position()[1], end, zorder=text.get_zorder(), bbox=plain) for text, end in zip(amounts, ends)]

    for x in sorted({flow[0] for flow in flows}):
        here = [flow for flow in flows if flow[0] == x]
        thick = [flow for flow in here if flow[2] >= line]
        thin = sorted((flow for flow in here if flow[2] < line), key=lambda flow: flow[1])
        written = [write(x, flow[1], flow[3], zorder=4) for flow in thick]
        taken = [(flow[1], line) for flow in thick]
        spans = taken + [(flow[1], plate) for flow in thin]
        crowded = any(abs(a[0] - b[0]) < (a[1] + b[1]) / 2 for i, a in enumerate(spans) for b in spans[i + 1:])
        if not thin or not crowded:
            plates = [write(x + 3 * device * wide, flow[1], flow[3], zorder=5, bbox=framed(flow[4])) for flow in thin]
            name_ends(written + plates, [flow[5] for flow in thick + thin])
            continue
        written += name_ends(written, [flow[5] for flow in thick]) if written else []
        top, bottom = sorted(ax.get_ylim())
        top = max(top, 0)                                          # the names of the stages stand above the blocks
        room = max(1, int((bottom - top + air) / (plate + air)))
        kept = sorted(sorted(thin, key=lambda flow: -flow[2])[:room], key=lambda flow: flow[1])
        centers = []
        for flow in kept:
            centers.append(max(flow[1], centers[-1] + plate + air if centers else top + plate / 2))
        ceiling = bottom - plate / 2
        for index in range(len(centers) - 1, -1, -1):              # back up from the lower edge where the last ones overran
            centers[index] = min(centers[index], ceiling)
            ceiling = centers[index] - plate - air
        start = ax.transData.transform((x, 0))[0]
        beside = max([text.get_window_extent(renderer).x1 - start for text in written], default=0) + 24 * device
        plates = []
        for (_x, middle, _height, text, color, _end), center in zip(kept, centers):
            ax.plot([x - 4 * device * wide, x + (beside - 5 * device) * wide], [middle, center], color=colors["text_primary"],
                    linewidth=.8, zorder=4.5, solid_capstyle="butt")
            plates.append(write(x + beside * wide, center, text, zorder=5, bbox=framed(color)))
        name_ends(plates, [flow[5] for flow in kept])


@archetype("sankey")
def draw_sankey(data, fields, options, style):
    """Keep one offset per path at each stage so a cohort stays together through the middle axes.

    stage_order runs from the lowest state to the highest. The highest stands on top, so a move up goes up. A sankey and
    an alluvial print the amount of each flow (see _xf_flow_amounts), and the total of each state where the sheet holds
    these totals (the handover puts them there), so that every printed number can be looked up. The accent marks what
    options["emphasis"] names (see _xf_named).

    In a sankey whose bands cross, each amount is followed by the name of the block it goes to, so that no band has to be
    traced.
    """
    mode = options.get("mode", "sankey")
    if mode == "sankey":
        stages = [fields["source"], fields["target"]]
    else:
        stages = fields["stage"]
        if isinstance(stages, str):
            stages = [fields[k] for k in ("stage", "stage2", "stage3", "stage4") if k in fields]
        if not 2 <= len(stages) <= 4:
            raise ValueError("alluvial and parallel sets require two to four stage columns")
    if data[list(stages)].isna().any().any():
        raise ValueError("every flow needs a category at each stage")
    weights = _xf_weights(data, fields["value"])
    table = data.loc[weights > 0].reset_index(drop=True)
    shares = weights[weights > 0] / weights.sum()
    totals = {name: series for name, series, _, _ in _xf_drawing_values("sankey", fields, table, options)}
    direction_share = totals.pop("direction_share_pct", None)
    if mode == "alluvial":
        totals = {name: series for name, series in totals.items() if name in table and np.allclose(table[name], series)}
    order = options.get("stage_order")
    if order:       # ordered states keep their order at every stage, also where a state is empty at one of them
        if not set(table[list(stages)].stack()) <= set(order):
            raise ValueError("stage_order omits an observed category")
        paths = np.column_stack([pd.Categorical(table[col], [s for s in order[::-1] if s in set(table[col])]).codes
                                 for col in stages]).astype(int)
    else:
        paths = np.column_stack([pd.factorize(table[col], sort=False)[0] for col in stages])
    colors = style["colors"]
    origin = paths[:, 0]
    wanted = {str(name) for name in options.get("emphasis") or ()}
    direction = fields.get("direction")
    if direction:
        # Colour tells which way a case moved along the ordered states, not where it came from.
        shades = {"Up": colors["accent"], "Stay": colors["context"], "Down": colors["categorical"][1]}
        words = dict({"up": "Up", "stay": "Unchanged", "down": "Down"}, **(options.get("words") or {}))
        fills = [shades[move] for move in table[direction]]
    elif mode == "sankey":
        fills = [colors["accent"] if named else colors["context"]
                 for named in _xf_named(table[list(stages)].itertuples(index=False), options)]
    else:
        # In the time view, emphasise the two largest cohorts (SPC-305).
        order = np.argsort(-np.bincount(origin, weights=shares), kind="stable")
        palette = colors["categorical"]
        hues = {j: palette[i % len(palette)] if mode == "parallel_sets" or i < 2 else colors["context"]
                for i, j in enumerate(order)}
        fills = [hues[j] for j in origin]
    fig, ax = _xf_canvas(style)
    ax.set(xlim=(-.32, len(stages) - .68), ylim=(1.02, -.1))
    font = style["font_size_min_pt"]
    # One label line of clearance even between two small neighbouring blocks.
    gap = font * PX_PER_INCH / 72 * 1.45 / style["height_px"]
    if mode == "parallel_sets":
        # Keep stacked bars contiguous when the smallest segments can hold their labels.
        if all(np.min(np.bincount(groups, weights=shares)) >= gap for groups in paths.T):
            gap = 0
    scale = 1 - gap * paths.max()
    if scale <= 0:
        raise ValueError("too many flow categories for the available chart height")
    thickness = shares * scale
    positions = np.empty_like(paths, dtype=float)
    half = .021 * len(stages)
    ends = [""] * len(paths)
    if mode == "sankey" and ((paths[:, :1] < paths[:, 0]) & (paths[:, 1:] > paths[:, 1])).any():
        ends = [_xf_label(place, options) for place in table[stages[1]]]
    for j, col in enumerate(stages):
        ax.text(j, -.05, _xf_label(col, options), ha="center", va="center", weight="bold")
        groups = paths[:, j]
        y = (1 - scale - gap * groups.max()) / 2
        for index in range(groups.max() + 1):
            rows = np.flatnonzero(groups == index)
            # Place incoming paths by origin, then by destination, to reduce crossings.
            rows = sorted(rows, key=lambda i: tuple(paths[i]))
            height = thickness[rows].sum()
            positions[rows, j] = y + np.cumsum(thickness[rows]) - thickness[rows]
            color = colors["accent"] if str(table.at[rows[0], col]) in wanted else colors["axis"]
            if direction:
                color = colors["axis"]
            elif mode != "sankey" and j == 0:
                color = fills[rows[0]]
            ax.add_patch(matplotlib.patches.Rectangle((j - half, y), 2 * half, height,
                         facecolor=color, edgecolor=colors["surface"], zorder=3))
            text = _xf_label(table.at[rows[0], col], options)
            total = ("source_total", "target_total")[j] if mode == "sankey" else "stage%s_total" % (j + 1 if j else "")
            if total in totals and options.get("value_labels", True):
                amount = totals[total].iat[rows[0]]
                text += "  " + _xf_number(amount, options)
            left = j == 0
            ax.text(j + (-1 if left else 1) * (half + .025), y + height / 2, text, fontsize=font,
                    va="center", ha="right" if left else "left", zorder=4,
                    bbox=dict(facecolor=colors["surface"], edgecolor="none", alpha=.94, pad=1))
            y += height + gap
    for i in np.argsort(shares, kind="stable"):
        for j in range(len(stages) - 1):
            _xf_band(ax, j + half, j + 1 - half, positions[i, j], positions[i, j + 1], thickness[i], fills[i])
    if mode != "parallel_sets" and options.get("value_labels", True):
        # Beside the block a flow starts from, where the bands still lie one above the other.
        amounts = weights[weights > 0]
        named = [(j + half + .012, positions[i, j] + thickness[i] / 2, thickness[i], _xf_number(amounts[i], options), fills[i],
                  ends[i])
                 for i in range(len(paths)) for j in range(len(stages) - 1)
                 # a cohort is named once, where it starts
                 if not (j and (paths[:, j] == paths[i, j]).sum() > 1 and len(stages) > 2)]
    else:
        named = []
    if direction:
        moved = dict(zip(table[direction], direction_share))
        present = [move for move in shades if moved.get(move, 0) > 0]
        places = options.get("value_decimals", 1)
        fig.legend([matplotlib.patches.Patch(facecolor=shades[move], alpha=.62) for move in present],
                   [f"{words[move.lower()]} {format_number(moved[move], places, '%')}" for move in present],
                   loc="outside upper left", ncols=3, fontsize=font)
    _xf_flow_amounts(fig, ax, named, font, style)      # last: the legend has taken its room, so heights are final
    return fig


def _xf_edges(data, fields, role):
    pair = data[[fields["source"], fields["target"]]]
    if pair.isna().any().any():
        raise ValueError("each edge needs both a source and a target")
    weights = _xf_weights(data, fields.get(role))
    indices, names = pd.factorize(pair.to_numpy().ravel(), sort=False)
    return names, indices.reshape(-1, 2), weights


@archetype("chord")
def draw_chord(data, fields, options, style):
    """Partition each arc by incident flow, then join its sub-arcs with directed ribbons."""
    names, edges, weights = _xf_edges(data, fields, "value")
    incident = np.bincount(edges.ravel(), weights=np.repeat(weights, 2))
    gap = 2 * np.pi * .09 / len(names)
    scale = (2 * np.pi - len(names) * gap) / incident.sum()
    spans = incident * scale
    starts = np.pi / 2 + np.cumsum(spans + gap) - spans
    fig, ax = _xf_canvas(style)
    ax.set(aspect="equal", xlim=(-1.55, 1.55), ylim=(-1.28, 1.28))
    colors = style["colors"]
    palette = colors["categorical"]
    path = matplotlib.path.Path

    def point(angle, radius=1):
        return (radius * np.cos(angle), radius * np.sin(angle))

    labels = []
    for i, (name, angle, span) in enumerate(zip(names, starts, spans)):
        ax.add_patch(matplotlib.patches.Wedge((0, 0), 1.06, np.degrees(angle), np.degrees(angle + span),
                                              width=.06, facecolor=palette[i % len(palette)]))
        x, y = point(angle + span / 2, 1.13)
        labels.append(ax.annotate(_xf_label(name, options), (x, y), ha="center", va="center",
                                  xytext=(0, 0), textcoords="offset points"))
    # Each directed band uses two equal angular slots. Its pointed end reaches the target arc.
    cursor = starts.copy()
    named = _xf_named(names[edges], options)
    for row in np.argsort(weights, kind="stable"):
        if weights[row] == 0:
            continue
        source, target = edges[row]
        span = weights[row] * scale
        a = cursor[source]
        cursor[source] += span
        b = cursor[target]
        cursor[target] += span
        arc = path.arc(np.degrees(a), np.degrees(a + span))
        points = [*arc.vertices, (0, 0), point(b, .91), point(b + span / 2), point(b + span, .91),
                  (0, 0), point(a), point(a)]
        codes = [*arc.codes, path.CURVE3, path.CURVE3, path.LINETO, path.LINETO,
                 path.CURVE3, path.CURVE3, path.CLOSEPOLY]
        ax.add_patch(matplotlib.patches.PathPatch(path(points, codes), facecolor=palette[source % len(palette)],
                     alpha=.89 if named[row] else .41, edgecolor=colors["surface"], linewidth=.6))
    ax.text(.5, .01, options.get("words", {}).get("chord", "Colour shows origin · Pointed end shows destination"),
            transform=ax.transAxes, ha="center", va="bottom", fontsize=style["font_size_min_pt"])
    place_annotations(ax, labels, gap_px=2)
    return fig


def _xf_regions(data, fields, options):
    """Read multipart outlines from a boundary option or the chart sheet itself."""
    if options.get("boundary"):
        outline = pd.DataFrame(options["boundary"])
        table = data
    else:
        columns = {fields.get("boundary_" + c, "boundary_" + c): c for c in ("region", "x", "y", "part")}
        required = list(columns)[:3]
        if not set(required) <= set(data):
            raise ValueError("cartogram needs polygon outlines in boundary or boundary_region, boundary_x, boundary_y")
        corner = data[required[1]].notna()
        outline = data.loc[corner, data.columns.intersection(columns)].rename(columns=columns)
        table = data.loc[~corner]
    if not {"region", "x", "y"} <= set(outline) or outline.empty:
        raise ValueError("cartogram boundary needs region, x and y")
    keys = ["region", "part"] if "part" in outline else "region"
    polygons = {}
    for group, rows in outline.groupby(keys, sort=False, dropna=False):
        region = group[0] if isinstance(group, tuple) else group
        points = rows[["x", "y"]].to_numpy(float)
        if len(points) < 3 or not np.isfinite(points).all():
            raise ValueError("each cartogram outline needs at least three finite corners")
        polygons.setdefault(str(region), []).append(points)
    index = table[fields["region"]].astype(str)
    if index.duplicated().any() or set(index) - polygons.keys():
        raise ValueError("cartogram needs one row per mapped region and matching boundaries")
    return table.set_index(index), polygons


def _xf_center(parts):
    """Shoelace centroid of the largest polygon, so islands don't pull the label offshore."""
    largest, center = 0, None
    for points in parts:
        # Shift the origin before taking cross products for small regions at large coordinates.
        a = points - points[0]
        b = np.roll(a, -1, axis=0)
        cross = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
        if abs(cross.sum()) > largest:
            largest = abs(cross.sum())
            center = points[0] + cross @ (a + b) / (3 * cross.sum())
    if center is None:
        raise ValueError("cartogram requires region outlines with positive area")
    return center


def _xf_dorling(centers, weights, area):
    """Relax colliding circles, then apply a common scale to preserve all area ratios exactly."""
    radii = np.sqrt(area * weights / (np.pi * weights.sum()))
    xy = centers.copy()
    # One sweep per node, followed by a common shrink to close any residual collisions.
    for _ in range(len(xy)):
        for i in range(len(xy)):
            delta = xy[i + 1:] - xy[i]
            distance = np.linalg.norm(delta, axis=1)
            overlap = radii[i] + radii[i + 1:] - distance
            for k in np.flatnonzero(overlap > 0):
                direction = delta[k] / distance[k] if distance[k] else np.array([1., 0.])
                shift = direction * overlap[k] / 2
                xy[i] -= shift
                xy[i + 1 + k] += shift
    scale = 1.
    for i in range(len(xy) - 1):
        distance = np.linalg.norm(xy[i + 1:] - xy[i], axis=1)
        ratio = distance / np.maximum(radii[i + 1:] + radii[i], np.finfo(float).tiny)
        scale = min(scale, ratio.min())
    return xy, radii * scale


@archetype("cartogram")
def draw_cartogram(data, fields, options, style):
    """Show an undistorted map beside a Dorling cartogram, using a common colour scale."""
    table, shapes = _xf_regions(data, fields, options)
    values = _xf_weights(table, fields["value"])
    centers = np.array([_xf_center(shapes[name]) for name in table.index])
    extent = np.ptp(np.vstack([p for parts in shapes.values() for p in parts]), axis=0)
    positions, radii = _xf_dorling(centers, values, np.prod(extent))
    fig = new_figure(style)
    original, circles = fig.subplots(1, 2)
    colors = style["colors"]
    fills = dict.fromkeys(table.index, colors["sequential"][2])
    words = options.get("words", {})
    if "color_value" in fields:
        column = fields["color_value"]
        shade = table[column].astype(float)
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list("cartogram", colors["sequential"])
        scale = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(shade.min(), shade.max()), cmap)
        fills.update(zip(shade.index, scale.to_rgba(shade)))
        fig.colorbar(scale, ax=[original, circles], location="bottom", shrink=.65, aspect=35,
                     label=_xf_label(column, options))
    for name, parts in shapes.items():
        for polygon in parts:
            original.add_patch(matplotlib.patches.Polygon(polygon, facecolor=fills.get(name, colors["grid"]),
                                                          edgecolor=colors["surface"], linewidth=1.5))
    for center, radius, name in zip(positions, radii, table.index):
        circles.add_patch(matplotlib.patches.Circle(center, radius, facecolor=fills[name],
                                                    edgecolor=colors["surface"], linewidth=1.5))
    area = words.get("circle_area", "Circle area") + " · " + _xf_label(fields["value"], options)
    for ax, coords, heading in ((original, centers, words.get("original_map", "Original boundaries")),
                                (circles, positions, area)):
        ax.set(xticks=[], yticks=[], aspect="equal")
        ax.axis("off")
        ax.autoscale_view()
        ax.margins(.08)
        ax.text(.5, 1.025, heading, transform=ax.transAxes, ha="center", va="bottom", weight="bold")
        notes = [ax.annotate(_xf_label(name, options), center, xytext=(0, 0), textcoords="offset points",
                             ha="center", va="center", fontsize=style["font_size_min_pt"],
                             bbox=dict(facecolor=colors["surface"], edgecolor="none", alpha=.91, pad=2))
                 for name, center in zip(table.index, coords)]
        place_annotations(ax, notes, gap_px=2)
    return fig


def _xf_layout(adjacency, layout):
    """Fruchterman-Reingold relaxation from a fixed circle, with linear cooling and no random seed."""
    n = len(adjacency)
    if layout == "arc":
        return np.column_stack((np.arange(n), np.zeros(n)))
    theta = np.pi / 2 - np.arange(n) * 2 * np.pi / n
    xy = np.column_stack((np.cos(theta), np.sin(theta)))
    if layout == "force":
        k = np.sqrt(4 / n)  # ideal spacing for a square of side two
        attraction = adjacency / adjacency.max()
        # Smoothly cool from a tenth of the plot width to rest (same schedule as spring_layout).
        for temperature in np.linspace(.2, 0, 51):
            delta = xy[:, None] - xy[None, :]
            distance = np.maximum(np.linalg.norm(delta, axis=2), np.finfo(float).eps)
            strength = k**2 / distance**2 - attraction * distance / k
            force = (delta * strength[:, :, None]).sum(axis=1)
            length = np.linalg.norm(force, axis=1, keepdims=True)
            xy += temperature * force / np.maximum(length, np.finfo(float).eps)
    return xy


@archetype("network")
def draw_network(data, fields, options, style):
    """Weighted undirected links in first-seen order, a circle, or a deterministic force layout."""
    validate_options(options, color_by=("cluster", "none"), layout=("force", "arc", "circular"),
                     node_size=("fixed", "degree", "centrality"), label_points=("none", "all", "selected", "outliers"))
    names, edges, weights = _xf_edges(data, fields, "weight")
    n = len(names)
    adjacency = np.zeros((n, n))
    np.add.at(adjacency, tuple(edges.T), weights)
    adjacency = adjacency + adjacency.T
    layout = options.get("layout", "force")
    arc = layout == "arc"
    points = _xf_layout(adjacency, layout)
    degree = np.count_nonzero(adjacency, axis=1)
    size = options.get("node_size", "fixed")
    importance = adjacency.sum(axis=1) if size == "centrality" else degree
    colors = style["colors"]
    fills = [colors["accent"]] * n
    cluster_columns = ["source_cluster", "target_cluster"]
    if options.get("color_by") == "cluster" and set(cluster_columns).issubset(data):
        # Use the analysis communities even when a weak link joins two clusters.
        codes, groups = pd.factorize(data[cluster_columns].to_numpy().ravel(), sort=False)
        palette = colors["categorical"]
        if (codes < 0).any() or len(groups) > len(palette):
            raise ValueError("Each network cluster needs a color")
        membership = dict(zip(edges.ravel(), codes))
        if any(membership[node] != code for node, code in zip(edges.ravel(), codes)):
            raise ValueError("Each term must belong to one cluster")
        fills = [palette[membership[i]] for i in range(n)]
    elif options.get("color_by") == "cluster":
        # Components are the clusters here. The registry caps categorical network hues at five.
        remaining = set(range(n))
        palette = colors["categorical"][:5]
        component = 0
        while remaining:
            stack = [min(remaining)]
            while stack:
                i = stack.pop()
                if i in remaining:
                    remaining.remove(i)
                    fills[i] = palette[component % len(palette)]
                    stack.extend(np.flatnonzero(adjacency[i]))
            component += 1
    fig, ax = _xf_canvas(style)
    maximum = weights.max()
    for (a, b), weight, named in zip(edges, weights, _xf_named(names[edges], options)):
        if weight == 0:
            continue
        stroke = dict(color=colors["accent"] if named else colors["axis"],
                      linewidth=6 * weight / maximum, alpha=.71)
        if a == b:
            radius = .08 if arc else .08 * max(np.ptp(points, axis=0).max(), 1)
            ax.add_patch(matplotlib.patches.Circle(points[a] + [0, radius], radius, fill=False, **stroke))
        elif arc:
            ax.add_patch(matplotlib.patches.Arc(((a + b) / 2, 0), abs(b - a), abs(b - a),
                                                theta1=0, theta2=180, **stroke))
        else:
            ax.plot(*points[[a, b]].T, **stroke)
    areas = np.full(n, 17**2) if size == "fixed" else 32**2 * importance / importance.max()
    ax.scatter(*points.T, s=areas, c=fills, edgecolors=colors["surface"], linewidths=1.5, zorder=3)
    if arc:
        ax.set(aspect="equal", xlim=(-.5, n - .5), ylim=(-.03, max(abs(a - b) for a, b in edges) / 2 + .12))
    else:
        ax.margins(.19)
        if layout == "circular":
            ax.set_aspect("equal")
    caption = {"arc": "Order of first appearance", "force": "Force layout, fixed circular start",
               "circular": "Circle in input order"}[layout]
    if size != "fixed":
        caption += " · Area by " + ("weighted degree" if size == "centrality" else "degree")
    if "weight" in fields:
        caption += " · Width by " + _xf_label(fields["weight"], options)
    font = style["font_size_min_pt"]
    if "min_frequency" in data:
        mins = data["min_frequency"].dropna()
        if not mins.empty:
            caption = f"Links in at least {mins.iat[0]:g} documents · Width by frequency"
            if options.get("color_by", "none") != "none":
                caption += " · Color by cluster"
    ax.annotate(options.get("words", {}).get("network", caption).replace("_", " "), (.5, 0), xycoords="axes fraction",
                xytext=(0, -3 * font if arc else 0), textcoords="offset points", ha="center",
                va="top" if arc else "bottom", fontsize=font)
    labels = options.get("label_points", "none")
    emphasis = set(map(str, options.get("emphasis", [])))
    notes = []
    for i, name in enumerate(names):
        selected = str(name) in emphasis if emphasis else importance[i] >= np.median(importance)
        if labels == "none" or (labels == "selected" and not selected):
            continue
        if labels == "outliers" and importance[i] != importance.max():
            continue
        text = _xf_label(name, options)
        if arc:
            ax.annotate(text, points[i], xytext=(0, -14), textcoords="offset points",
                        ha="center", va="top", fontsize=style["font_size_min_pt"])
        else:
            notes.append(ax.annotate(text, points[i], xytext=(0, 0), textcoords="offset points",
                                     ha="center", va="center", fontsize=style["font_size_min_pt"]))
    place_annotations(ax, notes)
    return fig
