"""Diagram drawing archetype: draws a placed diagram exactly where its sheets say.

The engine's layout (slideengine.diagrams) has already decided every position, every
line break and every text size. This function only draws; it computes no placement.
Like every drawing module, its source is copied into the generated script, so it uses
only what `_base` provides and the module-level tables below.

Coordinates are pixels of the picture itself, origin at the top left, y downwards.

    data     the nodes sheet: id, x, y, width, height, lines ("\\n"-joined), font_size_pt, style
    options  "edges": rows of the edges sheet: source, target, kind, dashed, label, label_x, label_y,
                      points ("x,y;x,y;...")
             "texts": rows of the texts sheet: text, x, y, font_size_pt, align, bold
                      (x = left edge, centre or right edge of the line according to align;
                       y = vertical middle of the line; bold text is drawn in the primary text
                       colour, other free text and line labels in the secondary one)
             "template": the layout template that placed it (not used for drawing)

How a node looks is decided by its style name alone (NODE_STYLES). Colours are names of
the theme's colours, never colour values: one accent, the rest gray, text in the text colours.
Styles also differ in line width, fill or place, so nothing is told apart by colour alone.

A style "icon:<name>" draws the pictogram of that name (ICONS) in the middle of its box, never stretched.
One pictogram names a thing; it is never repeated to show a count.
"""

from ._base import PX_PER_INCH, archetype, math, matplotlib, plt

LINE_PITCH = 1.2            # distance between text lines, in font sizes (same as the theme's line_height)
BASELINE_SHARE = 0.78       # where the baseline sits inside one line pitch, measured from its top
EDGE_WIDTH_PX = 2.0         # 2 px = 1.5 pt: lines at least 1.5 pt wide for presenting (research doc 11, DR-122, proposed)
ARROW_LENGTH_PX = 10.0      # arrow heads are triangles of a fixed size (research doc 12, section 5.3)
ARROW_WIDTH_PX = 8.0
DASH_ON_OFF = (4.0, 3.0)    # dashed line pattern, in line widths

# shape: "box" (rounded rectangle), "band" (plain filled rectangle), "dot" (ellipse), "line" (from the
#        box's top left to its bottom right corner), "text" (nothing but its text), "icon" (a pictogram).
# fill, stroke, text: names of theme colours (dotted path into style["colors"]); None = not drawn.
# solid: True for boxes that must not overlap one another and that no line may run across.
# pad_x_px, pad_y_px: space the layout keeps between the box edge and its text.
# dashed, bold: a dashed border, bold text; not set = no.
# align: "left" = lines start at the left edge of the box; not set = centred.
NODE_STYLES = {
    "box":      {"shape": "box", "fill": "panel", "stroke": "border", "stroke_px": 1.5, "radius_px": 10.0,
                 "text": "text_primary", "solid": True, "pad_x_px": 10.0, "pad_y_px": 8.0},
    "emphasis": {"shape": "box", "fill": "sequential.0", "stroke": "accent", "stroke_px": 2.5, "radius_px": 10.0,
                 "text": "text_primary", "solid": True, "pad_x_px": 10.0, "pad_y_px": 8.0},
    "excluded": {"shape": "box", "fill": "diverging.neutral", "stroke": "border", "stroke_px": 1.0, "radius_px": 10.0,
                 "text": "text_secondary", "solid": True, "pad_x_px": 10.0, "pad_y_px": 8.0},
    "quadrant": {"shape": "box", "fill": None, "stroke": "grid", "stroke_px": 1.5, "radius_px": 0.0,
                 "text": "text_secondary", "solid": False, "pad_x_px": 10.0, "pad_y_px": 8.0},
    "axis":     {"shape": "band", "fill": "diverging.neutral", "stroke": None, "stroke_px": 0.0, "radius_px": 0.0,
                 "text": "text_secondary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    "marker":   {"shape": "dot", "fill": "axis", "stroke": "surface", "stroke_px": 2.0, "radius_px": 0.0,
                 "text": "text_primary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    "leader":   {"shape": "line", "fill": None, "stroke": "axis", "stroke_px": 1.0, "radius_px": 0.0,
                 "text": "text_secondary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    # something the text says is not there or not checked yet: an empty dashed place
    "missing":  {"shape": "box", "fill": None, "stroke": "axis", "stroke_px": 2.0, "radius_px": 10.0, "dashed": True,
                 "text": "text_secondary", "solid": True, "pad_x_px": 10.0, "pad_y_px": 8.0},
    "plain":    {"shape": "text", "fill": None, "stroke": None, "stroke_px": 0.0, "radius_px": 0.0,
                 "text": "text_primary", "solid": False, "pad_x_px": 10.0, "pad_y_px": 0.0},
    "quiet":    {"shape": "text", "fill": None, "stroke": None, "stroke_px": 0.0, "radius_px": 0.0,
                 "text": "text_secondary", "solid": False, "pad_x_px": 2.0, "pad_y_px": 0.0},
    "heading":  {"shape": "text", "fill": None, "stroke": None, "stroke_px": 0.0, "radius_px": 0.0, "bold": True,
                 "text": "text_primary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    # what a panel shows: starts where the panel's name starts, so that the two read as one column
    "finding":  {"shape": "text", "fill": None, "stroke": None, "stroke_px": 0.0, "radius_px": 0.0, "bold": True, "align": "left",
                 "text": "accent", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    # points of an explaining drawing: the ones taken as right, and the one judged against them
    "point":    {"shape": "dot", "fill": "text_primary", "stroke": "surface", "stroke_px": 2.0, "radius_px": 0.0,
                 "text": "text_primary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    "point_judged": {"shape": "dot", "fill": "surface", "stroke": "accent", "stroke_px": 3.0, "radius_px": 0.0,
                     "text": "text_primary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    # where a way of working gets its result from; the word on the badge says it, the look only helps
    "status_recorded":     {"shape": "box", "fill": "accent", "stroke": "accent", "stroke_px": 1.5, "radius_px": 4.0,
                            "bold": True, "text": "surface", "solid": True, "pad_x_px": 8.0, "pad_y_px": 3.0},
    "status_recalculated": {"shape": "box", "fill": "sequential.1", "stroke": "accent", "stroke_px": 1.5, "radius_px": 4.0,
                            "bold": True, "text": "text_primary", "solid": True, "pad_x_px": 8.0, "pad_y_px": 3.0},
    "status_simulated":    {"shape": "box", "fill": "surface", "stroke": "accent", "stroke_px": 1.5, "radius_px": 4.0,
                            "bold": True, "text": "accent", "solid": True, "pad_x_px": 8.0, "pad_y_px": 3.0},
    "status_untested":     {"shape": "box", "fill": None, "stroke": "axis", "stroke_px": 1.5, "radius_px": 4.0, "dashed": True,
                            "bold": True, "text": "text_secondary", "solid": True, "pad_x_px": 8.0, "pad_y_px": 3.0},
    # a short row of marks: used, used in some cases, not used
    "mark_used":   {"shape": "dot", "fill": "accent", "stroke": "accent", "stroke_px": 1.5, "radius_px": 0.0,
                    "text": "text_primary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    "mark_maybe":  {"shape": "half_dot", "fill": "accent", "stroke": "accent", "stroke_px": 1.5, "radius_px": 0.0,
                    "text": "text_primary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    "mark_unused": {"shape": "dot", "fill": "surface", "stroke": "axis", "stroke_px": 1.5, "radius_px": 0.0,
                    "text": "text_primary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
    "icon":     {"shape": "icon", "fill": "text_secondary", "stroke": None, "stroke_px": 0.0, "radius_px": 0.0,
                 "text": "text_primary", "solid": False, "pad_x_px": 0.0, "pad_y_px": 0.0},
}
ICON_PREFIX = "icon:"

# Pictograms in a unit square, y downwards. Each part: (shape, True = icon colour / False = cut out, numbers...).
#   disc cx cy rx ry | block x y width height corner | shape x0 y0 x1 y1 ... | line width x0 y0 x1 y1 ... |
#   arc width cx cy rx ry from to (degrees, clockwise from the right)
ICONS = {
    "person": [("disc", True, 0.5, 0.25, 0.18, 0.18), ("block", True, 0.18, 0.49, 0.64, 0.45, 0.2)],
    "document": [("shape", True, 0.2, 0.05, 0.6, 0.05, 0.8, 0.25, 0.8, 0.95, 0.2, 0.95),
                 ("line", False, 0.06, 0.32, 0.42, 0.68, 0.42), ("line", False, 0.06, 0.32, 0.58, 0.68, 0.58),
                 ("line", False, 0.06, 0.32, 0.74, 0.56, 0.74)],
    "database": [("disc", True, 0.5, 0.18, 0.36, 0.12), ("block", True, 0.14, 0.18, 0.72, 0.64, 0.0),
                 ("disc", True, 0.5, 0.82, 0.36, 0.12), ("arc", False, 0.05, 0.5, 0.24, 0.36, 0.12, 0, 180),
                 ("arc", False, 0.05, 0.5, 0.45, 0.36, 0.12, 0, 180), ("arc", False, 0.05, 0.5, 0.66, 0.36, 0.12, 0, 180)],
    "device": [("block", True, 0.24, 0.04, 0.52, 0.92, 0.08), ("block", False, 0.32, 0.14, 0.36, 0.58, 0.0),
               ("disc", False, 0.5, 0.84, 0.05, 0.05)],
    "gauge": [("arc", True, 0.09, 0.5, 0.68, 0.42, 0.42, 180, 360), ("line", True, 0.07, 0.5, 0.68, 0.72, 0.4),
              ("disc", True, 0.5, 0.68, 0.09, 0.09), ("line", True, 0.09, 0.04, 0.82, 0.96, 0.82)],
    "clock": [("disc", True, 0.5, 0.5, 0.45, 0.45), ("disc", False, 0.5, 0.5, 0.35, 0.35),
              ("line", True, 0.08, 0.5, 0.24, 0.5, 0.52, 0.7, 0.62)],
    "calendar": [("block", True, 0.08, 0.14, 0.84, 0.8, 0.06), ("block", False, 0.16, 0.36, 0.68, 0.5, 0.0),
                 ("line", True, 0.1, 0.3, 0.04, 0.3, 0.2), ("line", True, 0.1, 0.7, 0.04, 0.7, 0.2),
                 ("line", True, 0.1, 0.24, 0.5, 0.76, 0.5), ("line", True, 0.1, 0.24, 0.7, 0.56, 0.7)],
    "book": [("shape", True, 0.04, 0.16, 0.46, 0.26, 0.46, 0.88, 0.04, 0.78),
             ("shape", True, 0.96, 0.16, 0.54, 0.26, 0.54, 0.88, 0.96, 0.78),
             ("line", False, 0.05, 0.13, 0.36, 0.37, 0.42), ("line", False, 0.05, 0.13, 0.53, 0.37, 0.59),
             ("line", False, 0.05, 0.87, 0.36, 0.63, 0.42), ("line", False, 0.05, 0.87, 0.53, 0.63, 0.59)],
    "money": [("block", True, 0.02, 0.22, 0.96, 0.56, 0.06), ("disc", False, 0.5, 0.5, 0.17, 0.17),
              ("disc", True, 0.5, 0.5, 0.1, 0.1), ("disc", False, 0.16, 0.5, 0.05, 0.05), ("disc", False, 0.84, 0.5, 0.05, 0.05)],
    "building": [("block", True, 0.18, 0.06, 0.64, 0.88, 0.0)] + [
        ("block", False, x, y, 0.12, 0.12, 0.0) for y in (0.17, 0.36, 0.55) for x in (0.29, 0.59)]
        + [("block", False, 0.43, 0.76, 0.14, 0.18, 0.0)],
    "tool": [("line", True, 0.17, 0.24, 0.76, 0.62, 0.38), ("disc", True, 0.24, 0.76, 0.1, 0.1),
             ("disc", True, 0.68, 0.32, 0.25, 0.25), ("shape", False, 0.62, 0.28, 0.82, 0.0, 1.0, 0.18, 0.72, 0.38)],
    "package": [("shape", True, 0.24, 0.1, 0.76, 0.1, 0.94, 0.32, 0.06, 0.32), ("block", True, 0.06, 0.38, 0.88, 0.54, 0.0),
                ("block", False, 0.4, 0.38, 0.2, 0.16, 0.0)],
}

# Arrow heads only on asymmetric relations; membership is a plain line (research doc 11, DR-40).
EDGE_ARROWS = {"sequence": True, "flow": True, "cause": True, "contains": False, "reference": False, "gap": False}
EDGE_COLOURS = {"reference": "text_primary", "gap": "accent"}      # every other kind: "axis"


def _px_to_pt(pixels):
    return pixels * 72.0 / PX_PER_INCH


def _colour(style, name):
    """A theme colour by its dotted name, e.g. "accent", "sequential.0", "diverging.neutral"."""
    value = style["colors"]
    if name not in value:
        name = {"panel": "surface", "border": "grid"}.get(name, name)
    for part in name.split("."):
        value = value[int(part)] if isinstance(value, (list, tuple)) else value[part]
    return value


def _blank(value):
    """Empty cells come back from the sheet as None or NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def _line_of_text(ax, x, y_middle, text, size_pt, colour, align="center", bold=False):
    """One line of text whose vertical middle is y_middle (the baseline is placed, so every line sits alike)."""
    pitch = LINE_PITCH * size_pt * PX_PER_INCH / 72.0
    baseline = y_middle + (BASELINE_SHARE - 0.5) * pitch
    ax.text(x, baseline, text, ha=align, va="baseline", fontsize=size_pt, color=colour,
            fontweight="bold" if bold else "normal", zorder=4)


def node_look(name):
    """How a style is drawn. "icon:<name>" has the look "icon"."""
    if name.startswith(ICON_PREFIX) and name[len(ICON_PREFIX):] in ICONS:
        return NODE_STYLES["icon"]
    if name not in NODE_STYLES:
        raise KeyError("unknown diagram node style %r (known: %s)" % (name, ", ".join(sorted(NODE_STYLES))))
    return NODE_STYLES[name]


def _draw_icon(ax, name, x, y, width, height, ink, paper):
    side = min(width, height)
    left, top = x + (width - side) / 2, y + (height - side) / 2

    def points(numbers):
        return [(left + a * side, top + b * side) for a, b in zip(numbers[::2], numbers[1::2])]

    for kind, inked, *numbers in ICONS[name]:
        colour = ink if inked else paper
        if kind == "disc":
            cx, cy, rx, ry = numbers
            ax.add_patch(matplotlib.patches.Ellipse(points((cx, cy))[0], 2 * rx * side, 2 * ry * side, facecolor=colour,
                                                    edgecolor="none", zorder=5))
        elif kind == "block":
            bx, by, bw, bh, corner = numbers
            ax.add_patch(matplotlib.patches.FancyBboxPatch(points((bx, by))[0], bw * side, bh * side, facecolor=colour,
                                                           boxstyle="round,pad=0,rounding_size=%g" % (corner * side),
                                                           edgecolor="none", zorder=5))
        elif kind == "shape":
            ax.add_patch(matplotlib.patches.Polygon(points(numbers), closed=True, facecolor=colour, edgecolor="none", zorder=5))
        else:
            if kind == "arc":
                thick, cx, cy, rx, ry, start, end = numbers
                angles = [math.radians(start + (end - start) * step / 48) for step in range(49)]
                path = [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in angles]
                numbers = [thick] + [number for point in path for number in point]
            line = points(numbers[1:])
            ax.plot([p[0] for p in line], [p[1] for p in line], color=colour, linewidth=_px_to_pt(numbers[0] * side),
                    solid_capstyle="butt", solid_joinstyle="round", zorder=5)


def _draw_node(ax, node, style):
    name = str(node["style"])
    look = node_look(name)
    x, y, width, height = (float(node[key]) for key in ("x", "y", "width", "height"))
    fill = _colour(style, look["fill"]) if look["fill"] else "none"
    stroke = _colour(style, look["stroke"]) if look["stroke"] else "none"
    line_width = _px_to_pt(look["stroke_px"]) if look["stroke"] else 0.0
    shape = look["shape"]
    if shape == "box":
        patch = matplotlib.patches.FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0,rounding_size=%g" % look["radius_px"],
            facecolor=fill, edgecolor=stroke, linewidth=line_width, zorder=3 if look["solid"] else 1,
            linestyle=(0, DASH_ON_OFF) if look.get("dashed") else "solid")
        ax.add_patch(patch)
    elif shape == "band":
        ax.add_patch(matplotlib.patches.Rectangle((x, y), width, height, facecolor=fill, edgecolor=stroke,
                                                  linewidth=line_width, zorder=1))
    elif shape == "dot":
        ax.add_patch(matplotlib.patches.Ellipse((x + width / 2, y + height / 2), width, height, facecolor=fill,
                                                edgecolor=stroke, linewidth=line_width, zorder=3))
    elif shape == "half_dot":                             # outline all round, only the left half filled
        ax.add_patch(matplotlib.patches.Ellipse((x + width / 2, y + height / 2), width, height,
                                                facecolor=_colour(style, "surface"), edgecolor=stroke, linewidth=line_width, zorder=3))
        ax.add_patch(matplotlib.patches.Wedge((x + width / 2, y + height / 2), min(width, height) / 2, 90, 270,
                                              facecolor=fill, edgecolor="none", zorder=3))
    elif shape == "icon":
        _draw_icon(ax, name[len(ICON_PREFIX):], x, y, width, height, fill, _colour(style, "surface"))
    elif shape == "text":
        pass
    elif shape == "line":
        ax.plot([x, x + width], [y, y + height], color=stroke, linewidth=line_width, solid_capstyle="butt", zorder=2)
    else:
        raise KeyError("node style %r has unknown shape %r" % (name, shape))

    lines = [] if _blank(node["lines"]) else str(node["lines"]).split("\n")
    if lines:
        size_pt = float(node["font_size_pt"])
        pitch = LINE_PITCH * size_pt * PX_PER_INCH / 72.0
        top = y + height / 2 - len(lines) * pitch / 2
        align = look.get("align", "center")
        text_x = x + look["pad_x_px"] if align == "left" else x + width / 2
        for index, line in enumerate(lines):
            _line_of_text(ax, text_x, top + (index + 0.5) * pitch, line, size_pt,
                          _colour(style, look["text"]), align, look.get("bold", False))


def _draw_edge(ax, edge, style):
    points = [tuple(float(number) for number in pair.split(",")) for pair in str(edge["points"]).split(";")]
    kind = str(edge["kind"])
    colour = _colour(style, EDGE_COLOURS.get(kind, "axis"))
    arrow = EDGE_ARROWS[kind]
    (x0, y0), (x1, y1) = points[-2], points[-1]
    length = math.hypot(x1 - x0, y1 - y0)
    if arrow and length > 0:
        ux, uy = (x1 - x0) / length, (y1 - y0) / length
        base = (x1 - ux * ARROW_LENGTH_PX, y1 - uy * ARROW_LENGTH_PX)
        half = ARROW_WIDTH_PX / 2
        head = [(x1, y1), (base[0] - uy * half, base[1] + ux * half), (base[0] + uy * half, base[1] - ux * half)]
        ax.add_patch(matplotlib.patches.Polygon(head, closed=True, facecolor=colour, edgecolor="none", zorder=2))
        points = points[:-1] + [base]                    # the line stops at the base of the arrow head
    dashed = bool(edge["dashed"]) and not _blank(edge["dashed"])
    ax.plot([p[0] for p in points], [p[1] for p in points], color=colour, linewidth=_px_to_pt(EDGE_WIDTH_PX),
            linestyle=(0, DASH_ON_OFF) if dashed else "solid", solid_capstyle="butt", dash_capstyle="butt",
            solid_joinstyle="miter", dash_joinstyle="miter", zorder=2)
    if not _blank(edge.get("label")) and not _blank(edge.get("label_x")):
        _line_of_text(ax, float(edge["label_x"]), float(edge["label_y"]), str(edge["label"]),
                      style["font_size_min_pt"], _colour(style, "text_secondary"))


@archetype("diagram")
def draw_diagram(data, fields, options, style):
    """Draw the nodes sheet, then the lines and the free texts, at their stored coordinates. No axes, no ticks."""
    width, height = style["width_px"], style["height_px"]
    fig = plt.figure(figsize=(width / PX_PER_INCH, height / PX_PER_INCH), dpi=style["dpi"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)                                # y grows downwards, like the slide
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    for node in data.to_dict("records"):
        _draw_node(ax, node, style)
    for edge in options.get("edges") or []:
        _draw_edge(ax, edge, style)
    for text in options.get("texts") or []:
        bold = bool(text["bold"]) and not _blank(text["bold"])
        _line_of_text(ax, float(text["x"]), float(text["y"]), str(text["text"]), float(text["font_size_pt"]),
                      _colour(style, "text_primary" if bold else "text_secondary"), str(text["align"]), bold)
    return fig
