"""The layout templates: each turns a checked structure into coordinates for one text size.

A template is a closed set of formulas on the picture's size (research doc 12, section 3:
templates first, because their size is known in closed form and fits a fixed canvas).
Each `place_*` function places the whole diagram at the canvas's text size, or raises NoFit
with the reason. It never shrinks text or drops an element: `layout.layout_diagram` tries
the next text size or variant, and reports when none fits.

Shared rules (research doc 11, section 4): boxes of one role have one size (DR-11), all nodes
share one text size (DR-33), labels are broken into lines by measured width and never cut,
lines start and end on box borders (DR-45), a hypothesis line is dashed (doc 13, section 4.6).
Coordinates are pixels of the picture, origin top left.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
from dataclasses import dataclass, field

from ..draw.diagram import ICON_PREFIX, NODE_STYLES
from ..specs import DiagramScene, Edge, Node, PlacedEdge, PlacedNode, PlacedText
from .ground import normalise
from .measure import TextMeasurer
from .registry import LayoutData, load_grounding
from .structure import QUADRANTS, Structure, stated_sides

Point = tuple[float, float]


class NoFit(Exception):
    """The structure cannot be placed at this text size and variant; the message says why."""


@dataclass
class Canvas:
    """Everything a template needs to place one structure at one text size."""

    structure: Structure
    layout: LayoutData
    measurer: TextMeasurer
    font_pt: float                      # node text
    label_pt: float                     # line labels, axis texts, notes (the theme's smallest chart text)
    value_lines: dict[str, str]         # node id -> the formatted number shown under its label
    note: str | None                    # says what a dashed line means, or that the positions are invented
    words: dict[str, str] = field(default_factory=dict)     # the engine's own words (registry/diagrams/wording.yaml)

    @property
    def template(self) -> str:
        return self.structure.spec.template

    def v(self, name: str) -> float:
        return self.layout.get(self.template, name)

    @property
    def pitch(self) -> float:
        return self.measurer.pitch(self.font_pt)

    @property
    def label_pitch(self) -> float:
        return self.measurer.pitch(self.label_pt)

    def area(self) -> tuple[float, float, float, float]:
        """left, top, right, bottom of the room for the diagram (inside the margin, above the note line)."""
        size, margin = self.structure.spec.size, self.v("margin_px")
        bottom = size.height - margin
        if self.note:
            bottom -= len(self.note_lines) * self.label_pitch + self.v("text_gap_px")
        return margin, margin, size.width - margin, bottom

    @property
    def note_lines(self) -> list[str]:
        room = self.structure.spec.size.width - 2 * self.v("margin_px")
        return self.measurer.wrap(self.note, room, self.label_pt, self.note_bold) if self.note else []

    @property
    def note_bold(self) -> bool:
        """The note that the positions are invented must be seen before the drawing is taken for data."""
        return self.template == "reference_change"

    def style_of(self, node: Node, default: str = "box") -> str:
        if node.id in self.structure.missing:
            return "missing"
        return "emphasis" if node.id in self.structure.options.emphasis else default

    def text_room(self, box_width: float, style: str = "box") -> float:
        return (box_width - 2 * NODE_STYLES[style]["pad_x_px"]) * (1 - self.v("width_slack_share"))

    def node_lines(self, node: Node, box_width: float, style: str = "box") -> list[str]:
        """The node's label broken to the box width, then its value line. NoFit when it cannot fit."""
        room = self.text_room(box_width, style)
        lines = self.measurer.wrap(node.label, room, self.font_pt)
        if len(lines) > self.v("max_label_lines"):
            raise NoFit(f"label of {node.id!r} needs {len(lines)} lines in a {box_width:.0f} px box at {self.font_pt:g} pt")
        lines = lines + self.body_lines(node, box_width, style)
        wide =[line for line in lines if self.measurer.width(line, self.font_pt) > room]
        if wide:
            raise NoFit(f"{wide[0]!r} of {node.id!r} is wider than a {box_width:.0f} px box at {self.font_pt:g} pt")
        return lines

    def body_lines(self, node: Node, box_width: float, style: str = "box") -> list[str]:
        """What stands below the node's label: its value, and the words that say it is not there."""
        value = [self.value_lines[node.id]] if node.id in self.value_lines else []
        absent = self.measurer.wrap(self.words["missing"], self.text_room(box_width, style), self.font_pt) if node.id in self.structure.missing else []
        return value + absent

    def box_height(self, line_count: int, style: str = "box") -> float:
        return line_count * self.pitch + 2 * NODE_STYLES[style]["pad_y_px"]

    def node(self, node: Node, x: float, y: float, width: float, height: float, lines: list[str],
             default_style: str = "box") -> PlacedNode:
        return PlacedNode(id=node.id, x=x, y=y, width=width, height=height, lines=lines,
                          font_size_pt=self.font_pt, style=self.style_of(node, default_style))

    def step_height(self, nodes: list[Node], width: float, lines: dict[str, list[str]]) -> float:
        """Height that holds the fullest of the steps, with its own pictogram and marks."""
        return max(self.box_height(self.text_rows(n, nodes, lines)) + self.icon_height([n]) + self.marks_height([n], width) for n in nodes)

    def text_rows(self, node: Node, nodes: list[Node], lines: dict[str, list[str]]) -> int:
        """Lines kept for the text of a step: as many as the fullest step with the same parts has, so that dates, names,
        pictograms and marks stand level in all of them. A step that is only a name is centred in its box and keeps its own."""
        def parts(n: Node) -> tuple[bool, ...]:
            return (n.id in self.structure.icons, n.id in getattr(self.structure.options, "marks", {}),
                    n.id in self.structure.dates, n.id in self.value_lines, n.id in self.structure.missing)

        return max(len(lines[n.id]) for n in nodes if parts(n) == parts(node)) if any(parts(node)) else len(lines[node.id])

    def level_with(self, node: Node, where: dict[str, Point]) -> list[Node]:
        """The nodes whose boxes stand beside this one, itself included. `where`: the top left corner of each box."""
        return [n for n in self.structure.spec.nodes if n.id in where and abs(where[n.id][1] - where[node.id][1]) < 0.5]

    # A box may hold a pictogram above its text and a row of marks below it. The box is then a helper of its own.

    def icon_height(self, nodes: list[Node]) -> float:
        return self.v("icon_px") + self.v("text_gap_px") if any(node.id in self.structure.icons for node in nodes) else 0.0

    def mark_lines(self, node: Node, width: float) -> list[str]:
        marks = getattr(self.structure.options, "marks", {}).get(node.id)
        return self.measurer.wrap(marks.label, width - 2 * NODE_STYLES["quiet"]["pad_x_px"], self.label_pt) if marks and marks.label else []

    def marks_height(self, nodes: list[Node], width: float) -> float:
        if not any(node.id in getattr(self.structure.options, "marks", {}) for node in nodes):
            return 0.0
        return self.v("mark_px") + 2 * self.v("text_gap_px") + max(len(self.mark_lines(n, width)) for n in nodes) * self.label_pitch

    def filled(self, node: Node, x: float, y: float, width: float, height: float, lines: list[str], text_rows: int = 0) -> list[PlacedNode]:
        """One step: its box, with its pictogram and marks when it has them. `text_rows`: lines its text has room for. A
        shorter text starts where the fullest one starts, and its value stands where the value of the fullest one stands."""
        icon, marks = self.structure.icons.get(node.id), getattr(self.structure.options, "marks", {}).get(node.id)
        if not icon and not marks and text_rows <= len(lines):
            return [self.node(node, x, y, width, height, lines)]
        icon_h, marks_h = self.icon_height([node]), self.marks_height([node], width)
        body = self.body_lines(node, width) if text_rows > len(lines) else []         # apart from the label only where there is room between
        label = lines[:len(lines) - len(body)]
        room_h = max(text_rows, len(lines)) * self.pitch
        top = y + (height - icon_h - room_h - marks_h) / 2
        placed = [self.helper(f"_box_{node.id}", x, y, width, height, self.style_of(node))]
        if icon:
            side = self.v("icon_px")
            placed.append(self.helper(f"_icon_{node.id}", x + (width - side) / 2, top, side, side, ICON_PREFIX + icon))
        text = self.node(node, x, top + icon_h, width, len(label) * self.pitch, label)
        text.style = "quiet" if text.style == "missing" else "plain"      # the text keeps the colour it has in its box
        placed.append(text)
        if body:
            body_h = len(body) * self.pitch
            placed.append(text.model_copy(update={"id": f"_body_{node.id}", "y": top + icon_h + room_h - body_h, "height": body_h, "lines": body}))
        if marks:
            size, gap = self.v("mark_px"), self.v("mark_gap_px")
            row = marks.total * size + (marks.total - 1) * gap
            if row > width - 2 * NODE_STYLES["box"]["pad_x_px"]:
                raise NoFit(f"{marks.total} marks are wider than the {width:.0f} px box of {node.id!r}")
            y_marks = top + icon_h + room_h + self.v("text_gap_px")
            for i in range(marks.total):
                kind = "used" if i < marks.used else "maybe" if i < marks.used + marks.maybe else "unused"
                placed.append(self.helper(f"_mark_{node.id}_{i + 1}", x + (width - row) / 2 + i * (size + gap), y_marks, size, size, f"mark_{kind}"))
            if found := self.mark_lines(node, width):
                placed.append(PlacedNode(id=f"_marks_{node.id}", x=x, y=y_marks + size + self.v("text_gap_px"), width=width,
                                         height=len(found) * self.label_pitch, lines=found, font_size_pt=self.label_pt, style="quiet"))
        return placed

    def helper(self, name: str, x: float, y: float, width: float, height: float, style: str) -> PlacedNode:
        """A drawn part that is not an element of the structure (axis, frame, mark). Its id starts with "_"."""
        return PlacedNode(id=name, x=x, y=y, width=width, height=height, lines=[], font_size_pt=self.font_pt, style=style)

    def edge(self, edge: Edge, points: list[Point], label_xy: Point | None = None) -> PlacedEdge:
        kept = [points[0]] + [p for previous, p in zip(points, points[1:]) if p != previous]
        if len(kept) < 2:
            raise NoFit(f"line {edge.source} -> {edge.target} has no length")
        return PlacedEdge(source=edge.source, target=edge.target, points=kept, kind=edge.kind,
                          dashed=edge.claim_status in load_grounding().claim_status.dashed or edge.target in self.structure.missing,
                          label=edge.label, label_xy=label_xy if edge.label else None)

    def label_above(self, edge: Edge, x_from: float, x_to: float, y_line: float) -> Point | None:
        """Where a line's label goes: centred above a horizontal run. NoFit when the run is too short for it."""
        if not edge.label:
            return None
        need = self.measurer.width(edge.label, self.label_pt) + 2 * self.v("text_gap_px")
        if need > abs(x_to - x_from):
            raise NoFit(f"label {edge.label!r} of line {edge.source} -> {edge.target} is wider than the line it sits on")
        return ((x_from + x_to) / 2, y_line - self.v("label_gap_px") - self.label_pitch / 2)

    def text(self, text: str, x: float, y_middle: float, align: str = "center", bold: bool = False,
             size_pt: float | None = None) -> PlacedText:
        return PlacedText(text=text, x=x, y=y_middle, font_size_pt=size_pt or self.label_pt, align=align, bold=bold)

    def scene(self, nodes: list[PlacedNode], edges: list[PlacedEdge], texts: list[PlacedText]) -> DiagramScene:
        spec = self.structure.spec
        if self.note:
            margin = self.v("margin_px")
            lines = self.note_lines
            texts = texts + [self.text(line, margin, spec.size.height - margin - (len(lines) - i - 0.5) * self.label_pitch, "left", bold=self.note_bold)
                             for i, line in enumerate(lines)]
        return DiagramScene(id=spec.id, template=spec.template, size=spec.size, nodes=nodes, edges=edges, texts=texts)

    def box_width(self, available: float, count: int, gap: float) -> float:
        """Width of `count` equal boxes side by side in `available` pixels, within the template's width range."""
        width = min(self.v("max_box_width_px"), (available - (count - 1) * gap) / count)
        if width < self.v("min_box_width_px"):
            raise NoFit(f"{count} boxes side by side would be {width:.0f} px wide, below the smallest box "
                        f"({self.v('min_box_width_px'):g} px)")
        return width


# ---------------------------------------------------------------- process

def process_variants(canvas: Canvas) -> list[int]:
    """Row counts worth trying: 1 row first, then more rows while each gives a different arrangement."""
    count = len(canvas.structure.order)
    rows = [r for r in range(1, int(canvas.v("max_rows")) + 1) if r <= count]
    return [r for r in rows if math.ceil(count / math.ceil(count / r)) == r]


def place_process(canvas: Canvas, rows: int) -> DiagramScene:
    """Steps left to right in `rows` rows. Return paths run below their row (or between two rows)."""
    s, c = canvas.structure, canvas
    count = len(s.order)
    per_row = math.ceil(count / rows)
    left, top, right, bottom = c.area()
    row_of = [i // per_row for i in range(count)]

    in_row_labels = [edge.label for i, edge in s.forward.items() if edge.label and row_of[i] == row_of[i + 1]]
    gap_x = max([c.v("gap_x_px")] + [c.measurer.width(t, c.label_pt) + 2 * c.v("text_gap_px") for t in in_row_labels])
    box_w = c.box_width(right - left, per_row, gap_x)
    lines = {node.id: c.node_lines(node, box_w) for node in s.order}
    box_h = c.step_height(s.order, box_w, lines)
    x0 = left + (right - left - (per_row * box_w + (per_row - 1) * gap_x)) / 2
    centre_x = [x0 + (i % per_row) * (box_w + gap_x) + box_w / 2 for i in range(count)]

    # Lanes: horizontal runs below each row. Nearest the row: return paths inside the row (shortest first,
    # so nested ones do not cross); then the line that carries on to the next row; then return paths from the next row.
    lanes: list[list[tuple[str, int, int, Edge]]] = [[] for _ in range(rows)]      # (kind, from index, to index, edge)
    for a, b, edge in sorted(s.back, key=lambda item: (item[0] - item[1], item[1])):
        if row_of[a] == row_of[b]:
            lanes[row_of[a]].append(("same", a, b, edge))
    for i, edge in sorted(s.forward.items()):
        if row_of[i] != row_of[i + 1]:
            lanes[row_of[i]].append(("wrap", i, i + 1, edge))
    for a, b, edge in sorted(s.back, key=lambda item: (item[0] - item[1], item[1])):
        if row_of[a] == row_of[b] + 1:
            lanes[row_of[b]].append(("up", a, b, edge))
        elif row_of[a] > row_of[b] + 1:
            raise NoFit(f"return path {edge.source} -> {edge.target} would cross a whole row of steps")

    stub = c.v("stub_px")
    labelled = any(edge.label for found in lanes for _kind, _a, _b, edge in found)
    lane_pitch = max(stub, (c.label_pitch + c.v("label_gap_px") if labelled else 0.0) + c.v("lane_gap_px"))
    band = [len(lanes[r]) * lane_pitch + (stub if r < rows - 1 else 0.0) for r in range(rows)]
    total = rows * box_h + sum(band)
    if total > bottom - top:
        raise NoFit(f"{rows} row(s) of steps with their return paths are {total:.0f} px tall, room is {bottom - top:.0f} px")
    row_top = [top + (bottom - top - total) / 2]
    for r in range(1, rows):
        row_top.append(row_top[-1] + box_h + band[r - 1])

    # Ports: where each routed line meets a box side. Lines leaving one side are spread out and ordered so
    # that they do not cross each other right at the box: leftward lines to the left, the nearest lane outermost.
    routed = []                                               # (kind, a, b, edge, lane y, side of a, side of b)
    ends: dict[tuple[int, str], list[tuple[float, float, int, str]]] = {}
    for r in range(rows):
        for k, (kind, a, b, edge) in enumerate(lanes[r]):
            lane_y = row_top[r] + box_h + (k + 1) * lane_pitch
            side_a, side_b = ("bottom", "bottom") if kind == "same" else ("bottom", "top") if kind == "wrap" else ("top", "bottom")
            routed.append((kind, a, b, edge, lane_y, side_a, side_b))
            for node, side, other, tag in ((a, side_a, b, "a"), (b, side_b, a, "b")):
                side_y = row_top[row_of[node]] + (box_h if side == "bottom" else 0.0)
                direction = (centre_x[other] > centre_x[node]) - (centre_x[other] < centre_x[node])
                ends.setdefault((node, side), []).append((direction, -direction * abs(lane_y - side_y), len(routed) - 1, tag))
    port_x: dict[tuple[int, str], float] = {}
    for (node, _side), found in ends.items():
        if (len(found) - 1) * c.v("port_gap_px") > box_w - 4 * NODE_STYLES["box"]["pad_x_px"]:
            raise NoFit(f"{len(found)} lines meet one side of step {s.order[node].id!r}: no room on a {box_w:.0f} px box")
        for k, (_direction, _near, line, tag) in enumerate(sorted(found)):
            port_x[(line, tag)] = centre_x[node] + (k - (len(found) - 1) / 2) * c.v("port_gap_px")

    where = {node.id: (centre_x[i] - box_w / 2, row_top[row_of[i]]) for i, node in enumerate(s.order)}
    nodes = [part for node in s.order
             for part in c.filled(node, *where[node.id], box_w, box_h, lines[node.id], c.text_rows(node, c.level_with(node, where), lines))]
    edges = []
    for i, edge in sorted(s.forward.items()):
        if row_of[i] == row_of[i + 1]:
            y = row_top[row_of[i]] + box_h / 2
            x_from, x_to = centre_x[i] + box_w / 2, centre_x[i + 1] - box_w / 2
            edges.append(c.edge(edge, [(x_from, y), (x_to, y)], c.label_above(edge, x_from, x_to, y)))
    for line, (_kind, a, b, edge, lane_y, side_a, side_b) in enumerate(routed):
        xa, xb = port_x[(line, "a")], port_x[(line, "b")]
        ya = row_top[row_of[a]] + (box_h if side_a == "bottom" else 0.0)
        yb = row_top[row_of[b]] + (box_h if side_b == "bottom" else 0.0)
        edges.append(c.edge(edge, [(xa, ya), (xa, lane_y), (xb, lane_y), (xb, yb)], c.label_above(edge, xa, xb, lane_y)))
    return c.scene(nodes, edges, [])


# ---------------------------------------------------------------- driver tree

def place_driver_tree(canvas: Canvas, _variant: int) -> DiagramScene:
    """Root at the left, branches to the right; a parent sits at the middle of its children."""
    s, c = canvas.structure, canvas
    left, top, right, bottom = c.area()
    gap_x = c.v("gap_x_px")
    box_w = c.box_width(right - left, s.depth, gap_x)
    lines = {node.id: c.node_lines(node, box_w) for node in s.spec.nodes}
    box_h = c.box_height(max(len(found) for found in lines.values()))
    x0 = left + (right - left - (s.depth * box_w + (s.depth - 1) * gap_x)) / 2

    centre_y: dict[str, float] = {}
    level: dict[str, int] = {}
    cursor = [0.0]
    last_leaf_parent: list[str | None] = [None]

    def walk(node: Node, depth: int, parent: str | None) -> None:
        level[node.id] = depth
        children = s.children[node.id]
        if not children:
            if centre_y:
                cursor[0] += c.v("sibling_gap_px") if parent == last_leaf_parent[0] else c.v("group_gap_px")
            centre_y[node.id] = cursor[0] + box_h / 2
            cursor[0] += box_h
            last_leaf_parent[0] = parent
            return
        for child in children:
            walk(child, depth + 1, node.id)
        centre_y[node.id] = (centre_y[children[0].id] + centre_y[children[-1].id]) / 2

    assert s.root is not None
    walk(s.root, 0, None)
    total = cursor[0]
    if total > bottom - top:
        raise NoFit(f"the branches are {total:.0f} px tall at {c.font_pt:g} pt, room is {bottom - top:.0f} px")
    shift = top + (bottom - top - total) / 2

    def box_left(node_id: str) -> float:
        return x0 + level[node_id] * (box_w + gap_x)

    nodes = [c.node(node, box_left(node.id), shift + centre_y[node.id] - box_h / 2, box_w, box_h, lines[node.id])
             for node in s.spec.nodes]
    edges, texts = [], []
    signs = c.layout.operators
    for parent in s.spec.nodes:
        children = s.children[parent.id]
        if not children:
            continue
        parent_right, parent_y = box_left(parent.id) + box_w, shift + centre_y[parent.id]
        trunk_x = parent_right + gap_x / 2
        for child in children:
            child_y = shift + centre_y[child.id]
            edges.append(c.edge(s.child_edges[child.id],
                                [(parent_right, parent_y), (trunk_x, parent_y), (trunk_x, child_y), (box_left(child.id), child_y)]))
        sign = signs[s.options.operators[parent.id]]
        for upper, lower in zip(children, children[1:]):          # the operator sign, between two neighbouring branches
            texts.append(c.text(sign, trunk_x + c.v("text_gap_px"), shift + (centre_y[upper.id] + centre_y[lower.id]) / 2,
                                "left", bold=True))
    return c.scene(nodes, edges, texts)


# ---------------------------------------------------------------- 2x2 matrix

def matrix_variants(canvas: Canvas) -> list[int]:
    return list(range(1, int(canvas.v("max_columns")) + 1))


def place_matrix(canvas: Canvas, columns: int) -> DiagramScene:
    """Four quadrants; the high ends of the criteria are at the top and at the right (research doc 11, DR-04)."""
    s, c = canvas.structure, canvas
    o = s.options
    left, top, right, bottom = c.area()
    gap, pitch = c.v("text_gap_px"), c.label_pitch
    width = c.measurer.width

    end_w = max(width(o.y_axis.high, c.label_pt), width(o.y_axis.low, c.label_pt))
    grid_left = left + end_w + gap
    grid_top = top + pitch + gap                                       # the vertical criterion's name sits above the grid
    x_texts = width(o.x_axis.low, c.label_pt) + width(o.x_axis.high, c.label_pt) + width(o.x_axis.label, c.label_pt, True)
    name_below = x_texts + 4 * gap > right - grid_left                  # no room on one line: the name goes on its own line
    grid_bottom = bottom - gap - pitch * (2 if name_below else 1)
    if width(o.y_axis.label, c.label_pt, True) > right - left:
        raise NoFit(f"axis name {o.y_axis.label!r} is wider than the picture")
    q_gap = c.v("quadrant_gap_px")
    q_w, q_h = (right - grid_left - q_gap) / 2, (grid_bottom - grid_top - q_gap) / 2
    pad_x, pad_y = NODE_STYLES["quadrant"]["pad_x_px"], NODE_STYLES["quadrant"]["pad_y_px"]
    item_gap = c.v("item_gap_px")
    item_w = (q_w - 2 * pad_x - (columns - 1) * item_gap) / columns
    if item_w < c.v("min_box_width_px"):
        raise NoFit(f"{columns} column(s) of items in a quadrant would be {item_w:.0f} px wide")
    lines = {node.id: c.node_lines(node, item_w) for node in s.spec.nodes}
    item_h = c.box_height(max(len(found) for found in lines.values()))
    items_top = pad_y + c.pitch + gap                                   # below the quadrant's name
    most_rows = max(math.ceil(len(items) / columns) for items in s.quadrants.values())
    need = items_top + most_rows * item_h + (most_rows - 1) * item_gap + pad_y
    if need > q_h:
        raise NoFit(f"a quadrant needs {need:.0f} px for {most_rows} row(s) of items at {c.font_pt:g} pt, it is {q_h:.0f} px tall")

    nodes, texts = [], []
    corners = {name: (grid_left + (q_w + q_gap if name.endswith("right") else 0.0),
                      grid_top + (q_h + q_gap if name.startswith("bottom") else 0.0)) for name in QUADRANTS}
    # All places first: the items of both quadrants of a row are read across, so their texts stand level.
    where = {node.id: (qx + pad_x + (k % columns) * (item_w + item_gap), qy + items_top + (k // columns) * (item_h + item_gap))
             for name, (qx, qy) in corners.items() for k, node in enumerate(s.quadrants[name])}
    for name, (qx, qy) in corners.items():
        nodes.append(c.helper(f"_quadrant_{name}", qx, qy, q_w, q_h, "quadrant"))
        title = o.quadrants[name].label
        if width(title, c.font_pt, True) > q_w - 2 * pad_x:
            raise NoFit(f"quadrant name {title!r} is wider than its quadrant at {c.font_pt:g} pt")
        texts.append(c.text(title, qx + pad_x, qy + pad_y + c.pitch / 2, "left", bold=True, size_pt=c.font_pt))
        for node in s.quadrants[name]:
            nodes += c.filled(node, *where[node.id], item_w, item_h, lines[node.id], c.text_rows(node, c.level_with(node, where), lines))
    texts.append(c.text(o.y_axis.label, left, top + pitch / 2, "left", bold=True))
    texts.append(c.text(o.y_axis.high, grid_left - gap, grid_top + pitch / 2, "right"))
    texts.append(c.text(o.y_axis.low, grid_left - gap, grid_bottom - pitch / 2, "right"))
    ends_y = grid_bottom + gap + pitch / 2
    texts.append(c.text(o.x_axis.low, grid_left, ends_y, "left"))
    texts.append(c.text(o.x_axis.high, right, ends_y, "right"))
    texts.append(c.text(o.x_axis.label, (grid_left + right) / 2, ends_y + (pitch if name_below else 0.0), "center", bold=True))
    return c.scene(nodes, [], texts)


# ---------------------------------------------------------------- timeline

_TICK_STEPS_MONTHS = (1, 3, 6, 12, 24, 60, 120, 240, 600, 1200)       # month, quarter, half year, 1-100 years


def _month_start(index: int) -> dt.date:
    return dt.date(index // 12, index % 12 + 1, 1)


def _time_axis(dates: list[dt.date], step: int) -> tuple[list[dt.date], bool]:
    """Tick dates every `step` months that enclose all dates; True when years alone label them."""
    first = (min(dates).year * 12 + min(dates).month - 1) // step * step
    last = (max(dates).year * 12 + max(dates).month - 1) // step * step + step
    return [_month_start(index) for index in range(first, last + 1, step)], step >= 12


def place_timeline(canvas: Canvas, _variant: int) -> DiagramScene:
    """Events on an evenly scaled time axis, their boxes by turns above and below it."""
    s, c = canvas.structure, canvas
    left, top, right, bottom = c.area()
    count = len(s.order)
    per_side = math.ceil(count / 2)
    box_gap = c.v("box_gap_px")
    box_w = c.box_width(right - left, per_side, box_gap)
    lines = {node.id: [s.options.dates[node.id]] + c.node_lines(node, box_w) for node in s.order}
    room = c.text_room(box_w)
    if any(c.measurer.width(found[0], c.font_pt) > room for found in lines.values()):
        raise NoFit(f"a date is wider than a {box_w:.0f} px box at {c.font_pt:g} pt")
    box_h = c.box_height(max(len(found) for found in lines.values()))
    marker, leader = c.v("marker_px"), c.v("leader_px")
    band_h = c.label_pitch + marker
    total = 2 * (box_h + leader) + band_h
    if total > bottom - top:
        raise NoFit(f"boxes above and below the time axis are {total:.0f} px tall at {c.font_pt:g} pt, room is {bottom - top:.0f} px")
    band_top = top + (bottom - top - total) / 2 + box_h + leader

    dates = [s.dates[node.id] for node in s.order]
    ticks, labels, inset = [], [], 0.0
    for step in _TICK_STEPS_MONTHS:
        ticks, years_only = _time_axis(dates, step)
        labels = [f"{tick.year:04d}" if years_only else f"{tick.year:04d}-{tick.month:02d}" for tick in ticks]
        widest = max(c.measurer.width(label, c.label_pt) for label in labels)
        inset = max(c.v("marker_inset_px"), widest / 2 + 1)
        spacing = (right - left - 2 * inset) / (len(ticks) - 1)
        if len(ticks) <= c.v("max_ticks") and spacing >= widest + 2 * c.v("text_gap_px"):
            break
    else:
        raise NoFit("the labels of the time axis do not fit")
    span = (ticks[-1] - ticks[0]).days

    def x_of(date: dt.date) -> float:
        return left + inset + (date - ticks[0]).days / span * (right - left - 2 * inset)

    nodes = [c.helper("_axis", left, band_top, right - left, band_h, "axis")]
    texts = [c.text(label, x_of(tick), band_top + band_h / 2) for tick, label in zip(ticks, labels)]
    keep_in = c.v("marker_inset_px")
    for side in (0, 1):                                              # 0 = above the axis, 1 = below
        events = [node for i, node in enumerate(s.order) if i % 2 == side]
        xs = [x_of(s.dates[node.id]) for node in events]
        lefts: list[float] = []
        for x in xs:                                                  # push right: stay in the picture, clear of the box before
            lefts.append(max(x - box_w / 2, left, x - box_w + keep_in, lefts[-1] + box_w + box_gap if lefts else left))
        for k in range(len(xs) - 1, -1, -1):                          # push back left: stay in the picture, clear of the box after
            limit = right - box_w if k == len(xs) - 1 else lefts[k + 1] - box_w - box_gap
            lefts[k] = min(lefts[k], limit, xs[k] - keep_in)
        for k, (node, x) in enumerate(zip(events, xs)):
            clear = k == 0 or lefts[k] >= lefts[k - 1] + box_w + box_gap - 1e-6
            if not (clear and lefts[k] >= left - 1e-6 and lefts[k] + box_w - keep_in >= x - 1e-6):
                raise NoFit(f"event {node.id!r} is too close in time to its neighbours to be labelled at {c.font_pt:g} pt")
            edge_y = band_top if side == 0 else band_top + band_h
            box_y = band_top - leader - box_h if side == 0 else band_top + band_h + leader
            nodes += c.filled(node, lefts[k], box_y, box_w, box_h, lines[node.id], c.text_rows(node, events, lines))
            nodes.append(c.helper(f"_marker_{node.id}", x - marker / 2, edge_y - marker / 2, marker, marker, "marker"))
            line_top = box_y + box_h if side == 0 else edge_y + marker / 2
            nodes.append(c.helper(f"_leader_{node.id}", x, line_top, 0.0, leader - marker / 2, "leader"))
    return c.scene(nodes, [], texts)


# ---------------------------------------------------------------- count flow

def place_count_flow(canvas: Canvas, _variant: int) -> DiagramScene:
    """Stages top to bottom; what is excluded between two stages leaves to the right (CONSORT style)."""
    s, c = canvas.structure, canvas
    left, top, right, bottom = c.area()
    any_excluded = any(s.excluded.values())
    branch_gap = c.v("branch_gap_px")
    widest, narrowest = c.v("max_box_width_px"), c.v("min_box_width_px")
    if any_excluded:
        main_w = min(widest, (right - left - branch_gap) * c.v("main_share"))
        side_w = min(widest, right - left - branch_gap - main_w)
        block_w = main_w + branch_gap + side_w
    else:
        main_w = side_w = block_w = min(widest, right - left)
    if min(main_w, side_w) < narrowest:
        raise NoFit(f"boxes would be {min(main_w, side_w):.0f} px wide, below the smallest box ({narrowest:g} px)")
    main_x = left + (right - left - block_w) / 2
    centre_x, side_x = main_x + main_w / 2, main_x + main_w + branch_gap

    stage_lines = {node.id: c.node_lines(node, main_w) for node in s.order}
    side_lines = {node.id: c.node_lines(node, side_w, "excluded") for found in s.excluded.values() for node, _edge in found}
    stage_h = c.box_height(max(len(found) for found in stage_lines.values()))
    side_h = c.box_height(max((len(found) for found in side_lines.values()), default=0), "excluded")
    stub, side_gap = c.v("stub_px"), c.v("excluded_gap_px")
    gaps = []
    for node in s.order[:-1]:
        hung = len(s.excluded[node.id])
        gaps.append(2 * stub + (hung * side_h + (hung - 1) * side_gap if hung else 0.0))
    total = len(s.order) * stage_h + sum(gaps)
    if total > bottom - top:
        raise NoFit(f"the stages and exclusion boxes are {total:.0f} px tall at {c.font_pt:g} pt, room is {bottom - top:.0f} px")

    nodes, edges = [], []
    y = top + (bottom - top - total) / 2
    for i, node in enumerate(s.order):
        nodes.append(c.node(node, main_x, y, main_w, stage_h, stage_lines[node.id]))
        if i == len(s.order) - 1:
            break
        stage_bottom = y + stage_h
        for k, (hung, edge) in enumerate(s.excluded[node.id]):
            box_y = stage_bottom + stub + k * (side_h + side_gap)
            nodes.append(c.node(hung, side_x, box_y, side_w, side_h, side_lines[hung.id], "excluded"))
            branch_y = box_y + side_h / 2
            edges.append(c.edge(edge, [(centre_x, stage_bottom), (centre_x, branch_y), (side_x, branch_y)]))
        y = stage_bottom + gaps[i]
        edges.append(c.edge(s.forward[i], [(centre_x, stage_bottom), (centre_x, y)]))
    return c.scene(nodes, edges, [])


# ---------------------------------------------------------------- the same items against a changing reference

_LEVELS = ("low", "middle", "high")
_SPACINGS = (1.0, 0.5, 2.0)          # even steps between the invented heights, or steps that shrink or grow


def _reference_height(heights: list[float], basis: list[int], at: float) -> float:
    """Height of the reference at a place: the level of one item, or the line through two."""
    a, b = basis[0], basis[-1]
    return heights[a] if a == b else heights[a] + (heights[b] - heights[a]) * (at - a) / (b - a)


def invented_heights(groups: list[str | None], views: list[tuple[list[int], list[int], int]]) -> tuple[list[float], float]:
    """Heights without a meaning, the same in every view, and the smallest distance shown (as a share of the drawn range).

    Of all orders of evenly or unevenly spaced heights, the one whose smallest distance to a reference is largest.
    Items the text puts on the same level get one height, a stated low, middle and high keep their order, and a judged
    item lies on the side of the reference that the text states. A distance below zero means that no heights do all this.
    """
    kinds = list(dict.fromkeys(group or f"item {i}" for i, group in enumerate(groups)))
    best: tuple[float, list[float]] = (-math.inf, [])
    for power, order in itertools.product(_SPACINGS, itertools.permutations(range(len(kinds)))):
        rank = dict(zip(kinds, order))
        stated = [rank[level] for level in _LEVELS if level in rank]
        if stated != sorted(stated):
            continue
        most = max(1, len(kinds) - 1)
        heights = [(rank[group or f"item {i}"] / most) ** power for i, group in enumerate(groups)]
        drawn, gaps = list(heights), []
        for basis, judged, side in views:
            for item in judged:
                level = _reference_height(heights, basis, item)
                drawn.append(level)
                gaps.append((heights[item] - level) * side if side else abs(heights[item] - level))
        score = round(min(gaps) / ((max(drawn) - min(drawn)) or 1.0), 6)
        if score > best[0]:
            best = (score, heights)
    return best[1], best[0]


def reference_change_variants(canvas: Canvas) -> list[tuple[int, bool]]:
    """(panels in a row, True = the word for the distance stands in a key above the drawings, not beside its line)."""
    count = len(canvas.structure.options.views)
    keyed = (False, True) if canvas.structure.options.gap else (False,)
    return [(columns, key) for columns in dict.fromkeys([count, math.ceil(count / 2), 1]) for key in keyed]


def place_reference_change(canvas: Canvas, variant: tuple[int, bool]) -> DiagramScene:
    """One panel per view: the same points in the same places; only the reference, and so the distance, changes."""
    s, c = canvas.structure, canvas
    columns, keyed = variant
    o, items = s.options, s.order
    left, top, right, bottom = c.area()
    gap = min(c.v("panel_gap_px"), (right - left) * c.v("panel_gap_share"))
    text_gap, point = c.v("text_gap_px"), c.v("point_px")
    rows = math.ceil(len(o.views) / columns)
    panel_w = (right - left - (columns - 1) * gap) / columns
    step = panel_w / len(items)
    index = {node.id: i for i, node in enumerate(items)}
    ways = [[([index[name] for name in sorted(view.basis, key=index.get)], [index[name] for name in view.judged], side)
             for view, side in zip(o.views, sides)] for sides in stated_sides(s.spec, o)]
    views, undirected = ways[0], ways[0] != ways[1]
    heights, smallest = max((invented_heights([node.group for node in items], way) for way in ways), key=lambda found: found[1])
    if smallest < c.v("min_gap_share"):
        raise NoFit("no positions agree with the stated levels and directions and still show a distance in every view")

    def wrapped(text: str | None, width: float, size: float, bold: bool = False) -> list[str]:
        found = c.measurer.wrap(text, width, size, bold) if text else []
        if len(found) > c.v("max_label_lines") or any(c.measurer.width(line, size, bold) > width for line in found):
            raise NoFit(f"{text!r} does not fit in {width:.0f} px at {size:g} pt")
        return found

    titles = [wrapped(view.label, panel_w, c.font_pt, True) for view in o.views]
    results = [wrapped(view.result, panel_w, c.font_pt, True) for view in o.views]
    names = [wrapped(node.label, step - 2 * NODE_STYLES["quiet"]["pad_x_px"], c.label_pt) for node in items]
    axis = c.words["no_scale"].replace("{axis}", o.axis.label) if o.axis and not undirected else None
    axis_lines = wrapped(axis, panel_w, c.label_pt)
    title_h = max(map(len, titles)) * c.pitch + text_gap
    axis_h = max(len(axis_lines), int(keyed)) * c.label_pitch + (text_gap if axis or keyed else 0.0)
    names_h = max(map(len, names)) * c.label_pitch + text_gap
    result_h = max(map(len, results)) * c.pitch + (text_gap if any(results) else 0.0)
    row_gap = c.pitch if rows > 1 else 0.0
    # The names of the axis and of the distance stand once, above the first row of drawings.
    plot_h = (bottom - top - axis_h - (rows - 1) * row_gap) / rows - title_h - names_h - result_h
    if plot_h < c.v("min_plot_height_px"):
        raise NoFit(f"{rows} row(s) of views leave {plot_h:.0f} px for each drawing at {c.font_pt:g} pt")

    # One vertical scale for all views, so that a point stands at the same place in each of them.
    overshoot = 0.25                                            # the line runs on a quarter step beyond its last point
    ends = []
    for basis, judged, _side in views:
        reached = [*basis, *judged] if len(basis) == 2 else range(len(items))
        ends.append((min(reached) - overshoot, max(reached) + overshoot))
    levels = [*heights, *(_reference_height(heights, basis, x) for (basis, *_), span in zip(views, ends) for x in span)]
    low, high = min(levels), max(levels)
    ends_h = point + 2 * text_gap                                # half a point and a little air at both ends
    least = min(abs(heights[i] - _reference_height(heights, basis, i)) for basis, judged, _side in views for i in judged) / (high - low)
    shortest = (min(plot_h, c.v("max_plot_height_px")) - ends_h) * least
    if shortest < c.v("min_gap_px"):
        raise NoFit(f"the smallest distance would be {shortest:.0f} px at {c.font_pt:g} pt, too short to be seen")
    # A blank line, not a mere gap, parts the last findings from the note under them, as far as the drawings can spare it.
    needed = max(c.v("min_plot_height_px"), c.v("min_gap_px") / least + ends_h)
    air = min(c.label_pitch - text_gap, rows * max(0.0, plot_h - needed)) if c.note else 0.0
    bottom -= air
    plot_h = min(plot_h - air / rows, c.v("max_plot_height_px"))
    inner = plot_h - ends_h
    row_h = title_h + plot_h + names_h + result_h
    first_top = top + (bottom - top - axis_h - rows * row_h - (rows - 1) * row_gap) / 2

    nodes, edges, texts = [], [], []
    for k, (view, (basis, judged, _side)) in enumerate(zip(o.views, views)):
        x0 = left + (k % columns) * (panel_w + gap)
        below_axis = axis_h if k < columns else 0.0
        y0 = first_top + (k // columns) * (row_h + row_gap) + axis_h - below_axis
        plot_top = y0 + title_h + below_axis

        def x_of(place: float) -> float:
            return x0 + (place + 0.5) * step

        def y_of(height: float) -> float:
            return plot_top + point / 2 + text_gap + (high - height) / (high - low) * inner

        texts += [c.text(line, x0, y0 + (i + 0.5) * c.pitch, "left", bold=True, size_pt=c.font_pt) for i, line in enumerate(titles[k])]
        if k == 0:
            texts += [c.text(line, x0, y0 + title_h + (i + 0.5) * c.label_pitch, "left") for i, line in enumerate(axis_lines)]
        nodes.append(c.helper(f"_side_{k + 1}", x0, plot_top, 0.0, plot_h, "leader"))
        nodes.append(c.helper(f"_floor_{k + 1}", x0, plot_top + plot_h, panel_w, 0.0, "leader"))
        a, b = ends[k]
        line = [(x_of(at), y_of(_reference_height(heights, basis, at))) for at in (a, b)]
        edges.append(PlacedEdge(source=items[basis[0]].id, target=items[basis[-1]].id, points=line, kind="reference"))
        for item in judged:
            ends_y = y_of(heights[item]), y_of(_reference_height(heights, basis, item))
            edges.append(PlacedEdge(source=items[item].id, target=items[item].id, points=[(x_of(item), y) for y in ends_y],
                                    kind="gap", dashed=True))
        for i, node in enumerate(items):
            style = "point" if i in basis else "point_judged" if i in judged else "marker"
            nodes.append(c.helper(f"_point_{k + 1}_{node.id}", x_of(i) - point / 2, y_of(heights[i]) - point / 2, point, point, style))
            nodes.append(PlacedNode(id=node.id if k == 0 else f"_name_{k + 1}_{node.id}", x=x0 + i * step, y=plot_top + plot_h + text_gap,
                                    width=step, height=len(names[i]) * c.label_pitch, lines=names[i], font_size_pt=c.label_pt, style="quiet"))
        if o.gap and k == 0 and not keyed:
            texts += _gap_label(c, edges, nodes, k + 1, x0, panel_w, plot_top, plot_h)
        elif o.gap and k == 0:                                   # the row of the axis name is empty above the other panels
            x = x0 + max([0.0] + [c.measurer.width(line, c.label_pt) + 4 * text_gap for line in axis_lines])
            y, sample = y0 + title_h + c.label_pitch / 2, 2 * point
            if x + sample + text_gap + c.measurer.width(o.gap.label, c.label_pt, True) > (right if columns > 1 else x0 + panel_w):
                raise NoFit(f"no room for {o.gap.label!r} above the drawings at {c.label_pt:g} pt")
            first = items[judged[0]].id
            edges.append(PlacedEdge(source=first, target=first, points=[(x, y), (x + sample, y)], kind="gap", dashed=True))
            texts.append(c.text(o.gap.label, x + sample + text_gap, y, "left", bold=True))
        if results[k]:
            nodes.append(PlacedNode(id=f"_result_{k + 1}", x=x0, y=plot_top + plot_h + names_h + text_gap, width=panel_w,
                                    height=len(results[k]) * c.pitch, lines=results[k], font_size_pt=c.font_pt, style="finding"))
    return c.scene(nodes, edges, texts)


def _gap_label(c: Canvas, edges: list[PlacedEdge], nodes: list[PlacedNode], view: int, x0: float, width: float,
               plot_top: float, plot_h: float) -> list[PlacedText]:
    """The word for the distance, beside the first dashed line where it touches nothing."""
    text = c.structure.options.gap.label
    need, half = c.measurer.width(text, c.label_pt, True), c.label_pitch / 2
    points = [node for node in nodes if node.id.startswith(f"_point_{view}_")]
    reference = next(edge.points for edge in edges if edge.kind == "reference")
    gaps = [edge.points for edge in edges if edge.kind == "gap"]

    def free(x: float, y: float) -> bool:
        if x < x0 + 2 or x + need > x0 + width or y - half < plot_top or y + half > plot_top + plot_h:
            return False
        air = c.v("label_gap_px")
        if any(p.x - air < x + need and x < p.x + p.width + air and p.y < y + half and y - half < p.y + p.height for p in points):
            return False
        if any(x - 2 < g[0][0] < x + need + 2 and min(g[0][1], g[1][1]) < y + half and y - half < max(g[0][1], g[1][1]) for g in gaps):
            return False
        (xa, ya), (xb, yb) = reference
        over = [ya + (yb - ya) * (at - xa) / (xb - xa) for at in (max(x, xa), min(x + need, xb))]
        return max(x, xa) >= min(x + need, xb) or max(over) < y - half or min(over) > y + half

    clear = c.v("text_gap_px") + 2
    for (x, ya), (_x, yb) in gaps:
        for share in (0.5, 0.35, 0.65, 0.2, 0.8):
            y = ya + (yb - ya) * share
            for at in (x + clear, x - clear - need):
                if free(at, y):
                    return [c.text(text, at, y, "left", bold=True)]
    raise NoFit(f"no free place for {text!r} beside the distance it names at {c.label_pt:g} pt")


# ---------------------------------------------------------------- ways that part from a shared start

def alternatives_variants(canvas: Canvas) -> list[str]:
    """Lanes as rows, read from left to right; in a narrow picture as columns, read downwards."""
    return ["rows", "columns"]


def _same_unknown(s: Structure) -> list[str]:
    """The last steps of all lanes when every way ends in the same thing that is not there: a reader needs to see it once."""
    ends = [steps[-1] for steps in s.lanes.values()]
    same = len({normalise(node.label, load_grounding()) for node in ends}) == 1
    if not same or any(len(steps) < 2 for steps in s.lanes.values()) or any(n.id not in s.missing or n.id in s.options.marks for n in ends):
        return []
    return [node.id for node in ends]


def _header_width(c: Canvas, lane, with_status: bool) -> float:
    icon, gap = c.v("icon_px") * 0.7 + c.v("text_gap_px") if lane.id in c.structure.icons else 0.0, c.v("text_gap_px")
    badge = c.measurer.width(c.words[f"status_{lane.status}"], c.label_pt, True) + 2 * NODE_STYLES["status_recorded"]["pad_x_px"] + 2 if lane.status else 0.0
    return icon + c.measurer.width(lane.label, c.font_pt, True) + (3 * gap + badge if with_status and badge else 0.0)


def _lane_header(c: Canvas, lane, x: float, y: float, width: float, indent: float | None, below: bool,
                 names_w: float = 0.0) -> tuple[list[PlacedNode], list[PlacedText]]:
    """Pictogram, name and status of a lane on one line, or the status `below` the name where a column is too narrow for that.
    The line starts `indent` from the lane's left edge (None = it is centred); the status stands clear of `names_w`, the
    room that the names of all lanes take."""
    nodes, texts = [], []
    icon, side, gap = c.structure.icons.get(lane.id), c.v("icon_px") * 0.7, c.v("text_gap_px")
    name_w = c.measurer.width(lane.label, c.font_pt, True)
    badge = c.words[f"status_{lane.status}"] if lane.status else ""
    look = NODE_STYLES["status_recorded"]
    badge_w = c.measurer.width(badge, c.label_pt, True) + 2 * look["pad_x_px"] + 2 if badge else 0.0
    badge_h = c.label_pitch + 2 * look["pad_y_px"]
    line_w = _header_width(c, lane, not below)
    if max(line_w, badge_w) > width:
        raise NoFit(f"the name and status of lane {lane.label!r} are wider than its {width:.0f} px")
    at = start = x + ((width - line_w) / 2 if indent is None else indent)
    line_h = max(c.pitch, side if icon else 0.0, 0.0 if below else badge_h)
    middle = y + line_h / 2
    if icon:
        nodes.append(c.helper(f"_icon_{lane.id}", at, middle - side / 2, side, side, ICON_PREFIX + icon))
        at += side + gap
    texts.append(c.text(lane.label, at, middle, "left", bold=True, size_pt=c.font_pt))
    if badge:
        bx = x + (width - badge_w) / 2 if below else max(at + name_w, start + names_w) + 3 * gap
        by = y + line_h + gap if below else middle - badge_h / 2
        nodes.append(PlacedNode(id=f"_status_{lane.id}", x=bx, y=by, width=badge_w, height=badge_h, lines=[badge],
                                font_size_pt=c.label_pt, style=f"status_{lane.status}"))
    return nodes, texts


def _marks_key(c: Canvas, left: float, right: float, y: float) -> tuple[list[PlacedNode], list[PlacedText]]:
    """What a filled, a half filled and an empty mark mean; only the ones that are drawn."""
    found = c.structure.options.marks.values()
    kinds = [("used", any(m.used for m in found)), ("maybe", any(m.maybe for m in found)),
             ("unused", any(m.used + m.maybe < m.total for m in found))]
    size, gap, x = c.v("mark_px"), c.v("text_gap_px"), left
    nodes, texts = [], []
    for kind, drawn in kinds:
        if drawn:
            word = c.words[f"marks_{kind}"]
            nodes.append(c.helper(f"_key_{kind}", x, y - size / 2, size, size, f"mark_{kind}"))
            texts.append(c.text(word, x + size + gap, y, "left"))
            x += size + gap + c.measurer.width(word, c.label_pt) + 3 * gap
    if x > right:
        raise NoFit("the key of the marks is wider than the picture")
    return nodes, texts


def place_alternatives(canvas: Canvas, direction: str) -> DiagramScene:
    """The shared start once, then one lane per way; steps that are not there stay as empty dashed places."""
    s, c = canvas.structure, canvas
    left, top, right, bottom = c.area()
    lanes, shared, rows = s.options.lanes, len(s.order), direction == "rows"
    gap, lane_gap, stub, text_gap = c.v("gap_x_px"), c.v("lane_gap_px"), c.v("stub_px"), c.v("text_gap_px")
    longest = max(len(steps) for steps in s.lanes.values())
    nodes, edges, texts = [], [], []
    if s.options.marks:
        nodes, texts = _marks_key(c, left, right, bottom - c.label_pitch / 2)
        bottom -= c.label_pitch + 2 * text_gap

    badge_h = c.label_pitch + 2 * NODE_STYLES["status_recorded"]["pad_y_px"] if any(lane.status for lane in lanes) else 0.0
    line_h = max(c.pitch, c.v("icon_px") * 0.7 if any(lane.id in s.icons for lane in lanes) else 0.0)
    every = list(s.spec.nodes)
    full_w, only_name_w = ([_header_width(c, lane, status) for lane in lanes] for status in (True, False))
    indent = None
    if rows:
        head_h = max(line_h, badge_h) + text_gap
        box_w = c.box_width(right - left, shared + longest, gap)
    else:
        box_w = c.box_width(right - left, len(lanes), lane_gap)
        below = bool(badge_h) and max(full_w) > box_w
        # Beside a status the names start at one place in every column: the longest is centred under the line that comes
        # down to it, and moves to the left only as far as the status needs.
        if badge_h and not below:
            indent = min((box_w - max(only_name_w)) / 2, box_w - max(full_w))
        head_h = (line_h + badge_h + text_gap if below else max(line_h, badge_h)) + text_gap
    unknown = [] if rows else _same_unknown(s)                   # drawn once, below all columns
    if unknown:
        every = [node for node in every if node.id not in unknown[1:]]
    width = len(lanes) * box_w + (len(lanes) - 1) * lane_gap     # of the columns together
    wide = {node.id: width if node.id in unknown else box_w for node in every}
    lines = {node.id: c.node_lines(node, wide[node.id]) for node in every}
    box_h = c.step_height(every, box_w, lines) if rows else 0.0
    tall = {node.id: box_h for node in every}
    where: dict[str, tuple[float, float]] = {}

    if rows:
        lane_h = head_h + box_h
        spare = bottom - top - len(lanes) * lane_h - (len(lanes) - 1) * lane_gap
        if spare < 0:
            raise NoFit(f"{len(lanes)} lanes are {bottom - top - spare:.0f} px tall at {c.font_pt:g} pt, room is {bottom - top:.0f} px")
        box_h += min(spare / len(lanes) / 2, box_h * 0.5)       # some of the spare room into the boxes, the rest between lanes
        lane_h = head_h + box_h
        between = min((bottom - top - len(lanes) * lane_h) / max(1, len(lanes) - 1), 3 * lane_gap)
        y0 = top + (bottom - top - len(lanes) * lane_h - (len(lanes) - 1) * between) / 2
        columns = shared + longest
        gap = min(3 * gap, (right - left - columns * box_w) / max(1, columns - 1))
        x0 = left + (right - left - columns * box_w - (columns - 1) * gap) / 2
        middle = y0 + (len(lanes) * lane_h + (len(lanes) - 1) * between) / 2
        if len(lanes) % 2:                                       # level with the middle lane, so that its line runs straight
            middle = y0 + (len(lanes) // 2) * (lane_h + between) + head_h + box_h / 2
        for i, node in enumerate(s.order):
            where[node.id] = (x0 + i * (box_w + gap), middle - box_h / 2)
        x = x0 + shared * (box_w + gap)
        lane_w = x0 + columns * box_w + (columns - 1) * gap - x
        names_w = max(only_name_w)                              # the statuses stand in one column where the lane is wide enough
        if names_w + max(full - name_w for full, name_w in zip(full_w, only_name_w)) > lane_w:
            names_w = 0.0
        for k, lane in enumerate(lanes):
            y = y0 + k * (lane_h + between)
            made = _lane_header(c, lane, x, y, lane_w, 0.0, False, names_w)
            nodes, texts = nodes + made[0], texts + made[1]
            for i, node in enumerate(s.lanes[lane.id]):
                where[node.id] = (x + i * (box_w + gap), y + head_h)
    else:
        # Boxes of one kind are equally tall: what all start from, what is done, what is not there.
        shared_ids, rise = {node.id for node in s.order}, 2 * stub
        kinds = [[n for n in every if (n.id in shared_ids, n.id in s.missing) == kind] for kind in ((True, False), (False, False), (False, True))]
        heights = [c.step_height(kind, box_w, lines) if kind else 0.0 for kind in kinds]
        tall = {node.id: height for kind, height in zip(kinds, heights) for node in kind}
        columns = [[node for node in steps if node.id not in unknown] for steps in s.lanes.values()]
        lanes_h = head_h + max(sum(tall[n.id] for n in steps) + (len(steps) - 1) * rise for steps in columns)
        total = shared * (heights[0] + rise) + (stub if shared else 0.0) + lanes_h + (rise + heights[2] if unknown else 0.0)
        spare = bottom - top - total
        if spare < 0:
            raise NoFit(f"lanes side by side are {total:.0f} px tall at {c.font_pt:g} pt, room is {bottom - top:.0f} px")
        y = top + spare / 2
        x0 = left + (right - left - width) / 2
        for node in s.order:
            where[node.id] = (x0 + (width - box_w) / 2, y)
            y += tall[node.id] + rise
        y += stub if shared else 0.0
        for k, (lane, steps) in enumerate(zip(lanes, columns)):
            x, step_y = x0 + k * (box_w + lane_gap), y + head_h
            made = _lane_header(c, lane, x, y, box_w, indent, below)
            nodes, texts = nodes + made[0], texts + made[1]
            for node in steps:
                where[node.id] = (x, step_y)
                step_y += tall[node.id] + rise
        lane_top = y
        if unknown:
            where[unknown[0]] = (x0, y + lanes_h + rise)

    for node in every:
        nodes += c.filled(node, *where[node.id], wide[node.id], tall[node.id], lines[node.id],
                          c.text_rows(node, c.level_with(node, where), lines))
    fork = s.order[-1].id if s.order else None
    untested = {steps[0].id for lane, steps in zip(lanes, s.lanes.values()) if lane.status == "untested"}
    for edge in s.spec.edges:
        if edge.target in unknown:
            edge = edge.model_copy(update={"target": unknown[0]})
        (xa, ya), (xb, yb) = where[edge.source], where[edge.target]
        first = edge.source == fork and edge.target not in {node.id for node in s.order}
        if edge.target in unknown:
            points = [(xa + box_w / 2, ya + tall[edge.source]), (xa + box_w / 2, yb)]
        elif rows:
            start, end = (xa + box_w, ya + box_h / 2), (xb, yb + box_h / 2)
            turn = (start[0] + end[0]) / 2
            points = [start, (turn, start[1]), (turn, end[1]), end] if abs(start[1] - end[1]) > 0.5 else [start, (end[0], start[1])]
        else:
            start, end = (xa + box_w / 2, ya + tall[edge.source]), (xb + box_w / 2, (lane_top - text_gap) if first else yb)
            turn = start[1] + stub
            points = [start, (start[0], turn), (end[0], turn), end] if abs(start[0] - end[0]) > 0.5 else [start, (start[0], end[1])]
        placed = c.edge(edge, points)
        placed.dashed = placed.dashed or edge.target in untested
        edges.append(placed)
    return c.scene(nodes, edges, texts)


# template -> (function that lists the variants to try, function that places one variant)
TEMPLATES = {
    "process": (process_variants, place_process),
    "driver_tree": (lambda canvas: [0], place_driver_tree),
    "matrix_2x2": (matrix_variants, place_matrix),
    "timeline": (lambda canvas: [0], place_timeline),
    "count_flow": (lambda canvas: [0], place_count_flow),
    "reference_change": (reference_change_variants, place_reference_change),
    "alternatives": (alternatives_variants, place_alternatives),
}
