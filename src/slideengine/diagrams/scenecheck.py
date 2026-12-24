"""Measurements on a placed diagram: overlaps, overflowing text, lines across boxes, crossings, bends.

Works on the DiagramScene alone (the coordinates that go to the xlsx sheets), so the same
numbers can be taken of any scene, whoever placed it. Research doc 11 section 6.3 (checks
G21, G22, G23, G26), check G10; doc 13 section 7.1 step D7 (geometry checks by algorithm).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..draw.diagram import node_look
from ..specs import DiagramScene, PlacedNode
from .measure import TextMeasurer

_EPS = 0.01                 # float rounding only
Rect = tuple[float, float, float, float]            # left, top, right, bottom
Segment = tuple[tuple[float, float], tuple[float, float]]


@dataclass
class SceneMetrics:
    node_overlaps: list[str] = field(default_factory=list)        # "a / b": two solid boxes overlap
    text_overflows: list[str] = field(default_factory=list)       # text wider or taller than its box
    outside_picture: list[str] = field(default_factory=list)      # anything reaching beyond the picture
    lines_across_nodes: list[str] = field(default_factory=list)   # "a->b across c"
    label_collisions: list[str] = field(default_factory=list)     # a label or free text on a box, a line or another text
    crossings: int = 0                                            # pairs of line segments of different lines that cross
    max_bends: int = 0                                            # most bends in one line

    def defects(self) -> list[str]:
        """Everything that must be zero for a diagram to be drawn."""
        return ([f"boxes overlap: {item}" for item in self.node_overlaps]
                + [f"text overflows: {item}" for item in self.text_overflows]
                + [f"outside the picture: {item}" for item in self.outside_picture]
                + [f"line across a box: {item}" for item in self.lines_across_nodes]
                + [f"text collides: {item}" for item in self.label_collisions])


def _rect(node: PlacedNode) -> Rect:
    return (node.x, node.y, node.x + node.width, node.y + node.height)


def _overlap(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] - _EPS and b[0] < a[2] - _EPS and a[1] < b[3] - _EPS and b[1] < a[3] - _EPS


def _inside(inner: Rect, outer: Rect) -> bool:
    return (inner[0] >= outer[0] - _EPS and inner[1] >= outer[1] - _EPS
            and inner[2] <= outer[2] + _EPS and inner[3] <= outer[3] + _EPS)


def _segment_hits_rect(segment: Segment, rect: Rect) -> bool:
    """True when the segment passes through the inside of the rectangle (touching its border does not count)."""
    (x0, y0), (x1, y1) = segment
    left, top, right, bottom = rect[0] + _EPS, rect[1] + _EPS, rect[2] - _EPS, rect[3] - _EPS
    if left >= right or top >= bottom:
        return False
    t0, t1 = 0.0, 1.0
    dx, dy = x1 - x0, y1 - y0
    for p, q in ((-dx, x0 - left), (dx, right - x0), (-dy, y0 - top), (dy, bottom - y0)):     # Liang-Barsky clipping
        if p == 0:
            if q <= 0:
                return False
        else:
            t = q / p
            if p < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    return t0 < t1


def _cross(a: Segment, b: Segment) -> bool:
    """True when the two segments cross at a point inside both (shared ends and overlaps along a line do not count)."""
    def side(p, q, r) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    d1, d2 = side(b[0], b[1], a[0]), side(b[0], b[1], a[1])
    d3, d4 = side(a[0], a[1], b[0]), side(a[0], a[1], b[1])
    return d1 * d2 < -_EPS and d3 * d4 < -_EPS


def _segments(points: list[tuple[float, float]]) -> list[Segment]:
    return [(points[i], points[i + 1]) for i in range(len(points) - 1) if points[i] != points[i + 1]]


def _bends(points: list[tuple[float, float]]) -> int:
    count = 0
    segments = _segments(points)
    for (a0, a1), (b0, b1) in zip(segments, segments[1:]):
        if abs((a1[0] - a0[0]) * (b1[1] - b0[1]) - (a1[1] - a0[1]) * (b1[0] - b0[0])) > _EPS:
            count += 1
    return count


def text_rect(x: float, y_middle: float, width: float, height: float, align: str = "center") -> Rect:
    left = {"left": x, "center": x - width / 2, "right": x - width}[align]
    return (left, y_middle - height / 2, left + width, y_middle + height / 2)


def measure_scene(scene: DiagramScene, measurer: TextMeasurer, label_size_pt: float) -> SceneMetrics:
    """Take all measurements of a placed diagram. `label_size_pt` is the size line labels are drawn at."""
    metrics = SceneMetrics()
    picture: Rect = (0.0, 0.0, float(scene.size.width), float(scene.size.height))
    solid = [node for node in scene.nodes if node_look(node.style)["solid"]]

    for i, a in enumerate(solid):
        for b in solid[i + 1:]:
            if _overlap(_rect(a), _rect(b)):
                metrics.node_overlaps.append(f"{a.id} / {b.id}")

    for node in scene.nodes:
        if not _inside(_rect(node), picture):
            metrics.outside_picture.append(f"node {node.id}")
        look = node_look(node.style)
        room = node.width - 2 * look["pad_x_px"]
        for line in node.lines:
            width = measurer.width(line, node.font_size_pt, look.get("bold", False))
            if width > room + _EPS:
                metrics.text_overflows.append(f"node {node.id}: line {line!r} is {width:.1f} px wide, room is {room:.1f} px")
        tall = len(node.lines) * measurer.pitch(node.font_size_pt)
        if node.lines and tall > node.height + _EPS:
            metrics.text_overflows.append(f"node {node.id}: {len(node.lines)} lines are {tall:.1f} px tall, box is {node.height:.1f} px")

    texts: list[tuple[str, Rect]] = []
    for text in scene.texts:
        rect = text_rect(text.x, text.y, measurer.width(text.text, text.font_size_pt, text.bold),
                         measurer.pitch(text.font_size_pt), text.align)
        texts.append((f"text {text.text!r}", rect))
    lines = [(f"{edge.source}->{edge.target}", _segments(edge.points)) for edge in scene.edges]
    for edge in scene.edges:
        name = f"{edge.source}->{edge.target}"
        metrics.max_bends = max(metrics.max_bends, _bends(edge.points))
        if any(not _inside((x, y, x, y), picture) for x, y in edge.points):
            metrics.outside_picture.append(f"line {name}")
        if edge.label and edge.label_xy:
            texts.append((f"label {edge.label!r} of {name}", text_rect(
                edge.label_xy[0], edge.label_xy[1], measurer.width(edge.label, label_size_pt), measurer.pitch(label_size_pt))))

    for name, segments in lines:
        for node in solid:
            if any(_segment_hits_rect(segment, _rect(node)) for segment in segments):
                metrics.lines_across_nodes.append(f"{name} across {node.id}")
    for i, (_name_a, segments_a) in enumerate(lines):
        for _name_b, segments_b in lines[i + 1:]:
            metrics.crossings += sum(_cross(a, b) for a in segments_a for b in segments_b)

    for i, (name, rect) in enumerate(texts):
        if not _inside(rect, picture):
            metrics.outside_picture.append(name)
        for node in solid:
            if _overlap(rect, _rect(node)):
                metrics.label_collisions.append(f"{name} on box {node.id}")
        for line_name, segments in lines:
            if any(_segment_hits_rect(segment, rect) for segment in segments):
                metrics.label_collisions.append(f"{name} on line {line_name}")
        for other_name, other in texts[i + 1:]:
            if _overlap(rect, other):
                metrics.label_collisions.append(f"{name} on {other_name}")
    return metrics
