"""Structure -> DiagramScene: places a checked structure into its picture, or says why it cannot.

Procedure (research doc 12, section 2.2: "do not shrink to fit, place again"):

    1. element limits of the template (registry/diagrams/layout.yaml) - above a limit nothing is drawn
    2. for each text size from body (flows and trees) or chart_text down to chart_text_min, and each variant of
       the template (rows of a process, columns of a 2x2): place, then measure the result
    3. a placement counts only when the measurements find no overlap, no overflowing text, nothing
       outside the picture, no line across a box and no more bends or crossings than allowed
    4. of the placements that count, take the one with the fewest line crossings, then the largest
       text, then the simplest variant

Text is never shrunk below chart_text_min and never cut, and no element is dropped: when
nothing fits, LayoutError says so and the diagram is not drawn. The same input always gives
the same scene: there is no randomness and no dependence on time or order of execution.
"""

from __future__ import annotations

from dataclasses import replace
from typing import get_args

from .. import config
from ..render.textfit import line_breaks
from ..specs import DiagramScene, SpecError
from .measure import TextMeasurer
from .registry import load_grounding, load_layout, wording
from .scenecheck import SceneMetrics, measure_scene
from .structure import LaneStatus, Structure
from .templates import TEMPLATES, Canvas, NoFit


class LayoutError(SpecError):
    """The diagram is above its template's limits or does not fit its picture. Nothing is drawn."""


def check_limits(structure: Structure) -> None:
    """Element counts against the template's limits (research doc 11 check G7). Raises LayoutError naming each limit broken."""
    spec, layout = structure.spec, load_layout()
    counts = {
        "process": {"max_nodes": len(structure.order), "max_back_edges": len(structure.back)},
        "driver_tree": {"max_nodes": len(spec.nodes), "max_depth": structure.depth},
        "matrix_2x2": {"max_nodes": len(spec.nodes)},
        "timeline": {"max_nodes": len(spec.nodes)},
        "count_flow": {"max_nodes": len(spec.nodes), "max_stages": len(structure.order),
                       "max_excluded": sum(len(found) for found in structure.excluded.values())},
        "reference_change": {"max_nodes": len(spec.nodes), "max_views": len(getattr(structure.options, "views", []))},
        "alternatives": {"max_nodes": len(spec.nodes), "max_lanes": len(structure.lanes)},
    }[spec.template]
    broken = []
    for name, count in counts.items():
        limit = layout.source_of(spec.template, name)
        if count > limit.value:
            what = name.removeprefix("max_").replace("_", " ")
            broken.append(f"{count} {what}, the limit is {limit.value:g} "
                          f"({'proposed value; ' if limit.proposed else ''}{limit.source})")
    if broken:
        raise LayoutError(
            f"diagram {spec.id!r} ({spec.template}) has more elements than the template's limit and is not drawn:\n"
            + "\n".join(f"  - {item}" for item in broken)
            + "\n  Group the elements, split the diagram, or use a table (research doc 11, DR-21)."
        )


def _text_sizes(style: dict, step: float) -> list[float]:
    largest, smallest = float(style["font_size_pt"]), float(style["font_size_min_pt"])
    sizes, size = [], largest
    while size > smallest + 1e-9:
        sizes.append(size)
        size -= step
    return sizes + [smallest]


def _fill_flow(scene, canvas):
    """Use spare room for the flow and its connectors, preserving all ports and labels."""
    if scene.template not in ("process", "count_flow", "driver_tree"):
        return
    left, top, right, bottom = canvas.area()
    points = [p for edge in scene.edges for p in edge.points]
    xs = [v for n in scene.nodes for v in (n.x, n.x + n.width)] + [x for x, _ in points]
    ys = [v for n in scene.nodes for v in (n.y, n.y + n.height)] + [y for _, y in points]
    # Keep room around the diagram equal to one text line, in addition to the template margin.
    def stretch(values, start, end):
        lo, hi = min(values), max(values)
        scale = max(1, (end - start - 2 * canvas.pitch) / (hi - lo))
        return scale, lambda x: (x - (lo + hi) / 2) * scale + (start + end) / 2

    sx, x = stretch(xs, left, right)
    sy, y = stretch(ys, top, bottom)
    # What stands inside a box of its own keeps its size and its distances; only the box grows.
    boxes = {n.id.removeprefix("_box_"): n for n in scene.nodes if n.id.startswith("_box_")}
    inside = [(n, boxes[name]) for n in scene.nodes if (name := n.id.removeprefix("_icon_").removeprefix("_body_")) in boxes]
    offsets = [(n.y + n.height / 2 - box.y - box.height / 2, n.height) for n, box in inside]
    for node in scene.nodes:
        node.x, node.y = x(node.x), y(node.y)
        node.width *= sx
        node.height *= sy
    for (node, box), (below, height) in zip(inside, offsets):
        node.height = height
        node.y = box.y + box.height / 2 + below - height / 2
    for edge in scene.edges:
        edge.points = [(x(a), y(b)) for a, b in edge.points]
        if edge.label_xy:
            a, b = edge.label_xy
            edge.label_xy = x(a), y(b)
    for text in scene.texts:
        if text.text not in canvas.note_lines:
            text.x, text.y = x(text.x), y(text.y)


def layout_diagram(structure: Structure, style: dict, *, value_lines: dict[str, str] | None = None,
                   language: str = "en") -> DiagramScene:
    """Place the structure in a picture of `structure.spec.size`. Raises LayoutError when it cannot be drawn."""
    spec, layout = structure.spec, load_layout()
    check_limits(structure)
    breaks = line_breaks(language)
    measurer = TextMeasurer(style, breaks["break_unit"], breaks["glue_units"])
    label_pt = float(style["font_size_min_pt"])
    dashed = load_grounding().claim_status.dashed
    note = wording(language, "hypothesis_note") if any(edge.claim_status in dashed for edge in spec.edges) else None
    if spec.template == "reference_change":
        note = wording(language, "illustration_note")
    words = {"missing": wording(language, "missing"), "no_scale": wording(language, "no_scale"),
             **{f"status_{name}": wording(language, "status", name) for name in get_args(LaneStatus)},
             **{f"marks_{name}": wording(language, "marks", name) for name in ("used", "maybe", "unused")}}
    variants_of, place = TEMPLATES[spec.template]
    most_crossings, most_bends = layout.get(spec.template, "max_crossings"), layout.get(spec.template, "max_bends")

    found: list[tuple[tuple[int, float, int], DiagramScene]] = []
    last_reasons: list[str] = []
    if spec.template not in ("matrix_2x2", "timeline"):
        style = dict(style, font_size_pt=max(style["font_size_pt"], config.font_size("body")))
    for font_pt in _text_sizes(style, layout.get(spec.template, "font_step_pt")):
        canvas = Canvas(structure=structure, layout=layout, measurer=measurer, font_pt=font_pt, label_pt=label_pt,
                        value_lines=value_lines or {}, note=note, words=words)
        last_reasons = []
        for order, variant in enumerate(variants_of(canvas)):
            try:
                scene = place(canvas, variant)
                _fill_flow(scene, canvas)
            except NoFit as exc:
                last_reasons.append(str(exc))
                continue
            metrics = measure_scene(scene, measurer, label_pt)
            reasons = _reasons_not_to_draw(metrics, most_crossings, most_bends)
            if reasons:
                last_reasons.extend(reasons)
                continue
            if metrics.crossings == 0:
                return scene                    # nothing later can be better: larger text and simpler variants come first
            found.append(((metrics.crossings, -font_pt, order), scene))
    if found:
        return min(found, key=lambda item: item[0])[1]
    if structure.icons:                         # a pictogram is an aid: it must not cost the reader the drawing
        return layout_diagram(replace(structure, icons={}), style, value_lines=value_lines, language=language)
    raise LayoutError(
        f"diagram {spec.id!r} ({spec.template}, {len(spec.nodes)} nodes, {len(spec.edges)} lines) does not fit a "
        f"{spec.size.width}x{spec.size.height} px picture with text of {style['font_size_min_pt']:g} pt or larger, "
        "so it is not drawn: it has more elements, or longer labels, than this template can place at this size.\n"
        f"  At {style['font_size_min_pt']:g} pt:\n" + "\n".join(f"  - {reason}" for reason in dict.fromkeys(last_reasons))
        + "\n  Shorten the labels, group the elements or split the diagram (research doc 11, DR-21 and DR-33)."
    )


def _reasons_not_to_draw(metrics: SceneMetrics, most_crossings: float, most_bends: float) -> list[str]:
    reasons = metrics.defects()
    if metrics.crossings > most_crossings:
        reasons.append(f"{metrics.crossings} line crossings, more than {most_crossings:g}")
    if metrics.max_bends > most_bends:
        reasons.append(f"a line with {metrics.max_bends} bends, more than {most_bends:g}")
    return reasons
