"""Three-format comparison: is the deck the same in html, pdf and pptx?

For every slide the html is screenshotted, the pdf page is rendered, and
PowerPoint itself draws the pptx slide. The three pictures are set side by
side (record/compare/slide_XX.png, and all slides on record/compare/sheet.png)
and measured; the numbers go to record/compare.json:

  a. picture differences   html vs pdf pixels; picture areas html/pdf/pptx; text ink edges
  b. positions             deck spec boxes vs shapes inside the pptx file
  c. text                  line counts and line widths: engine vs what PowerPoint reports
  d. file                  PowerPoint opens the pptx without the repair path; text boxes take an edit
  +  page counts, pdf page size, blank pdf pages

Allowed differences are in registry/verify.yaml, tool settings in registry/tools.yaml. Without PowerPoint, the
PowerPoint parts are skipped and the report says so.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pptx import Presentation

from .. import config
from ..render import textfit
from ..render.browser import find_browser
from ..render.pptx import tables_of
from ..render.style import EMU_PER_PX, PT_PER_PX, tool_settings, verify_settings
from ..specs import CANVAS_HEIGHT, CANVAS_WIDTH, DeckSpec, FigureElement, ShapeElement, TextElement
from . import powerpoint, shots

FORMATS = ("html", "pdf", "pptx")
_LINE_BREAK, _PARAGRAPH_END = "\x0b", "\r"     # how PowerPoint ends a line's text
_LABEL_HEIGHT, _LABEL_SIZE, _GAP = 28, 16, 8   # comparison picture: caption strip, caption size, gutter (px)


def _rgb(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.int16)


def _load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def _load_blurred(path: Path, radius: float) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").filter(ImageFilter.GaussianBlur(radius)), dtype=np.int16)


def _clip(x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int]:
    return (max(int(np.floor(x0)), 0), max(int(np.floor(y0)), 0),
            min(int(np.ceil(x1)), CANVAS_WIDTH), min(int(np.ceil(y1)), CANVAS_HEIGHT))


def _contains(outer, inner) -> bool:
    return (outer.x <= inner.x and outer.y <= inner.y and outer.x + outer.width >= inner.x + inner.width
            and outer.y + outer.height >= inner.y + inner.height)


def _background(slide, index: int, surface: str) -> str:
    """Colour behind a text element: the last filled rect drawn before it that contains it, else the surface."""
    box = slide.elements[index].box
    color = surface
    for element in slide.elements[:index]:
        if isinstance(element, ShapeElement) and element.shape == "rect" and element.fill and _contains(element.box, box):
            color = element.fill
    return color


def _ink_box(image: np.ndarray, slide, index: int, background: str, level: int, margin: int, reach: float = 0):
    """Bounding box (left, top, right, bottom; canvas px) of a text element's ink, searched a margin
    beyond its box but not inside any other element that does not lie behind it, nor in the `reach` its
    letters may have beyond their box: the hook of a "j" that begins a line lies 1 px left of it. None: no ink."""
    box = slide.elements[index].box
    x0, y0, x1, y1 = _clip(box.x - margin, box.y - margin, box.x + box.width + margin, box.y + box.height + margin)
    ink = np.abs(image[y0:y1, x0:x1] - _rgb(background)).max(axis=2) > level
    for other_index, other in enumerate(slide.elements):
        if other_index == index or _contains(other.box, box):
            continue
        ox0, oy0, ox1, oy1 = _clip(other.box.x - reach, other.box.y - reach, other.box.x + other.box.width + reach, other.box.y + other.box.height + reach)
        ink[max(oy0 - y0, 0):max(oy1 - y0, 0), max(ox0 - x0, 0):max(ox1 - x0, 0)] = False
    rows, columns = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    if rows.size == 0:
        return None
    return [int(columns[0]) + x0, int(rows[0]) + y0, int(columns[-1]) + 1 + x0, int(rows[-1]) + 1 + y0]


def _outside(ink: list[int], box) -> float:
    """How far the ink reaches beyond the box, in px (0 = inside)."""
    return max(box.x - ink[0], box.y - ink[1], ink[2] - (box.x + box.width), ink[3] - (box.y + box.height), 0)


def _across(limits: dict[str, Any], width: float) -> float:
    """How far apart the ends of a text of this width may lie: PowerPoint rounds every letter, so it adds up over a long line."""
    return round(max(limits["text_edge_px"], limits["text_edge_share"] * float(width)), 1)


def _brightness(image: np.ndarray, box) -> float:
    x0, y0, x1, y1 = _clip(box.x, box.y, box.x + box.width, box.y + box.height)
    return float(image[y0:y1, x0:x1].mean())


def _pptx_boxes(pptx_path: Path) -> list[dict[str, list[float]]]:
    """Shape name -> [x, y, width, height] in px, per slide, read from the file itself. Of a cell of a table (named as the probe names it)
    the place of its text: x, y and width."""
    slides = []
    for slide in Presentation(str(pptx_path)).slides:
        boxes = {s.name: [s.left / EMU_PER_PX, s.top / EMU_PER_PX, s.width / EMU_PER_PX, s.height / EMU_PER_PX] for s in slide.shapes}
        for shape in slide.shapes:
            if shape.has_table:
                y = shape.top
                for r, row in enumerate(shape.table.rows, start=1):
                    x = shape.left
                    for c, (cell, column) in enumerate(zip(row.cells, shape.table.columns), start=1):
                        boxes[f"{shape.name}/{r}/{c}"] = [part / EMU_PER_PX for part in (
                            x + cell.margin_left, y + cell.margin_top, column.width - cell.margin_left - cell.margin_right)]
                        x += column.width
                    y += row.height
        slides.append(boxes)
    return slides


def _text_report(element: TextElement, shape: dict[str, Any] | None, fonts: tuple[str, ...]) -> dict[str, Any]:
    """Engine line count and widths beside what PowerPoint reports for the same text box."""
    report: dict[str, Any] = {"lines_engine": len(element.lines)}
    if shape is None:
        return report
    report.update({
        "lines_powerpoint": shape.get("line_count"),
        "editable": shape.get("editable"),
        "word_wrap_off": shape.get("word_wrap") == 0,
        "autofit_off": shape.get("auto_size") == 0,
        "line_widths": [],
    })
    # PowerPoint counts the line break or paragraph mark that ends a line as one space of the main font.
    mark = textfit.text_width_px(" ", fonts[:1], element.font_size_pt, element.bold)
    for line, reported in zip(element.lines, shape.get("lines", [])):
        ends_with_mark = reported["text"].endswith((_LINE_BREAK, _PARAGRAPH_END))
        engine = textfit.text_width_px(line, fonts, element.font_size_pt, element.bold)
        seen = reported["width"] / PT_PER_PX
        report["line_widths"].append({
            "text": line, "engine_px": round(engine, 2), "powerpoint_px": round(seen, 2),
            "end_mark_px": round(mark, 2) if ends_with_mark else 0.0,
            "diff_px": seen - (mark if ends_with_mark else 0.0) - engine,
        })
    return report


def _caption_font(fonts: tuple[str, ...]) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(textfit.faces(fonts, False)[0].path, _LABEL_SIZE)


def _side_by_side(paths: dict[str, Path | None], caption: str, missing: str, font) -> Image.Image:
    """html | pdf | pptx of one slide, each under its name."""
    width = len(FORMATS) * CANVAS_WIDTH + (len(FORMATS) + 1) * _GAP
    sheet = Image.new("RGB", (width, CANVAS_HEIGHT + _LABEL_HEIGHT + _GAP), "#808080")
    pen = ImageDraw.Draw(sheet)
    for position, name in enumerate(FORMATS):
        x = _GAP + position * (CANVAS_WIDTH + _GAP)
        label = f"{caption}  {name}" + ("  (drawn by PowerPoint)" if name == "pptx" else "")
        pen.text((x, (_LABEL_HEIGHT - _LABEL_SIZE) // 2), label, fill="#FFFFFF", font=font)
        if paths[name] is None:
            pen.rectangle([x, _LABEL_HEIGHT, x + CANVAS_WIDTH - 1, _LABEL_HEIGHT + CANVAS_HEIGHT - 1], fill="#B0B0B0")
            pen.text((x + _GAP, _LABEL_HEIGHT + _GAP), missing, fill="#000000", font=font)
        else:
            sheet.paste(Image.open(paths[name]).convert("RGB"), (x, _LABEL_HEIGHT))
    return sheet


def check_parity(deck: DeckSpec, fits: list[textfit.Fit], out_dir: Path, record: Path) -> dict[str, Any]:
    """Run the comparison on the written outputs of the fitted `deck`; write record/compare*; return the report."""
    limits = verify_settings()["parity"]
    tools = tool_settings()
    theme = config.load_theme(deck.theme)
    fonts = tuple(config.fonts_for(deck.language, deck.theme))
    surface = theme["colors"]["surface"]
    out_dir, record = Path(out_dir), Path(record)
    compare = record / "compare"
    count = len(deck.slides)
    failures: list[str] = []
    skipped: list[str] = []

    # --- the three sets of pictures
    capture_scale = int(limits.get("capture_scale", 1))
    html_text = (out_dir / "deck.html").read_text(encoding="utf-8")
    html_slides = len(re.findall(r'<section class="slide"', html_text))
    html_pngs = shots.screenshot_slides(
        out_dir / "deck.html", compare / "html", html_slides, CANVAS_WIDTH, CANVAS_HEIGHT,
        scale=capture_scale, downsample=capture_scale > 1,
    )
    page_sizes = shots.pdf_page_sizes_in(out_dir / "deck.pdf")
    pdf_pngs = shots.render_pdf_pages(
        out_dir / "deck.pdf", compare / "pdf", CANVAS_WIDTH,
        scale=capture_scale, downsample=capture_scale > 1,
    )
    file_boxes = _pptx_boxes(out_dir / "deck.pptx")
    probe = powerpoint.probe_deck(
        out_dir / "deck.pptx", compare / "pptx", CANVAS_WIDTH, CANVAS_HEIGHT,
        float(tools["powerpoint_timeout_seconds"]), float(tools["powerpoint_quit_wait_seconds"]),
    )
    has_powerpoint = not probe.get("skipped") and not probe.get("error") and len(probe.get("slides", [])) == count
    if probe.get("skipped"):
        skipped.append(f"PowerPoint comparison ({probe['skipped']})")
    elif probe.get("error"):
        failures.append(f"PowerPoint could not open or draw deck.pptx: {probe['error']}")
    if probe.get("left_running"):
        failures.append(f"PowerPoint process(es) started by this run are still running: {probe['left_running']}")

    # --- counts, page size, blank pages
    counts = {"deck_spec": count, "html_slides": html_slides, "pdf_pages": len(page_sizes),
              "pptx_slides": len(file_boxes), "powerpoint_slides": probe.get("slide_count")}
    if len({count, html_slides, len(page_sizes), len(file_boxes)}) != 1:
        failures.append(f"slide counts differ: {counts}")
    if not probe.get("skipped") and not probe.get("error") and not has_powerpoint:
        failures.append(f"PowerPoint returned {len(probe.get('slides', []))} slide probes, expected {count}")
    if has_powerpoint and probe["slide_count"] != count:
        failures.append(f"PowerPoint sees {probe['slide_count']} slides, the deck has {count}")
    want_in = (float(theme["canvas"]["width_in"]), float(theme["canvas"]["height_in"]))
    for number, (w, h) in enumerate(page_sizes, start=1):
        if abs(w - want_in[0]) > limits["pdf_page_size_in"] or abs(h - want_in[1]) > limits["pdf_page_size_in"]:
            failures.append(f"pdf page {number} is {w:.3f} x {h:.3f} in, expected {want_in[0]} x {want_in[1]}")
    blank_pages = []

    # --- per slide
    font = _caption_font(fonts)
    slide_reports = []
    sheet_rows = []
    worst = {"html_pdf_pixel_share": 0.0, "position_px": 0.0, "figure_brightness_share": 0.0,
             "text_edge_px": 0.0, "outside_box_px": 0.0, "line_width_px": 0.0}
    for number, slide in enumerate(deck.slides, start=1):
        where = f"slide {number} ({slide.id})"
        pictures: dict[str, np.ndarray] = {}
        paths: dict[str, Path | None] = {"html": None, "pdf": None, "pptx": None}
        if number <= len(html_pngs):
            paths["html"], pictures["html"] = html_pngs[number - 1], _load(html_pngs[number - 1])
        if number <= len(pdf_pngs):
            paths["pdf"], pictures["pdf"] = pdf_pngs[number - 1], _load(pdf_pngs[number - 1])
        if has_powerpoint:
            paths["pptx"] = Path(probe["slides"][number - 1]["png"])
            pictures["pptx"] = _load(paths["pptx"])
        for name, picture in pictures.items():
            if picture.shape[:2] != (CANVAS_HEIGHT, CANVAS_WIDTH):
                failures.append(f"{where}: {name} picture is {picture.shape[1]}x{picture.shape[0]} px")
        usable = {n: p for n, p in pictures.items() if p.shape[:2] == (CANVAS_HEIGHT, CANVAS_WIDTH)}

        report: dict[str, Any] = {"slide": slide.id, "number": number, "elements": []}
        if "pdf" in usable and not (np.abs(usable["pdf"] - _rgb(surface)).max(axis=2) > limits["ink_level"]).any():
            blank_pages.append(number)
        if "html" in usable and "pdf" in usable:
            # Blurred first: the browser's screen text and the pdf renderer's text differ at every glyph edge.
            soft = [_load_blurred(paths[name], limits["html_pdf_blur_px"]) for name in ("html", "pdf")]
            differs = np.abs(soft[0] - soft[1]).max(axis=2) > limits["pixel_difference_level"]
            report["html_pdf_pixel_share"] = float(differs.mean())
            worst["html_pdf_pixel_share"] = max(worst["html_pdf_pixel_share"], report["html_pdf_pixel_share"])
            if report["html_pdf_pixel_share"] > limits["html_pdf_pixel_share"]:
                failures.append(f"{where}: html and pdf differ in {report['html_pdf_pixel_share']:.4%} of pixels "
                                f"(allowed {limits['html_pdf_pixel_share']:.4%})")

        cells = {cell.id: f"{name}/{r}/{c}" for name, rows in tables_of(slide).items() for r, row in enumerate(rows, start=1) for c, cell in enumerate(row, start=1)}
        shapes = {s["name"]: s for s in probe["slides"][number - 1]["shapes"]} if has_powerpoint else {}
        in_file = file_boxes[number - 1] if number <= len(file_boxes) else {}
        for index, element in enumerate(slide.elements):
            item: dict[str, Any] = {"id": element.id, "kind": element.kind}
            spot = f"{where}, {element.id}"
            box, name = element.box, cells.get(element.id, element.id)
            if isinstance(element, ShapeElement) and element.table:
                pass                                        # a border or the ground of cells, no shape of its own
            elif name in in_file:
                item["position_diff_px"] = round(max(abs(a - b) for a, b in zip(
                    in_file[name], (box.x, box.y, box.width, box.height))), 3)
                worst["position_px"] = max(worst["position_px"], item["position_diff_px"])
                if item["position_diff_px"] > limits["position_px"]:
                    failures.append(f"{spot}: pptx shape is {item['position_diff_px']} px off its box")
            else:
                failures.append(f"{spot}: no shape with this name in the pptx")

            if isinstance(element, FigureElement):
                item["brightness"] = {n: round(_brightness(p, box), 2) for n, p in usable.items()}
                values = list(item["brightness"].values())
                item["brightness_diff_share"] = round((max(values) - min(values)) / 255, 5) if values else None
                if values:
                    worst["figure_brightness_share"] = max(worst["figure_brightness_share"], item["brightness_diff_share"])
                    if item["brightness_diff_share"] > limits["figure_brightness_share"]:
                        failures.append(f"{spot}: picture brightness differs by {item['brightness_diff_share']:.2%} "
                                        f"between formats (allowed {limits['figure_brightness_share']:.0%})")
            elif isinstance(element, TextElement):
                item["role"], item["bold"], item["font_size_pt"] = element.role, element.bold, element.font_size_pt
                item.update(_text_report(element, shapes.get(name), fonts))
                if has_powerpoint and element.text.strip():             # a cell may be empty
                    if item.get("lines_powerpoint") != item["lines_engine"]:
                        failures.append(f"{spot}: engine broke the text into {item['lines_engine']} lines, "
                                        f"PowerPoint shows {item.get('lines_powerpoint')}")
                    if len(item.get("line_widths", [])) != item["lines_engine"]:
                        failures.append(f"{spot}: incomplete PowerPoint line measurements")
                    if not item.get("editable"):
                        failures.append(f"{spot}: PowerPoint did not take an edit of this text")
                    for line in item.get("line_widths", []):
                        worst["line_width_px"] = max(worst["line_width_px"], abs(line["diff_px"]))
                        if abs(line["diff_px"]) > _across(limits, line["engine_px"]):
                            failures.append(f"{spot}: line {line['text']!r} is {line['engine_px']} px wide for the "
                                            f"engine but {line['powerpoint_px'] - line['end_mark_px']:.2f} px in PowerPoint")
                background = _background(slide, index, surface)
                item["ink"] = {n: _ink_box(p, slide, index, background, limits["ink_level"], limits["ink_search_margin_px"], limits["outside_box_px"])
                               for n, p in usable.items()}
                found = {n: b for n, b in item["ink"].items() if b is not None}
                if element.text.strip() and len(found) < len(usable):
                    failures.append(f"{spot}: no text ink found in {sorted(set(usable) - set(found))}")
                leans = textfit.leans_out_px(element.text, fonts, element.font_size_pt, element.bold)       # a line that begins with a j
                item["outside_box_px"] = {n: round(max(0, _outside(b, box) - leans), 2) for n, b in found.items()}
                for name, distance in item["outside_box_px"].items():
                    worst["outside_box_px"] = max(worst["outside_box_px"], distance)
                    if distance > limits["outside_box_px"]:
                        far = "at least " if distance >= limits["ink_search_margin_px"] else ""
                        failures.append(f"{spot}: text reaches {far}{distance:g} px outside its box in the {name}")
                if len(found) > 1:
                    edges = np.array(list(found.values()))
                    apart = edges.max(axis=0) - edges.min(axis=0)          # left, top, right, bottom
                    item["edge_diff_px"] = int(apart.max())
                    worst["text_edge_px"] = max(worst["text_edge_px"], item["edge_diff_px"])
                    across, down = _across(limits, (edges[:, 2] - edges[:, 0]).max()), limits["text_edge_px"]
                    if (apart > [across, down, across, down]).any():
                        failures.append(f"{spot}: text edges differ by {item['edge_diff_px']} px between formats "
                                        f"(allowed {across:g} across and {down} down)")
            report["elements"].append(item)
        slide_reports.append(report)

        row = _side_by_side(paths, f"{number:02d} {slide.id}", "PowerPoint picture not available", font)
        row.save(compare / f"slide_{number:02d}.png")
        scale = float(limits["sheet_scale"])
        sheet_rows.append(row.resize((round(row.width * scale), round(row.height * scale)), Image.LANCZOS))

    if blank_pages:
        failures.append(f"blank pdf page(s): {blank_pages}")
    sheet = Image.new("RGB", (sheet_rows[0].width, sum(r.height for r in sheet_rows)), "#808080")
    y = 0
    for row in sheet_rows:
        sheet.paste(row, (0, y))
        y += row.height
    sheet.save(compare / "sheet.png")
    for folder in (compare, compare / "html", compare / "pdf", compare / "pptx"):   # pictures of a longer, earlier deck
        for stale in folder.glob("slide_*.png"):
            if int(stale.stem.split("_")[1]) > count:
                stale.unlink()

    text_boxes = [e for s in slide_reports for e in s["elements"] if e["kind"] == "text"]
    result = {
        "tolerances": limits,
        "tools": {"browser": find_browser().name,
                  "powerpoint": probe.get("version") or probe.get("skipped") or probe.get("error"),
                  "powerpoint_started_by_this_run": probe.get("started_by_us"),
                  "powerpoint_left_running": probe.get("left_running", []),
                  "powerpoint_left_open": bool(probe.get("left_open"))},
        "counts": counts,
        "pdf": {"page_sizes_in": [[round(w, 4), round(h, 4)] for w, h in page_sizes], "blank_pages": blank_pages},
        "pptx": {"opened_without_repair": probe.get("opened_without_repair") if not probe.get("skipped") else None,
                 "text_boxes": len(text_boxes),
                 "text_boxes_editable": sum(1 for e in text_boxes if e.get("editable")),
                 "text_boxes_same_line_count": sum(1 for e in text_boxes if e.get("lines_powerpoint") == e["lines_engine"])},
        "text_fit_problems": [{"slide": f.slide_id, "element": f.element_id, "problems": f.problems} for f in fits if f.problems],
        "worst": {k: round(v, 6) for k, v in worst.items()},
        "slides": slide_reports,
        "pictures": {"per_slide": "compare/slide_XX.png", "all_slides": "compare/sheet.png"},
        "failures": failures,
        "skipped": skipped,
        "notes": ["PowerPoint stays open: another document or window was opened in it during the comparison"]
        if probe.get("left_open") else [],
    }
    (record / "compare.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
