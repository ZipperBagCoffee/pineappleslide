"""Gallery: one example picture for every chart the engine can draw (project goal G9).

    python -m slideengine.charts.gallery [--out gallery/charts] [--only CH-0001 ...]

For each drawable registry item it takes example data from the samples the drawing
tickets provide, draws the item with its own archetype and options, and writes
`<chart id>.png`. It then writes contact sheets (`sheet_01.png`, ...) for a person
to look over, and `gallery.json` with what was drawn.

Samples live in `slideengine/draw/_samples_*.py`. Each such module has

    SAMPLES = {"<archetype>": function}
    def function(options) -> (pandas.DataFrame, fields dict)

Optional item factories in _samples_items.py receive the item and default factory,
and return (data, fields, additional options) for precomputed domain results.
The default function gets the registry item's draw_options so it can return data that
suits them (for example, shares that sum to 100 when stack == "percent").
"""

from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import sys
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

from .. import config, draw
from ..render.style import make_style
from ..specs import SpecError
from .registry import ChartItem, load_chart_registry

SampleFunction = Callable[[dict[str, Any]], tuple[Any, dict[str, str]]]


def load_samples() -> dict[str, SampleFunction]:
    samples: dict[str, SampleFunction] = {}
    for module_info in pkgutil.iter_modules(draw.__path__):
        if module_info.name.startswith("_samples_"):
            module = importlib.import_module(f"{draw.__name__}.{module_info.name}")
            for archetype, function in module.SAMPLES.items():
                if archetype in samples:
                    raise SpecError(f"gallery: two sample modules give data for archetype {archetype!r}")
                samples[archetype] = function
    return samples


def sample_item(item: ChartItem, samples: dict[str, SampleFunction]):
    """Resolve the item before falling back to the common form's example."""
    from ..draw._samples_items import ITEMS

    options = dict(item.draw_options)
    factory = samples[item.draw_function]
    if item.id in ITEMS:
        data, fields, extra = ITEMS[item.id](item, factory)
        options.update(extra)
    else:
        data, fields = factory(options)
    return data, fields, options


def draw_item(item: ChartItem, samples: dict[str, SampleFunction], out_dir: Path, language: str = "en") -> dict[str, Any]:
    """Draw one registry item from its sample data. Returns what was drawn."""
    if item.draw_function not in samples:
        raise SpecError(f"gallery: no sample data for archetype {item.draw_function!r} (chart {item.id})")
    data, fields, options = sample_item(item, samples)
    slot = config.slot("evidence", "figure")
    style = make_style("default", language, int(slot.width), int(slot.height))
    figure = draw.draw(item.draw_function, data, fields, options, style)
    texts = draw.drawn_texts(figure)
    draw.save_figure(figure, out_dir / item.id, style)
    return {"id": item.id, "name": item.name_en, "archetype": item.draw_function,
            "options": options, "tier": item.tier, "rows": int(len(data)), "texts": texts}


def contact_sheets(records: list[dict[str, Any]], out_dir: Path, columns: int = 4, rows: int = 4,
                   thumb_width: int = 424) -> list[Path]:
    """Pictures side by side with their id and name, for one look by a person."""
    label_height, gap = 34, 8
    font = ImageFont.truetype("arial.ttf", 15)
    sheets: list[Path] = []
    per_sheet = columns * rows
    for start in range(0, len(records), per_sheet):
        chunk = records[start:start + per_sheet]
        thumbs = []
        for record in chunk:
            picture = Image.open(out_dir / f"{record['id']}.png").convert("RGB")
            height = round(picture.height * thumb_width / picture.width)
            thumbs.append((record, picture.resize((thumb_width, height))))
        cell_height = max(t.height for _, t in thumbs) + label_height
        sheet_rows = (len(thumbs) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * (thumb_width + gap) + gap, sheet_rows * (cell_height + gap) + gap), "#808080")
        pen = ImageDraw.Draw(sheet)
        for index, (record, thumb) in enumerate(thumbs):
            x = gap + (index % columns) * (thumb_width + gap)
            y = gap + (index // columns) * (cell_height + gap)
            pen.rectangle([x, y, x + thumb_width, y + label_height], fill="#FFFFFF")
            pen.text((x + 6, y + 8), f"{record['id']}  {record['name']}"[:58], fill="#191919", font=font)
            sheet.paste(thumb, (x, y + label_height))
        path = out_dir / f"sheet_{len(sheets) + 1:02d}.png"
        sheet.save(path)
        sheets.append(path)
    return sheets


def build_gallery(out_dir: Path, only: list[str] | None = None) -> dict[str, Any]:
    registry = load_chart_registry()
    samples = load_samples()
    items = [registry.get(key) for key in only] if only else registry.drawable()
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [draw_item(item, samples, out_dir) for item in items]
    sheets = contact_sheets(records, out_dir) if records else []
    summary = {"drawn": len(records), "counts": registry.counts(), "sheets": [str(p) for p in sheets], "items": records}
    (out_dir / "gallery.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m slideengine.charts.gallery",
                                     description="Draw one example picture for every chart the engine can draw.")
    parser.add_argument("--out", type=Path, default=Path("gallery/charts"))
    parser.add_argument("--only", nargs="*", metavar="CHART_ID", help="draw only these charts (drawable or not)")
    args = parser.parse_args(argv)
    try:
        summary = build_gallery(args.out, args.only)
    except SpecError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"Gallery ready: {args.out.resolve().as_posix()}  ({summary['drawn']} charts, {len(summary['sheets'])} sheets)")
    for tier, row in summary["counts"].items():
        print(f"  {tier}: {row['drawable']} drawable, {row['not_yet']} not yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
