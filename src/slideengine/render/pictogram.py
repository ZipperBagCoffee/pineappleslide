"""A pictogram as a small picture of its own, for the places of a slide that are no picture: drawn once, so the three formats show the same one."""

from __future__ import annotations

import io
from functools import lru_cache

from matplotlib.figure import Figure

from .. import config
from ..draw.icons import ICONS
from ..draw.kit import PICTURE_DPI, Kit

FINER = 8                               # pixels of the picture per slide pixel: it is small, and a slide is shown large
WIDEST = 1.25                           # of its height, as in Kit.icon: a wide pictogram is set lower


def size_of(name: str, height: float) -> tuple[float, float]:
    """Width and height of what one sees of a pictogram that may be this high."""
    x0, y0, x1, y1 = Kit.ink_box(ICONS[name])
    scale = min(height / (y1 - y0), WIDEST * height / (x1 - x0))
    return round((x1 - x0) * scale, 2), round((y1 - y0) * scale, 2)


@lru_cache(maxsize=64)
def png(name: str, width: float, height: float, color: str, theme: str = "default") -> bytes:
    """The pictogram from edge to edge on a clear ground. Its cut-out parts have the color of the slide."""
    figure = Figure(figsize=(width / PICTURE_DPI, height / PICTURE_DPI), dpi=PICTURE_DPI, facecolor="none")
    kit = Kit(figure, {"colors": {}, "icons": {name: ICONS[name]}}, (width, height))
    kit.icon(name, width / 2, 0, max(height, width / WIDEST), color, config.color("surface", theme), anchor="bottom")
    held = io.BytesIO()
    figure.savefig(held, format="png", dpi=PICTURE_DPI * FINER, transparent=True, metadata={"Software": None})
    return held.getvalue()
