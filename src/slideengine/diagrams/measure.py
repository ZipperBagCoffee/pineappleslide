"""Text measuring for diagram layout, with the renderer that later draws the picture.

A diagram's text is drawn by matplotlib inside the picture (draw/diagram.py), so widths
are asked from matplotlib's own text layout at the picture's resolution: what is measured
here is what is drawn. (Slide text outside pictures is measured from the font files in
render/textfit.py, because PowerPoint and the browser draw it.)

Line breaking follows the deck's rule (render/textfit.break_paragraph): at spaces; a single
word wider than the box is broken between Hangul, kana or Han characters, a Latin word stays whole.
"""

from __future__ import annotations

from functools import lru_cache

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties

from ..draw._base import PX_PER_INCH
from ..draw.diagram import LINE_PITCH
from ..render.textfit import break_paragraph


@lru_cache(maxsize=4)
def _renderer(dpi: int) -> RendererAgg:
    return RendererAgg(16, 16, dpi)


@lru_cache(maxsize=20000)
def _width_px(text: str, fonts: tuple[str, ...], size_pt: float, bold: bool, dpi: int) -> float:
    properties = FontProperties(family=list(fonts), size=size_pt, weight="bold" if bold else "normal")
    width, _height, _descent = _renderer(dpi).get_text_width_height_descent(text, properties, ismath=False)
    return width * PX_PER_INCH / dpi


class TextMeasurer:
    """Widths and line breaks of diagram text for one style (fonts and resolution)."""

    def __init__(self, style: dict, break_unit: str = "word", glue_units: tuple[str, ...] = ()) -> None:
        self.fonts = tuple(style["fonts"])
        self.dpi = int(style["dpi"])
        self.break_unit = break_unit
        self.glue_units = tuple(glue_units)

    def width(self, text: str, size_pt: float, bold: bool = False) -> float:
        """Width of one line in slide pixels."""
        return _width_px(text, self.fonts, float(size_pt), bool(bold), self.dpi) if text else 0.0

    @staticmethod
    def pitch(size_pt: float) -> float:
        """Height one line takes, in slide pixels (the drawing code uses the same pitch)."""
        return LINE_PITCH * size_pt * PX_PER_INCH / 72.0

    def wrap(self, text: str, width_px: float, size_pt: float, bold: bool = False) -> list[str]:
        """Break a label into lines no wider than width_px where the rule allows a break, measured as it is drawn.
        A piece that may not be broken stays whole, so a returned line can still be too wide: the caller checks."""
        return break_paragraph(text, width_px, lambda piece: self.width(piece, size_pt, bold), self.break_unit, self.glue_units)
