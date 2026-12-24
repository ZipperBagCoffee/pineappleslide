"""The style handed to every drawing function, and the text layout values shared
by the text fitting and the html and pptx writers. All values come from the registry data files."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from .. import config
from ..specs import SpecError

PT_PER_PX = 72 / 96          # slide canvas: 96 px per inch, 72 pt per inch (theme: 1280 px = 13.333 in)
EMU_PER_PX = 9525            # 914400 EMU per inch / 96 px per inch


def make_style(theme: str, language: str, width_px: int, height_px: int,
               group_colors: dict[str, dict[str, str]] | None = None) -> dict[str, Any]:
    """Style dict for `slideengine.draw` (see draw/_base.py). Plain data: it is written into make_charts.py.

    group_colors: {column: {group name: color}}, the fixed color a group keeps in every chart of the deck.
    """
    data = config.load_theme(theme)
    return {
        "width_px": int(width_px),
        "height_px": int(height_px),
        "dpi": int(data["figure"]["dpi"]),
        "fonts": config.fonts_for(language, theme),
        "font_size_pt": float(data["font_sizes_pt"]["chart_text"]),
        "font_size_min_pt": float(data["font_sizes_pt"]["chart_text_min"]),
        "colors": data["colors"],
        "language": language,
        "group_colors": {str(column): {str(k): v for k, v in colors.items()} for column, colors in (group_colors or {}).items()},
    }


@lru_cache(maxsize=None)
def verify_settings() -> dict[str, Any]:
    """registry/verify.yaml: comparison tolerances and measured text placement corrections."""
    return config.read_registry_yaml("verify.yaml")


@lru_cache(maxsize=None)
def tool_settings() -> dict[str, Any]:
    """registry/tools.yaml: the programs the engine runs and their time limits."""
    return config.read_registry_yaml("tools.yaml")


def text_layout(theme: str) -> dict[str, Any]:
    """The theme's text box values (bullets, paragraph gap, shrink step, outline width)."""
    data = config.load_theme(theme)
    if "text_layout" not in data:
        raise SpecError(f"theme {theme!r} has no text_layout block")
    return data["text_layout"]


def language_setting(language: str, key: str) -> str:
    """A per-language setting from the language's wording file (registry/text/<language>.yaml)."""
    pack = config.load_text(language)
    if key not in pack:
        raise SpecError(f"wording file of language {language!r} has no {key!r} "
                        f"({config.registry_path('text', language + '.yaml')})")
    return str(pack[key])


def line_height_px(font_size_pt: float, theme: str) -> float:
    """Fixed line pitch of a text box: font size times the theme's line height, as PowerPoint will draw it.

    Two measured PowerPoint behaviours shape it (registry/verify.yaml, text_placement):
    an exact line spacing is applied in whole points, and only a pitch above PowerPoint's
    single spacing is placed the same way for every font. So the pitch is a whole number of
    points, and never at or below single spacing.
    """
    placement = verify_settings()["text_placement"]
    wanted = round(font_size_pt * float(config.load_theme(theme)["line_height"]))
    # Whole-number arithmetic in hundredths, so a size like 20 pt (1.2 x 20 = 24 exactly) is not
    # pushed to the wrong side by float rounding: the pitch must be strictly above single spacing.
    single = round(font_size_pt * 100) * round(float(placement["powerpoint_single_spacing"]) * 100)
    above_single = single // 10000 + 1
    return max(wanted, above_single) / PT_PER_PX


def baseline_offset_px(pitch_px: float) -> float:
    """Distance from the top of a line to its baseline, as PowerPoint places it (measured)."""
    return float(verify_settings()["text_placement"]["baseline_share"]) * pitch_px
