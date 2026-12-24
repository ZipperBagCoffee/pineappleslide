"""Drawing functions. Importing this package registers every archetype.

Each module here must stay importable on its own with only numpy, pandas and
matplotlib, because its source is copied into generated scripts (see _base.py).
"""

import importlib
import pkgutil

from . import _base
from ._base import ARCHETYPES, NUMBER_SCALES, decimals_apart, draw, drawn_texts, format_number, same_level, save_figure

for _module in pkgutil.iter_modules(__path__):
    if not _module.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_module.name}")

__all__ = ["ARCHETYPES", "NUMBER_SCALES", "decimals_apart", "draw", "drawn_texts", "format_number", "same_level", "save_figure", "_base"]
