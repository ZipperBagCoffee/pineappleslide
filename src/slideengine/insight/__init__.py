"""Stage 4: which facts to show. Stats-only detection, gates, order."""

from .model import Exhibit, FactNote, FactSelection, Source
from .rules import load_insight_rules
from .select import novelty, overlap, select_facts

__all__ = ["Exhibit", "FactNote", "FactSelection", "Source", "load_insight_rules", "novelty", "overlap", "select_facts"]
