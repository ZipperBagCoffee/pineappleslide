"""What the insight stage hands to chart selection and to the story stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from ..analysis.registry import ChartLink
from ..question.answer import Answer
from ..specs import Fact, FactLedger

Placement = Literal["body", "appendix"]
# What a column of a table is, when the table's maker knows it. Chart selection fills chart roles from these.
ColumnKind = Literal["axis", "series", "measure", "lower", "upper", "reference", "context"]


@dataclass
class Source:
    """Where facts come from: one analysis result, or one run of a stats-only detector, with its tables."""

    id: str
    method_id: str | None                      # analysis method registry id; None for a stats-only detector
    role: str                                  # main | check | cross_check | stats_only
    tables: dict[str, pd.DataFrame]
    links: list[ChartLink]                     # standard output charts of the method (empty for a detector)
    fact_ids: list[str]
    answers: list[str] = field(default_factory=list)          # sub-question ids
    cross_check_of: list[str] = field(default_factory=list)   # source ids this one checks
    kinds: dict[str, dict[str, ColumnKind]] = field(default_factory=dict)   # table -> column -> kind
    forms: dict[str, str] = field(default_factory=dict)       # table -> form its measure is already in (share, difference, ...)


@dataclass
class Exhibit:
    """One picture to decide a chart for: a table (or a slice of it) and the facts it shows."""

    id: str                                    # "<source id>/<table>" plus "#<slice>" for one breakdown of a table
    source_id: str
    table_name: str | None                     # None = no table of the method fits; the facts themselves are the table
    slice: str | None                          # value of the table's dimension column this exhibit shows
    fact_ids: list[str]                        # lead fact first, then by priority
    placement: Placement = "appendix"
    sub_question_ids: list[str] = field(default_factory=list)
    reason: str = ""
    rules: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    shown_with: list[str] = field(default_factory=list)       # exhibits that must be shown alongside (reversal)
    merged_from: list[str] = field(default_factory=list)      # exhibits folded into this one (same picture)

    companion: str | None = None               # chart alias for a separately bound diagnostic
    shared_tables: list[dict[str, str]] = field(default_factory=list)  # equivalent method bindings
    whole_question: bool = False               # its result splits by every breakdown the question names together
    primary_evidence: bool = False             # a main method's only chart: body evidence even in a diagnostic form (PLC-4)

    def links(self, source: Source) -> list[ChartLink]:
        return [link for link in source.links if link.table == self.table_name
                and (link.chart == self.companion if self.companion else not link.lead_fact)]

    @property
    def lead_fact_id(self) -> str:
        return self.fact_ids[0]


@dataclass
class FactNote:
    """Why a fact is in the body, an appendix candidate, or left out."""

    fact_id: str
    status: Literal["body", "appendix", "dropped"]
    exhibit_id: str | None
    role: Literal["lead", "support", "none"]
    reason: str
    rules: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class FactSelection:
    ledger: FactLedger                         # the analysis ledger plus the stats-only facts
    sources: dict[str, Source]
    exhibits: list[Exhibit]                    # body exhibits in order, then appendix candidates
    notes: list[FactNote]                      # one per fact of the ledger, in ledger order
    tests_run: int                             # how many tests the stats-only detectors ran (m of the correction)
    skipped: list[str] = field(default_factory=list)          # what the detectors did not make, and why

    needs_attention: list[str] = field(default_factory=list)
    answer: Answer | None = None               # which facts answer the question, as the model read them

    def body(self) -> list[Exhibit]:
        return [e for e in self.exhibits if e.placement == "body"]

    def appendix(self) -> list[Exhibit]:
        return [e for e in self.exhibits if e.placement == "appendix"]

    def exhibit(self, exhibit_id: str) -> Exhibit:
        for exhibit in self.exhibits:
            if exhibit.id == exhibit_id:
                return exhibit
        raise KeyError(f"no exhibit {exhibit_id!r}")

    def note(self, fact_id: str) -> FactNote:
        for note in self.notes:
            if note.fact_id == fact_id:
                return note
        raise KeyError(f"no selection note for fact {fact_id!r}")

    def fact(self, fact_id: str) -> Fact:
        return self.ledger.get(fact_id)


def plain(value: Any) -> Any:
    """Numpy and pandas values as plain Python, for fact params and serialised records."""
    import math

    import numpy as np

    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, pd.Period)):
        return str(value)
    return value
