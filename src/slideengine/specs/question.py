"""Question spec: the question moved into a closed frame.

A language model proposes the values; the engine validates them against the data profile.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_serializer

from .base import Audience, Intent, Purpose, Spec

QuestionType = Literal["W1", "W2", "W3", "W4", "W5", "mixed"]   # registry/question/frames.yaml
ReadMode = Literal["value", "summary"]
MatchType = Literal["explicit", "implicit", "default"]
Aggregation = Literal["sum", "mean", "median", "count", "count_distinct", "min", "max", "rate", "none"]
FilterOp = Literal["eq", "ne", "in", "gt", "ge", "lt", "le", "between"]
ComparisonBasis = Literal[
    "prev_period", "yoy", "target", "average", "peer", "rest", "control", "plan", "spec", "none",
]
Cardinality = Literal["1:1", "1:n", "n:m", "n"]


class Measure(Spec):
    field: str
    aggregation: Aggregation = "none"
    match_type: MatchType = "explicit"
    evidence_span: str | None = None      # the words of the question this came from
    alternatives: list[str] = Field(default_factory=list)


class FieldRef(Spec):
    field: str
    match_type: MatchType = "explicit"
    evidence_span: str | None = None


class FieldValue(Spec):
    field: str
    value: str


class Filter(Spec):
    field: str
    op: FilterOp
    values: list[str]
    match_type: MatchType = "explicit"
    evidence_span: str | None = None


class TimeSpec(Spec):
    field: str
    start: str | None = None
    end: str | None = None
    grain: str | None = None
    complete_periods_only: bool = True


class Comparison(Spec):
    basis: ComparisonBasis = "none"
    cardinality: Cardinality = "n"


class Interpretation(Spec):
    """Another way the question could be read."""

    id: str
    diff_from_primary: str
    outcome_differs: bool


class Assumption(Spec):
    slot: str
    chosen: str
    rule_id: str
    alternatives: list[str] = Field(default_factory=list)


class SubQuestion(Spec):
    id: str
    parent_id: str | None = None
    text: str
    question_type: QuestionType
    task_chain: list[str] = Field(default_factory=list)
    allowed_fact_types: list[str] = Field(min_length=1, max_length=3)
    comparison: Comparison = Field(default_factory=Comparison)
    decides: str | None = None            # which decision this answer separates; None -> appendix candidate
    source: Literal["template", "llm", "user"] = "template"
    measures: list[str] = Field(default_factory=list)   # columns or pair ids that may answer it; empty = any

    @model_serializer(mode="wrap")
    def _leave_out_an_empty_scope(self, handler):
        """A saved spec without a scope reads as it did before `measures` existed."""
        saved = handler(self)
        if not self.measures:
            saved.pop("measures", None)
        return saved


class QuestionPair(Spec):
    """Two columns with the same reading of the same units at two moments ("before" and "after"), which the question compares."""

    before: str = Field(min_length=1)
    after: str = Field(min_length=1)
    unit: str | None = None                               # the column that names the units


class QuestionSpec(Spec):
    raw: str = Field(min_length=1)
    question_type: QuestionType
    intent: Intent
    read_mode: ReadMode = "summary"
    task_chain: list[str] = Field(default_factory=list)
    measures: list[Measure] = Field(min_length=1)
    breakdowns: list[FieldRef] = Field(default_factory=list)    # first the column whose values are compared with each other
    filters: list[Filter] = Field(default_factory=list)
    time: TimeSpec | None = None
    comparison: Comparison = Field(default_factory=Comparison)
    focus: list[FieldValue] = Field(default_factory=list)
    pairs: list[QuestionPair] = Field(default_factory=list)
    requested_chart: str | None = None
    diagnostic_charts: list[str] = Field(default_factory=list)  # diagnostic chart names, ids or aliases directly asked about
    audience: Audience = "practitioner"
    mode: Purpose = "present"
    interpretations: list[Interpretation] = Field(default_factory=list, max_length=5)
    chosen_interpretation_reason: str | None = None
    assumption_log: list[Assumption] = Field(default_factory=list)
    sub_questions: list[SubQuestion] = Field(default_factory=list)

    def referenced_fields(self) -> list[str]:
        """Every data column this spec names, for checking against the data profile."""
        names = [m.field for m in self.measures]
        names += [b.field for b in self.breakdowns]
        names += [f.field for f in self.filters]
        names += [f.field for f in self.focus]
        names += [name for pair in self.pairs for name in (pair.before, pair.after, pair.unit) if name]
        if self.time is not None:
            names.append(self.time.field)
        return list(dict.fromkeys(names))
