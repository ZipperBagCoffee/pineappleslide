"""Decision record: why each chart was chosen (project goal G10).

One record per chart, with a reason at each of the five decision points
(research I003 synthesis 4, doc 17 sections 6.3 and 10.2).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from .base import FORMAT_VERSION, Intent, Spec

DECISION_POINTS = ("transform", "chart", "arrangement", "emphasis", "title_annotation")
DecisionPointName = Literal["transform", "chart", "arrangement", "emphasis", "title_annotation"]
SelectionPath = Literal["method", "intent", "requested"]


class DecisionPoint(Spec):
    name: DecisionPointName
    chosen: str
    reason: str = Field(min_length=1)
    rules: list[str] = Field(default_factory=list)      # ids of the rules that fired


class Candidate(Spec):
    registry_id: str
    passed_hard_rules: bool
    removed_by: str | None = None           # rule id that removed it
    rank: int | None = None                 # order among survivors, 1 = chosen

    @model_validator(mode="after")
    def _removed_has_rule(self) -> "Candidate":
        if not self.passed_hard_rules and not self.removed_by:
            raise ValueError("a removed candidate must name the rule that removed it")
        return self


class ComplexityAdjustment(Spec):
    dial: str
    changed_from: str
    changed_to: str
    because: str


class ChartDecisionRecord(Spec):
    slide_id: str
    chart_id: str
    question_span: str | None = None        # the words of the question this chart answers
    sub_question_id: str | None = None
    fact_id: str | None = None
    path: SelectionPath
    intent: Intent
    read_mode: str
    method_id: str | None = None            # set on the method path
    profile_snapshot: dict[str, Any] = Field(default_factory=dict)   # the data conditions used
    candidates: list[Candidate] = Field(default_factory=list)
    chosen: str                             # chart registry id
    decisive_rules: list[str] = Field(default_factory=list)
    points: list[DecisionPoint]
    complexity_adjustments: list[ComplexityAdjustment] = Field(default_factory=list)
    llm_second_opinion: str | None = None   # recorded only; never changes the choice
    # Chart id that already makes this chart's point: this one was selected but not published on a slide of its own.
    merged_into: str | None = None

    @model_validator(mode="after")
    def _all_five_points(self) -> "ChartDecisionRecord":
        names = [p.name for p in self.points]
        if sorted(names) != sorted(DECISION_POINTS):
            raise ValueError(
                "a decision record needs each of the five points exactly once: "
                + ", ".join(DECISION_POINTS)
            )
        return self


class DecisionLog(Spec):
    format_version: int = FORMAT_VERSION
    records: list[ChartDecisionRecord] = Field(default_factory=list)
