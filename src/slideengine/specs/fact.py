"""Fact ledger: every computed result, with where it came from.

The deck may only state numbers that are in this ledger (project goal G8).
Research doc 17 section 10.2, I001 synthesis 5.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from .base import Spec
from .profile import QualityCheck
from .question import FieldValue

Direction = Literal["increase", "decrease", "no_change", "higher", "lower"]
IntervalKind = Literal["confidence", "prediction", "credible", "tolerance", "control_limit"]


class FactValue(Spec):
    number: float
    unit: str = ""                         # "", "%", "USD", "days", ...
    display_decimals: int = Field(default=1, ge=0, le=6)
    n: int | None = None                   # sample size behind the number
    ci_low: float | None = None
    ci_high: float | None = None
    ci_level: float | None = None          # e.g. 0.95
    ci_kind: IntervalKind | None = None

    @model_validator(mode="after")
    def _interval_is_whole(self) -> "FactValue":
        parts = (self.ci_low, self.ci_high, self.ci_level, self.ci_kind)
        if any(p is not None for p in parts) and any(p is None for p in parts):
            raise ValueError("an interval needs ci_low, ci_high, ci_level and ci_kind together")
        if self.ci_low is not None and self.ci_high is not None and self.ci_low > self.ci_high:
            raise ValueError("ci_low is above ci_high")
        return self


class Fact(Spec):
    id: str                                # unique within a ledger
    type: str = Field(pattern=r"^F\d{2}$")  # fact type, research doc 17 section 4
    definition: str                        # what the number means, in words
    measure: str | None = None
    aggregation: str | None = None
    subspace: list[FieldValue] = Field(default_factory=list)
    breakdown: str | None = None
    focus: list[FieldValue] = Field(default_factory=list)
    value: FactValue
    direction: Direction | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    method_id: str | None = None           # analysis method registry id
    code_ref: str                          # where the number is computed (module:function or script line)
    answers: list[str] = Field(default_factory=list)   # sub-question ids
    origin: Literal["question", "stats_only"] = "question"
    scores: dict[str, float] = Field(default_factory=dict)
    checks: dict[str, Any] = Field(default_factory=dict)
    causal_language_allowed: bool = False  # only true when randomization is known
    cross_checks: list[str] = Field(default_factory=list)   # ids of facts that cross-check this one
    limitations: list[str] = Field(default_factory=list)


class FactLedger(Spec):
    facts: list[Fact] = Field(default_factory=list)
    trust_checks: list[QualityCheck] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ids_unique(self) -> "FactLedger":
        seen: set[str] = set()
        for fact in self.facts:
            if fact.id in seen:
                raise ValueError(f"fact id {fact.id!r} appears more than once")
            seen.add(fact.id)
        return self

    def get(self, fact_id: str) -> Fact:
        for fact in self.facts:
            if fact.id == fact_id:
                return fact
        raise KeyError(f"no fact {fact_id!r} in the ledger")

    def add(self, fact: Fact) -> Fact:
        """Store a fact once: a result stated in several places is one fact, and the one already held is given back.
        Another statement under the same id is an error."""
        known = next((held for held in self.facts if held.id == fact.id), None)
        if known is None:
            self.facts.append(fact)
            return fact
        if (known.definition, known.value.number, known.value.unit) != (fact.definition, fact.value.number, fact.value.unit):
            raise ValueError(f"two different facts under the id {fact.id!r}")
        return known
