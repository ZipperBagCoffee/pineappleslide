"""What the deck says, before it is written: one message per slide, one conclusion, and no message twice.

Between the figure plan (which facts and pictures were selected) and `story/deck.py` (which words go where):

    plan_story(inputs, question, analysis, figure_plan) -> StoryPlan

  conclusion    the fact the deck opens with. A single row, a test statistic, a diagnostic or a row count never
                takes that place while the analysis also has an effect, a model summary or an aggregate.
  messages      one per body picture: its lead fact with the facts noted beside it.
  absorbed      pictures that would repeat a message from the same data. They stay in the decision log with
                `merged_into`: selected, but not published on a slide of their own.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .. import config
from ..analysis.context import _PERIOD_FREQ, dated_levels
from ..charts.plan import Figure, FigurePlan
from ..charts.rules_extra import load_selection_rules
from ..draw import format_number
from ..insight import load_insight_rules
from ..specs import Fact, FactValue
from .material import STRETCHES, note_fact_ids, scoped_id
from .wording import (as_name, claim_kind, comparison_facts, display, foreign, label_for, local_label, match_rule, missing_question,
                      null_value, number, pack, phrase, rules, separated)

# What one number can stand for. The first four describe a part or a condition of the analysis, not its answer.
SUPPORTING_KINDS = ("single_observation", "test_statistic", "diagnostic", "sample_count")
CONCLUDING_KINDS = ("effect", "model_summary", "aggregate")          # best first
_EFFECT_TYPES = ("F02", "F03", "F08", "F09", "F15", "F16", "F17")    # doc 17 section 4.3: differences, trends, associations
MAX_FACTS = 3                                                        # a message groups one to three facts
# With the summary and the checks, two pictures make half of the slides pictures (limits.yaml, the least figure share).
MIN_BODY = 2


@dataclass
class Message:
    """What one slide says."""

    key: tuple                                       # (measure, breakdown scope, comparison basis, time axis, claim role)
    section_id: str | None                           # the sub-question it answers
    claim: str                                       # the sentence of the slide title, set when the title is written
    figure_id: str | None
    fact_ids: list[str]                              # the lead fact, then the facts noted beside it
    absorbed_figure_ids: list[str] = field(default_factory=list)
    bridge: str = ""                                 # how this picture follows from the one before it
    decision_note: str = ""                          # what the answer is for, in the words of the sub-question


@dataclass
class StoryPlan:
    figures: FigurePlan                              # the plan with the published figures only
    conclusion: Message | None
    support_ids: list[str]                           # facts that belong beside the conclusion before any other
    messages: list[Message]
    absorbed: list[Figure]                           # selected, and shown by another picture

    def message(self, figure_id: str) -> Message | None:
        return next((m for m in self.messages if m.figure_id == figure_id), None)


# ---------------------------------------------------------------- the conclusion

def scope_kind(fact: Fact, role: str = "main") -> str:
    """What the number stands for: one row, a test statistic, a diagnostic, a row count, an aggregate, an effect or a
    summary of a model. `role` is the role of the analysis result the fact comes from."""
    kind = match_rule("scope_kinds", fact.definition)
    if kind:
        return kind
    if role == "check":
        return "diagnostic"
    return "effect" if fact.type in _EFFECT_TYPES else "aggregate"


def conclusion_fact(question, plan: FigurePlan, analysis) -> Fact | None:
    """The fact the deck concludes with: the one the question type asks for, else the lead of the first picture.
    When that one only supports an answer, the best effect, model summary or aggregate takes its place. Where a model has read
    which facts answer the question, its first one is the conclusion."""
    if plan.answer is not None and plan.answer.main.fact_ids:
        return plan.ledger.get(plan.answer.main.fact_ids[0])
    found = _computed_conclusion(question, plan, analysis)
    by_group = asked_by_group(question, analysis.ledger)
    asked = {m.field for m in getattr(question, "measures", None) or ()} - {f.measure for f in by_group}
    # The value of each group comes before a test of means, and not before the answer about another measure that was asked for.
    return by_group[0] if by_group and (found is None or found.measure not in asked) else found


def _computed_conclusion(question, plan: FigurePlan, analysis) -> Fact | None:
    """The conclusion as the question type, the first picture and the methods give it."""
    roles = {fid: result.role for result in analysis.results for fid in result.fact_ids}

    def kind_of(fact: Fact) -> str:
        return scope_kind(fact, roles.get(fact.id, "main"))

    def concludes(fact: Fact) -> bool:
        return kind_of(fact) in CONCLUDING_KINDS or (
            kind_of(fact) == "sample_count" and bool(re.search(rules()["asks_count"], question.raw, re.I)))

    matched = next((fact for pattern in rules()["answers"].get(question.question_type, [])
                    for fact in analysis.ledger.facts if re.search(pattern, fact.definition) and concludes(fact)), None)
    if matched is not None:
        return whole_gap(matched, question, analysis.ledger) or matched
    body = [plan.ledger.get(figure.title_fact_id) for figure in plan.body()]
    results = [result for result in analysis.results if result.role == "main"]
    # What a method marks as its result comes before what it needed on the way, such as the mean before a change.
    main = [plan.ledger.get(fid) for fid in dict.fromkeys([fid for result in results for fid in result.headline_ids]
                                                          + [fid for result in results for fid in result.fact_ids])]
    first = next(iter([*body, *main]), None)
    if first is None or concludes(first):
        return first and (whole_gap(first, question, analysis.ledger) or first)
    shown = {fact.id for fact in body}
    pool = [fact for fact in [*body, *main] if kind_of(fact) in CONCLUDING_KINDS]
    if not pool:
        return first                                 # nothing better was computed: say what there is
    return min(pool, key=lambda fact: (CONCLUDING_KINDS.index(kind_of(fact)), fact.id not in shown,
                                       -fact.scores.get("priority", 0.0)))


def asked_by_group(question, ledger) -> list[Fact]:
    """The median, lowest or highest value of each group where the question asks for one, the largest first. The tests between
    the groups are about their means, so their result is no answer to it. A comparison of survival is one: it is about the
    whole time to the event."""
    asked = {(m.field, m.aggregation) for m in getattr(question, "measures", None) or () if m.aggregation in ("median", "min", "max")}
    asked -= {(f.measure, "median") for f in ledger.facts if claim_kind(f) in ("hazard", "hazard_change")}
    return [f for f in ledger.facts if f.type == "F01" and f.focus and not f.subspace and (f.measure, f.aggregation) in asked]


def whole_gap(fact: Fact, question, ledger) -> Fact | None:
    """The total gap to a plan that this fact is one category's part of, or None. "How did costs compare with the budget,
    and where" is answered by the total first. A question about one category it names keeps the part."""
    if fact.type not in ("F03", "F17") or not fact.focus or getattr(question, "focus", None):
        return None
    totals = [f for f in ledger.facts if claim_kind(f) == "gap" and not f.focus and not f.subspace
              and (f.measure, f.method_id) == (fact.measure, fact.method_id)]
    return next((f for f in totals if f.value.unit == fact.value.unit), next(iter(totals), None))


def _ranked_parts(total: Fact, question, ledger) -> list[Fact]:
    """The categories a total gap to a plan splits into, the largest part on its side first. The breakdown the question
    asks for comes before any other."""
    if claim_kind(total) != "gap" or total.focus or not total.value.number:
        return []
    parts: dict[str, list[Fact]] = {}
    for f in ledger.facts:
        if (f.type == "F17" and f.focus and not f.subspace and "share_of_net_pct" in f.params
                and (f.measure, f.method_id) == (total.measure, total.method_id)):
            parts.setdefault(f.breakdown, []).append(f)
    asked = [b.field for b in getattr(question, "breakdowns", None) or () if b.field in parts]
    if not parts:
        return []
    # share_of_net_pct is positive for a part on the side of the total, whichever side that is.
    return sorted((f for f in parts[next(iter(asked), next(iter(parts)))] if f.focus[0].value != MISSING),
                  key=lambda f: -f.params["share_of_net_pct"])


def gap_parts(total: Fact, question, ledger) -> list[Fact]:
    """What a total gap to a plan is read with: the category that adds most to it, then the one that offsets most of it.
    Without an offset worth naming, the second largest addition."""
    ranked, least = _ranked_parts(total, question, ledger), 100 * rules()["semantic"]["missing_share"]
    same = [f for f in ranked if f.params["share_of_net_pct"] > 0]
    offsets = [f for f in reversed(ranked) if -f.params["share_of_net_pct"] >= least]
    return same[:1] + (offsets[:1] or same[1:2]) if same else []


def second_part(total: Fact, question, ledger) -> list[Fact]:
    """The second largest addition to a total gap, when it is worth naming and `gap_parts` does not hold it yet."""
    told = {f.id for f in gap_parts(total, question, ledger)}
    return [f for f in _ranked_parts(total, question, ledger)[1:2]
            if f.id not in told and f.params["share_of_net_pct"] >= 100 * rules()["semantic"]["missing_share"]]


def material_parts(total: Fact, question, ledger) -> tuple[list[Fact], list[Fact]]:
    """(parts that add to a total gap, parts that offset it) which are large enough to act on, the largest first."""
    least = 100 * rules()["semantic"]["missing_share"]
    ranked = _ranked_parts(total, question, ledger)
    adds = [f for f in ranked if f.params["share_of_net_pct"] >= least]
    return adds or ranked[:1], [f for f in reversed(ranked) if -f.params["share_of_net_pct"] >= least]


def leading_pair(total: Fact, question, ledger) -> tuple[Fact, Fact, float] | None:
    """(the two largest parts on the side of a total gap, the sum of everything on that side, which they are a share of).
    The parts that offset the gap stay out of the base, so the share cannot pass 100%. None when one part says it all, or
    when rows without a category hold some of the gap."""
    if any(f.focus[0].value == MISSING for f in ledger.facts if f.type == "F17" and f.focus and "share_of_net_pct" in f.params
           and (f.measure, f.method_id) == (total.measure, total.method_id)):
        return None
    same = [f for f in _ranked_parts(total, question, ledger) if f.params["share_of_net_pct"] > 0]
    if len(same) < 3 or same[1].params["share_of_net_pct"] < 100 * rules()["semantic"]["missing_share"]:
        return None
    return same[0], same[1], sum(f.value.number for f in same)


def shift_of(part: Fact, ledger) -> Fact | None:
    """The lasting shift the scan found in the gap of this category, or None. The largest one when there are several."""
    found = [f for f in ledger.facts if is_level_shift(f) and f.measure == part.measure and f.breakdown == part.breakdown
             and {p.value for p in (*f.focus, *f.subspace)} == {part.focus[0].value} and f.value.number * part.value.number > 0]
    return max(found, key=lambda f: abs(f.value.number), default=None)


def standing(fact: Fact) -> str:
    """What a category leads in by this fact: its share moved, it has a trend, its place in a ranking, or a statistic."""
    kinds = {"F16": "share_change", "F08": "trend"}
    return kinds.get(fact.type) or ("rank" if claim_kind(fact) == "rank_change" else fact.aggregation or "")


def leader_of(fact: Fact, ledger) -> tuple[str, str] | None:
    """(column, category) when this fact puts one category before all others of its column, or None. A change or a typical
    value leads only when the ledger holds no larger one."""
    held = fact.subspace if fact.type == "F08" else fact.focus
    if fact.type == "F05":
        names = fact.params.get("categories") or ()
        return (fact.breakdown, str(names[0])) if len(names) == 1 and not fact.subspace else None
    if len(held) != 1 or fact.type != "F08" and fact.subspace:
        return None
    if fact.type in ("F04", "F06"):
        return (held[0].field, held[0].value) if fact.params.get("rank") == 1 else None
    if fact.type not in ("F08", "F16") and not (fact.type == "F01" and fact.aggregation in ("median", "mean")):
        return None

    def of(f: Fact) -> list:
        return f.subspace if f.type == "F08" else f.focus

    same = [f for f in ledger.facts if (f.type, f.measure, f.aggregation, f.method_id, f.value.unit) == (
        fact.type, fact.measure, fact.aggregation, fact.method_id, fact.value.unit) and len(of(f)) == 1 and of(f)[0].field == held[0].field]
    height = (lambda f: f.value.number) if fact.type == "F01" else (lambda f: abs(f.value.number))
    first = [f for f in same if height(f) == max(map(height, same))]
    return (held[0].field, held[0].value) if len(same) > 1 and {of(f)[0].value for f in first} == {held[0].value} else None


def leads_apart(answer: Fact | None, plan: FigurePlan) -> list[Fact]:
    """What the main pictures say of categories that lead by another measure of the question than the answer does, where that
    is another category. Empty when all of them point to the same one, so that nothing has to be explained."""
    lead = leader_of(answer, plan.ledger) if answer is not None else None
    if lead is None:
        return []
    found: dict[tuple, Fact] = {}
    for figure in plan.body():
        fact = plan.ledger.get(figure.title_fact_id)
        other, basis = leader_of(fact, plan.ledger), (fact.measure, standing(fact))
        if other and other[0] == lead[0] and other[1] != lead[1] and basis != (answer.measure, standing(answer)):
            found.setdefault(basis, fact)
    return list(found.values())


def opposite_trend(plan: FigurePlan, column: str) -> Fact | None:
    """The largest trend of a category that runs against the one a main picture is titled with, among those noted beside it."""
    for figure in plan.body():
        lead = plan.ledger.get(figure.title_fact_id)
        if lead.type != "F08" or [part.field for part in lead.subspace] != [column]:
            continue
        noted = [plan.ledger.get(fid) for fid in note_fact_ids(figure, plan)]
        against = [f for f in noted if f.type == "F08" and f.measure == lead.measure and [p.field for p in f.subspace] == [column]
                   and separated(f) and f.value.number * lead.value.number < 0]
        if against:
            return max(against, key=lambda f: abs(f.value.number))
    return None


def _support(answer: Fact | None, question, analysis) -> list[str]:
    """What the answer is read with: for a total gap the categories on either side of it, for a model summary how well
    the model fits and the input that comes next."""
    if answer is not None and (parts := gap_parts(answer, question, analysis.ledger)):
        return [f.id for f in [*parts, *second_part(answer, question, analysis.ledger)]]
    if answer is not None and answer.id in (groups := [f.id for f in asked_by_group(question, analysis.ledger)]):
        return [fid for fid in groups if fid != answer.id][:2]
    if answer is not None:
        # What the question asks beside the answer: the stretch after its date, or whether the stated goal was reached.
        wanted = STRETCHES if claim_kind(answer) in STRETCHES else ("goal_gap",)
        beside = [f.id for f in analysis.ledger.facts if claim_kind(f) in wanted and f.id != answer.id and f.measure == answer.measure]
        if beside and claim_kind(answer) != "model_driver":
            return beside
    if answer is None or claim_kind(answer) != "model_driver":
        return []
    result = next(r for r in analysis.results if answer.id in r.fact_ids)
    facts = [analysis.ledger.get(fid) for fid in result.fact_ids]
    fit = [f.id for f in facts if claim_kind(f) == "model_fit"]
    return fit[:1] + [f.id for f in facts if f.params.get("rank") == 2 and claim_kind(f) == "model_contribution"][:1]


# ---------------------------------------------------------------- what a number has to be read with

MISSING = "(missing)"                                # the segment of rows without a category (analysis/methods/describe.py)


def zero_share(fact: Fact, profile) -> float:
    """The share of zeros behind a mean, 0 for any other number. A yes/no column has a rate, which needs no such note."""
    if "zero_share" in fact.params:
        return fact.params["zero_share"]
    column = next((c for c in profile.columns if c.name == fact.measure), None) if profile else None
    if column is None or fact.aggregation != "mean" or fact.value.unit == "%" or column.n_unique <= 2:
        return 0.0
    return column.zero_rate or 0.0


def contributions(fact: Fact, ledger) -> list[Fact]:
    """The parts of the total change that `fact` belongs to: one fact per segment of its breakdown."""
    if not fact.breakdown:
        return []
    return [f for f in ledger.facts if f.type == "F17" and f.focus and "share_of_net_pct" in f.params
            and (f.measure, f.breakdown, f.method_id) == (fact.measure, fact.breakdown, fact.method_id)]


def missing_share(fact: Fact, ledger) -> float:
    """The part of a change that lies in rows without a category, relative to the whole change (or to the sum of the
    absolute changes when they offset each other)."""
    if "missing_share" in fact.params:
        return fact.params["missing_share"]
    parts = {f.focus[0].value: f.value.number for f in contributions(fact, ledger)}
    if MISSING not in parts or any(part.value == MISSING for part in fact.focus):
        return 0.0
    net, sizes = abs(sum(parts.values())), [abs(v) for v in parts.values()]
    total = net if net >= max(sizes) else sum(sizes)
    return abs(parts[MISSING]) / total if total else 0.0


def is_level_shift(fact: Fact) -> bool:
    return (fact.type == "F09" and "at" in fact.params and fact.value.number != 0
            and fact.params.get("rejects_null") is not False)


def is_calm(fact: Fact) -> bool:
    """Does the fact say that no period was unusual?"""
    return claim_kind(fact) == "anomaly_count" and fact.value.number == 0


def cautions(fact: Fact, ledger, profile, shown: list[Fact], language: str) -> list[str]:
    """Short notes for the source line, so that a number is not read as something it does not say. `shown` are the facts
    the other slides state."""
    limits, notes = rules()["semantic"], []
    if zero_share(fact, profile) >= limits["zero_share"]:
        notes.append(phrase(language, "zero_mean"))
    if missing_share(fact, ledger) >= limits["missing_share"]:
        notes.append(phrase(language, "missing_part"))
    if is_calm(fact) and any(is_level_shift(other) and other.measure == fact.measure for other in shown):
        notes.append(phrase(language, "single_periods"))
    if _rounding_shows(fact, ledger, language):
        notes.append(phrase(language, "before_rounding"))
    return notes


def _rounding_shows(fact: Fact, ledger, language) -> bool:
    """Do the two printed values behind a difference differ by something else than the printed difference (41.9% and
    43.7% for 1.7 pp)? Then the reader who subtracts them finds another number."""
    p, (decimals, _) = fact.params, display(fact, language)
    pair = [(p.get("share_first_pct"), p.get("share_last_pct")), (p.get("goal"), p.get("rate_pct"))]
    if len(found := comparison_facts(fact, ledger)) == 2 and claim_kind(fact) != "typical_gap":
        pair.append((found[1].value.number, found[0].value.number))
    low, high = next(((a, b) for a, b in pair if a is not None and b is not None), (None, None))
    if low is None or abs(high - low - fact.value.number) > 10.0 ** -decimals:
        return False                            # the number is not the difference of these two
    return round(round(high, decimals) - round(low, decimals), decimals) != round(fact.value.number, decimals)


def rows_without_category(fact: Fact, ledger, profile) -> Fact | None:
    """The count of rows left out of this breakdown because their category is empty, or None. The scan of the data drops
    these rows (insight/detect.py). For any other fact its own n has to show it."""
    if not fact.breakdown or not profile or not profile.has_column(fact.breakdown):
        return None
    empty = profile.column(fact.breakdown).missing_count
    scanned = fact.origin == "stats_only" and fact.type in ("F04", "F06", "F07", "F16")
    if not empty or not (scanned or fact.value.n == profile.n_rows - empty):
        return None
    key = f"@no_category.{fact.breakdown}"
    known = next((f for f in ledger.facts if f.id == key), None)
    if known is None:
        known = Fact(id=key, type="F01", definition=f"Rows without a value of {fact.breakdown}", aggregation="count",
                     value=FactValue(number=empty, display_decimals=0), code_ref="slideengine.story.planner:rows_without_category")
        ledger.facts.append(known)
    return known


# ---------------------------------------------------------------- one message per slide

def title_key(figure: Figure, fact: Fact) -> str | None:
    """The wording a secondary view has of its own, whatever its lead fact says."""
    table, kind = figure.record.profile_snapshot.get("table"), claim_kind(fact)
    if table == "effect" and figure.spec.registry_id == "CH-1017" and fact.type != "F01":
        return "difference_ci"
    if table == "cumulative" and kind == "assignment_effect":
        return "cumulative_gap"
    if table == "reliability" and kind == "hazard":
        return "reliability"
    if table == "schoenfeld":
        status = fact.checks.get("diagnostics", {}).get("DX-05")
        return "schoenfeld_" + status if status in ("passed", "triggered") else rules()["chart_titles"].get(table)
    return rules()["chart_titles"].get(table)


def _has_time_axis(table: pd.DataFrame) -> bool:
    return "period" in table or any(pd.api.types.is_datetime64_any_dtype(table[column]) for column in table)


def message_key(figure: Figure, fact: Fact) -> tuple:
    """Two pictures with the same key tell the reader the same thing: the same measure, for the same part of the data,
    against the same basis, over time or not, in the same kind of statement."""
    params = fact.params
    basis = params.get("baseline") or params.get("reference") or params.get("pair") or ""
    scope = (fact.breakdown or "", *((part.field, part.value) for part in [*fact.focus, *fact.subspace]))
    worded = claim_kind(fact)
    role = title_key(figure, fact) or (fact.definition if worded == fact.type else f"{worded}: {fact.type}")
    return fact.measure or "", scope, str(basis), _has_time_axis(figure.table), role


def ice_spread(table: pd.DataFrame, x: str, y: str, series: str) -> float:
    """How far apart individual curves are once each is centred on its own mean, relative to the height of the curves.
    Zero means that the model is additive in this feature, so every curve is the average curve moved up or down."""
    curves = table.pivot_table(index=x, columns=series, values=y, aggfunc="mean").dropna()
    if curves.empty or curves.shape[1] < 2:
        return float("inf")
    centred = curves - curves.mean()
    height = float(np.ptp(curves.to_numpy()))
    return float((centred.max(axis=1) - centred.min(axis=1)).max()) / max(height, 1.0)


def _source_table(figure: Figure, plan: FigurePlan) -> pd.DataFrame:
    exhibit = plan.selection.exhibit(figure.exhibit_id)
    return plan.selection.sources[exhibit.source_id].tables.get(exhibit.table_name, figure.table)


def _same_curve(figures: list[Figure], plan: FigurePlan) -> dict[str, tuple[Figure, str]]:
    """{individual-curve chart id: (average-curve chart of the same feature, reason)} for additive models."""
    views, most = rules()["additive_views"], rules()["additive_views"]["max_spread"]
    found = {}
    for ice in figures:
        if ice.record.chosen != views["individual"]:
            continue
        table, fields = _source_table(ice, plan), ice.spec.fields
        features = set(table["feature"]) if "feature" in table else set()
        average = next((f for f in figures if f.record.chosen == views["average"] and features
                        and set(_source_table(f, plan).get("feature", ())) == features), None)
        if average is None or not {"x", "y", "series"} <= set(fields):
            continue
        spread = ice_spread(ice.table, fields["x"], fields["y"], fields["series"])
        if spread < most:
            found[ice.spec.id] = (average, f"every individual curve has the shape of the average curve (spread {spread:.0e})")
    return found


def _absorb(plan: FigurePlan, keep: Figure, extra: Figure, reason: str) -> None:
    """Show `extra` through `keep`. Its decision stays on record as selected and not published."""
    keep.sub_question_ids = list(dict.fromkeys([*keep.sub_question_ids, *extra.sub_question_ids]))
    keep.fact_ids = list(dict.fromkeys([*keep.fact_ids, *extra.fact_ids]))
    extra.record.merged_into = keep.spec.id
    # Nothing is drawn for it, so there is no picture and no drawing error to report.
    extra.record.profile_snapshot.update(rendered=None, drawing_errors=[], merge_reason=reason)
    exhibit = plan.selection.exhibit(extra.exhibit_id)
    exhibit.reason += f"; shown by {keep.spec.id}: {reason}"


def _demote(plan: FigurePlan, keep: Figure, extra: Figure) -> None:
    """The same message seen in other data: kept for reference, out of the story."""
    keep.sub_question_ids = list(dict.fromkeys([*keep.sub_question_ids, *extra.sub_question_ids]))
    _place(plan, extra, "appendix", f"it repeats the message of {keep.spec.id}",
           load_insight_rules().filters.rule_id("duplicates", "same_message"))


def _asked_columns(question) -> set[str]:
    """The columns the question splits by, whether it names the column or says it in other words. A column the engine
    filled in by a rule of its own ("default") was not asked for."""
    return {b.field for b in question.breakdowns if b.match_type != "default"}


def _split_columns(fact: Fact, question) -> set[str]:
    """The columns whose categories this fact is about, less the ones the question filters by."""
    split = {part.strip() for part in (fact.breakdown or "").split(",") if part.strip()}
    return (split | {part.field for part in [*fact.focus, *fact.subspace]}) - {item.field for item in question.filters}


def _unasked(figure: Figure, question, plan: FigurePlan) -> bool:
    """Does this picture split the data by another column than the one the question asks for? Only a finding of the scan
    counts, which answers no sub-question. One that explains a major part of the change (PLC-6) keeps its slide."""
    asked = _asked_columns(question)
    fact = plan.ledger.get(figure.title_fact_id)
    if (not asked or fact.origin != "stats_only" or fact.answers or figure.sub_question_ids or figure.record.path == "requested"
            or load_insight_rules().filters.rule_id("placement", "major_change_share")
            in plan.selection.exhibit(figure.exhibit_id).rules):
        return False
    split = _split_columns(fact, question)
    return bool(split) and not split & asked


def _asked_instead(figure: Figure, question, plan: FigurePlan) -> Figure | None:
    """The finding on the breakdown that was asked for which lost its place to this unasked one, or None. The scan gets a
    limited number of slides (PLC-2). Only a finding that this limit alone kept out can take the slide: the same kind of
    finding first, then the one with the highest priority."""
    limit = load_insight_rules().filters.rule_id("placement", "stats_only_limit")
    shown = {message_key(f, plan.ledger.get(f.title_fact_id)) for f in plan.body()}
    lead, found = plan.ledger.get(figure.title_fact_id), []
    for other in plan.appendix():
        fact = plan.ledger.get(other.title_fact_id)
        if (fact.origin == "stats_only" and _split_columns(fact, question) & _asked_columns(question)
                and plan.selection.exhibit(other.exhibit_id).rules == [limit] and fact.scores.get("strength", 0.0) > 0
                and message_key(other, fact) not in shown):
            found.append(((fact.type != lead.type, -fact.scores.get("priority", 0.0)), other))
    return min(found, key=lambda item: item[0])[1] if found else None


def _place(plan: FigurePlan, figure: Figure, placement: str, reason: str, rule: str) -> None:
    """Move a picture between the body and the appendix, with its records and its name."""
    exhibit = plan.selection.exhibit(figure.exhibit_id)
    snapshot, points = figure.record.profile_snapshot, {p.name: p for p in figure.record.points}
    planned = f"Placement in {figure.placement}: {snapshot['placement_reason']}"
    figure.placement = exhibit.placement = placement
    exhibit.reason += f"; moved to the {placement}: {reason}"
    exhibit.rules.append(rule)
    snapshot.update(placement=placement, placement_reason=exhibit.reason, placement_rules=list(exhibit.rules))
    # The record says once where the picture is. How it came there stays in the reason.
    points["chart"].reason = points["chart"].reason.replace(planned, f"Placement in {placement}: {exhibit.reason}")
    for note in plan.selection.notes:
        if note.exhibit_id == exhibit.id:
            note.status, note.rules = placement, [*note.rules, rule]
            note.reason += f"; moved to the {placement}: {reason}"
    points["arrangement"].reason += f". Moved to the {placement}: {reason}"
    letter = "A" if placement == "appendix" else "C"
    numbers = [int(f.spec.id[1:]) for f in plan.figures if re.fullmatch(letter + r"\d+", f.spec.id)]
    _rename(plan, figure, f"{letter}{max(numbers, default=0) + 1:02d}")


def _rename(plan: FigurePlan, figure: Figure, name: str) -> None:
    """Appendix charts are called A.., and the facts for single cells of a chart's table carry the name of the chart."""
    old, cells = figure.spec.id, {}
    for fact in plan.ledger.facts:
        if fact.id.startswith(f"FIG.{old}."):
            cells[fact.id] = f"FIG.{name}." + fact.id.removeprefix(f"FIG.{old}.")
            fact.id, fact.definition = cells[fact.id], name + fact.definition.removeprefix(old)
    figure.spec.id = figure.record.chart_id = name
    figure.spec.fact_ids = [cells.get(fid, fid) for fid in figure.spec.fact_ids]
    figure.fact_ids = [cells.get(fid, fid) for fid in figure.fact_ids]


def _without_repeats(question, plan: FigurePlan) -> tuple[FigurePlan, dict[str, list[str]], list[Figure]]:
    """(plan of the published figures, {chart: charts it absorbed}, absorbed figures)."""
    by_user = {sq.id for sq in question.sub_questions if sq.source == "user"}
    evidence_methods = load_insight_rules().filters.placement["chart_belongs_in_appendix"]["evidence_methods"]
    first: dict[tuple, Figure] = {}
    absorbed: dict[str, list[str]] = {}
    gone: list[Figure] = []
    moved: dict[str, str] = {}                       # body name -> appendix name
    same_curve = _same_curve(plan.body(), plan)

    def protected(extra: Figure, keep: Figure) -> bool:
        """What the reader asked for by name, and what answers a question of their own, keeps its slide."""
        return (extra.record.path == "requested" or extra.record.method_id in evidence_methods
                or bool((set(extra.sub_question_ids) - set(keep.sub_question_ids)) & by_user))

    for figure in plan.body():
        if figure.spec.id in same_curve:
            keep, reason = same_curve[figure.spec.id]
            if not protected(figure, keep):
                _absorb(plan, keep, figure, reason)
                absorbed.setdefault(keep.spec.id, []).append(figure.spec.id)
                gone.append(figure)
                continue
        keep = first.setdefault(message_key(figure, plan.ledger.get(figure.title_fact_id)), figure)
        if keep is figure or protected(figure, keep):
            continue
        same_data = (keep.record.profile_snapshot.get("source"), keep.record.profile_snapshot.get("table")) == (
            figure.record.profile_snapshot.get("source"), figure.record.profile_snapshot.get("table"))
        if same_data:
            _absorb(plan, keep, figure, "the same data and the same message")
            absorbed.setdefault(keep.spec.id, []).append(figure.spec.id)
            gone.append(figure)
        elif len(plan.body()) - len(gone) > MIN_BODY:       # a second view of the answer is better than a story of one picture
            old = figure.spec.id
            _demote(plan, keep, figure)
            moved[old] = figure.spec.id
    for figure in plan.body():
        if any(figure is other for other in gone) or not _unasked(figure, question, plan):
            continue
        instead = _asked_instead(figure, question, plan)
        if instead is None and len(plan.body()) - len(gone) <= MIN_BODY:
            continue
        rule = load_insight_rules().filters.rule_id("placement", "stats_only_limit")
        for item, placement, reason in ((figure, "appendix", "the question asks for another breakdown"),
                                        (instead, "body", "it shows the breakdown the question asks for")):
            if item is not None:
                old = item.spec.id
                _place(plan, item, placement, reason, rule)
                moved[old] = item.spec.id
    # A chart that stands for another one can itself have moved or been absorbed since.
    target = {figure.spec.id: figure.record.merged_into for figure in gone}
    for figure in gone:
        name = figure.record.merged_into
        while name in target:
            name = target[name]
        figure.record.merged_into = moved.get(name, name)

    def place(figure: Figure) -> int:
        """Body, then appendix, in the order of the chart plan. One row is read after the model or the group it comes
        from, and a chart moved to the appendix follows the ones planned for it."""
        if figure.placement == "body":
            return scope_kind(plan.ledger.get(figure.title_fact_id)) == "single_observation"
        return 3 if figure.spec.id in moved.values() else 2

    kept = sorted((f for f in plan.figures if not any(f is other for other in gone)), key=place)
    return replace(plan, figures=kept), absorbed, gone


# ---------------------------------------------------------------- how one picture follows the last

def _bridge(before: Figure | None, after: Figure, plan: FigurePlan, question, language: str) -> str:
    """A short cue where the chart stage flagged that two or more things change at once (DK-8)."""
    if before is None or "DK-8" not in after.deck_flags:
        return ""
    old, new = plan.ledger.get(before.title_fact_id), plan.ledger.get(after.title_fact_id)

    def dims(fact):
        return {part.strip() for part in (fact.breakdown or "").split(",") if part.strip()} | {p.field for p in fact.subspace}

    if old.measure != new.measure:
        label = local_label(label_for(new, question), language)
        text = phrase(language, "bridge_measure", label=label) if label else ""
    elif added := sorted(dims(new) - dims(old)):
        # The question's own words can name one group of the column ("the new page"), so the column names itself.
        text = phrase(language, "bridge_drill", field=added[0].replace("_", " "))
    elif _has_time_axis(after.table) and not _has_time_axis(before.table):
        text = phrase(language, "bridge_time")
    elif dims(old) - dims(new):
        text = phrase(language, "bridge_whole")
    else:
        return ""
    # A name with a digit would read as a number no fact supports, and an English name breaks a Korean sentence.
    return "" if re.search(r"\d", text) or (language == "ko" and re.search("[A-Za-z]{3,}", text)) else text


# ---------------------------------------------------------------- what to decide

def decision_rule(fact: Fact, language: str, *, randomized: bool, threshold: float | None = None) -> str | None:
    """The next decision an estimated difference and its interval support, or None when neither applies.

    The reader's own minimum worthwhile effect is used when it is given. Without one the sentence names the values at
    which the decision changes. It never supposes a threshold. Without random assignment the difference may have another
    cause, so the sentence asks to verify or to pilot, never to roll out.
    """
    v = fact.value
    if v.ci_low is None or v.ci_kind not in ("confidence", "credible") or null_value(fact) != 0:
        return None
    if not randomized:
        unfavorable = fact.params.get("favorable") is False and separated(fact)
        if unfavorable and fact.params.get("switched"):         # nobody is left to extend the change to
            return config.phrase(language, "decision_and_limits", "switched_unfavorable", value=number(fact, language))
        return phrase(language, "decide_observed_unfavorable" if unfavorable else "decide_observed", value=number(fact, language))
    decimals, unit = display(fact, language)
    low, high = v.ci_low, v.ci_high
    if low <= 0 <= high:
        return phrase(language, "decide_uncertain", value=number(fact, language))
    if fact.params.get("favorable") is False:
        return phrase(language, "decide_unfavorable", value=number(fact, language))
    if fact.params.get("favorable") is None:
        return None
    near, far = sorted((abs(low), abs(high)))              # the size of the gain, whichever direction is good
    words = dict(low=format_number(near, decimals, unit), high=format_number(far, decimals, unit))
    if threshold is None:
        return phrase(language, "decide_conditional", **words)
    limit = abs(threshold)
    key = "decide_above" if near >= limit else "decide_below" if far < limit else "decide_between"
    return phrase(language, key, threshold=format_number(limit, max(decimals, decimal_places(limit)), unit), **words)


def mark_switched(ledger, frame: pd.DataFrame) -> None:
    """Note on every difference between two groups whether its group took the place of all others: each group has dates of
    its own and this one has the latest. No part of the units kept the earlier state then, so the change is complete."""
    latest: dict[str, str | None] = {}
    for fact in ledger.facts:
        if fact.type != "F02" or len(fact.focus) != 1 or "baseline" not in fact.params or fact.focus[0].field not in frame:
            continue
        column = fact.focus[0].field
        if column not in latest:
            latest[column] = (dated_levels(frame, column) or [None])[-1]
        if str(fact.focus[0].value) == latest[column]:
            fact.params["switched"] = True


def decimal_places(value: float) -> int:
    return min(6, len(f"{value:.6f}".rstrip("0").partition(".")[2]))


def decision_purpose(sub_question, language: str) -> tuple[str, str]:
    """(what the answer is for, in the words of the sub-question, why the deck cannot print it: "" when it can). Column names
    and English in a Korean deck stay out."""
    text = (sub_question.decides or "").strip().rstrip(".") if sub_question else ""
    if not text:
        return "", ""
    return text, ("it is not in the language of the report" if bool(re.search("[가-힣]", text)) != (language == "ko") else
                  "it names a column of the data" if "_" in text else
                  "it holds a number that no fact supports" if re.search(r"\d", text) else "")


def decision_note(sub_question, language: str) -> str:
    """The line of the closing slide that says what the answer is for, or "" (see `decision_purpose`)."""
    text, fault = decision_purpose(sub_question, language)
    return phrase(language, "decision_note", decides=text[:1].lower() + text[1:]) if text and not fault else ""


# ---------------------------------------------------------------- the stage

def answers_question(fact: Fact, sub_question, question) -> bool:
    """Does this fact answer the sub-question? Either the analysis says so, or a standard sub-question asks for exactly
    this type of fact, for the measure and the breakdown of the question. A question in the reader's own words can ask
    for more than its types say, so only the analysis can link a fact to it."""
    if sub_question.id in fact.answers or _counts_directions(fact, sub_question):
        return True
    if sub_question.source != "template":
        return False
    if on_topic(fact, sub_question, question):
        return True
    if fact.type != sub_question.allowed_fact_types[0] or fact.subspace:
        return False
    measures = set(sub_question.measures) or {m.field for m in question.measures}
    return fact.measure in measures and (not fact.breakdown or fact.breakdown in {b.field for b in question.breakdowns})


# The standard sub-questions (rules.yaml `unanswered`) that more fact types answer than the one the template asks for:
# "how large is the difference between the groups" is answered by a difference, a gap to plan or a part of the change.
# The deck, its records and the check of the finished deck (verify/semantic.py, SEM-1) all read this one rule.
TOPIC_TYPES = {"difference": ("F02", "F03", "F17")}


def on_topic(fact: Fact, sub_question, question) -> bool:
    """Does this fact state what the sub-question is about, whatever the analysis linked it to? It must be about a group
    of the breakdown that was asked for, and about the same measure."""
    if fact.type not in TOPIC_TYPES.get(match_rule("unanswered", sub_question.text), ()) or not (fact.focus or fact.subspace):
        return False
    measures = set(sub_question.measures) or {m.field for m in question.measures}
    return fact.measure in measures and fact.breakdown in {b.field for b in question.breakdowns}


# Words that end "the share of ..." in a question: what follows says how the share is compared, not what it is of.
_SHARE_ENDS = (r"differ\w*|chang\w*|var(?:y|ies)|depend\w*|reach\w*|between|by|in|within|across|among|under|for|from|to|per|at|and|or|"
               r"than|with|over")


def asks_share_of(text: str, value: str) -> bool:
    """Does the question ask how large a part of the rows, or how many of them, have this value: "the share of parcels
    that are still open"? Any words that describe the rows may stand between the amount and the value."""
    word = r"(?<![\w.,-])" + re.escape(value) + r"(?![\w]|[.,]\d)"
    amount = r"\b(?:share|proportion|percentage|fraction|number|how many)\s+"
    return bool(re.search(rf"{amount}(?:(?:[\w-]+\s+){{0,2}}|(?:(?!(?:{_SHARE_ENDS})\b)[\w-]+\s+)*){word}"
                          rf"|{re.escape(value)}\w*\s+(?:\S+\s+)?(?:비율|비중|수|건수)", text, re.I))


def splits_between(text: str, values) -> bool:
    """Does the question name two values of one column side by side, "within both the north and the south sites"? Then it
    asks for a result in each of them. `text` and `values` come in the same normal form."""
    named = [re.escape(value) for value in dict.fromkeys(v.strip() for v in values) if any(c.isalpha() for c in value)]
    joined = r"(?: \w+)? (?:and|or|versus|vs)(?: the| both)? |(?:와|과|이나|나) "
    return any(re.search(rf"(?<!\w){a}(?:{joined}){b}(?![a-z0-9])", text) for a in named for b in named if a != b)


def asks_row_count(fact: Fact, sub_question, question) -> bool:
    """Does a standard sub-question ask for the very number of rows this fact counts, not for a comparison of groups or for
    the rows that meet a condition? A question in free words can hold a condition, so none of these counts."""
    return (sub_question.source == "template" and sub_question.id in fact.answers and fact.type == sub_question.allowed_fact_types[0]
            and match_rule("unanswered", sub_question.text) not in ("difference", "distribution", "attributes")
            and fact.measure in (set(sub_question.measures) or {m.field for m in question.measures}))


def prints_row_count(fact: Fact, text: str) -> bool:
    """Is this fact the count of all rows, and does the text print it as its whole sample ("· n = 290") or as the whole
    of a share ("(188 of 290)", "(290건 중 188건)")? The count of one group stands behind the name of the group, and a
    count of distinct items is not the number of rows."""
    v = fact.value
    if (fact.type != "F01" or fact.aggregation != "count" or fact.breakdown or fact.focus or fact.subspace
            or v.number is None or v.number != v.n):
        return False
    whole = re.escape(format_number(v.number, 0, ""))
    return bool(re.search(rf"(?:^|·)\s*n\s*=\s*{whole}(?!\w|[.,]\d)|\([\d,]+ of {whole}(?!\w|[.,]\d)|(?<![\d.,]){whole}건 중 [\d,]+건\)", text))


def counts_rows_by(text: str, fact: Fact, column: str) -> int | None:
    """The number of rows of one category of `column`, where this fact holds it and the text prints it beside the name of
    the category: "Never late 12.4% (36)". None for a distinct count, and for a category inside another one."""
    if (fact.aggregation != "count" or fact.breakdown != column or fact.subspace
            or [part.field for part in fact.focus] != [column]):
        return None
    count = fact.params.get("count") if fact.type == "F04" else fact.value.number if fact.type in ("F01", "F06") else None
    if count is None:
        return None
    name, shown = re.escape(str(fact.focus[0].value)), re.escape(format_number(count, 0, ""))
    beside = rf"(?<!\w){name}(?!\w)[^·\n]*?(?<![\d.,]){shown}(?!\d|[.,]\d|\s?%)"
    return int(count) if re.search(beside, text, re.I) else None


def asks_rows_of_each(sub_question, units: set[str]) -> bool:
    """Does a question in free words ask how many rows there are, by what one row is ("How many orders fall into ...")? A
    word before the unit ("how many late orders") is a condition, and then all rows of a category are not its answer."""
    if sub_question.source == "template":
        return False
    found = re.search(r" (?:how many|number of) (?:of )?(?:the |all )?(\w+) ", stems(sub_question.text))
    return bool(found and found[1] in units) or bool(re.search(r"몇\s?(?:건|행)|건수", sub_question.text))


def _time_limits(question, profile) -> tuple | None:
    """(column, first, last period) of a stated time range that leaves rows out, None when all rows are in it. The analysis
    reads the range in periods of the grain (analysis/context.py), so "to 2025-12" holds the 31st, and it leaves out rows
    without a date."""
    time = getattr(question, "time", None)
    if time is None or not (time.start or time.end):
        return None
    column = next((c for c in getattr(profile, "columns", None) or [] if c.name == time.field), None)
    freq = _PERIOD_FREQ.get(time.grain or getattr(column, "grain", None))
    if freq is None or column is None or not (column.time_start and column.time_end):
        return time.field, time.start, time.end
    start, end = (pd.Period(value, freq=freq) if value else None for value in (time.start, time.end))
    if not column.missing_count and (start is None or start <= pd.Period(column.time_start, freq=freq)) and (
            end is None or end >= pd.Period(column.time_end, freq=freq)):
        return None
    return time.field, start and start.start_time, end and end.end_time


def same_rows(question, other, profile=None) -> bool:
    """Do two questions on one table analyse the same rows of it? `profile`: of that table. With it, a stated period that
    covers the whole table counts as no limit."""
    def limits(q):
        return [getattr(q, "filters", None) or [], _time_limits(q, profile)]
    return limits(question) == limits(other)


def stems(text: str) -> str:
    """The words of a text in the singular, one space around each."""
    words = re.findall(r"[^\W_]+", text.casefold())
    return f" {' '.join(re.sub(r'(?<=ch|sh|ss)es$|(?<=x)es$|(?<=[^s])s$', '', re.sub(r'ies$', 'y', word)) for word in words)} "


# What stands before the name of a column when a question asks for a result in every one of its categories, and when some of
# them or one of them will do.
_OF_EACH = r"each|every|all|same|across|by|per|within|among|individual|different|between|각|모든|같은|동일한"
_OF_SOME = r"some|any|which|what|어느|어떤|일부|특정"


def asked_by(text: str, names: set[str], found: set[str], *, each: bool = False) -> bool:
    """Does the question ask for its answer by this column: "in each branch", "of the same branch", "by district", "지점별"?
    In "three-week branches" the same word only says what is compared. `found`: names already asked by, which "and"
    continues. All of them come from `stems`. `each`: only where it asks for every category, not "in which branch" and not
    "within the largest branch"."""
    before = f"({_OF_EACH})(?! (?:the|a|an|one) )" if each else f"({_OF_EACH}|{_OF_SOME})"
    for name in names:
        word = re.escape(name.strip())
        which = "" if each else rf"|{word}(은|는|이|가)? (어디|무엇|누구)"             # "늘어난 지점은 어디인가"
        if re.search(rf" {before} (\w+ )?{word}(?![a-z0-9])|{word}\s?(별|마다|에 따라|간 ){which}", text) or any(
                re.search(rf" {re.escape(one.strip())} (and|or) {word} ", text) for one in found):
            return True
    return False


def splits_of(fact: Fact) -> list[set[str]]:
    """The columns that a fact crosses. A fact over "district, fault type" holds two splits side by side, and neither says
    what happens inside a category of the other, so each split stands alone."""
    inside = {part.field for part in (*fact.focus, *fact.subspace)}
    return [inside | {name} - {""} for name in re.split(r",\s*", fact.breakdown or "")]


def splits_drawn(table: pd.DataFrame) -> list[set[str]]:
    """The columns that a picture crosses, once per split. A table that lists the groups of several columns below each other
    names the column of a row in `dimension`."""
    columns = set(table.columns)
    return [columns | {str(name)} for name in table["dimension"].dropna().unique()] if "dimension" in columns else [columns]


# "어느 정도" asks how much, not in which category. "특정 부서에 집중" asks which one, "특정 이상치 때문" does not.
_WHICH_NOUN = re.compile(r"(?:어느|어떤)\s+(?!정도)(?=[가-힣])(\S+)")
_CERTAIN_NOUN = re.compile(r"특정\s+(?=[가-힣])(\S+)")
_CONCENTRATED = re.compile(r"집중|몰려|몰린|몰렸|쏠려|쏠린|쏠렸")
_TIME_NOUN = re.compile(r"(?:월|달|분기|반기|연도|년도|해|주|날|일자|요일|시점|시기|기간|때)"
                        r"(?:에서|에|의|은|는|이|가|을|를|부터|까지|과|와|이나|나|로|인지|인가요?|[?.,])*")
# "by day 28" names one day, and "the monthly share" and "sales per day" say what is measured.
_BY_PERIOD = re.compile(r"\b(?:which|what|each|every|by|particular|specific) (?:calendar )?(?:month|week|day|date|quarter|year)s?\b(?! ?\d)"
                        r"|(?:월|분기|반기|주|일|연도|년도|요일)별로", re.I)
_PERIOD_COLUMNS = {"period", "month", "week", "day", "date", "quarter", "year"}


def _which_nouns(text: str) -> list[str]:
    """The Korean nouns whose category a question asks for: "어느 부서와 어느 월에", "특정 부서나 특정 월에 집중"."""
    return _WHICH_NOUN.findall(text) + (_CERTAIN_NOUN.findall(text) if _CONCENTRATED.search(text) else [])


def _names_period(text: str) -> bool:
    return bool(_BY_PERIOD.search(text) or any(map(_TIME_NOUN.fullmatch, _which_nouns(text))))


def asks_by_period(sub_question) -> bool:
    """Does a question in free words ask in which months, weeks or years something happened?"""
    return sub_question.source != "template" and _names_period(sub_question.text)


def tells_period(fact: Fact, question) -> bool:
    """Does this fact say when: a date of its own, the periods it found, or a split by the time column?"""
    field = getattr(getattr(question, "time", None), "field", None)
    return (bool(field) and any(field in split for split in splits_of(fact)) or "periods" in fact.params
            or any(isinstance(value, str) and re.match(r"(?:19|20)\d\d-\d\d", value) for value in fact.params.values()))


def draws_period(table: pd.DataFrame, question) -> bool:
    """Does this picture run over time?"""
    field = getattr(getattr(question, "time", None), "field", None)
    return field in table or _has_time_axis(table) or any(str(column).casefold() in _PERIOD_COLUMNS for column in table)


def categories_told(fact: Fact, column: str, values: set[str]) -> set[str]:
    """The categories among `values` for which this fact states a result. A fact that is split by the column and names none
    of its categories speaks for all of them ("3 of 4 regions agree"). A difference states both groups it compares."""
    told = {str(part.value) for part in (*fact.focus, *fact.subspace) if part.field == column}
    if not told:
        return set(values) if any(column in split for split in splits_of(fact)) else set()
    if fact.type == "F02" and not any(part.field == column for part in fact.subspace):
        told |= set(values) if len(values) == 2 else {str(fact.params.get("baseline"))}
    return told & values


def categories_drawn(table: pd.DataFrame, values: set[str]) -> set[str]:
    """The categories among `values` that a picture shows, in whichever column of its table they are."""
    return values & {str(cell) for name in table.select_dtypes(exclude="number") for cell in table[name].dropna().unique()}


def missing_categories(column: str, values: set[str], told: set[str]) -> str:
    """How a record says that only some categories of a column have their result, with the shorter of the two lists."""
    left = sorted(values - told)
    if len(left) <= len(told):
        return f"no slide states {' or '.join(left)}"
    return f"of the {len(values)} values of {column.replace('_', ' ')}, only {' and '.join(sorted(told))} {'has' if len(told) == 1 else 'have'} a result"


@dataclass(frozen=True)
class _Asked:
    """What a question in free words asks its answer by. Nothing of it applies to a standard question."""

    columns: frozenset[str] = frozenset()       # every one of these
    one_of: frozenset[str] = frozenset()        # at least one of these
    each: frozenset[str] = frozenset()          # those of `columns` of which it asks for every category
    period: bool = False                        # and when
    inside: frozenset[str] = frozenset()        # those of `columns` that only say inside which category it asks

    def __bool__(self) -> bool:
        return bool(self.columns or self.one_of or self.period)

    def carried(self, columns: set[str], period: bool) -> bool:
        return self.columns <= columns and (not self.one_of or bool(self.one_of & columns)) and (period or not self.period)


def _asked_splits(sub_question, question, ledger, *, written: bool = False) -> _Asked:
    """`one_of` is for a noun that no column name or word of the question explains: "어느 부서" over a column named
    `department`. It then asks by one of the categories that are left, and a picture without any of them cannot be its answer.
    `written`: read a standard question too, which is also how a question typed into a question spec is marked."""
    if sub_question.source == "template" and not written:
        return _Asked()
    # The words that stand for the column can hold the question word: "어느 구간".
    own = {b.field: {stems(b.field), *([re.sub(rf"^ (?:{_OF_EACH}|{_OF_SOME})(?= )", "", stems(b.evidence_span))]
                                       if b.evidence_span and b.match_type == "explicit" else [])}
           for b in question.breakdowns}
    time = getattr(question, "time", None)
    measures = {m.field for m in question.measures} | ({time.field} if time else set())
    names = own | {column: {stems(column)} for fact in ledger.facts for split in splits_of(fact) for column in split
                   if column not in own and column not in measures}
    text, asked, found = stems(sub_question.text), set(), set()
    each, continued = set(), set()
    for column in [*names, *names]:                     # a second pass for "within each fault type and district"
        if asked_by(text, names[column], found):
            asked.add(column)
            found |= names[column]
        if asked_by(text, names[column], continued, each=True):
            each.add(column)
            continued |= names[column]
    known = {name.strip() for column in names for name in names[column]}
    unknown = [noun for noun in _which_nouns(sub_question.text) if not _TIME_NOUN.fullmatch(noun)
               and not any(noun.startswith(name.split()[0]) for name in known if name)]
    left = {column for column in names if column not in asked and column not in own and column.isascii()} if unknown else set()
    period, inside = _names_period(sub_question.text), set()
    if (asked - set(own)) or left:                      # inside a category of the question's own breakdown, if it names one
        inside = {column for column in own if any(name.strip() in text for name in own[column])} - asked
    return _Asked(frozenset(asked | inside), frozenset(left), frozenset(each & asked), period, frozenset(inside))


def _values_of(column: str, ledger) -> set[str]:
    """The categories of a column that the analysis has a result for."""
    return {str(part.value) for fact in ledger.facts for part in (*fact.focus, *fact.subspace) if part.field == column}


def _untold(asked: _Asked, question, ledger, facts: list[Fact], tables: list[pd.DataFrame]
            ) -> dict[str, tuple[set[str], set[str]]] | None:
    """What these facts and pictures of one place leave out of the answer: {} when nothing, column -> (the categories they
    have, all of them) where they have only some, None when none of them carries what the question asks by."""
    if any(asked.carried(split, draws_period(table, question)) for table in tables for split in splits_drawn(table)):
        return {}
    carrying = [fact for fact in facts if any(asked.carried(split, tells_period(fact, question)) for split in splits_of(fact))]
    if not carrying:
        return None
    gaps = {}
    for column in sorted(asked.each):
        values = _values_of(column, ledger)
        told = set().union(*(categories_told(fact, column, values) for fact in carrying),
                           *(categories_drawn(table, values) for table in tables))
        if told < values:
            gaps[column] = (told, values)
    return gaps


def answers_in_full(sub_question, question, ledger, facts: list[Fact], tables: list[pd.DataFrame]) -> bool:
    """Do these facts and pictures, which are linked to the question, cover everything it asks its answer by?"""
    asked = _asked_splits(sub_question, question, ledger)
    return not asked or _untold(asked, question, ledger, facts, tables) == {}


def _evidence(sub_question, question, ledger, figure) -> tuple[bool, list[Fact]]:
    """(is this picture about the question, its facts that are). The analysis links by the type of a fact."""
    facts = [ledger.get(fid) for fid in (figure.title_fact_id, *figure.annotation_fact_ids)]
    if sub_question.id in figure.sub_question_ids:
        return True, facts
    telling = [fact for fact in facts if answers_question(fact, sub_question, question) or on_topic(fact, sub_question, question)]
    return bool(telling), telling


def question_shown(sub_question, question, ledger, figures, *stated: Fact) -> bool:
    """Does one of these pictures, or a fact the deck states, show what the question asks for? The analysis links by the type
    of a fact. When the question asks for its answer by certain columns, one picture or fact must carry all of them, and for
    each category where it asks for each."""
    for figure in figures:
        linked, telling = _evidence(sub_question, question, ledger, figure)
        if linked and answers_in_full(sub_question, question, ledger, telling, [figure.table]):
            return True
    telling = [fact for fact in stated if answers_question(fact, sub_question, question) or on_topic(fact, sub_question, question)]
    return bool(telling) and answers_in_full(sub_question, question, ledger, telling, [])


@dataclass
class PartShown:
    """What the pictures of a deck show of an open question. "period" stands for the time column in `told` and `left`."""

    figures: list
    categories: dict[str, tuple[set[str], set[str]]] = field(default_factory=dict)      # column -> (with a result, all)
    told: list[str] = field(default_factory=list)               # what it asks by and a picture shows
    left: list[str] = field(default_factory=list)               # what it asks by and no picture shows
    any_of: list[str] = field(default_factory=list)             # the same, where one of these columns would do

    def note(self) -> str:
        """For the record, in English like its other notes."""
        if self.categories:
            return " · ".join(missing_categories(column, values, told) for column, (told, values) in self.categories.items())
        left = [*self.left, *([" or ".join(self.any_of)] if self.any_of else [])]
        shown = " and ".join(self.told)
        return (f"shown by {shown}, not by {' and '.join(left)}" if left else
                f"shown by {shown} in separate pictures, not together" if len(self.figures) > 1 else
                "the picture shows it, no sentence states the answer").replace("_", " ")


def part_shown(sub_question, question, ledger, figures) -> tuple[list, str] | None:
    """(the pictures that show a part of what the question asks for, what is there and what is missing), see `part_of`."""
    part = part_of(sub_question, question, ledger, figures)
    return (part.figures, part.note()) if part else None


def part_of(sub_question, question, ledger, figures) -> PartShown | None:
    """Which part of its answer these pictures show, for a question that `question_shown` finds open. A part is the result for
    some of the categories, or the result by one of several things it asks by: by month and not by department. A picture that
    was selected for another question counts when it is about the measures of this one."""
    asked = _asked_splits(sub_question, question, ledger)
    if not asked:
        return None
    some, gaps, crossed = [], {}, {}
    fields = [measure.field for measure in question.measures]
    for figure in figures:
        linked, telling = _evidence(sub_question, question, ledger, figure)
        if linked and (left := _untold(asked, question, ledger, telling, [figure.table])):
            some.append(figure)
            for column, (told, values) in left.items():
                gaps[column] = (gaps.get(column, (set(),))[0] | told, values)
        lead = ledger.get(figure.title_fact_id)
        if not linked and not all(field == lead.measure or field in str(lead.params.get("series", "")).split() for field in fields):
            continue
        for split in splits_drawn(figure.table):
            if asked.inside <= split:
                found = (asked.columns - asked.inside | asked.one_of) & split
                found |= {"period"} if asked.period and draws_period(figure.table, question) else set()
                if found:
                    crossed.setdefault(figure.spec.id, (figure, set()))[1].update(found)
    if some:
        return PartShown(some, categories=gaps)
    if not crossed:
        return None
    told = set().union(*(found for _, found in crossed.values()))
    return PartShown(
        [figure for figure, _ in crossed.values()], told=sorted(told),
        left=[*sorted(asked.columns - asked.inside - told), *(["period"] if asked.period and "period" not in told else [])],
        any_of=[] if asked.one_of & told else sorted(asked.one_of))


def open_questions(question, analysis, plan: FigurePlan) -> list:
    """The sub-questions nothing in the deck answers: no picture shows them, and no method was planned for them or the
    results that were linked to them leave out a column they ask by."""
    answer = conclusion_fact(question, plan, analysis)
    unplanned = {record.sub_question for record in analysis.unanswered()}
    read = {item.id: item for item in plan.answer.asked} if plan.answer else {}
    return [sq for sq in question.sub_questions
            if (not read[sq.id].fact_ids and not read[sq.id].of_person if sq.id in read       # `left_open` tells the person's own
                else (sq.id in unplanned or _asked_splits(sq, question, plan.ledger))
                and not question_shown(sq, question, plan.ledger, plan.figures, *([answer] if answer is not None else [])))]


def left_open(plan: FigurePlan, shown: Iterable[str] | None = None) -> list[str]:
    """What the person asked and no fact says, in the words of the model that read the facts. `shown`: the facts the
    finished slides state. An answer that no slide states is open as well."""
    if plan.answer is None:
        return []
    told = None if shown is None else set(shown)
    return list(dict.fromkeys(text for item in plan.answer.asked if item.of_person for text in (
        item.missing if told is None or told & set(item.fact_ids) or not item.fact_ids else [item.text])))


def _counts_directions(fact: Fact, sub_question) -> bool:
    """Does the slide of this paired change say how many units rose and fell, and does the question ask for that?"""
    return "units_up" in fact.params and bool(re.search(rules()["asks_direction_counts"], sub_question.text, re.I))


def settle_attention(question, plan: FigurePlan) -> None:
    """A sub-question needs no attention when a picture of the body states what it is about, whichever sub-question the
    picture was selected for. The chart plan only knows the latter. The type of a fact alone is not enough here: a gap to
    plan does not say whether the gap is unusual."""
    shown = [plan.ledger.get(fid) for figure in plan.body() for fid in (figure.title_fact_id, *figure.annotation_fact_ids)]
    answered = {sq.id for sq in question.sub_questions
                if any(on_topic(fact, sq, question) or _counts_directions(fact, sq) for fact in shown)}
    plan.needs_attention[:] = [sq for sq in plan.needs_attention if sq not in answered]


def _link_shown(question, plan: FigurePlan) -> None:
    """The scan of the data links its findings to no question. Where the main part has no picture for a question, one of these
    can be its answer: the same measure, a kind of result the question asks for, and everything it asks by."""
    for sq in question.sub_questions:
        asked = _asked_splits(sq, question, plan.ledger, written=True)
        if sq.id not in plan.needs_attention or not asked.columns:
            continue
        measures = set(sq.measures) or {m.field for m in question.measures}
        for figure in plan.body():
            lead = plan.ledger.get(figure.title_fact_id)
            if (lead.type in sq.allowed_fact_types and lead.measure in measures
                    and any(asked.carried(split, tells_period(lead, question)) for split in splits_of(lead))
                    and _untold(asked, question, plan.ledger, [lead], [figure.table]) == {}):
                figure.sub_question_ids = list(dict.fromkeys([*figure.sub_question_ids, sq.id]))
                lead.answers = list(dict.fromkeys([*lead.answers, sq.id]))
                plan.needs_attention[:] = [open_id for open_id in plan.needs_attention if open_id != sq.id]


def _unlink_open(question, plan: FigurePlan, *stated: Fact) -> None:
    """The analysis links facts to a question by their type. Of a question that stays open, only the facts that carry what it
    asks by remain its evidence in the ledger: the gap of the whole says nothing of the departments."""
    for sq in question.sub_questions:
        asked = _asked_splits(sq, question, plan.ledger)
        if not asked or question_shown(sq, question, plan.ledger, plan.figures, *stated):
            continue
        for fact in plan.ledger.facts:
            if sq.id in fact.answers and not any(asked.carried(split, tells_period(fact, question)) for split in splits_of(fact)):
                fact.answers.remove(sq.id)


def question_label(sub_question, question, language: str) -> str:
    """How the limits panel names a sub-question that stays open."""
    text = sub_question.text
    if not foreign(text, language):         # a Korean name inside an English sentence does not make it Korean
        for measure in question.measures:
            text = text.replace(measure.field, as_name(measure.evidence_span) or measure.field.replace("_", " "))
    return missing_question(text, language)


def _against(answer: Fact | None, ledger) -> list[str]:
    """"6 of 8 teams got faster" is half the answer while the one that got slower has no name."""
    if answer is None or "of_units" not in answer.params:
        return []
    method, _, _ = answer.id.rpartition(".")
    return [fact.id for fact in ledger.facts if fact.params.get("one_unit") and fact.id.startswith(method + ".")]


def plan_story(inputs, question, analysis, figure_plan: FigurePlan) -> StoryPlan:
    language = inputs.language
    answer = conclusion_fact(question, figure_plan, analysis)
    published, absorbed, gone = _without_repeats(question, figure_plan)
    _link_shown(question, published)
    settle_attention(question, published)
    for figure in [*published.figures, *gone]:           # what `settle_records` compares neighbouring pictures by
        lead = published.ledger.get(figure.title_fact_id)
        figure.record.profile_snapshot.update(
            lead_measure=lead.measure, lead_breakdown=lead.breakdown or "", how_to_read=figure.spec.how_to_read,
            planned_annotations={fid: _printed_form(published.ledger.get(fid), language) for fid in figure.annotation_fact_ids})
    by_id = {sq.id: sq for sq in question.sub_questions}
    messages, before = [], None
    for figure in published.body():
        lead = published.ledger.get(figure.title_fact_id)
        section = next(iter(figure.sub_question_ids), None)
        messages.append(Message(
            key=message_key(figure, lead), section_id=section, claim="", figure_id=figure.spec.id,
            fact_ids=[lead.id, *note_fact_ids(figure, published)][:MAX_FACTS],
            absorbed_figure_ids=absorbed.get(figure.spec.id, []),
            bridge=_bridge(before, figure, published, question, language),
            decision_note=decision_note(by_id.get(section), language)))
        before = figure
    conclusion, support = None, _support(answer, question, analysis)
    chosen = figure_plan.answer.main.fact_ids[1:] if figure_plan.answer is not None else []
    support = list(dict.fromkeys([*chosen, *_against(answer, figure_plan.ledger), *support]))
    if answer is not None:
        shown = next((m for m in messages if m.fact_ids[0] == answer.id), None)
        section = next((a for a in answer.answers if a in by_id), None)
        conclusion = Message(
            key=("conclusion", answer.id), section_id=section, claim="", figure_id=shown.figure_id if shown else None,
            fact_ids=[answer.id, *support][:MAX_FACTS], decision_note=decision_note(by_id.get(section), language))
    # The analysis links facts by their type. What the pictures state about a standard question belongs to it in the ledger too.
    for fact in [published.ledger.get(fid) for figure in published.figures for fid in (figure.title_fact_id, *figure.annotation_fact_ids)]:
        fact.answers += [sq.id for sq in question.sub_questions
                         if sq.source == "template" and sq.id not in fact.answers and on_topic(fact, sq, question)]
    _unlink_open(question, published, *([answer] if answer is not None else []))
    return StoryPlan(figures=published, conclusion=conclusion, support_ids=support, messages=messages, absorbed=gone)


# ---------------------------------------------------------------- the record of the finished deck

def _printed_form(fact: Fact, language: str) -> str:
    """The number of a fact as a slide or a chart prints it. A fall can be told without its sign."""
    return number(fact, language).lstrip("-\u2212") if fact.value.number is not None else ""


def _settle_notes(snapshot: dict, record, slide, language: str, drawn) -> None:
    """Write which planned notes and which reading guide the slide of a picture really shows. The text can lack the room, and
    a note or a guide is then left out or moves to the speaker notes. `slide`: None for a picture that is not drawn."""
    texts = [e for e in slide.elements if e.kind == "text" and e.role != "page_number"] if slide else []
    section = record.chart_id.rpartition("_")[0]
    held = set(slide.fact_ids).union(*(e.fact_ids for e in texts)) if slide else set()

    def prints(form: str, lines) -> bool:
        return bool(form) and any(re.search(rf"(?<![\w.,]){re.escape(form)}(?!\w|[.,]\d)", line) for line in lines)

    def labelled(form: str) -> bool:
        """An axis can carry the unit for its labels. A whole number without its unit could count anything."""
        bare = re.match(r"[\d,]+\.\d+", form)
        return prints(form, drawn or ()) or bool(bare) and prints(bare[0], drawn or ())

    def told(fid: str, form: str, roles=None) -> bool:
        """Is it told by the texts of these roles, or anywhere on the slide and in its picture?"""
        ids = {fid, scoped_id(fid, section)} if section else {fid}
        near = [e for e in texts if roles is None or e.role in roles]
        if any(ids & {*e.fact_ids, *(span.fact_id for span in e.spans)} for e in near if e.role != "source"):
            return True
        return bool(ids & held) and prints(form, [e.text for e in near]) or roles is None and labelled(form)

    others = {e.role for e in texts} - {"title", "source"}
    prefix = f"{section}:" if section else ""
    noted = list(dict.fromkeys(fid.removeprefix(prefix) for e in texts if e.id in ("annotation", "takeaway")
                               for fid in (*e.fact_ids, *(span.fact_id for span in e.spans)) if fid.startswith(prefix)))

    if "planned_annotations" in snapshot:
        planned = snapshot["planned_annotations"]
        # A planned note can have become the title. The slide tells it, but not as a note, and the record says which.
        headed = [fid for fid, form in planned.items() if slide and told(fid, form, ("title",)) and not told(fid, form, others) and not labelled(form)]
        shown = [fid for fid, form in planned.items() if slide and told(fid, form)]
        snapshot.update(annotations_shown=shown, annotations_not_shown=[fid for fid in planned if fid not in shown],
                        annotations_in_title=headed, annotations_added=[fid for fid in noted if fid not in planned])
    if snapshot.get("how_to_read"):
        label = config.phrase(language, "deck", "how_to_read", text="")
        guides = (label, snapshot["how_to_read"], *config.load_text(language)["chart_guides"].values(), *pack(language)["table_guides"].values())
        on_slide = any(guide in e.text for e in texts for guide in guides)
        in_notes = bool(slide) and any(guide in (slide.notes or "") for guide in guides)
        snapshot["guide_shown"] = "slide" if on_slide else "notes" if in_notes else "none"


def settle_records(deck, records, drawn=None) -> list:
    """The chart decisions as the finished deck shows them, in its order. The chart plan and the plan of the report place a
    picture before its slide exists: it can move, or another picture can stand for it. Each record then says where the
    picture is and which of its notes are there, keeps the plan as the plan, and is compared with the picture that now
    comes before it (DK-8). `drawn`: the texts inside each picture."""
    homes: dict[str, list] = {}
    for slide in deck.slides:
        for element in slide.elements:
            if element.kind == "figure":
                homes.setdefault(element.figure_id, []).append(slide)
    known = {record.chart_id: record for record in records}
    pages = [ids for slide in deck.slides if slide.kind != "appendix"
             if (ids := [e.figure_id for e in slide.elements if e.kind == "figure" and e.figure_id in known])]
    before = {page[0]: known[last[-1]] for last, page in zip(pages, pages[1:])}         # two on one slide are read together
    order = {slide.id: i for i, slide in enumerate(deck.slides)}

    def settled(record):
        shown = homes.get(record.chart_id, [])
        if not shown and record.merged_into not in homes:
            return record
        home = next((s for s in shown or homes[record.merged_into] if s.id == record.slide_id), (shown or homes[record.merged_into])[0])
        placement = "merged" if not shown else "appendix" if home.kind == "appendix" else "body"
        snapshot, points = dict(record.profile_snapshot), {p.name: p.model_copy() for p in record.points}
        planned = snapshot.get("placement")
        if planned and planned != placement:
            old = f"Placement in {planned}: {snapshot['placement_reason']}"
            where = "not on a slide of its own" if placement == "merged" else f"shown on {home.id} of the finished deck"
            reason = f"{where}. The chart plan had it in the {planned} ({snapshot['placement_reason']})"
            label = "Placement" if placement == "merged" else f"Placement in {placement}"
            points["chart"].reason = points["chart"].reason.replace(old, f"{label}: {reason}")
            snapshot.update(placement=placement, placement_reason=reason, planned_placement=planned)
        _settle_neighbour(points, record, before.get(record.chart_id) if shown else None)
        _settle_notes(snapshot, record, home if shown else None, deck.language, (drawn or {}).get(record.chart_id))
        finished = [f"{what}: {', '.join(snapshot[key])}" for what, key in (
            ("planned as a note, the title of the finished slide", "annotations_in_title"),
            ("notes the finished slide adds", "annotations_added")) if snapshot.get(key)]
        if finished:
            points["title_annotation"].reason = "; ".join([points["title_annotation"].reason, *finished])
        return record.model_copy(update={"slide_id": home.id, "profile_snapshot": snapshot,
                                         "points": [points[p.name] for p in record.points]})

    return sorted((settled(record) for record in records),
                  key=lambda r: (order.get(r.slide_id, len(order)), r.merged_into is not None))


def _settle_neighbour(points: dict, record, previous) -> None:
    """Write DK-8 anew: what changes from the picture that comes before this one in the finished deck, or nothing."""
    rule, point = load_selection_rules().deck["DK-8"], points["title_annotation"]
    point.reason = re.sub(rf"; {rule.id}: [^;]*", "", point.reason)
    point.rules = [name for name in point.rules if name != rule.id]
    if previous is None:
        return

    def compared(r) -> dict:
        return {"measure": r.profile_snapshot.get("lead_measure"), "breakdown": r.profile_snapshot.get("lead_breakdown"),
                "transform": next(p.chosen for p in r.points if p.name == "transform"), "chart": r.chosen}

    old, new = compared(previous), compared(record)
    changed = [name for name in rule.counted if None not in (old[name], new[name]) and old[name] != new[name]]
    if len(changed) > rule.max_changes["value"]:
        point.reason += f"; {rule.id}: {len(changed)} things change from {previous.chart_id} ({', '.join(changed)})"
        point.rules.append(rule.id)


def selected_evidence(report, deck):
    """Every automatic chart decision of a deck: the rows of `report.slide_evidence(deck)` as `published`, then the
    absorbed charts with the chart that shows them. Reachability counts the first group as shown and none of the second."""
    published = {}
    for row in report.slide_evidence(deck):
        published[row["figure"]] = row
        yield {**row, "published": True, "merged_into": None}
    for record in report.decisions.records:
        if record.merged_into is None or record.path not in ("method", "intent"):
            continue
        snapshot, home = record.profile_snapshot, published.get(record.merged_into, {})
        variant = snapshot.get("variant")
        yield {"path": record.path, "table": snapshot.get("table"), "chart": record.chosen, "figure": record.chart_id,
               "method": record.method_id + (f":{variant}" if variant else "") if record.path == "method" else "-",
               "slide": home.get("slide", record.slide_id), "placement": "body",
               "shared": "-", "published": False, "merged_into": record.merged_into}
