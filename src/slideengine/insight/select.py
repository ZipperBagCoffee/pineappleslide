"""Stage 4: which facts to show, in which order, and what each picture holds.

    select_facts(analysis_output, question_spec, profile, inputs, frame) -> FactSelection

Research doc 17 section 5: stats-only detection, gates (trivial, repeated, many tests, reversal), then
priority = relevance x (strength, impact) x novelty, at least one exhibit per deciding sub-question.
Weights, limits and rule ids are data in `registry/insight/`. Nothing here knows a method, a chart or
a field by name.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from ..analysis import AnalysisOutput, load_method_registry
from ..analysis.context import DataContext, build_context, dated_levels
from ..analysis.registry import usable_links
from ..charts.archetypes import load_archetypes
from ..charts.registry import load_chart_registry
from ..question.answer import choose_answer
from ..question.llm import LlmClient
from ..specs import DataProfile, Fact, FactLedger, QuestionSpec, RunInputs
from .detect import detect_stats_only, observation_table
from .filters import benjamini_hochberg, evidence_checks, reversal_check
from .model import Exhibit, FactNote, FactSelection, Source
from .rules import InsightRules, load_insight_rules


# ---------------------------------------------------------------- scores

@dataclass
class _Slots:
    """The slots of the question a fact is matched against (doc 17 section 5.2)."""

    measures: set[str]
    breakdowns: set[str]
    scope_fields: set[str]
    focus: set[tuple[str, str]]


def _breakdowns(fact: Fact) -> set[str]:
    return {part.strip() for part in (fact.breakdown or "").split(",") if part.strip()}


def relevance(fact: Fact, slots: _Slots, types: list[str], weights: dict[str, float]) -> float:
    own = _breakdowns(fact)
    pairs = {(p.field, p.value) for p in [*fact.focus, *fact.subspace]}
    score = 0.0
    if fact.measure in slots.measures:
        score += weights["measure"]
    scope = {s.field for s in fact.subspace}
    if ((own | scope) & slots.breakdowns) if slots.breakdowns else not (own or scope):
        score += weights["breakdown"]
    if {s.field for s in fact.subspace} <= slots.scope_fields:
        score += weights["subspace"]
    if fact.type in types:
        score += weights["fact_type"]
    if not slots.focus or pairs & slots.focus:
        score += weights["focus"]
    return round(score, 6)


def overlap(a: Fact, b: Fact, weights: dict[str, float]) -> float:
    sub_a, sub_b = {(s.field, s.value) for s in a.subspace}, {(s.field, s.value) for s in b.subspace}
    score = 0.0
    if a.measure == b.measure:
        score += weights["measure"]
    if _breakdowns(a) == _breakdowns(b):
        score += weights["breakdown"]
    if sub_a <= sub_b or sub_b <= sub_a:
        score += weights["subspace"]
    if a.type == b.type:
        score += weights["fact_type"]
    return round(score, 6)


def novelty(fact: Fact, chosen: list[Fact], weights: dict[str, float]) -> float:
    return 1.0 - max((overlap(fact, other, weights) for other in chosen), default=0.0)


class _Scorer:
    def __init__(self, spec: QuestionSpec, ctx: DataContext, rules: InsightRules):
        self.spec, self.ctx, self.values = spec, ctx, rules.priority
        self.filters = rules.filters
        self.slots = _Slots(
            measures={m.field for m in spec.measures}, breakdowns={b.field for b in spec.breakdowns},
            scope_fields={b.field for b in spec.breakdowns} | {f.field for f in spec.filters} | {f.field for f in spec.focus},
            focus={(f.field, f.value) for f in spec.focus})
        self.main_types = self.values.get("intent_fact_types")[spec.intent]
        self.sub_types = {sq.id: list(sq.allowed_fact_types) for sq in spec.sub_questions}
        self.null_types = self.filters.trivial["nothing_found"]["types"]

    def is_null(self, fact: Fact) -> bool:
        return fact.type in self.null_types and fact.value.number == 0

    def strength(self, fact: Fact) -> float:
        if self.is_null(fact):
            return 0.0
        if "strength" in fact.scores:
            return fact.scores["strength"]
        # One of several comparisons counts with the p-value corrected for all of them.
        p_value = fact.params.get("p_adjusted", fact.params.get("p_value"))
        if isinstance(p_value, (int, float)):
            return float(min(1.0, max(0.0, 1.0 - p_value)))
        if "interval_excludes_zero" in fact.checks:
            key = "interval_excludes_null" if fact.checks["interval_excludes_zero"] else "interval_includes_null"
            return float(self.values.get(f"strength.{key}"))
        asked = fact.type in self.main_types or any(fact.type in self.sub_types.get(a, []) for a in fact.answers)
        return float(self.values.get("strength.asked_without_test" if asked else "strength.unasked_without_test"))

    def impact(self, fact: Fact) -> float:
        """Share of the rows the fact's scope holds (1 for the whole data)."""
        if "impact" in fact.scores:
            return fact.scores["impact"]
        keep = np.ones(len(self.ctx.frame), dtype=bool)
        for pair in fact.subspace:
            if pair.field not in self.ctx.frame.columns:
                return 1.0
            keep &= (self.ctx.frame[pair.field].astype("string") == pair.value).fillna(False).values
        return float(keep.mean()) if len(keep) else 1.0

    def score(self, fact: Fact) -> dict[str, float]:
        w_rel, w_int = self.values.get("relevance_weights"), self.values.get("interest_weights")
        strength, impact = self.strength(fact), self.impact(fact)
        interest = w_int["strength"] * strength + w_int["impact"] * impact
        main = relevance(fact, self.slots, self.main_types, w_rel)
        by_sub = {a: relevance(fact, self.slots, self.sub_types[a], w_rel) for a in fact.answers if a in self.sub_types}
        scores = {"relevance": main, "strength": round(strength, 6), "impact": round(impact, 6),
                  "interest": round(interest, 6), "priority": round(main * interest, 6)}
        scores.update({f"relevance.{a}": value for a, value in by_sub.items()})
        return scores


# ---------------------------------------------------------------- exhibits

def _holds(table: pd.DataFrame, number: float, tolerance: float) -> bool:
    numeric = table.select_dtypes(include="number")
    if numeric.empty:
        return False
    return bool(np.isclose(numeric.to_numpy(dtype=float, na_value=np.nan), number, rtol=tolerance, atol=0.0).any())


def _exhibits_of(source: Source, facts: dict[str, Fact], rules: InsightRules) -> list[Exhibit]:
    """The pictures one source can give: one per table a standard chart is drawn from, cut by breakdown when
    the table holds several and no linked chart can list them in sections; facts go to the table that holds
    their number."""
    registry, archetypes = load_chart_registry(), load_archetypes()
    dim_column, section = rules.exhibits.get("dimension_column"), rules.exhibits.get("section_field")
    tolerance = rules.exhibits.get("value_match_tolerance")
    if source.kinds and source.role != "stats_only":
        names = list(source.kinds)
    elif source.role == "stats_only":
        names = sorted(source.tables)
    else:
        names = list(dict.fromkeys(link.table for link in source.links
                                   if not link.lead_fact and link.table in source.tables and not source.tables[link.table].empty))
    slots: list[tuple[str | None, str | None, pd.DataFrame | None]] = []
    for name in names:
        table = source.tables[name]
        charts = [registry.get(link.chart) for link in source.links if link.table == name]
        sectioned = any(item.draw_function and archetypes.get(item.draw_function).field(section) for item in charts)
        levels = list(dict.fromkeys(table[dim_column].dropna().astype(str))) if dim_column in table.columns and name not in source.kinds else []
        if len(levels) > 1 and not sectioned:
            slots += [(name, level, table[table[dim_column].astype(str) == level]) for level in levels]
        else:
            slots.append((name, None, table))
    if not slots:
        slots = [(None, None, None)]
    assigned: list[list[str]] = [[] for _ in slots]
    for fact_id in source.fact_ids:
        fact = facts[fact_id]
        own = _breakdowns(fact)
        pool = [i for i, (_, level, _) in enumerate(slots) if level is not None and level in own and not fact.subspace] \
            or list(range(len(slots)))
        holding = [i for i in pool if slots[i][2] is not None and _holds(slots[i][2], fact.value.number, tolerance)]
        assigned[(holding or pool)[0]].append(fact_id)
    exhibits = []
    for (name, level, _), fact_ids in zip(slots, assigned):
        if fact_ids:
            suffix = (f"/{name}" if name else "") + (f"#{level}" if level else "")
            exhibits.append(Exhibit(id=f"{source.id}{suffix}", source_id=source.id, table_name=name, slice=level,
                                    fact_ids=fact_ids))
    # Diagnostic curves often contain none of the summary numbers. Bind by fact key
    # within this run only. Separate views can share the same source table and lead.
    for link in source.links:
        if not link.lead_fact or link.table not in source.tables or source.tables[link.table].empty:
            continue
        key = f"{source.id}.{link.lead_fact}"
        lead = next((fid for fid in source.fact_ids if fid == key or fid.startswith(key + ".")), None)
        if lead:
            exhibits.append(Exhibit(id=f"{source.id}/{link.table}/{link.chart}", source_id=source.id,
                                    table_name=link.table, slice=None, fact_ids=[lead], companion=link.chart))
    return exhibits


def _with_answers(exhibits: list[Exhibit], said: set[str]) -> list[Exhibit]:
    """A method with one picture can state the answer in another fact than the one that leads the picture: how many units fell,
    beside the mean change. That answer is told with the picture, not in an exhibit that has none."""
    for plain in exhibits:
        pictures = [e for e in exhibits if e.source_id == plain.source_id and e.companion]
        if plain.table_name is None and len(pictures) == 1:
            pictures[0].fact_ids += [fid for fid in plain.fact_ids if fid in said and fid not in pictures[0].fact_ids]
            plain.fact_ids = [fid for fid in plain.fact_ids if fid not in said]
    return [e for e in exhibits if e.fact_ids]


# ---------------------------------------------------------------- the stage

def diagnostic_placement(items, source_role, spec, inputs, filters, primary_evidence=False):
    """Return (body eligible, reason) for PLC-4, or None for ordinary evidence.

    `primary_evidence` marks the only chart a main method has for a deciding sub-question, or a chart of a method the
    rule names in `evidence_methods` (`select_facts` finds both).
    """
    rule = filters.placement["chart_belongs_in_appendix"]
    diagnostic = [i for i in items if i.placement == "appendix" or source_role in rule["diagnostic_roles"]]
    if not diagnostic:
        return None
    asked = {name.strip().casefold() for name in [*spec.diagnostic_charts, *inputs.requested_charts,
                                                 spec.requested_chart] if name}
    for item in diagnostic:
        names = [item.id, *item.aliases, item.name_en, item.name_ko, *item.other_names]
        if any(name.casefold() in asked for name in names):
            return True, f"direct question about diagnostic {item.id}"
    if len(diagnostic) < len(items):
        return None  # the chart stage will check which alternative won
    if inputs.audience in rule["eligible_audiences"]:
        return True, f"diagnostic eligible for {inputs.audience} audience"
    if primary_evidence:
        return True, "diagnostic form kept as evidence: the main method answers this question with it"
    return False, "diagnostic belongs in the appendix for this question and audience"


def _cutoff(column: pd.Series, others: list[pd.Series]) -> float | None:
    """The value above which `column` counts only the excess of another asked column, zero below it, or None. Read from the
    rows alone: a name with a number in it proves nothing."""
    for other in others:
        both = pd.concat([column, other], axis=1).dropna()
        amount, whole = both.iloc[:, 0], both.iloc[:, 1]
        over = amount > 0
        if whole[over].nunique() < 2 or over.all() or not (amount[~over] == 0).all():
            continue
        gaps = whole[over] - amount[over]
        cutoff = float(gaps.iloc[0])
        below = whole[~over]
        if cutoff > 0 and np.allclose(gaps, cutoff) and ((below <= cutoff) | np.isclose(below, cutoff)).all():
            return round(cutoff, 9)
    return None


def _amount_params(fact: Fact, frame: pd.DataFrame, spec: QuestionSpec) -> dict:
    """How the total of one category came about: in how many of its rows there is any amount, and the cutoff it counts from."""
    if fact.type not in ("F04", "F05", "F06") or fact.aggregation != "sum" or fact.subspace:
        return {}
    # The share of the first k categories names them in its params. With k = 1 it is the total of one category too.
    held = [(fact.breakdown, name) for name in fact.params.get("categories") or []] if fact.type == "F05" else [
        (part.field, part.value) for part in fact.focus]
    asked = {m.field for m in spec.measures}
    if len(held) != 1 or fact.measure not in asked or not {fact.measure, held[0][0]} <= set(frame.columns) \
            or not pd.api.types.is_numeric_dtype(frame[fact.measure]):
        return {}
    field, name = held[0]
    values = frame.loc[(frame[field].astype("string") == str(name)).fillna(False), fact.measure].dropna()
    found = {"amount_rows": int((values != 0).sum()), "valued_rows": len(values)}
    others = [frame[name] for name in sorted(asked - {fact.measure}) if name in frame and pd.api.types.is_numeric_dtype(frame[name])]
    cutoff = _cutoff(frame[fact.measure], others)
    return found if cutoff is None else {**found, "cutoff": cutoff}


def select_facts(analysis: AnalysisOutput, spec: QuestionSpec, profile: DataProfile, inputs: RunInputs,
                 frame: pd.DataFrame, client: LlmClient | None = None) -> FactSelection:
    rules = load_insight_rules()
    ctx = build_context(frame, profile, spec, inputs, load_method_registry().limits)
    observations = observation_table(ctx) if inputs.table_roles else None
    detection = detect_stats_only(ctx, rules, analysis.ledger.facts)
    alpha = rules.detectors.get("significance_level")
    corrected = benjamini_hochberg(detection.p_values, detection.tests_run, alpha)
    scorer = _Scorer(spec, ctx, rules)
    filters = rules.filters

    facts: dict[str, Fact] = {}
    for fact in [*analysis.ledger.facts, *detection.facts]:
        checks = dict(fact.checks)
        checks.update(evidence_checks(fact, ctx, rules))
        if fact.origin == "stats_only" and fact.id not in corrected:
            checks["multiplicity"] = {"tests": detection.tests_run, "passes": False, "method": "descriptive only"}
        if fact.id in corrected:
            checks["multiplicity"] = corrected[fact.id]
        reversal = reversal_check(fact, ctx, rules)
        if reversal is not None:
            checks["simpson"] = reversal
        facts[fact.id] = fact.model_copy(update={"checks": checks, "params": {**fact.params, **_amount_params(fact, ctx.frame, spec)}})
    facts = {fid: fact.model_copy(update={"scores": scorer.score(fact)}) for fid, fact in facts.items()}
    ledger = FactLedger(facts=list(facts.values()), trust_checks=list(analysis.ledger.trust_checks),
                        assumptions=list(analysis.ledger.assumptions))
    order = {fid: i for i, fid in enumerate(facts)}
    answer = choose_answer(client, spec, inputs, ledger.facts)
    if answer is not None:
        # The analysis linked facts to the questions in free words by their type. What answers them is known now.
        for item in answer.asked[1:]:
            for fact in ledger.facts:
                fact.answers = [sq for sq in fact.answers if sq != item.id] + ([item.id] if fact.id in item.fact_ids else [])
    said = set(answer.fact_ids) if answer else set()

    sources: dict[str, Source] = {}
    for result in analysis.results:
        sources[result.id] = Source(id=result.id, method_id=result.method_id, role=result.role, tables=result.tables,
                                    links=usable_links(result.charts, result.tables), fact_ids=list(result.fact_ids), answers=list(result.answers),
                                    cross_check_of=list(result.cross_check_of))
        if "group_parts" in result.tables:
            # Both columns stay apart: every group is a whole of its own, and its parts are the series.
            sources[result.id].kinds["group_parts"] = {"value": "measure", "group": "axis", "part": "series", "n": "context"}
        elif result.method_id == "MTH-001" and "summary" not in result.tables:
            name, table = next(iter(result.tables.items()))
            source = sources[result.id]
            kinds = {"value": "measure"}
            if "period" in table:
                kinds["period"] = "axis"
            if "category" in table:
                kinds["category"] = "series" if "period" in table else "axis"
            kinds.update({name: "context" for name in ("events", "n") if name in table})
            source.kinds[name] = kinds
            # A whole-population distinct count need not be the sum of its parts.
            slices = [fid for fid in result.fact_ids if facts[fid].breakdown]
            source.fact_ids = slices or source.fact_ids
        if observations and "summary" in result.tables and any(
                facts[fid].measure in inputs.table_roles.values() for fid in result.fact_ids):
            table, kinds = observations
            source = sources[result.id]
            source.tables = {**source.tables, "observations": table}
            source.kinds["observations"] = kinds
    for source in detection.sources:
        sources[source.id] = source

    def best_relevance(fact: Fact) -> float:
        return max(value for key, value in fact.scores.items() if key.startswith("relevance"))

    def gate(fact: Fact) -> tuple[str, str] | None:
        checks = fact.checks
        if fact.origin == "stats_only":
            correction = checks["multiplicity"]
            if not correction["passes"]:
                return filters.multiplicity["id"], f"exploratory, no passing adjusted test across {correction['tests']} calibrated tests"
        fragile = filters.trivial["fragile"]
        problems = [k for k in ("single_record_driven", "baseline_explained", "small_n") if checks.get(k)]
        if checks.get("missing_rate", 0) > fragile["missing_max"]:
            problems.append("missing_rate")
        if problems:
            return fragile["id"], ", ".join(problems)
        return None

    answers = answer.fact_ids if answer else []

    def lead_key(fact_id: str, table: pd.DataFrame | None) -> tuple:
        """The fact a picture's title states: the answer where the picture has it, else the one closest to the question or to
        a sub-question it answers. A picture of one result, such as the interval of a difference, is titled with that one and
        not with the mean of one group, where both are as close."""
        fact = facts[fact_id]
        drawn = table is None or len(table) > 1 or _holds(table, fact.value.number, rules.exhibits.get("value_match_tolerance"))
        return (answers.index(fact_id) if fact_id in answers else len(answers), gate(fact) is not None,
                fact.params.get("asked_stretch") is False, -best_relevance(fact), not drawn, -fact.scores["relevance"],
                -round(best_relevance(fact) * fact.scores["interest"], 2), fact.direction is None, order[fact_id])

    exhibits: list[Exhibit] = []
    for source in sources.values():
        exhibits += _exhibits_of(source, facts, rules)
    exhibits = _with_answers(exhibits, said)
    # A check and a primary method can independently compute the same series.
    # Fold equivalent bindings before the body budget is spent, keeping the
    # primary exhibit's title and annotations and the other source's provenance.
    shared = {}
    unique = []
    for exhibit in exhibits:
        source = sources[exhibit.source_id]
        links = exhibit.links(source)
        if len(links) == 1 and exhibit.slice is None:
            link = links[0]
            roles = sorted(link.roles)
            key = (facts[exhibit.lead_fact_id].measure, link.chart, tuple(roles))
            data = source.tables[link.table][[link.roles[r] for r in roles]]
            data.columns = roles
            if key in shared and shared[key][1].equals(data):
                keep = shared[key][0]
                keep.merged_from.append(exhibit.id)
                keep.shared_tables.append({"method": source.method_id, "table": link.table})
                keep.fact_ids.extend(fid for fid in exhibit.fact_ids if fid not in keep.fact_ids)
                continue
            shared[key] = (exhibit, data)
        unique.append(exhibit)
    exhibits = unique
    own_facts = {e.id: list(e.fact_ids) for e in exhibits}
    first_of = {}
    for exhibit in exhibits:
        first_of.setdefault(exhibit.source_id, exhibit)

    # XC-1: a cross-check lends its facts to the first exhibit of the result it checks.
    lend_rule = filters.rule_id("duplicates", "cross_check_supports")
    for exhibit in exhibits:
        source = sources[exhibit.source_id]
        if source.role != "cross_check":
            continue
        for parent in source.cross_check_of:
            if parent in first_of:
                first_of[parent].fact_ids += [f for f in exhibit.fact_ids if f not in first_of[parent].fact_ids
                                              and not scorer.is_null(facts[f])]
    sub_order = {sq.id: i for i, sq in enumerate(spec.sub_questions)}
    agenda = [sq.id for sq in spec.sub_questions if sq.source == "user"]
    # What the person asked is served first; the other questions share what is left of the body.
    deciding = agenda + [sq.id for sq in spec.sub_questions if sq.decides and sq.id not in agenda]
    for exhibit in exhibits:
        own = own_facts[exhibit.id]
        table = sources[exhibit.source_id].tables.get(exhibit.table_name)
        lead = own[0] if exhibit.companion else min(own, key=partial(lead_key, table=table))    # a companion picture has a lead of its own
        rest = sorted((f for f in exhibit.fact_ids if f != lead), key=lambda f: (-facts[f].scores["priority"], order[f]))
        exhibit.fact_ids = [lead, *rest]
        exhibit.sub_question_ids = sorted({a for f in own for a in facts[f].answers if a in sub_order}, key=sub_order.get)
        exhibit.scores = {"relevance": facts[lead].scores["relevance"], "priority": facts[lead].scores["priority"]}

    # A question that names several breakdowns ("which districts rose between the two periods") is answered by the result
    # that splits by all of them at once; a result for one of them is context.
    named = scorer.slots.breakdowns
    for exhibit in exhibits:
        source = sources[exhibit.source_id]
        exhibit.whole_question = len(named) > 1 and source.role == "main" and any(
            named <= _breakdowns(facts[f]) | {p.field for p in [*facts[f].subspace, *facts[f].focus]} for f in source.fact_ids)

    # Gates: who may go into the body at all.
    registry = load_chart_registry()
    eligible: list[Exhibit] = []
    diagnostic_reasons = {}
    placement_rule = filters.rule_id("placement", "chart_belongs_in_appendix")
    primary_roles = filters.placement["chart_belongs_in_appendix"]["primary_roles"]
    # The picture that holds the answer is shown, however few rows it rests on. Its limits stand beside it.
    answering = {e.id for e in exhibits if said & set(own_facts[e.id])}

    def placement_of(exhibit: Exhibit):
        source = sources[exhibit.source_id]
        linked = [registry.get(link.chart) for link in exhibit.links(source)]
        return diagnostic_placement(linked, source.role, spec, inputs, filters, exhibit.primary_evidence)

    def admit(exhibit: Exhibit) -> None:
        source, lead = sources[exhibit.source_id], facts[exhibit.lead_fact_id]
        if exhibit.id in answering:
            eligible.append(exhibit)
            return
        blocked = gate(lead)
        diagnostic = placement_of(exhibit)
        if diagnostic and not diagnostic[0]:
            _appendix(exhibit, placement_rule, diagnostic[1])
        elif not diagnostic and source.role in ("check", "cross_check"):
            _appendix(exhibit, lend_rule, f"{source.role.replace('_', '-')} of another result: it supports that result and is not body evidence")
        elif scorer.is_null(lead):
            _appendix(exhibit, filters.rule_id("trivial", "nothing_found"), "nothing was found: a sentence, not an exhibit")
        elif not diagnostic and exhibit.sub_question_ids and not set(exhibit.sub_question_ids) & set(deciding):
            # A question of the person's own agenda is always in `deciding`, whether or not it names a decision.
            _appendix(exhibit, filters.rule_id("placement", "sub_question_does_not_decide"),
                      f"answers only {', '.join(exhibit.sub_question_ids)}, which no decision hangs on")
        elif blocked:
            _appendix(exhibit, *blocked)
        elif source.role == "stats_only" and ctx.switch is not None and lead.type in ("F08", "F09") \
                and any(s.field not in scorer.slots.scope_fields or dated_levels(ctx.frame, s.field) for s in lead.subspace):
            _appendix(exhibit, filters.rule_id("placement", "stats_only_limit"),
                      f"the question asks about the time before and after {ctx.switch.first_after}: a split by a category it "
                      "does not name answers something else, and one whose values follow each other in time repeats the two stretches")
        elif source.role == "stats_only" and lead.scores["strength"] == 0:
            _appendix(exhibit, filters.rule_id("placement", "stats_only_limit"),
                      "not asked by the question and not a finding by itself (no test, or the interval includes no difference)")
        else:
            if diagnostic:
                exhibit.rules.append(placement_rule)
                diagnostic_reasons[exhibit.id] = diagnostic[1]
            eligible.append(exhibit)

    # PLC-4: a main method whose standard output is only a diagnostic form (e.g. a Bland-Altman plot for agreement)
    # has no other picture of its data. One such exhibit per deciding sub-question is evidence for every audience.
    ordinary = {e.source_id for e in exhibits if e.table_name is not None and placement_of(e) is None}
    # A method named in the rule's evidence_methods answers with that form as much as with its other chart.
    evidence_methods = filters.placement["chart_belongs_in_appendix"]["evidence_methods"]
    waiting = [e for e in exhibits if e.table_name is not None and sources[e.source_id].role in primary_roles
               and set(e.sub_question_ids) & set(deciding)
               and (e.source_id not in ordinary or sources[e.source_id].method_id in evidence_methods)
               and (placement_of(e) or (True,))[0] is False]
    for exhibit in exhibits:
        if exhibit not in waiting:
            admit(exhibit)
    # PLC-1 keeps side results out of the way of the answer. When nothing answers a deciding sub-question there is no
    # such answer, and what a main method did compute for the question is the best evidence there is.
    side_rule = filters.rule_id("placement", "sub_question_does_not_decide")
    open_question = not any(set(e.sub_question_ids) & set(deciding) for e in [*eligible, *waiting])
    for exhibit in exhibits if open_question else []:
        if side_rule in exhibit.rules and sources[exhibit.source_id].role in primary_roles \
                and gate(facts[exhibit.lead_fact_id]) is None:
            exhibit.rules.remove(side_rule)
            exhibit.reason = ""                    # `take` or the body limit gives the final word
            eligible.append(exhibit)
    for exhibit in sorted(waiting, key=lambda e: -e.scores["relevance"]):
        needed = set(exhibit.sub_question_ids) & set(deciding)
        answered = any(e.table_name is not None and sources[e.source_id].role in primary_roles
                       and needed & set(e.sub_question_ids) for e in eligible)
        exhibit.primary_evidence = not answered or sources[exhibit.source_id].method_id in evidence_methods
        admit(exhibit)

    index = {e.id: i for i, e in enumerate(exhibits)}
    eligible.sort(key=lambda e: index[e.id])

    def bare(exhibit: Exhibit) -> bool:
        source = sources[exhibit.source_id]
        return exhibit.table_name is None or len(source.tables[exhibit.table_name]) == 1 and not exhibit.links(source)

    # A number by itself gets no page where a chart holds the answer and this number is no part of it.
    if any(e.id in answering and not bare(e) for e in eligible):
        for exhibit in [e for e in eligible if e.id not in answering and bare(e)]:
            eligible.remove(exhibit)
            exhibits.remove(exhibit)
    # PLC-5: a result with no standard chart stays out of the body when a charted exhibit answers the same sub-questions.
    for exhibit in [e for e in eligible if e.table_name is None]:
        needed = set(exhibit.sub_question_ids) & set(deciding)
        if any(other.table_name is not None and set(other.sub_question_ids) >= needed for other in eligible):
            eligible.remove(exhibit)
            _appendix(exhibit, filters.rule_id("placement", "no_standard_chart"),
                      "its method has no standard chart and a charted exhibit answers the same sub-question(s)")

    # SIMP-1: a reversed fact is not shown alone.
    reversal_id = filters.reversal["id"]
    companions: dict[str, Exhibit] = {}
    for exhibit in list(eligible):
        flag = facts[exhibit.lead_fact_id].checks.get("simpson")
        if flag is None:
            continue
        partner = next((e for e in eligible if e is not exhibit and not facts[e.lead_fact_id].checks.get("simpson")
                        and any(flag["condition_field"] in _breakdowns(facts[f]) | {s.field for s in facts[f].subspace}
                                for f in own_facts[e.id])), None)
        if partner is None and (exhibit.id in answering
                                or _asked_series(facts[exhibit.lead_fact_id], sources[exhibit.source_id], spec)):
            # The answer, and the course over time that was asked for, stay, with what limits their reading said beside them.
            _say_reversal(facts[exhibit.lead_fact_id], flag)
            exhibit.rules.append(reversal_id)
        elif partner is None:
            eligible.remove(exhibit)
            _appendix(exhibit, reversal_id, f"its direction reverses inside the levels of {flag['condition_field']} and no "
                                            "exhibit by that column exists to show with it")
        else:
            exhibit.shown_with.append(partner.id)
            exhibit.rules.append(reversal_id)
            companions[exhibit.id] = partner

    # Body: one exhibit per deciding sub-question first, then by priority x novelty up to the limit.
    w_overlap = rules.priority.get("overlap_weights")
    body_max, stats_max = max(rules.priority.get("body_max"), len(agenda)), rules.priority.get("stats_only_body_max")
    body: list[Exhibit] = []
    major = {e.id: share for e in eligible
             if (share := _change_share(facts[e.lead_fact_id], scorer.slots.breakdowns)) >= rules.priority.get("major_change_share")}
    explained = {facts[e.lead_fact_id].measure for e in eligible if e.id in major}
    for exhibit in eligible:
        lead = facts[exhibit.lead_fact_id]
        if lead.type in ("F08", "F09") and lead.origin == "stats_only" and not lead.subspace and lead.measure in explained:
            major[exhibit.id] = 1.0         # the change that the promoted category explains is shown with it
        if exhibit.id in major:
            exhibit.scores["change_share"] = round(major[exhibit.id], 6)

    def bundle(exhibit: Exhibit) -> list[Exhibit]:
        pair = [exhibit]
        if exhibit.id in companions:
            pair.append(companions[exhibit.id])
        return [e for e in pair if e not in body]

    def fits(exhibit: Exhibit) -> bool:
        proposed = body + bundle(exhibit)
        # PLC-2 limits what nobody asked for. A scanned fact that answers a deciding sub-question, or explains much of the
        # change by the category the question names, is not that.
        unasked = [e for e in proposed if sources[e.source_id].role == "stats_only"
                   and not set(e.sub_question_ids) & set(deciding) and e.id not in major]
        return len(proposed) <= body_max and all(e in eligible for e in proposed) and len(unasked) <= stats_max

    def take(exhibit: Exhibit, reason: str, rule: str) -> None:
        for e in bundle(exhibit):
            e.placement = "body"
            e.reason = reason if e is exhibit else f"required alongside {exhibit.id} to show the reversal"
            e.rules.append(rule if e is exhibit else reversal_id)
            e.fact_ids = [fid for fid in e.fact_ids if fid == e.lead_fact_id or fid in said or
                          (not gate(facts[fid]) and not facts[fid].checks.get("simpson") and not scorer.is_null(facts[fid]))]
            body.append(e)

    limit_rule = filters.rule_id("placement", "body_limit")
    for fact_id in answer.fact_ids if answer else ():
        holding = [e for e in eligible if fact_id in own_facts[e.id]]
        if holding and not any(e in body for e in holding) and fits(first := min(holding, key=lambda e: index[e.id])):
            take(first, "holds the answer to the question", limit_rule)
    for sq_id in deciding:
        if any(sq_id in e.sub_question_ids for e in body):
            continue
        def sub_key(e: Exhibit) -> tuple:
            best = max(facts[f].scores.get(f"relevance.{sq_id}", 0.0) * facts[f].scores["interest"] for f in own_facts[e.id])
            return (sources[e.source_id].role == "stats_only", -best, index[e.id])
        pool = [e for e in eligible if sq_id in e.sub_question_ids and fits(e)]
        if pool:
            take(min(pool, key=sub_key), f"answers sub-question {sq_id} (every deciding sub-question keeps one exhibit)", limit_rule)
    for exhibit in sorted((e for e in eligible if e.id in major), key=lambda e: (-major[e.id], index[e.id])):
        if exhibit not in body and fits(exhibit):
            take(exhibit, ("is the change of the whole that a shown category explains" if major[exhibit.id] == 1.0 else
                           f"explains {major[exhibit.id]:.0%} of the change of the whole") + f" (priority {exhibit.scores['priority']:.2f})",
                 filters.rule_id("placement", "major_change_share"))
    remaining = [e for e in eligible if e not in body]
    while remaining and len(body) < body_max:
        leads = [facts[e.lead_fact_id] for e in body]
        best = min(remaining, key=lambda e: (-e.scores["priority"] * novelty(facts[e.lead_fact_id], leads, w_overlap),
                                             -e.scores["relevance"], index[e.id]))
        remaining.remove(best)
        if best in body:
            continue
        if not fits(best):
            if len(body) + len(bundle(best)) > body_max:
                _appendix(best, limit_rule, "the exhibit and its companion exceed the body limit")
            else:
                _appendix(best, filters.rule_id("placement", "stats_only_limit"),
                          f"at most {stats_max} exploratory exhibit(s) including companions")
            continue
        take(best, f"priority {best.scores['priority']:.2f} (relevance {best.scores['relevance']:.2f}) within the body limit of {body_max}",
             limit_rule)
    for exhibit in remaining:
        if exhibit.placement != "body" and not exhibit.reason:
            _appendix(exhibit, limit_rule, f"the body limit of {body_max} exhibits was reached")
    if not body:
        # A report without a picture says less than one whose picture rests on few rows or needs a second look.
        held = {filters.rule_id("trivial", "fragile"), reversal_id}
        kept = [e for e in exhibits if held & set(e.rules) and e.table_name is not None and sources[e.source_id].role in primary_roles]
        if kept:
            best = min(kept, key=lambda e: (-e.scores["relevance"], index[e.id]))
            eligible.append(best)
            if flag := facts[best.lead_fact_id].checks.get("simpson"):
                _say_reversal(facts[best.lead_fact_id], flag)
            take(best, f"the only kind of picture there is, although: {best.reason}", limit_rule)
    for exhibit in exhibits:
        if exhibit.id in diagnostic_reasons:
            exhibit.reason = f"{diagnostic_reasons[exhibit.id]}. {exhibit.reason}"
    # With an agenda the deck follows the questions in their order; without one, the closest evidence comes first.
    body.sort(key=lambda e: (min(map(sub_order.get, e.sub_question_ids), default=len(sub_order)) if agenda else 0,
                             e.id not in answering, not e.whole_question, -e.scores["relevance"], not _states_both_sides(facts[e.lead_fact_id]),
                             -e.scores["priority"], index[e.id]))
    appendix = [e for e in exhibits if e.placement != "body"]

    notes = _notes(list(facts.values()), body + appendix, own_facts, scorer, filters.rule_id("trivial", "nothing_found"))
    return FactSelection(ledger=ledger, sources=sources, exhibits=body + appendix, notes=notes,
                         needs_attention=[sq for sq in deciding if not any(sq in e.sub_question_ids for e in body)],
                         tests_run=detection.tests_run, skipped=detection.skipped, answer=answer)


def _states_both_sides(fact: Fact) -> bool:
    """Is the fact the comparison itself? The value of one group says nothing about the other."""
    return fact.type == "F02" and bool(fact.params.get("baseline"))


def _say_reversal(fact: Fact, flag: dict[str, Any]) -> None:
    fact.limitations.append(f"The direction over all rows reverses inside the levels of {flag['condition_field']}.")


def _asked_series(fact: Fact, source: Source, spec: QuestionSpec) -> bool:
    return (spec.intent == "TREND" and source.role == "main" and not fact.subspace
            and fact.measure in {m.field for m in spec.measures})


def _change_share(fact: Fact, asked: set[str]) -> float:
    """The share of the change of the whole that a shift or trend of one asked-about category makes up; 0 for other facts.
    A category that moved against the whole explains none of its change, and offsetting moves have no net change to explain."""
    if fact.type in ("F08", "F09") and {s.field for s in fact.subspace} & asked:
        if fact.params.get("change_share_of") == "net_change":
            return max(0.0, float(fact.params.get("change_share") or 0.0))
    return 0.0


def _appendix(exhibit: Exhibit, rule: str, reason: str) -> None:
    exhibit.placement, exhibit.reason = "appendix", reason
    exhibit.rules.append(rule)


def _notes(facts: list[Fact], exhibits: list[Exhibit], own_facts: dict[str, list[str]], scorer: _Scorer,
           null_rule: str) -> list[FactNote]:
    home = {fid: exhibit for exhibit in reversed(exhibits) for fid in own_facts[exhibit.id]}
    lent = {fid: exhibit for exhibit in exhibits if exhibit.placement == "body"
            for fid in exhibit.fact_ids if fid not in own_facts[exhibit.id]}
    notes = []
    for fact in facts:
        exhibit = lent.get(fact.id) or home.get(fact.id)
        if exhibit is None:
            notes.append(FactNote(fact_id=fact.id, status="dropped", exhibit_id=None, role="none",
                                  reason="no exhibit holds this fact", scores=dict(fact.scores)))
            continue
        role = "lead" if exhibit.lead_fact_id == fact.id else "support"
        if fact.id not in exhibit.fact_ids:
            notes.append(FactNote(fact_id=fact.id, status="dropped", exhibit_id=exhibit.id, role="none",
                                  reason="support failed an evidence gate", scores=dict(fact.scores)))
            continue
        if scorer.is_null(fact) and role != "lead":
            notes.append(FactNote(fact_id=fact.id, status="dropped", exhibit_id=exhibit.id, role="none",
                                  reason="nothing was found: a sentence, not a point on a chart", rules=[null_rule],
                                  scores=dict(fact.scores)))
            continue
        if fact.id in lent:
            reason = f"supports {exhibit.id} as a cross-check of its result"
        elif role == "lead":
            reason = f"leads {exhibit.id}: {exhibit.reason}"
        else:
            reason = f"shown on {exhibit.id} beside its lead fact ({exhibit.reason})"
        notes.append(FactNote(fact_id=fact.id, status=exhibit.placement, exhibit_id=exhibit.id, role=role, reason=reason,
                              rules=list(exhibit.rules), scores=dict(fact.scores)))
    return notes
