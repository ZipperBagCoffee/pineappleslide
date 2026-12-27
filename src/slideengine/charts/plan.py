"""Stages 4 and 5 together: from the analysis to the figures of the deck.

    plan_figures(analysis_output, question_spec, profile, inputs, slot_size, require_drawable=True) -> FigurePlan

Picks the facts to show (insight stage), turns them into exhibits, decides a chart for each exhibit
(select.py), folds exhibits that would be the same picture into one, applies the deck-level rules
and returns the chosen facts, the chart decisions (chart spec, final table, record) and the decision log.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import pandas as pd

from ..analysis import AnalysisOutput, load_method_registry
from ..config import load_limits
from ..insight import Exhibit, FactSelection, load_insight_rules, novelty, select_facts
from ..insight.model import Source, plain
from ..insight.select import diagnostic_placement
from ..profile import profile_data
from ..question.answer import Answer
from ..question.llm import LlmClient
from ..specs import ChartSpec, DataProfile, Fact, FactLedger, QuestionSpec, RunInputs, Size
from ..specs.record import Candidate, ChartDecisionRecord, DecisionLog
from .deck_rules import apply_deck_rules
from .handover import group_colors
from .order import natural_order
from .rules import evaluate
from .rules_extra import SelectionRules, load_selection_rules
from .select import ChartDecision, ChartRequest, Rejection, SelectionContext, decide, table_view
from .shape import ChartTable, read_columns


@dataclass
class Figure:
    """One chart of the deck: what to draw, the table it is drawn from, and why."""

    exhibit_id: str
    placement: str                                   # body | appendix
    sub_question_ids: list[str]
    spec: ChartSpec
    table: pd.DataFrame
    record: ChartDecisionRecord
    title_fact_id: str                               # the fact the slide title states
    annotation_fact_ids: list[str]                   # facts to annotate on the chart
    fact_ids: list[str]                              # every fact of the exhibit, title fact first
    original: ChartSpec | None = None                # the chart replaced for the audience: an appendix candidate
    value_axis_range: tuple[float, float] | None = None     # DK-2: the least span the value axis shares with the other
                                                             # charts of the measure (columns named in `fields` only)
    deck_flags: list[str] = field(default_factory=list)     # deck rules that ask the story stage for something


@dataclass
class NoChart:
    exhibit_id: str
    placement: str
    fact_ids: list[str]
    reason: str
    candidates: list[Candidate] = field(default_factory=list)


@dataclass
class FigurePlan:
    ledger: FactLedger                               # analysis facts plus stats-only facts, with scores and checks
    selection: FactSelection                         # exhibits in order (body, then appendix) and one note per fact
    figures: list[Figure]                            # body figures in deck order, then appendix candidates
    log: DecisionLog                                 # one record per figure, same order
    without_chart: list[NoChart]                     # exhibits with facts but no chart, and why
    deck_notes: list[str]                            # what the deck rules ask of the story stage

    needs_attention: list[str] = field(default_factory=list)
    group_colors: dict[str, dict[str, str]] = field(default_factory=dict)    # {column: {group: color}} for every chart

    @property
    def answer(self) -> Answer | None:
        """Which facts answer the question, as the model read them; None when the rules have to choose."""
        return self.selection.answer

    def body(self) -> list[Figure]:
        return [f for f in self.figures if f.placement == "body"]

    def appendix(self) -> list[Figure]:
        return [f for f in self.figures if f.placement == "appendix"]

    def figure(self, chart_id: str) -> Figure:
        for figure in self.figures:
            if figure.spec.id == chart_id:
                return figure
        raise KeyError(f"no figure {chart_id!r}")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {figure.spec.id: figure.table for figure in self.figures}

    def to_dict(self) -> dict[str, Any]:
        """Everything decided, as plain data in a fixed order (for records and for comparing two runs)."""
        return {
            "facts": [{"fact_id": n.fact_id, "status": n.status, "exhibit": n.exhibit_id, "role": n.role, "reason": n.reason,
                       "rules": n.rules, "scores": n.scores} for n in self.selection.notes],
            "exhibits": [{"id": e.id, "placement": e.placement, "facts": e.fact_ids, "sub_questions": e.sub_question_ids,
                          "reason": e.reason, "rules": e.rules, "shown_with": e.shown_with, "merged_from": e.merged_from}
                         for e in self.selection.exhibits],
            "figures": [{"exhibit": f.exhibit_id, "placement": f.placement, "spec": f.spec.model_dump(mode="json"),
                         "table": plain(f.table.astype(object).where(f.table.notna(), None).to_dict("list")),
                         "title_fact": f.title_fact_id, "annotations": f.annotation_fact_ids,
                         "original": f.original.model_dump(mode="json") if f.original else None,
                         "value_axis_range": list(f.value_axis_range) if f.value_axis_range else None,
                         "deck_flags": f.deck_flags} for f in self.figures],
            "log": self.log.model_dump(mode="json"),
            "without_chart": [{"exhibit": n.exhibit_id, "placement": n.placement, "reason": n.reason,
                               "candidates": [c.model_dump(mode="json") for c in n.candidates]} for n in self.without_chart],
            "group_colors": self.group_colors, "deck_notes": self.deck_notes, "needs_attention": self.needs_attention,
            "stats_only_facts": [f.model_dump(mode="json") for f in self.ledger.facts if f.origin == "stats_only"],
        }


# ---------------------------------------------------------------- requests

def facts_table(facts: list[Fact]) -> ChartTable:
    """The facts themselves as a table, for an exhibit no table of the method shows: one row per fact that states
    the same kind of number as the title fact."""
    lead = facts[0]
    rows = [f for f in facts if f.type == lead.type and f.value.unit == lead.value.unit]
    labels = [(f.focus[0].value if f.focus else f.subspace[0].value if f.subspace else f.id.rsplit(".", 1)[-1]) for f in rows]
    frame = pd.DataFrame({"item": labels, "value": [f.value.number for f in rows]})
    kinds = {"item": "axis", "value": "measure"}
    if all(f.params.get("events") is not None and f.value.n for f in rows):
        frame["events"], frame["n"] = [f.params["events"] for f in rows], [f.value.n for f in rows]
        kinds.update(events="context", n="context")
    if all(f.value.ci_low is not None and not f.params.get("unpaired_repeat") for f in rows):
        frame["lower"], frame["upper"] = [f.value.ci_low for f in rows], [f.value.ci_high for f in rows]
        kinds.update(lower="lower", upper="upper")
    return table_view(frame, kinds=kinds)


def compared_groups(lead: Fact, facts: list[Fact]) -> list[Fact]:
    """The facts that state the lead's number for each group of the comparison it belongs to, the lead included."""
    def kind(fact: Fact) -> tuple:
        return (fact.type, fact.method_id, fact.measure, fact.aggregation, fact.breakdown, fact.value.unit,
                tuple(f.field for f in fact.focus), tuple((s.field, s.value) for s in fact.subspace))

    if not lead.breakdown or not lead.focus:
        return [lead]
    return [fact for fact in facts if kind(fact) == kind(lead)]


def _with_groups(table: pd.DataFrame, exhibit: Exhibit, source: Source, rules: SelectionRules) -> pd.DataFrame:
    """The sheet of a difference with the size and the value of both groups it was taken between, so that neither side of
    the comparison is left to another sheet. The picture draws none of these columns."""
    names = rules.handover["tables"].get(exhibit.table_name, {}).get("groups_from", [])
    groups = next((source.tables[name] for name in names if name in source.tables), None)
    if groups is None or len(table) != 1 or len(groups) != 2:
        return table
    given = {}
    for side, (_, row) in zip(("baseline", "comparison"), groups.iterrows()):
        given.update({f"{side}_{column}": row[column] for column in ("group", "n", "events", "rate_pct", "mean") if column in row})
    added = table.assign(**{name: [value] for name, value in given.items() if name not in table})
    added.attrs = table.attrs
    return added


def _observed_groups(meta: dict[str, Any], source: Source, rules: SelectionRules) -> tuple[str, ChartTable] | None:
    """(chart, view) of the values behind a difference of two groups, when the outcome is skewed in one of them: the
    interval of the difference then shows neither the typical value of a group nor its long tail."""
    seen = meta.get("observed")
    table = source.tables.get(seen["table"]) if seen else None
    if table is None or table.empty:
        return None
    values = table.groupby(seen["roles"]["group"], sort=False, observed=True)[seen["roles"]["value"]]
    enough = [c for c in rules.registry.get(seen["chart"]).conditions if c.var == "obs_per_group"]
    if (values.ngroups != 2 or not all(evaluate(c, {"obs_per_group": int(values.count().min())}) for c in enough)
            or not values.skew().abs().max() > load_method_registry().limits.get("two_groups.skew_abs_min")):
        return None
    view = table_view(table, roles=dict(seen["roles"]))
    view.metadata = rules.handover["tables"].get(seen["table"], {})
    return seen["chart"], view


def _annotations(facts: list[Fact], audience: str, rules: SelectionRules) -> list[str]:
    """Facts to annotate besides the title fact: the next by priority x novelty, never a repeat of what is already
    said (novelty 0), within the limit for the audience and for an evidence slide."""
    limit = min(rules.annotation_max[audience], load_limits()["evidence_slide"]["max_annotations"])
    weights = load_insight_rules().priority.get("overlap_weights")
    chosen, pool = [facts[0]], list(facts[1:])
    while pool and len(chosen) - 1 < limit:
        scored = [(f.scores.get("priority", 0.0) * novelty(f, chosen, weights), -i, f) for i, f in enumerate(pool)]
        best_score, _, best = max(scored, key=lambda item: (item[0], item[1]))
        if best_score <= 0:
            break
        chosen.append(best)
        pool.remove(best)
    return [f.id for f in chosen[1:]]


def _compared_pair(lead: Fact, facts: list[Fact]) -> list[str]:
    """[baseline, other] when the lead belongs to a comparison of exactly two groups, else nothing."""
    pairs = {(str(f.params["baseline"]), f.focus[0].value) for f in facts if f.type == "F02" and f.focus and not f.subspace
             and isinstance(f.params.get("baseline"), str) and (f.breakdown, f.measure) == (lead.breakdown, lead.measure)}
    return list(pairs.pop()) if len(pairs) == 1 else []


def in_natural_order(view: ChartTable, inputs: RunInputs, rules: SelectionRules, ranking: bool,
                     pair: list[str] | None = None) -> ChartTable:
    """The view with its categories in the order they have by themselves, typed as ordered. The two groups of a comparison
    (`pair`) stand baseline first, so that they keep their places from one chart to the next.

    A question that asks for a ranking wants the order of the values, so its categories are typed as nominal, and so are
    ordered categories whose order nothing states. Views of single observations come back as they are.
    """
    axis, series, _ = read_columns(view, rules)
    if axis is None or view.types[axis] not in ("N", "O"):
        return view
    frame = view.frame
    if frame[axis].isna().any() or frame.duplicated([axis, series] if series else [axis]).any():
        return view
    order = None if ranking else natural_order(frame[axis], inputs.state_order)
    if order is None and not ranking and view.types[axis] == "O" and pd.api.types.is_numeric_dtype(frame[axis]):
        order = sorted(frame[axis].unique())
    if order is None and not ranking and pair and set(frame[axis].astype(str)) == set(pair):
        order = sorted(frame[axis].unique(), key=lambda label: pair.index(str(label)))
    if order is None and not ranking and isinstance(frame[axis].dtype, pd.CategoricalDtype) and frame[axis].dtype.ordered:
        order = list(frame[axis].dtype.categories)          # the analysis states it: Launch, Month A, Month B
    if order is None:
        return replace(view, types={**view.types, axis: "N"})
    rank = frame[axis].map({label: place for place, label in enumerate(order)})
    ordered = frame.loc[rank.sort_values(kind="stable").index].reset_index(drop=True)
    ordered.attrs = frame.attrs
    return replace(view, frame=ordered, types={**view.types, axis: "O"})


def _request(exhibit: Exhibit, selection: FactSelection, spec: QuestionSpec, profile: DataProfile, inputs: RunInputs,
             rules: SelectionRules, chart_id: str, slide_id: str, size: Size, requested: list[str]) -> ChartRequest:
    source: Source = selection.sources[exhibit.source_id]
    facts = [selection.fact(fid) for fid in exhibit.fact_ids]
    lead = facts[0]
    intents = rules.fact_intents.get(lead.type, [spec.intent])
    # The first exhibit answers the main question. Under a user agenda it answers the first item, whatever its intent.
    primary = (exhibit is next(iter(selection.body()), None)
               and not any(sq.source == "user" for sq in spec.sub_questions))
    intent = spec.intent if primary or spec.intent in intents else intents[0]
    view, linked = None, []
    if exhibit.table_name == "observations" and inputs.table_roles:
        intent = spec.intent
        view = table_view(source.tables[exhibit.table_name], profile, kinds=source.kinds[exhibit.table_name],
                          roles=inputs.table_roles)
        # A declared coordinate or measurement can be a low-cardinality integer.
        for column, kind in view.kinds.items():
            if kind in ("measure", "context", "lower", "upper", "reference"):
                view.types[column] = "Q"
        if "status" in inputs.table_roles:
            view.roles = {**view.roles, "value": inputs.table_roles["status"]}
        view.metadata["declared"] = True
    elif exhibit.table_name in source.kinds and source.role != "stats_only":
        # Derived columns have their own types, even when a raw field has the same name.
        view = table_view(source.tables[exhibit.table_name], kinds=source.kinds[exhibit.table_name])
        if "T" in view.types.values():
            intent = "TREND"
        elif intent == "PART_WHOLE" and "series" in view.kinds.values():
            pass                            # the parts of each group: the table keeps the wholes the shares belong to
        elif len(view.frame) > 1 and intent not in ("RANKING", "LOOKUP"):
            intent = "MAGNITUDE"
    elif source.role == "stats_only":
        view = table_view(source.tables[exhibit.table_name], profile, kinds=source.kinds.get(exhibit.table_name, {}),
                          form=source.forms.get(exhibit.table_name, "raw"))
    elif exhibit.table_name is not None:
        table = source.tables[exhibit.table_name]
        if exhibit.slice is not None:
            column = load_insight_rules().exhibits.get("dimension_column")
            table = table[table[column].astype(str) == exhibit.slice].reset_index(drop=True)
        meta = rules.handover["tables"].get(exhibit.table_name, {})
        if meta.get("unit_from_measure"):
            units = {fact.value.unit for fact in selection.ledger.facts if fact.measure == lead.measure
                     and fact.value.unit not in ("%", "pp", "")}
            if len(units) == 1:
                meta = {**meta, "unit": units.pop()}
        if meta.get("parts"):
            table = pd.concat([source.tables[name].assign(part=name) for name in meta["parts"]
                               if name in source.tables and not source.tables[name].empty], ignore_index=True)
        for link in exhibit.links(source):
            roles = dict(link.roles)
            if axis := meta.get("value_axis"):
                # Bind one repeated value role per observed axis, in input order.
                series = roles["series"]
                axes = table[axis].unique()
                wide = table.pivot(index=series, columns=axis, values=roles["value"])
                while series in axes:
                    series += "_id"
                table = wide.loc[table[roles["series"]].unique(), axes].rename_axis(series).reset_index()
                roles = {"series": series, "value": axes[0]}
                roles.update({f"value{i}": col for i, col in enumerate(axes[1:], 2)})
            form = meta.get("forms", {}).get(roles.get("value"), meta.get("form", "raw"))
            linked_view = table_view(table, profile, roles=roles, form=form)
            linked_view.metadata = meta
            linked.append((link.chart, linked_view))
        # Secondary evidence uses a compatible method intent when its fact
        # default does not describe the linked chart (e.g. a forecast band).
        if (not primary or exhibit.companion) and linked:
            supported = [i for key, _ in linked for i in rules.registry.get(key).intents]
            if supported and intent not in supported:
                intent = next((i for i in intents if i in supported), supported[0])
        if linked and (observed := _observed_groups(meta, source, rules)):
            linked.insert(0, observed)
            intent = meta["observed"]["intent"]
        compared = len(compared_groups(lead, facts)) > 1
        if compared and (intent == "SINGLE_VALUE" or intent == "LOOKUP" and lead.params.get("events") is not None):
            # One group of a comparison is not an answer without the other, and a plain table of the shares has no
            # place for the counts behind them.
            intent = "MAGNITUDE"
        elif intent == "SINGLE_VALUE" and lead.type in ("F02", "F08", "F09") and any("T" in table.types.values() for _, table in linked):
            intent = "TREND"        # how much it changed is seen between its periods; the number alone is in the title already
        elif intent == "SINGLE_VALUE":
            view = facts_table([lead])
    else:
        view = facts_table(facts)
        if len(view.frame) > 1 and "MAGNITUDE" not in intents:
            intents = [*intents, "MAGNITUDE"]
    ranking = spec.intent == "RANKING"      # what the question asks, not what the type of the fact suggests
    pair = _compared_pair(lead, selection.ledger.facts)
    if view is not None:
        view = in_natural_order(view, inputs, rules, ranking, pair)
    linked = [(chart, in_natural_order(table, inputs, rules, ranking, pair)) for chart, table in linked]
    if intent == "RANKING" and not ranking and any(
            t.types.get(read_columns(t, rules)[0]) == "O" for t in [view, *(table for _, table in linked)] if t is not None):
        # The type of the fact suggests a ranking, the question does not, and the categories have an order of their own.
        intent = next((i for i in intents if i != "RANKING"), "MAGNITUDE")
    answered = [sq for sq in exhibit.sub_question_ids if sq in lead.answers] or exhibit.sub_question_ids
    spans = [b.evidence_span for b in spec.breakdowns if b.field == lead.breakdown and b.evidence_span] \
        + [m.evidence_span for m in spec.measures if m.field == lead.measure and m.evidence_span]
    return ChartRequest(
        chart_id=chart_id, slide_id=slide_id, facts=facts, intent=intent, size=size, view=view, linked=linked,
        placement=exhibit.placement, method_id=source.method_id, sub_question_id=answered[0] if answered else None,
        question_span=spans[0] if spans else None, requested=list(requested), other_intents=list(intents),
        annotation_fact_ids=_annotations(facts, inputs.audience, rules))


def _picture_key(decision: ChartDecision) -> tuple:
    """Two decisions with the same key would draw the same picture: same chart, same values in the same fields."""
    digits = load_selection_rules().setting("snapshot_significant_digits")
    columns = {}
    fields = dict(decision.spec.fields)
    parts = decision.spec.options.get("parts", [])
    if decision.spec.options.get("base"):
        parts = [decision.spec.options["base"]]
    for index, part in enumerate(parts):
        fields.update({f"{index}.{key}": col for key, col in part["fields"].items()})
    for role, column in sorted(fields.items()):
        values = decision.table[column]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            values = values.map(lambda v: format(float(v), f".{digits}g"))      # 60 and 60.0 are the same bar
        columns[role] = values
    if decision.spec.draw_function == "bar" and {"share", "amount"} & fields.keys():
        # The bars of the counts and of their shares have the same lengths, and each chart prints both numbers.
        category, share = decision.table[fields["category"]], decision.table[fields.get("share", fields["value"])]
        bars = pd.DataFrame({"category": category, "share": share.map(lambda v: format(v, f".{digits}g"))}).dropna()
        return ("bar", tuple(sorted(pd.util.hash_pandas_object(bars, index=False))))
    hashes = pd.util.hash_pandas_object(pd.DataFrame(columns), index=False)
    return (decision.spec.registry_id, tuple(columns), tuple(sorted(hashes)), repr(decision.spec.options))


# ---------------------------------------------------------------- the stage

def plan_figures(analysis_output: AnalysisOutput, question_spec: QuestionSpec, profile: DataProfile, inputs: RunInputs,
                 slot_size: Size | tuple[int, int], require_drawable: bool = True, *,
                 frame: pd.DataFrame | None = None, client: LlmClient | None = None) -> FigurePlan:
    """`slot_size` is the size of the slide slot a figure goes into. `frame` is the data as the profile stage
    returned it; when it is not given it is read again from `inputs.data_path` the same way. `client`: the model that
    says which facts answer the question."""
    size = slot_size if isinstance(slot_size, Size) else Size(width=slot_size[0], height=slot_size[1])
    if frame is None:
        frame, _ = profile_data(inputs.data_path, inputs)
    rules = load_selection_rules()
    selection = select_facts(analysis_output, question_spec, profile, inputs, frame, client)
    # Prefer an exhibit already answering the question over reinterpreting
    # an incompatible lead (e.g. ranking categories rather than time points).
    # A user agenda fixes the order instead: its questions are answered as they were asked.
    agenda = any(sq.source == "user" for sq in question_spec.sub_questions)
    selection.exhibits.sort(key=lambda exhibit: (
        exhibit.placement != "body", not exhibit.whole_question,
        question_spec.intent not in rules.fact_intents[selection.fact(exhibit.lead_fact_id).type]
        if exhibit.placement == "body" and not agenda else False))
    asked = list(inputs.requested_charts)
    if question_spec.requested_chart and rules.registry.has(question_spec.requested_chart):
        asked.append(question_spec.requested_chart)
    asked = list(dict.fromkeys(rules.registry.get(key).id for key in asked))

    def charted(exhibit: Exhibit) -> bool:
        """Appendix candidates get a chart only when their method has a standard one or a detector made their table."""
        return exhibit.placement == "body" or exhibit.table_name is not None

    def decide_all(final=False) -> list[tuple[Exhibit, ChartDecision | Rejection]]:
        context = SelectionContext(spec=question_spec, profile=profile, inputs=inputs, rules=rules,
                                   require_drawable=require_drawable, ledger=selection.ledger if final else FactLedger())
        pending, results, counts = list(asked), [], {"body": 0, "appendix": 0}
        for exhibit in selection.exhibits:
            if not charted(exhibit):
                continue
            counts[exhibit.placement] += 1
            n = counts[exhibit.placement]
            chart_id = f"C{n:02d}" if exhibit.placement == "body" else f"A{n:02d}"
            request = _request(exhibit, selection, question_spec, profile, inputs, rules, chart_id,
                               f"{exhibit.placement}-{n:02d}", size, pending if exhibit.placement == "body" else [])
            # draw_gantt uses 80% of the canvas and a minimum 1.1-line pitch
            # (draw/timeseries.py). Reject an oversized view before rendering.
            if exhibit.companion and rules.registry.get(exhibit.companion).draw_function == "gantt":
                from ..render.style import PT_PER_PX, make_style
                style = make_style("default", inputs.language, size.width, size.height)
                view = request.linked[0][1]
                rows = view.frame[view.roles["row"]].nunique()
                if rows * style["font_size_min_pt"] * 1.1 > size.height * 0.8 * PT_PER_PX:
                    results.append((exhibit, Rejection(chart_id, f"{rows} rows exceed the available height", [])))
                    continue
            result = decide(request, context)
            if isinstance(result, ChartDecision) and result.record.path == "requested":
                pending.remove(result.spec.registry_id)
            results.append((exhibit, result))
        return results

    # First pass: find exhibits the registry sends to the appendix and exhibits that would be the same picture.
    filters = load_insight_rules().filters
    first: dict[tuple, Exhibit] = {}
    for exhibit, result in decide_all():
        if not isinstance(result, ChartDecision):
            continue
        source = selection.sources[exhibit.source_id]
        placement = diagnostic_placement([rules.registry.get(result.spec.registry_id)], source.role,
                                         question_spec, inputs, filters, exhibit.primary_evidence)
        if exhibit.placement == "body" and placement and not placement[0]:
            _move_to_appendix(selection, exhibit, filters.rule_id("placement", "chart_belongs_in_appendix"),
                              placement[1])
        key = _picture_key(result)
        if key in first:
            _merge(selection, first[key], exhibit, filters.rule_id("duplicates", "same_picture"))
        else:
            first[key] = exhibit

    figures: list[Figure] = []
    without: list[NoChart] = []
    decisions: list[ChartDecision] = []
    for exhibit, result in decide_all(final=True):
        if isinstance(result, Rejection):
            without.append(NoChart(exhibit_id=exhibit.id, placement=exhibit.placement, fact_ids=list(exhibit.fact_ids),
                                   reason=result.reason, candidates=result.candidates))
            continue
        source = selection.sources[exhibit.source_id]
        result.table = _with_groups(result.table, exhibit, source, rules)
        placement = diagnostic_placement([rules.registry.get(result.spec.registry_id)], source.role,
                                         question_spec, inputs, filters, exhibit.primary_evidence)
        if placement and placement[1] not in exhibit.reason:
            rule = filters.rule_id("placement", "chart_belongs_in_appendix")
            exhibit.reason = f"{placement[1]}. {exhibit.reason}"
            if rule not in exhibit.rules:
                exhibit.rules.append(rule)
            for note in selection.notes:
                if note.exhibit_id == exhibit.id:
                    note.reason = f"{placement[1]}. {note.reason}"
                    if rule not in note.rules:
                        note.rules.append(rule)
        reason = exhibit.reason
        result.record.profile_snapshot.update(source=exhibit.source_id, table=exhibit.table_name or "facts",
                                              variant=selection.fact(exhibit.lead_fact_id).params.get("variant"),
                                              split=exhibit.slice, merged_from=exhibit.merged_from,
                                              shared_tables=exhibit.shared_tables,
                                              triggers=selection.fact(exhibit.lead_fact_id).params.get("selected_by", []),
                                              placement=exhibit.placement, placement_reason=reason,
                                              placement_rules=list(exhibit.rules))
        chart_point = next(point for point in result.record.points if point.name == "chart")
        chart_point.reason += f". Placement in {exhibit.placement}: {reason}"
        decisions.append(result)
        figures.append(Figure(exhibit_id=exhibit.id, placement=exhibit.placement, sub_question_ids=list(exhibit.sub_question_ids),
                              spec=result.spec, table=result.table, record=result.record, title_fact_id=result.title_fact_id,
                              annotation_fact_ids=result.annotation_fact_ids, fact_ids=list(exhibit.fact_ids),
                              original=result.original))
    for exhibit in selection.exhibits:
        if not charted(exhibit):
            without.append(NoChart(exhibit_id=exhibit.id, placement=exhibit.placement, fact_ids=list(exhibit.fact_ids),
                                   reason="appendix candidate without a standard chart: its facts go into a table or a sentence"))

    body = [(f, d) for f, d in zip(figures, decisions) if f.placement == "body"]
    leads = {d.spec.id: selection.fact(d.title_fact_id) for _, d in body}
    ranges, notes = apply_deck_rules([d for _, d in body], leads, rules)
    for figure, decision in body:
        figure.spec, figure.record, figure.deck_flags = decision.spec, decision.record, list(decision.flags)
        figure.value_axis_range = ranges.get(decision.spec.id)
    missing = [sq.id for sq in question_spec.sub_questions if sq.decides and
               not any(sq.id in f.sub_question_ids for f, _ in body)]
    selection.needs_attention = missing
    notes += [f"{sq} needs attention. No body figure answers this deciding sub-question." for sq in missing]
    return FigurePlan(group_colors=group_colors(figures, selection.ledger.facts), needs_attention=missing, ledger=selection.ledger, selection=selection, figures=figures,
                      log=DecisionLog(records=[f.record for f in figures]), without_chart=without, deck_notes=notes)


def _move_to_appendix(selection: FactSelection, exhibit: Exhibit, rule: str, reason: str) -> None:
    exhibit.placement, exhibit.reason, exhibit.rules = "appendix", reason, [*exhibit.rules, rule]
    selection.exhibits.sort(key=lambda e: e.placement != "body")          # stable: body order and appendix order stay
    for note in selection.notes:
        if note.exhibit_id == exhibit.id:
            note.status, note.rules = "appendix", [*note.rules, rule]
            note.reason = f"{note.reason}; moved to the appendix: {reason}"


def _merge(selection: FactSelection, keep: Exhibit, extra: Exhibit, rule: str) -> None:
    """Fold `extra` into `keep`: its facts annotate the kept picture (DUP-2)."""
    keep.fact_ids += [fid for fid in extra.fact_ids if fid not in keep.fact_ids]
    keep.sub_question_ids = list(dict.fromkeys([*keep.sub_question_ids, *extra.sub_question_ids]))
    keep.merged_from.append(extra.id)
    keep.rules.append(rule)
    if extra.placement == "body" and keep.placement != "body":
        keep.placement, keep.reason = "body", extra.reason
    selection.exhibits.remove(extra)
    selection.exhibits.sort(key=lambda e: e.placement != "body")
    for note in selection.notes:
        if note.exhibit_id == extra.id:
            note.exhibit_id, note.status, note.role = keep.id, keep.placement, "support"
            note.rules = [*note.rules, rule]
            note.reason = f"shown on {keep.id}: {extra.id} would be the same picture"
