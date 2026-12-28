"""Prepare the actual pictures and their provenance before filling slide slots."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .. import config
from ..charts.rules_extra import load_selection_rules
from ..specs import ChartDecisionRecord, ChartSpec, DecisionLog, DecisionPoint, DiagramScene, Fact, FactValue, FieldValue, Size
from ..verify.numbers import Audit, check_figure, figure_texts
from ..units import name_and_unit
from ..verify.windows import time_unit
from .wording import (ascii_minus, claim_kind, counted_rows, counting_unit, fact_context, foreign, interval, label_for, local_label, match_rule,
                      number, pack, phrase, rules, share_counts, slope_period, slope_step, thing_not_counted)


def size(layout):
    box = config.slot(layout, "figure")
    return Size(width=round(box.width), height=round(box.height))


def scoped_id(fact_id, section):
    """The id of a section's fact in a report of several sections: "s1:MTH-001.x.mean", "@rows_in_file.s1"."""
    return f"{fact_id}.{section}" if fact_id.startswith("@") else f"{section}:{fact_id}"


def record_counts(ledger, profile, sources=(), *, section=None):
    """Make profile counts, method exclusions and the guideline traceable in the Facts sheet.

    With `section` the counts carry the id they have in a report of several sections (see scoped_id).
    """
    raw = profile.n_rows_in_file if profile.n_rows_in_file is not None else profile.n_rows
    values = {
        "@rows_in_file": (raw, "Input rows"),
        "@rows_analysed": (profile.n_rows_analysed or profile.n_rows, "Analyzed rows"),
        "@rows_removed": (raw - profile.n_rows, "Exact duplicate rows removed"),
    }
    for fact in ledger.facts:
        if "guideline" in fact.params:
            values["@guideline"] = (fact.params["guideline"], f"Guideline from {fact.id}")
            break
    repeated = _repeated_units(ledger, profile)
    if repeated and repeated["distinct"]:
        values["@units_analysed"] = (repeated["distinct"], f"Different {repeated['many']} in the analyzed rows")
    # The analysis engine records the same exclusions on each fact of a run.
    for source in sources:
        if source.fact_ids:
            count = ledger.get(source.fact_ids[0]).params.get("dropped_missing")
            if count:
                values[f"@missing.{source.id}"] = (count, f"Rows excluded for missing values in {source.id}")
    existing = {f.id for f in ledger.facts}
    for key, (value, definition) in values.items():
        key = scoped_id(key, section) if section else key
        if key not in existing:
            decimals = len(str(value).partition(".")[2])
            ledger.facts.append(Fact(id=key, type="F01", definition=definition,
                                     value=FactValue(number=value, display_decimals=decimals),
                                     code_ref="slideengine.story.material:record_counts"))


@dataclass
class StoryReport:
    charts: list[ChartSpec] = field(default_factory=list)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    scenes: list[DiagramScene] = field(default_factory=list)
    decisions: DecisionLog = field(default_factory=DecisionLog)
    paths: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    omitted: list[str] = field(default_factory=list)
    audit: Audit = field(default_factory=Audit)
    group_colors: dict[str, dict[str, str]] = field(default_factory=dict)
    names: list[str] = field(default_factory=list)           # names with digits that the person gave to columns

    def add_chart(self, chart, table, ledger, profile, language, *, sources=()):
        reason = check_figure(chart, table, ledger, profile, language, self.audit, sources=sources,
                              group_colors=self.group_colors, names=self.names)
        if reason and chart.id not in self.audit.figures:
            self.omitted.append(f"{chart.draw_function} {reason}")
            return None
        self.charts.append(chart)
        self.tables[chart.id] = table
        return chart.id

    def printed_text(self, chart_id, language):
        """Every text a picture shows, the names on its axes included, one per line. A title need not repeat what stands there.
        "" for a picture that is not drawn."""
        chart, everything = next((c for c in self.charts if c.id == chart_id), None), []
        if chart is None:
            return ""
        figure_texts(chart, self.tables[chart_id], language, self.group_colors, with_ticks=everything)
        return "\n".join(" ".join(text.split()) for text in everything)

    def slide_evidence(self, deck):
        """Join final decisions to actual slide elements and successful drawing calls."""
        slides = {(s.id, e.figure_id): s for s in deck.slides for e in s.elements if e.kind == "figure"}
        charts = {c.id: c.registry_id for c in self.charts}
        for record in self.decisions.records:
            snapshot = record.profile_snapshot
            slide = slides.get((record.slide_id, record.chart_id))
            if (slide is None or record.path not in ("method", "intent")
                    or (record.path == "method" and not record.method_id)
                    or not snapshot.get("table") or snapshot.get("rendered") != record.chart_id
                    or snapshot.get("drawing_errors") or record.chart_id not in self.audit.figures
                    or record.chart_id not in self.tables
                    or charts.get(record.chart_id) != record.chosen):
                continue
            # The conclusion uses the story registry's single-value chart without ranking candidates.
            fixed = slide.kind == "conclusion" and record.path == "intent" and record.chosen == rules()["key_figure"]
            if not fixed and not any(c.registry_id == record.chosen and c.passed_hard_rules and c.rank == 1
                                     for c in record.candidates):
                continue
            variant = snapshot.get("variant")
            method = record.method_id + (f":{variant}" if variant else "") if record.path == "method" else "-"
            yield {"path": record.path, "method": method,
                   "table": snapshot["table"], "chart": record.chosen, "figure": record.chart_id,
                   "slide": slide.id, "placement": "appendix" if slide.kind == "appendix" else "body",
                   "shared": ", ".join(f"{row['method']}/{row['table']}" for row in snapshot.get("shared_tables", ())) or "-"}

    def key_picture(self, fact, ledger, profile, language, slide_id):
        item = load_selection_rules().registry.get(rules()["key_figure"])
        label = phrase(language, "key")
        chart = ChartSpec(id="Key_value", registry_id=item.id, draw_function=item.draw_function,
                          options=dict(item.draw_options, value_decimals=fact.value.display_decimals,
                                       value_unit=fact.value.unit),
                          fields={"value": label}, fact_ids=[fact.id], size=size("conclusion_with_figure"))
        start = len(self.audit.failures)
        shown = self.add_chart(chart, pd.DataFrame({label: [fact.value.number]}), ledger, profile, language)
        if shown:
            points = [
                ("transform", "raw", "the estimate already has its reporting unit"),
                ("chart", item.id, "the conclusion calls for one key value"),
                ("arrangement", "single", "one answer fits beside its supporting evidence"),
                ("emphasis", "size", "the number is the focus of the conclusion"),
                ("title_annotation", fact.id, "the title and picture state the same result"),
            ]
            self.decisions.records.append(ChartDecisionRecord(
                slide_id=slide_id, chart_id=shown, fact_id=fact.id, path="intent", intent="SINGLE_VALUE",
                read_mode="value", chosen=item.id,
                profile_snapshot={"n_measures": 1, "n_rows": 1, "table": chart.id, "rendered": shown,
                                  "drawing_errors": self.audit.failures[start:]},
                points=[DecisionPoint(name=k, chosen=v, reason=r) for k, v, r in points]))
        return shown

    def prepare(self, plan, diagrams, inputs, profile):
        ledger, language = plan.ledger, inputs.language
        self.group_colors = plan.group_colors
        state_declared(ledger, inputs, profile)
        record_counts(ledger, profile, plan.selection.sources.values())
        contracts = load_selection_rules().handover["tables"]
        for f in plan.figures:
            layout = layout_for(f, plan)
            exhibit = plan.selection.exhibit(f.exhibit_id)
            tables = plan.selection.sources[exhibit.source_id].tables
            meta = contracts.get(exhibit.table_name, {})
            sources = [tables[name] for name in meta.get("parts", [exhibit.table_name]) if name in tables]
            start = len(self.audit.failures)
            shown = self.add_chart(f.spec.model_copy(update={"size": size(layout)}, deep=True),
                                   f.table, ledger, profile, language, sources=sources)
            # deck.evidence copies this record with the final slide ID only for included figures.
            f.record.profile_snapshot["rendered"] = shown
            f.record.profile_snapshot["drawing_errors"] = self.audit.failures[start:]
        for entry in diagrams.diagrams:
            if entry.decision.case == "count_flow" and profile.n_rows_analysed:
                continue                        # it ends on the rows of the whole table
            if not entry.drawn:
                if entry.decision.include or (entry.decision.case == "reference_text" and inputs.reference_text_path):
                    self.omitted.append(f"{entry.decision.case}: {entry.rejected}")
                continue
            bindings = {n.id: n.value_fact_id or n.evidence.ref for n in entry.spec.nodes
                        if n.value_fact_id or n.evidence.kind == "fact" or n.evidence.ref.startswith("@rows_")}
            scene = entry.scene.model_copy(deep=True)
            reason = check_figure(scene, None, ledger, profile, language, self.audit, bindings, names=self.names)
            if reason and scene.id not in self.audit.figures:
                self.omitted.append(reason)
            else:
                self.scenes.append(scene)


# ---------------------------------------------------------------- what the input says about the numbers

AMOUNTS = ("sum", "mean", "median", "max", "min")        # these keep the unit of the values they are taken from


def _counted_thing(row_meaning, word):
    """Does the sentence about a row count these things? "... 한 달 동안 옮긴 팔레트" ends on them, "Pallets moved from ..." and
    "Number of pallets moved ..." start with them."""
    text, name = " ".join((row_meaning or "").split()).rstrip(".").casefold(), re.escape(word.casefold())
    return bool(re.search(rf"(?:^|\s){name}$" if re.search("[가-힣]", word) else rf"^(?:(?:the\s+)?number of\s+)?{name}\b", text))


def declared_units(inputs, profile):
    """{column: unit} for the amounts whose unit only the person's own words give: the brackets behind a name ("이동 물량(팔레트)")
    when the input shows that they hold what is counted, or a name that ends on a counting word ("배송 건수").

    Brackets can hold anything ("Revenue (net)"). They are taken for a unit when the sentence about a row counts these things,
    when the column is named after them, or when the word is always a counter."""
    found = {}
    for column in (c.name for c in profile.columns if c.type == "Q"):
        label = inputs.labels.get(column, column.replace("_", " "))
        brackets = re.search(r"\(([^()]+)\)\s*$", label)
        word = brackets[1].strip() if brackets else ""
        if name_and_unit(column, label)[1] or foreign(word, inputs.language):
            continue                            # the analysis has read this unit already, or the deck cannot print it
        if word and (_counted_thing(inputs.row_meaning, word) or column.replace("_", " ").casefold() == word.casefold()):
            found[column] = word
        elif unit := counting_unit(label, inputs.language):
            found[column] = unit
    return found


def _role_labels(inputs, profile):
    """{column: (what a reader calls it, its values that stand in another column too)}: a place that goods leave and reach
    has one name in both columns, and an amount of it is only clear with the column it is summed by."""
    values = {c.name: {str(name) for name, _ in c.top_values if not str(name).isnumeric()
                       and not re.search(pack(inputs.language)["flag_values"], str(name), re.I)}
              for c in profile.columns if c.type in ("N", "O")}
    found = {}
    for column, own in values.items():
        label = inputs.labels.get(column, column.replace("_", " "))
        shared = own & set().union(*(other for name, other in values.items() if name != column))
        if shared and not foreign(label, inputs.language):
            found[column] = label, shared
    return found


def state_declared(ledger, inputs, profile):
    """Give the facts what the input says about their numbers and the analysis had no field for: the unit of an amount, which of
    two columns a name is taken from, and the period a total adds up. Runs before any figure or sentence is checked."""
    units, roles = declared_units(inputs, profile), _role_labels(inputs, profile)
    time = profile.column(profile.time_field) if profile.time_field else None
    dated = time is not None and time.time_start and time.time_end and (time.n_time_points or 0) > 1
    cut = {"month": 7, "year": 4}.get(time.grain, 10) if dated else None         # "2025-01-01" as this grain names it
    for fact in ledger.facts:
        amount = fact.type in ("F01", "F06", "F12") and fact.aggregation in AMOUNTS
        slope = fact.type == "F08" and slope_period(fact) is not None
        between = fact.type == "F02" and re.match(r"Difference in (?:mean|median) ", fact.definition)
        if not fact.value.unit and fact.measure in units and (amount or slope or between):
            fact.value.unit = units[fact.measure]
        column = fact.focus[0].field if fact.focus else fact.breakdown
        label, shared = roles.get(column, ("", ()))
        if shared and shared & {str(name) for name in fact.params.get("categories") or [part.value for part in fact.focus]}:
            fact.params["role_label"] = label
        if dated and amount and fact.aggregation == "sum" and not fact.subspace and time.name not in (fact.breakdown, column):
            fact.params.update(span_field=time.name, span_from=profile.period()[0][:cut], span_to=profile.period()[1][:cut])


def sample_fact(fact, ledger):
    """The fact whose n counts every row behind the comparison this fact is a part of, or None when that is not known.

    The n of one category is the size of that category. A picture of all categories, and a share of their total, rest on
    all of them, so the n printed with either is the whole one. The method states it (params.n_total), or another fact
    does, or it is added up from the parts when the rows a method left out account for the difference.
    """
    n, whole = fact.value.n, fact.params.get("n_total")
    if whole is not None:
        return _count_fact(fact, int(whole), ledger)
    if not fact.breakdown or (n is not None and not fact.focus):
        return fact if n is not None else None
    peers = [f for f in ledger.facts if f.value.n is not None and f.measure == fact.measure and f.subspace == fact.subspace]
    wholes = [f for f in peers if f.type == "F01" and not f.focus and not f.breakdown]

    def dropped(f):
        return f.params.get("dropped_missing", 0)

    if n is None:
        if fact.type not in ("F04", "F05", "F06"):          # a share of a total, or a rank within it
            return None
        return next((f for f in wholes if f.aggregation == fact.aggregation and dropped(f) == dropped(fact)
                     and (fact.aggregation != "count" or fact.params.get("whole", f.value.n) == f.value.n)), None)
    fields = [x.field for x in fact.focus]
    parts = {tuple(x.value for x in f.focus): f.value.n for f in peers
             if (f.method_id, f.type, f.aggregation, f.breakdown, f.value.unit, [x.field for x in f.focus])
             == (fact.method_id, fact.type, fact.aggregation, fact.breakdown, fact.value.unit, fields)}
    # Only an amount per category counts the rows of its category. A change in the mix counts its periods.
    if len(parts) < 2 or fact.type not in ("F01", "F03", "F17"):
        return fact
    total = sum(parts.values())
    known = any(f.value.n == total for f in peers) or any(f.value.n + dropped(f) == total + dropped(fact) for f in wholes)
    return _count_fact(fact, total, ledger) if known else None


def state_ranks(plan):
    """Let the title of a picture of ranks over time state the ranks, not the amount they were computed from.

    A new first place is the title, with the one that led before. The number of categories whose rank ever changed
    stands beside it, or is the title when the lead did not pass on. Both are read from the table the picture is drawn
    from, so no rank here can differ from a mark there. Runs before the story is planned, which goes by the title fact."""
    known = {f.id for f in plan.ledger.facts}
    for figure in plan.figures:
        fields = figure.spec.fields
        if figure.spec.transform != "rank" or not {"time", "category", "value"} <= fields.keys():
            continue
        time, category, value = (fields[role] for role in ("time", "category", "value"))
        table, lead = figure.table.dropna(subset=[time, category, value]), plan.ledger.get(figure.title_fact_id)
        if table.empty or table.duplicated([time, category]).any() or claim_kind(lead) in ("rank_change", "rank_moved"):
            continue
        periods = table[time].drop_duplicates()
        if not pd.api.types.is_string_dtype(periods):       # text keeps the order of the rows, as on the axis
            periods = periods.sort_values()
        wide = table.pivot(index=time, columns=category, values=value).reindex(periods)
        if len(wide) < 2:
            continue
        start, end = ({str(name): int(rank) for name, rank in row.dropna().sort_values(kind="stable").items()}
                      for row in (wide.iloc[0], wide.iloc[-1]))
        changes = {str(name): int(column.dropna().diff().iloc[1:].ne(0).sum()) for name, column in wide.items()}
        source = {"source_fact": lead.id, "column": value, "formula": f"descending rank within {time}, as drawn",
                  "period_from": str(periods.iloc[0]), "period_to": str(periods.iloc[-1]),
                  "ranks_first": start, "ranks_last": end, "rank_changes": changes}

        def fact(name, definition, number, focus=(), direction=None, **params):
            key = f"{lead.id}.{name}.{category}"
            if key not in known:
                known.add(key)
                plan.ledger.facts.append(lead.model_copy(deep=True, update=dict(
                    id=key, type="F06", definition=definition, aggregation=None, breakdown=category,
                    focus=[FieldValue(field=category, value=name) for name in focus], direction=direction,
                    value=FactValue(number=number, display_decimals=0, n=lead.value.n), params={**source, **params},
                    checks={}, cross_checks=[], code_ref="slideengine.story.material:state_ranks")))
            return key

        moved = sum(count > 0 for count in changes.values())
        stated = [fact("rank_moved", f"Number of values of {category} whose rank by {lead.measure} changed between periods",
                       moved, direction=None if moved else "no_change")]
        first, last = ([name for name, rank in ranks.items() if rank == 1] for ranks in (start, end))
        if len(first) == len(last) == 1 and first != last and last[0] in start and first[0] in end:
            stated.insert(0, fact("rank_change", f"Rank of {category} = {last[0]} by {lead.measure} in the last period, "
                                  f"after {first[0]} led in the first", 1, last, baseline=first[0], rank=1, of=len(end),
                                  n_total=lead.value.n))
        figure.title_fact_id = stated[0]
        figure.annotation_fact_ids = list(dict.fromkeys([*stated[1:], *figure.annotation_fact_ids]))
        figure.fact_ids = list(dict.fromkeys([*stated, *figure.fact_ids]))
        figure.record.fact_id = stated[0]
        for point in figure.record.points:
            if point.name == "title_annotation":
                point.chosen, point.reason = stated[0], f"{point.reason}. The picture shows ranks, so its title states a rank read from it"
        if last and not figure.spec.emphasis.targets:
            # The picture sets off the one that is first at the end. Written down here, the drawing, the sheet and the record agree.
            figure.spec.emphasis = figure.spec.emphasis.model_copy(update={"targets": last[:1]})
            for point in figure.record.points:
                if point.name == "emphasis":
                    point.chosen = last[0]
                    point.reason = f"{last[0]} is first in the last period of the ranks drawn; means={figure.spec.emphasis.means}"
                    point.rules = ["EMP-FOCUS", *(rule for rule in point.rules if rule != "EMP-NONE")]


def _count_fact(fact, total, ledger):
    """A fact with this n: the fact itself, one of the same measure and scope (a plain one first), or a new entry."""
    same = [f for f in ledger.facts if f.value.n == total and f.measure == fact.measure and f.subspace == fact.subspace]
    stated = sorted(same, key=lambda f: (f.id != fact.id, bool(f.focus), f.type != "F01"))
    if stated:
        return stated[0]
    return ledger.add(Fact(
        id=f"@sample.{fact.id}", type="F01", definition=f"Rows in all categories of {fact.breakdown or fact.measure}",
        measure=fact.measure, aggregation="count", value=FactValue(number=total, display_decimals=0, n=total),
        code_ref="slideengine.story.material:sample_fact"))


# ---------------------------------------------------------------- what the rows are, and which of them are missing

def _repeated_units(ledger, profile):
    """What the analysis found about units that stand in several rows, or None. It holds for the whole table only when the
    analysis read all of it: a filter in the question leaves fewer rows, and may leave fewer units."""
    found = next((r for f in ledger.facts if (r := f.params.get("repeated_units"))), None)
    return found if found and profile and found["rows"] == profile.n_rows else None


def population_line(ledger, profile, language, section=None):
    """(sentence, facts in the order of its numbers) for a table in which one unit stands in several rows: "40 sites in 80
    rows". None when every row is a unit of its own. `section`: see scoped_id."""
    repeated = _repeated_units(ledger, profile)
    if repeated is None:
        return None
    named = {f.id: f for f in ledger.facts}
    rows, units = (named.get(scoped_id(key, section) if section else key) for key in ("@rows_analysed", "@units_analysed"))
    if rows is None:
        return None
    many = config.phrase(language, "samples", "cases") if foreign(repeated["many"], language) else repeated["many"]
    if units is None:
        return config.phrase(language, "samples", "some_repeat", rows=number(rows, language), units=many), [rows]
    return config.phrase(language, "samples", "units_in_rows", distinct=number(units, language), units=many,
                         rows=number(rows, language)), [units, rows]


def slope_line(fact, language):
    """The interval of a slope with what it is counted per: "slope 95% CI 1.2 to 3.4 days per extra unit of copies". The unit
    of the interval is the outcome's alone, and a slope is that much for each unit of the other measure. "" without one."""
    if not (text := interval(fact, language)):
        return ""
    name, (kind, one) = fact_context(fact, language)["x_name"], slope_step(fact, language)
    if kind == "counted":                       # "per extra copy per new release", and "한 부당" in Korean
        return phrase(language, "slope_per_counted", interval=text, x_name=name, x_step=phrase(language, "step_counted", unit=one))
    called, unit =name_and_unit(fact.params["x"], str(fact.params.get("x_label") or ""))
    return config.phrase(language, "samples", "slope_per" if unit else "slope_per_one", interval=text, unit=unit,
                         x_name=called.replace("_", " ") if unit else name)


def _same_measure(answer, ledger):
    return [answer, *(f for f in ledger.facts if f.measure == answer.measure)]


def _rows_fact(key, definition, value, ledger, measure):
    """A count of rows that a sentence states, as a fact of the ledger."""
    known = next((f for f in ledger.facts if f.id == key), None)
    if known is None:
        known = Fact(id=key, type="F01", definition=definition, aggregation="count", measure=measure,
                     value=FactValue(number=value, display_decimals=0), code_ref="slideengine.story.material:_rows_fact")
        ledger.facts.append(known)
    return known


def _lost_period(answer, ledger, profile):
    """{"first_period", "last_period"} (months) of the rows without a result, or {} when a date is not known or when they
    run through all the months of the data, which tells the reader nothing."""
    p = next((f.params for f in _same_measure(answer, ledger) if f.params.get("missing_periods")), None)
    if p is None or any(count and level not in p["missing_periods"] for level, count in p["missing_by_group"].items()):
        return {}
    first, last = (pick(day[:7] for days in p["missing_periods"].values() for day in days) for pick in (min, max))
    if first != last and any(c.time_start and c.time_end and (c.time_start[:7], c.time_end[:7]) == (first, last)
                             for c in (profile.columns if profile else ())):
        return {}
    return {"first_period": first, "last_period": last}


def _missing_fact(answer, total, ledger, profile, section=None):
    """The count of the rows without a result, with the months they lie in, so that a text may name both."""
    key = f"@missing.{answer.measure}"
    rows = _rows_fact(scoped_id(key, section) if section else key, f"Rows without a value of {answer.measure}", total, ledger, answer.measure)
    rows.params.update(_lost_period(answer, ledger, profile))
    return rows


def _missing_rows(answer, ledger, profile):
    """(count of the rows without a value of the answer's measure, {category: "all" or "most"}, what they are marked as)."""
    same = _same_measure(answer, ledger)
    place = next((m for f in same if (m := f.params.get("missing_in"))), {})
    groups = next((m for f in same if (m := f.params.get("missing_by_group")) and any(m.values())), {})
    total = place.get("missing") or sum(groups.values())
    if not total:                               # the rows a method left out may lack another column
        total = next((n for f in same if (n := f.params.get("dropped_missing"))), 0)
        if not total or not profile or not profile.has_column(answer.measure) or profile.column(answer.measure).missing_count != total:
            return None
    held = [(place["value"], place["held"])] if "column" in place else []
    held += [max(groups.items(), key=lambda item: item[1])] if groups else []
    where = {name: "all" if count == total else "most" for name, count in held if 2 * count > total}
    return total, dict(sorted(where.items(), key=lambda item: item[1])), place.get("reason_value")


def missing_line(answer, ledger, profile, language, question=None):
    """(sentence, fact ids) about the rows without a result: how many, in which category most of them lie, and what that
    does to the answer. None when every row has a result.

    A time that is still running is longer than it is so far. Where the data marks exactly these rows as unfinished, the
    finished ones alone can make the time look too short. For any other result the direction is not known."""
    if answer is None or not answer.measure or not (found := _missing_rows(answer, ledger, profile)):
        return None
    total, where, reason = found
    rows = _missing_fact(answer, total, ledger, profile)
    period = fact_context(rows, language).get("stretch")
    called = lambda name: local_label(name.replace("_", " "), language)
    places = "".join(phrase(language, f"place_{share}", place=called(name)) for name, share in where.items())
    places += phrase(language, "place_period", period=period) if period else ""
    place = next((m for f in _same_measure(answer, ledger) if (m := f.params.get("missing_in"))), {})
    ids = [rows.id]
    if "also_column" in place:                  # a part of them lacks more than the result
        also = _rows_fact(f"@missing_also.{answer.measure}", f"Rows without a value of {answer.measure} and of {place['also_column']}",
                          place["also_missing"], ledger, answer.measure)
        places += config.phrase(language, "samples", "also_missing", value=number(also, language), label=re.sub(
            r"\s*\([^()]*\)$", "", called(str(place["also_label"]))))
        ids.append(also.id)
    timed = any(f.type in ("F01", "F02") and time_unit(f.value.unit or "") for f in _same_measure(answer, ledger))
    key = "missing_unfinished" if reason and timed and match_rule("row_states", reason) == "unfinished" else "missing_where"
    return ascii_minus(phrase(language, key, rows=counted_rows(answer, number(rows, language), language), places=places,
                              reason=called(reason or ""), label=re.sub(r"\s*\([^()]*\)$", "", local_label(label_for(answer, question), language)))), ids


def excluded_line(answer, ledger, profile, language, section=None):
    """(sentences, the longest first, the count as a fact) for a source line: how many rows a comparison leaves out for want
    of a result, with the groups and the months they lie in as far as there is room. None when it leaves out none.
    `section`: the ledger is one of a report of several sections (see scoped_id)."""
    if not answer.measure or not answer.params.get("dropped_missing") or not (found := _missing_rows(answer, ledger, profile)):
        return None
    total, where, _ = found
    rows = _missing_fact(answer, total, ledger, profile, section)
    held = [phrase(language, f"held_{share}", place=local_label(name.replace("_", " "), language)) for name, share in where.items()]
    period = [text for text in [fact_context(rows, language).get("stretch")] if text]
    short = phrase(language, "excluded_rows", value=number(rows, language))
    forms = [f"{short} ({', '.join(details)})" for details in ([*held, *period], [*held[:1], *period], period or held[:1]) if details]
    return [ascii_minus(text) for text in dict.fromkeys([*forms, short])], rows


def basis_line(answer, ledger, language):
    """(sentence, fact ids) that says how many of all rows a comparison inside categories uses, and why not all of them.
    None when it uses every row. The categories of a column hold fewer rows than the whole where some rows have none, so each
    such column has its own total."""
    basis = answer.params.get("denominator") if answer is not None else None
    split = {field: part for field, part in (basis or {}).get("split", {}).items() if part["without_category"]}
    if not basis or not (basis["without_outcome"] or split):
        return None

    def count(key, definition, value):
        return _rows_fact(f"@{key}.{answer.measure}", definition, value, ledger, answer.measure)

    whole = count("asked", "Rows the question is about", basis["rows"])
    rows, texts, ids = counted_rows(answer, number(whole, language), language), [], []
    if basis["without_outcome"]:
        used = count("used", f"Rows with a value of {answer.measure}", basis["used"])
        without = count("missing", f"Rows without a value of {answer.measure}", basis["without_outcome"])
        texts.append(phrase(language, "basis_rows", rows=rows, used=number(used, language), missing=number(without, language)))
        ids += [used.id, whole.id, without.id]
    else:                                       # the estimate of all rows in the picture rests on this n, the parts on fewer
        texts.append(config.phrase(language, "samples", "whole", rows=rows, n=number(whole, language)))
    for field, part in split.items():
        inside = _rows_fact(f"@used.{answer.measure}.{field}", f"Rows with a value of {answer.measure} and of {field}", part["used"],
                            ledger, answer.measure)
        texts.append(config.phrase(language, "samples", "of_these_by", used=number(inside, language),
                                   field=local_label(field.replace("_", " "), language)))
        ids += [inside.id, whole.id]
    return " · ".join(texts), list(dict.fromkeys(ids))


def unit_line(answer, ledger, language, question=None):
    """(sentence, fact ids) that says what a share counts, where the question asks about another thing: a table of repair
    jobs has no share of machines. None when the question names what a row is."""
    if answer is None or not question or not thing_not_counted(question.raw, answer, language):
        return None
    unit = answer.params["row_unit"]
    if foreign(unit["many"], language):
        return None
    key = "unit_repeats" if "other_column" in unit else "unit_unknown"
    return phrase(language, key, units=unit["many"], others=unit["others"].split()[-1], other=unit["other"].split()[-1]), [answer.id]


def _companion(fact, ledger):
    """The same category's share when the fact is its amount, and its amount when the fact is its share."""
    if not fact.focus or fact.type not in ("F01", "F04", "F06"):
        return None
    share = fact.type == "F04"
    found = [f for f in ledger.facts if f.type in (("F01", "F06") if share else ("F04",)) and f.aggregation == fact.aggregation
             and (f.measure, f.breakdown, f.focus, f.subspace) == (fact.measure, fact.breakdown, fact.focus, fact.subspace)
             and (f.value.unit == "%") != (fact.value.unit == "%")]
    return next(iter(sorted(found, key=lambda f: f.method_id != fact.method_id)), None)


def is_sparse(figure):
    """Does a picture of categories have too few of them to fill a slide? Counted in rows of its table: a category with
    three series has three marks."""
    density, box = config.load_layouts()["density"], config.slot("evidence_full", "figure")
    return "category" in figure.spec.fields and len(figure.table) * density["row_pitch_px"] < density["min_fill_share"] * box.height


def focus_fact_id(figure, plan):
    """The number to set large beside a sparse picture, or None. It has to say more than the title, so it is the share of an
    amount or a count. The title of a share has its count in brackets already, and an estimate would only be repeated: the
    picture gets that room."""
    fact = plan.ledger.get(figure.title_fact_id)
    companion = _companion(fact, plan.ledger)
    return companion.id if companion and companion.type == "F04" else None


def _subgroup_note(figure, plan):
    """A companion view can own all selected estimates for the same subgroup table."""
    exhibit = plan.selection.exhibit(figure.exhibit_id)
    source_ids = set(plan.selection.sources[exhibit.source_id].fact_ids)
    shown = set(zip(figure.table["dimension"], figure.table["subgroup"]))
    selected = [fid for other in plan.figures if other.record.profile_snapshot.get("table") == exhibit.table_name
                for fid in other.annotation_fact_ids if fid in source_ids]
    count = plan.ledger.get(figure.title_fact_id).params
    found = []
    lead = plan.ledger.get(figure.title_fact_id)
    effects = [f.id for f in plan.ledger.facts if (f.method_id, f.measure) == (lead.method_id, lead.measure)]
    for place, fid in enumerate(dict.fromkeys([*figure.annotation_fact_ids, *selected, *figure.fact_ids, *effects])):
        fact = plan.ledger.get(fid)
        if claim_kind(fact) in ("subgroup_gap", "subgroup_ratio"):
            field = fact.subspace[0]
            if (field.field, field.value) in shown:
                # First a group that clearly goes the other way, then one that may, then a clear one, an unclear one last.
                label = f"{field.field} = {field.value}"
                rank = next((i for i, key in enumerate(("exceptions", "uncertain_opposite")) if label in (count.get(key) or ())),
                            3 if label in (count.get("uncertain") or ()) else 2)
                found.append((rank, place, fid))
    return min(found)[-1] if found else None


STRETCHES = ("stretch_trend", "stretch_jump")      # what is told of the periods before and after a date in the question


def only_counts(fact, lead):
    """Is this only how many rows a group has, beside a result that is no count? That is its sample and no finding."""
    return (fact.type == "F01" and fact.aggregation == "count" and bool(fact.focus) and not fact.value.unit
            and fact.value.number == fact.value.n and not (lead.aggregation == "count" and lead.value.unit != "%"))


def _behind_share(fact, lead):
    """Is this the amount that a share in the title is made of ("225 of 320" for 70.3%)? The title or its picture gives it, so
    a note would only say it again."""
    if lead.type not in ("F04", "F05") or fact.type not in ("F01", "F06") or fact.value.unit == "%":
        return False
    held = [str(name) for name in lead.params.get("categories") or [part.value for part in lead.focus]]
    summed = lead.aggregation == "sum" and lead.params.get("whole") and not match_rule("gross_sides", lead.definition)
    return ([str(part.value) for part in fact.focus] == held and (fact.measure, fact.aggregation, fact.breakdown, fact.subspace)
            == (lead.measure, lead.aggregation, lead.breakdown, lead.subspace) and bool(share_counts(lead) or summed))


def note_fact_ids(figure, plan):
    """The facts worth a note beside this picture. Sample size, interval and reading guide are not among them:
    they go to the header and the source line. Neither is the title's own number under another method's name."""
    ids = list(figure.annotation_fact_ids)
    lead = plan.ledger.get(figure.title_fact_id)
    if claim_kind(lead) in STRETCHES:           # one line on either side of a date is read with the other one
        ids = [f.id for f in plan.ledger.facts if claim_kind(f) == "stretch_trend"
               and (f.measure, f.method_id) == (lead.measure, lead.method_id)]
    if claim_kind(lead) in ("mix_part", "within_part"):       # the two parts of one change are read together
        ids = [f.id for f in plan.ledger.facts if claim_kind(f) in ("mix_part", "within_part")
               and (f.measure, f.breakdown) == (lead.measure, lead.breakdown)] + ids
    if claim_kind(lead) == "correlation":       # how much one value changes with the other says more than how closely
        ids = [f.id for f in plan.ledger.facts if f.id == f"{lead.id}.slope"]
    if (figure.record.profile_snapshot.get("table") == "subgroup_effects"
            and claim_kind(plan.ledger.get(figure.title_fact_id)) == "subgroup_count"):
        ids.insert(0, _subgroup_note(figure, plan))

    def said(fid):
        fact = plan.ledger.get(fid)
        held = [(part.field, str(part.value)) for part in fact.focus]
        if fact.type == "F05" and not held:     # the share of the one leading category is that category's share
            held = [(fact.breakdown, str(name)) for name in fact.params.get("categories") or ()]
        return fact.measure, held, fact.subspace, fact.value.unit, fact.value.number

    return [fid for fid in dict.fromkeys(ids) if fid and said(fid) != said(figure.title_fact_id)
            and not only_counts(plan.ledger.get(fid), lead) and not _behind_share(plan.ledger.get(fid), lead)
            and not re.search(rules()["basis_facts"], plan.ledger.get(fid).definition)]


def layout_for(figure, plan):
    """Decided before the picture is drawn, by how much there is to show. A picture of a few marks shares the slide with a
    large number. One note stands below the picture, and only two or more take a column of its width."""
    if figure.placement == "appendix" and not figure.spec.how_to_read:
        return "appendix"
    if is_sparse(figure) and focus_fact_id(figure, plan):
        return "evidence_focus"
    notes = min(len(note_fact_ids(figure, plan)), 2)
    return ("evidence_full", "evidence_note", "evidence")[notes]
