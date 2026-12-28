"""Compose a deck from the answer outwards, keeping the chart plan's order within each group."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from functools import partial

from .. import config
from ..analysis.registry import load_method_registry
from ..charts.rules_extra import load_selection_rules
from ..diagrams.decide import read_reference_text
from ..draw import format_number
from ..draw.flow import _wf_labels
from ..render.style import line_height_px
from ..render.textfit import text_width_px
from ..specs import DeckSpec, Fact, FactValue, TextElement
from ..units import name_and_unit
from ..verify.numbers import bind_numbers, check_numbers, column_names, is_quantity, problems, question_names, span_problems
from . import slides
from .material import (STRETCHES, StoryReport, basis_line, focus_fact_id, layout_for, missing_line, note_fact_ids, only_counts,
                       population_line, sample_fact, slope_line, state_ranks, unit_line)
from .planner import (SUPPORTING_KINDS, asked_by_group, cautions, decimal_places, decision_purpose, decision_rule, is_level_shift, leader_of, leading_pair, leads_apart, material_parts,
                      left_open, open_questions, opposite_trend, part_of, plan_story, question_label, rows_without_category, scope_kind, shift_of, standing, title_key)
from .wording import (Bound, as_name, ascii_minus, basis_amounts, claim_kind, compared_groups, display, fact_context, foreign, form_for,
                      group_and_part, interval, is_generic, label_for, leading_categories, listed, local_label, match_rule, metric_parts, named_statistic, number, pack,
                      phrase, plan_name, possessive, row_level_only, rules, separated, share_amounts, share_counts, signed_line, size,
                      states_amounts, stretch_limit, subtraction, template, title_errors, with_interval, without_intervals, wording_kind,
                      write_claims)


MINIMUM_EFFECT = "@minimum_effect"      # the ledger id of the threshold the person gave
GOAL = "@goal"                          # the ledger id of the goal the question states


def _worded(language, key):
    """Has the wording file of this language a sentence for this key?"""
    return key in pack(language)["templates"]


def _brief(text, language, ledger):
    key = match_rule("shorten", text)
    if key == "guideline":
        return phrase(language, key, value=number(ledger.get("@guideline")))
    named = re.search(rules()["shorten"][key], text).groupdict() if key else {}
    if key and _worded(language, f"{key}_named"):       # the sentence names a column: so does the short one, in its own language
        if not any(foreign(name, language) for name in named.values()):
            return phrase(language, f"{key}_named", **named)
    if key and _worded(language, key):
        return phrase(language, key, **named)
    if foreign(text, language) and re.search(r"[a-zA-Z]{3,}", text):
        return config.phrase(language, "deck", "unknown_limit")
    return text.rstrip(".")


def _check_label(check, language):
    key = check.id.partition(".")[0]
    fallback = config.phrase(language, "deck", "unknown_check") if language == "ko" else check.label
    checks = pack(language)["checks"]
    return checks.get(check.id) or checks.get(key, fallback)


def _period(profile, fixed):
    period = profile.period()
    return fixed("period", start=period[0], end=period[1]) if period else ""


def _checks(question, profile, ledger, language, report, answer=None, blanks=()):
    """(lines, notes) of the checks slide. `blanks`: what `_blank_categories` says of the columns the deck splits by."""
    fixed = partial(config.phrase, language, "deck")
    period = _period(profile, fixed) or phrase(language, "full")
    rows = phrase(language, "rows", raw=number(ledger.get("@rows_in_file")), used=number(ledger.get("@rows_analysed")))
    if units := population_line(ledger, profile, language):         # one unit stands in several rows: a row is no case of its own
        # The line with the units has the number of rows too. Only when some were removed do the received ones need saying.
        rows = f"{rows} · {units[0]}" if ledger.get("@rows_removed").value.number else units[0]
    details = [f"{period} · {rows}"]
    statuses = defaultdict(list)
    for check in [*profile.quality_checks, *ledger.trust_checks]:
        label = _check_label(check, language)
        statuses[check.status].append(label)
        heading = fixed("passed" if check.status == "passed" else "needs_attention")
        detail = f"{check.label}: {check.detail}" if language == "en" else label
        details.append(f"{heading} — {detail}")
        if check.status == "attention":
            report.issues.append(f"{label}: {check.detail}" if check.id == "how_it_was_read" else detail)          # which of several ways was taken, the label alone does not say
    # The count flow already shows the input and retained counts.
    flow = any(scene.template == "count_flow" for scene in report.scenes)
    lines = [period if flow and profile.time_field else details[0] if profile.time_field else rows]
    for status, labels in statuses.items():
        key = "passed" if status == "passed" else "needs_attention"
        if status == "passed":
            labels = [_check_label(c, language) for c in ledger.trust_checks if c.status == status]
            if not labels:
                labels = [_check_label(c, language) for c in profile.quality_checks if c.status == status]
        lines.append(f"{fixed(key)} — {', '.join(dict.fromkeys(labels))}")
    if blanks:          # few enough to pass the check of the whole table, and still missing from every split by that column
        attention = fixed("needs_attention")
        at = next((i for i, line in enumerate(lines) if line.startswith(attention)), None)
        if at is None:
            lines.append(f"{attention} — {' · '.join(blanks)}")
        else:
            lines[at] = " · ".join([lines[at], *blanks])
        details.extend(blanks)
    assumptions = _method_assumptions(ledger, language, answer)
    assumptions.extend(fixed("assumption_choice") if language == "ko" else
                       # A standard part has a key of the engine's own ("W1.2"). A reader needs to know what is missing and why.
                       f"A standard part of the analysis was {a.chosen.replace('_', ' ')}" if a.slot.startswith("sub_questions.") else
                       f"{a.slot.replace('_', ' ').replace('.', ' ')} = {a.chosen.replace('_', ' ')}"
                       for a in question.assumption_log)
    removed = ledger.get("@rows_removed")
    if removed.value.number:
        assumptions.append(phrase(language, "removed", value=number(removed)))
    assumptions = list(dict.fromkeys(assumptions))
    if assumptions:
        # What holds for every observational result stands once, with the limits. The notes and the record keep it here too.
        lines.extend(f"{fixed('assumption')} — {a}" for a in [a for a in assumptions if a != phrase(language, "random")][:1])
        details.extend(f"{fixed('assumption')} — {a}" for a in assumptions)
        report.issues.extend(f"{fixed('assumption')}: {a}" for a in assumptions)
    return lines, "\n".join(dict.fromkeys(details))


def _method_assumptions(ledger, language, answer):
    """What the methods took for granted. A gap to a plan is counted, not estimated from groups, so random assignment does not
    matter to it."""
    counted = answer is not None and claim_kind(answer) == "gap"
    return [_brief(s, language, ledger) for s in ledger.assumptions if not (counted and match_rule("shorten", s) == "random")]


def _open_scope(part, question, inputs) -> str:
    """The part of a question that stays open, and what the deck does show: "the result by department (shown by month)"."""
    tr, language = partial(phrase, inputs.language), inputs.language
    grain = getattr(question.time, "grain", None) or "period"

    def named(column):
        if column == "period":
            return pack(language)["part_periods"].get(grain, pack(language)["part_periods"]["period"])
        return local_label(inputs.labels.get(column, column), language).replace("_", " ")

    def by(columns, joined="part_all"):
        return tr("part_by", names=tr(joined).join(map(named, columns)))

    if part.categories:
        left, shown = [], []
        for column, (told, values) in part.categories.items():
            missing = sorted(values - told)
            few = len(missing) <= len(told)                 # name the shorter list, and count the other
            left.append(tr("part_values", column=named(column), names=", ".join(missing)) if few else
                        tr("part_count", column=named(column), n=len(missing), of=len(values)))
            shown.append(tr("part_others") if few else tr("part_told", names=", ".join(sorted(told))))
        left, shown = tr("part_all").join(left), ", ".join(dict.fromkeys(shown))
    elif part.left or part.any_of:
        left = tr("part_all").join([*([by(part.left)] if part.left else []), *([by(part.any_of, "part_any")] if part.any_of else [])])
        shown = tr("part_shown", names=by(part.told))
    elif len(part.figures) > 1:
        left, shown = tr("part_together", names=by(part.told)), tr("part_apart")
    else:
        left, shown = tr("part_stated"), tr("part_drawn")
    return tr("part_open", left=left, shown=shown)


def _open(question, analysis, plan, inputs, drawn, *, engine=True):
    """(labels of the questions nothing answers, (label, open part) of those that pictures of the deck answer in part).
    `drawn`: the ids of the pictures the deck holds. `engine`: with the engine's own further questions."""
    whole, partly = [], []
    for sq in open_questions(question, analysis, plan):
        if sq.source == "template" and not engine:
            continue
        label = question_label(sq, question, inputs.language)
        part = part_of(sq, question, plan.ledger, [f for f in plan.figures if f.spec.id in drawn])
        whole.append(label) if part is None else partly.append((label, _open_scope(part, question, inputs)))
    return list(dict.fromkeys(whole)), list(dict.fromkeys(partly))


def _basis_rows(question, analysis, plan, ledger, inputs, answer, drawn):
    """The rows under the methods: what a scan of all data added to them, what was assumed and which questions stay open.
    The table is where a reader looks for how far the results carry. Each assumption and each question has its own line."""
    language = inputs.language
    words = config.load_text(language)["methods_table"]
    found = {ledger.get(f.title_fact_id).type for f in plan.figures if ledger.get(f.title_fact_id).origin == "stats_only"
             and not ledger.get(f.title_fact_id).method_id}
    named = [text for kind, text in words["scan_finds"].items() if kind in found]
    rows = [(words["scan"], ", ".join(named), words["scan_role"])] if named else []
    chosen = [words["defaults"].get(a.slot.rpartition(".")[2], {}).get(a.chosen) for a in question.assumption_log]
    removed = ledger.get("@rows_removed")
    assumed = [*filter(None, chosen), *(a for a in _method_assumptions(ledger, language, answer) if a != phrase(language, "random")),
               *([phrase(language, "removed", value=number(removed))] if removed.value.number else [])]
    if assumed:
        rows.append((words["assumed"], "\n".join(dict.fromkeys(assumed)), words["assumed_role"]))
    whole, partly = _open(question, analysis, plan, inputs, drawn)
    if whole:
        rows.append((words["open"], "\n".join(whole), words["open_role"]))
    return rows + [(words["open_part"], label, words["open_part_role"].format(scope=scope)) for label, scope in partly]


def _method_name(result, language):
    """The name of the analysis whose results the report states. The catalog can name a whole family of tests."""
    return pack(language).get("method_names", {}).get(result.method_id) or getattr(load_method_registry().get(result.method_id), "name_" + language)


def _methods(analysis, ledger, profile, language):
    """One (method, purpose, role and key assumption) row per method, main results first."""
    word = partial(config.phrase, language, "methods_table")
    runs = defaultdict(list)
    for result in sorted(analysis.results, key=lambda r: ("main", "cross_check", "check").index(r.role)):
        runs[result.method_id].append(result)
    rows = []
    for method_id, results in runs.items():
        name = _method_name(results[0], language)
        name = name[:1].upper() + name[1:]
        purpose = pack(language)["methods"].get(method_id, name)
        if problems(name, ledger, profile):       # a digit in a method's name ("2×2") is not a result
            name = purpose
        checks = [d for r in results for d in r.diagnostics]
        warning = next((d.limitation or d.premise for d in checks if d.triggered), None)
        status = _brief(warning, language, ledger) if warning else word("passed") if checks else None
        rows.append((name, purpose, " · ".join(filter(None, (word(results[0].role), status)))))
    return rows


def _declared_names(inputs, ledger):
    """The names with digits that the person gave to columns and pairs ("Finished within 24 hours"), as the slides print
    them: with and without the unit in brackets. A number with its unit ("24 hours", "40%") is no name, so it stays checked.
    Each fact keeps the name of its own measure, for the sentences that are written before the deck exists. The time windows
    and the dates of the question are names too."""
    names = []

    def printed(column, label):
        """(the name without its unit, the forms of it that are names with digits)"""
        spoken = re.sub(r"\s*\([^()]*\)$", "", name_and_unit(column, as_name(label) or label)[0])
        return spoken, [form for form in dict.fromkeys((label, as_name(label), spoken)) if form and re.search(r"\d", form)
                        and re.search(r"[^\W\d_]", form) and not is_quantity(form)]

    given = [(pair.after, pair.label.strip()) for pair in getattr(inputs, "pairs", ()) if pair.label.strip()]
    for column, label in [*inputs.labels.items(), *given]:
        names += [form for name in printed(column, label)[1] for form in (name, name[:1].upper() + name[1:])]
    for column, label in inputs.labels.items():
        spoken, forms = printed(column, label)
        for fact in ledger.facts:
            if fact.measure == column and spoken in forms:
                fact.params["declared_name"] = spoken
            if fact.params.get("before") == column and fact.params.get("pair_label"):
                fact.params["baseline_name"] = spoken
    # The periods on either side of a date lie inside the data, so the first and last date of the data do not cover them.
    names += [name for fact in ledger.facts if claim_kind(fact) in STRETCHES
              and (name := fact_context(fact, getattr(inputs, "language", "en")).get("stretch")) and not is_quantity(name)]
    names += question_names(getattr(inputs, "question", ""), getattr(inputs, "language", "en"))
    return list(dict.fromkeys(names))


def _left_out(plan, ledger, profile, language, question):
    """One line per breakdown of the deck that leaves out rows without a category: how many, and what they amount to."""
    lines = {}
    for fact in (ledger.get(figure.title_fact_id) for figure in plan.figures):
        rows = rows_without_category(fact, ledger, profile)
        if rows is None or fact.breakdown in lines:
            continue
        words = dict(field=local_label(fact.breakdown.replace("_", " "), language), value=number(rows, language))
        amount = _amount_left_out(fact.breakdown, ledger)
        lines[fact.breakdown] = phrase(language, "no_category", **words)
        if amount:
            lines[fact.breakdown] = phrase(language, "no_category_amount", amount=number(amount, language),
                                           label=local_label(label_for(amount, question), language), **words)
    # A comparison inside the categories of a column leaves out the rows without one, also when no picture says so.
    for fact in (ledger.get(figure.title_fact_id) for figure in plan.figures):
        for field, rows in _unclassified(fact, ledger, profile):
            lines.setdefault(field, phrase(language, "no_category_split", field=local_label(field.replace("_", " "), language),
                                           value=number(rows, language)))
    return list(lines.values())


def _unclassified(fact, ledger, profile):
    """[(column, count of the rows without a value of it)] for a comparison inside the categories of these columns: the
    whole holds these rows, and no category does."""
    if claim_kind(fact) != "subgroup_count" or not profile:
        return []
    fields = sorted({part.strip() for part in (fact.breakdown or "").split(",")})
    return [(field, _count(f"@no_category.{field}", f"Rows without a value of {field}", empty, ledger))
            for field in fields if profile.has_column(field) and (empty := profile.column(field).missing_count)]


def _blank_categories(question, plan, profile, ledger, language, drawn):
    """One line per column that the question or a picture splits by and that some rows have no value of."""
    facts = [ledger.get(figure.title_fact_id) for figure in plan.figures if figure.spec.id in drawn]
    fields = [*(item.field for item in question.breakdowns),
              *(name for fact in facts for name in (*(part.strip() for part in (fact.breakdown or "").split(",")),
                                                    *(part.field for part in [*fact.focus, *fact.subspace])))]
    return [phrase(language, "no_category_split", field=local_label(field.replace("_", " "), language), value=number(
                _count(f"@no_category.{field}", f"Rows without a value of {field}", empty, ledger), language))
            for field in dict.fromkeys(fields) if field and profile.has_column(field) and (empty := profile.column(field).missing_count)]


def _spreads(fact, ledger):
    """The standard deviations of the two groups of a pair, in the order of the subtraction, as facts of the ledger. Empty for
    a comparison that assumes equal spread or does not state it."""
    p = fact.params
    if p.get("adjustment") != "Games-Howell" or None in (p.get("sd_other"), p.get("sd_baseline")):
        return []
    found = []
    for side, group in zip(("other", "baseline"), compared_groups(fact)):
        key = f"{fact.id}.sd_{side}"
        if all(f.id != key for f in ledger.facts):
            ledger.facts.append(Fact(
                id=key, type="F01", definition=f"Standard deviation of {fact.measure} in {fact.breakdown} = {group}", measure=fact.measure,
                aggregation="std", value=FactValue(number=p[f"sd_{side}"], unit=fact.value.unit, n=p.get(f"n_{side}"),
                                                   display_decimals=fact.value.display_decimals),
                code_ref="slideengine.story.deck:_spreads"))
        found.append(ledger.get(key))
    return found


def _state_slopes(ledger):
    """The slope behind a correlation as a fact, with its interval, so that a slide can say how much and not only how closely."""
    for fact in [f for f in ledger.facts if claim_kind(f) == "correlation" and f.params.get("slope") is not None]:
        p, key = fact.params, f"{fact.id}.slope"
        if all(f.id != key for f in ledger.facts):
            ledger.facts.append(fact.model_copy(update=dict(
                id=key, definition=f"Straight-line change in {fact.measure} per one unit more of {p['x']}",
                value=fact.value.model_copy(update=dict(number=p["slope"], unit=p.get("slope_unit", ""), ci_low=p.get("slope_low"), ci_high=p.get("slope_high"),
                                                        display_decimals=1 if abs(p["slope"]) >= 1 else 2)),
                params={name: p[name] for name in ("x", "x_label") if name in p}, code_ref="slideengine.story.deck:_state_slopes")))


def _state_quantities(ledger, question, figure_plan, profile):
    """What a reader has to be told about an amount of one category, noted with its fact for the wording: which statistic it is
    where the question asks one column for two of them and for every median of a group, how many rows the category has, and
    whether a total adds up both directions between two places."""
    asked = defaultdict(set)
    for item in question.measures:
        asked[item.field].add(item.aggregation)
    # A flow picture names its ends source and target, a matrix of the same moves row and column.
    flows = [(f.table, *(f.spec.fields[role] for role in (*ends, "value"))) for f in figure_plan.figures
             for ends in (("source", "target"), ("row", "column")) if {*ends, "value"} <= f.spec.fields.keys()]
    for fact in ledger.facts:
        held = [part.value for part in fact.focus] or (fact.params.get("categories") if fact.type == "F05" else None)
        if not held or fact.type not in ("F01", "F04", "F05", "F06", "F12") or fact.aggregation not in ("sum", "median", "mean"):
            continue
        if len(asked[fact.measure]) > 1 or fact.type == "F01" and fact.aggregation == "median" and "n_total" in fact.params:
            fact.params["statistic"] = fact.aggregation
        if len(fact.focus) != 1 or fact.subspace or fact.type not in ("F06", "F12"):
            continue
        rows = _category_rows(fact, ledger, profile)
        if rows:
            fact.params["category_rows"] = rows
        for table, source, target, value in flows:
            # The name of the category holds both places, and the flows between them add up to its total.
            if value != fact.measure:
                continue
            ends = [(str(a), str(b)) for a, b in zip(table[source], table[target])]
            inside = [pair for pair in ends if pair[0] != pair[1] and all(name in held[0] for name in pair)]
            if len(inside) == 2 and inside[0] == inside[1][::-1] and math.isclose(
                    sum(x for pair, x in zip(ends, table[value]) if pair in inside), fact.value.number):
                fact.params["both_ways"] = True


def _state_net_flows(ledger, figure_plan):
    """{picture: (net, received, sent)} of the place that gains or loses most, for pictures of flows titled with their total:
    the total says nothing of where they do not balance. The three are facts of the ledger. A picture is left out unless
    every lane has its way back on record, because the net of a place is not known without it, and where two places tie."""
    found = {}
    for figure in figure_plan.body():
        total, fields = ledger.get(figure.title_fact_id), figure.spec.fields
        ends = next((ends for ends in (("source", "target"), ("row", "column")) if {*ends, "value"} <= fields.keys()), None)
        if ends is None or (total.type, total.aggregation) != ("F01", "sum") or total.focus or total.subspace:
            continue
        source, target, value = (fields[role] for role in (*ends, "value"))
        moves = figure.table.dropna(subset=[source, target, value])
        lanes = {(str(a), str(b)) for a, b in zip(moves[source], moves[target]) if str(a) != str(b)}
        if (value != total.measure or not lanes or any(lane[::-1] not in lanes for lane in lanes)
                or not math.isclose(float(moves[value].sum()), total.value.number)):        # some lanes are not drawn
            continue
        sent, received = (moves[value].groupby(moves[end].astype(str)).sum().to_dict() for end in (source, target))
        net = {place: received[place] - sent[place] for place in sent}
        place, *others = sorted(net, key=lambda name: -abs(net[name]))
        if math.isclose(net[place], 0, abs_tol=1e-9) or others and math.isclose(abs(net[others[0]]), abs(net[place])):
            continue

        def stated(name, definition, amount, field, breakdown=None):
            key = f"{total.id}.{name}.{place}"
            if all(f.id != key for f in ledger.facts):
                ledger.facts.append(Fact(
                    id=key, type="F01", definition=definition, measure=value, aggregation="sum", breakdown=breakdown,
                    focus=[{"field": field, "value": place}], code_ref="slideengine.story.deck:_state_net_flows",
                    value=FactValue(number=float(amount), unit=total.value.unit, display_decimals=total.value.display_decimals)))
            return ledger.get(key)

        found[figure.spec.id] = (stated("net", f"{value} received less {value} sent at {place}", net[place], target),
                                 stated("received", f"Total {value} received at {place}", received[place], target, target),
                                 stated("sent", f"Total {value} sent from {place}", sent[place], source, source))
    return found


def _net_flow_title(facts, language):
    """(title, Bound spans) for the net flow of a place with the two amounts it is the difference of, or None when it does not
    fit a title."""
    net, received, sent = facts
    amounts = dict(net=net, received=received, sent=sent)
    words = {key: number(fact, language) for key, fact in amounts.items()}
    if net.value.number > 0:
        words["net"] = "+" + words["net"]
    text = phrase(language, "flow_net_title", subject=local_label(net.focus[0].value.replace("_", " "), language), **words)
    order = [key for key in re.findall(r"\{(\w+)\}", pack(language)["templates"]["flow_net_title"]) if key in amounts]
    if title_errors(text, language):
        return None
    try:
        return text, bind_numbers(text, [(amounts[key], "number") for key in order], language)
    except ValueError:                          # a digit in the name of the place that reads as a number
        return None


def _category_rows(fact, ledger, profile):
    """The rows of the category an amount is about, or None when they are not known."""
    same = next((f.value.n for f in ledger.facts if f.type == "F01" and f.value.n is not None and not f.subspace and f.aggregation != "count"
                 and (f.measure, f.breakdown, f.focus) == (fact.measure, fact.breakdown, fact.focus)), None)
    if same is not None:
        return same
    if not profile or not all(profile.has_column(name) for name in (fact.measure, fact.breakdown)):
        return None
    whole = fact.params.get("n_total", fact.value.n)
    if profile.column(fact.measure).missing_count or whole != profile.n_rows:       # some rows of the category are not in the amount
        return None
    return dict(profile.column(fact.breakdown).top_values).get(fact.focus[0].value)


def _count(key, definition, value, ledger, measure=None):
    """A count of rows or units that the text states, as a fact of the ledger."""
    known = next((f for f in ledger.facts if f.id == key), None)
    if known is None:
        known = Fact(id=key, type="F01", definition=definition, aggregation="count", measure=measure,
                     value=FactValue(number=value, display_decimals=0), code_ref="slideengine.story.deck:_count")
        ledger.facts.append(known)
    return known


def _missing_outcomes(answer, ledger, profile):
    """(count of the rows without a result, group, "group" when all of them lie in it and "mostly" when most do) for the
    measure of the answer, or None. Such rows are not cases without the event, so the reader has to know of them."""
    if answer is None or not answer.measure:
        return None
    same = [answer, *(f for f in ledger.facts if f.measure == answer.measure)]
    groups = next((m for f in same if (m := f.params.get("missing_by_group")) and any(m.values())), None)
    if groups:
        name, most = max(groups.items(), key=lambda item: item[1])
        total = sum(groups.values())
        share = "group" if most == total else "mostly" if most > total / 2 else None
    else:
        total = next((n for f in same if (n := f.params.get("dropped_missing"))), 0)
        if not total or not profile or not profile.has_column(answer.measure) or profile.column(answer.measure).missing_count != total:
            return None                         # the rows may lack another column
        name = share = None
    rows = _count(f"@missing.{answer.measure}", f"Rows without a value of {answer.measure}", total, ledger, answer.measure)
    return rows, name, share


def _unit_counts(ledger):
    """How many units of a paired comparison rose, fell and stayed, as facts: a mean alone hides units that went the other way."""
    for fact in [f for f in ledger.facts if "units_up" in f.params and claim_kind(f) == "pair_change"]:
        for key in ("units_up", "units_down", "units_unchanged"):
            _count(f"{fact.id}.{key}", f"Number of units, {key.replace('_', ' ')}, in {fact.definition}", fact.params.get(key, 0),
                   ledger, fact.measure)


def _state_goal(ledger):
    """The goal the question states, as a fact, so that the cover and the actions may repeat it."""
    gap = next((f for f in ledger.facts if claim_kind(f) == "goal_gap"), None)
    if gap and all(f.id != GOAL for f in ledger.facts):
        goal = float(gap.params["goal"])
        ledger.facts.append(Fact(id=GOAL, type="F01", definition="Goal stated in the question", measure=gap.measure, aggregation=gap.aggregation,
                                 value=FactValue(number=goal, unit="%", display_decimals=decimal_places(goal)), code_ref="inputs.question"))


def _unit_line(fact, ledger, language):
    """("35 rose and 13 fell", the facts of the counts) for a paired change, or None."""
    facts = {f.id.rpartition(".")[2]: f for f in ledger.facts if f.id.startswith(fact.id + ".units_")}
    if not facts:
        return None
    key = "pair_units_same" if facts["units_unchanged"].value.number else "pair_units"
    words = dict(up="units_up", down="units_down", same="units_unchanged")
    many = (fact.params.get("row_unit") or {}).get("many") or facts["units_up"].params.get("units")     # "35 stations rose"
    units = many if many and not foreign(many, language) else phrase(language, "units")
    most, told = max(facts.values(), key=lambda f: f.value.number), {}
    for word, name in words.items():
        side = facts[name]
        names = [] if side is most else side.params.get("names") or []
        if 0 < len(names) <= len(words) and not re.search(r"\d", " ".join(names)):
            told[word] = listed(names, language)        # a count of so few would only raise the question which ones they are
        else:
            told[word] = phrase(language, "pair_units_count", n=number(side, language), units=units).strip()
            units = ""                                  # said once: "35 stations rose and 13 fell"
    return (phrase(language, key, **told),
            [facts[name].id for word, name in words.items() if word != "same" or key == "pair_units_same"])


def _amount_left_out(breakdown, ledger):
    """The part of a total that lies in rows without a category: the total less the amounts of all categories. None when
    the ledger does not hold both."""
    key = f"@no_category_amount.{breakdown}"
    if known := next((f for f in ledger.facts if f.id == key), None):
        return known
    for ranked in ledger.facts:
        values = ranked.params.get("values")
        if (ranked.type != "F06" or ranked.breakdown != breakdown or ranked.subspace or ranked.aggregation != "sum"
                or not isinstance(values, dict) or len(values) != ranked.params.get("of")):
            continue
        whole = _measure_total(ranked.measure, ledger)
        if whole is None or not (rest := round(whole - sum(values.values()), 6)):
            return None
        amount = Fact(id=key, type="F01", definition=f"Total {ranked.measure} in rows without a value of {breakdown}",
                      measure=ranked.measure, aggregation="sum", code_ref="slideengine.story.deck:_amount_left_out",
                      value=FactValue(number=rest, unit=ranked.value.unit, display_decimals=ranked.value.display_decimals))
        ledger.facts.append(amount)
        return amount
    return None


def _measure_total(measure, ledger):
    """The total of a measure over all rows: stated as such, or the planned total and the gap to it."""
    for fact in ledger.facts:
        if fact.measure != measure or fact.focus or fact.subspace or fact.breakdown:
            continue
        if fact.type == "F01" and fact.definition.startswith(f"Total {measure} over all rows"):
            return fact.value.number
        if fact.value.unit != "%" and (plan := _plan_total(fact, ledger)):
            return plan.value.number + fact.value.number
    return None


# Answers that are a total, a share or a rank of the rows. Nothing in them is compared as the effect of a group, so how the
# groups were formed does not limit them.
COUNTED = ("F04", "F05", "F06", "F16")


def _only_describes(answer, plan):
    """Is the answer a total, a share or a rank, and does every main picture only describe the rows? A value, an outlier or a
    trend beside it is one more description. Where the analysis also compared groups by this measure, the value of one group
    is half of that comparison."""
    if answer is None or answer.type not in COUNTED or answer.type != "F16" and scope_kind(answer) != "aggregate":
        return False
    shown = {plan.ledger.get(figure.title_fact_id).type for figure in plan.body()}
    compared = any(f.type in ("F02", "F15", "F18") and f.measure == answer.measure for f in plan.ledger.facts)
    return not compared and shown <= {*COUNTED, "F01", "F08", "F12"}


def _measure_label(fact, question, language):
    return named_statistic(fact, local_label(label_for(fact, question), language), language)


def _cutoff_limits(answer, plan, question, language):
    """A total of what lies above a cutoff names it: the order of the categories depends on it, and no analysis chose it."""
    lines = []
    for fact in [answer, *leads_apart(answer, plan)] if answer is not None and _worded(language, "cutoff") else []:
        if (value := fact.params.get("cutoff")) is None:
            continue
        key = f"@cutoff.{fact.measure}"
        if all(f.id != key for f in plan.ledger.facts):
            plan.ledger.facts.append(Fact(
                id=key, type="F01", definition=f"Value above which {fact.measure} counts", measure=fact.measure,
                value=FactValue(number=value, unit=fact.value.unit, display_decimals=decimal_places(value)),
                code_ref="slideengine.insight.select:_cutoff"))
        lines.append(phrase(language, "cutoff", label=local_label(label_for(fact, question), language), value=number(plan.ledger.get(key), language)))
    return list(dict.fromkeys(lines))


def _why_apart(answer, plan, question, language):
    """(sentence, ids of the facts its numbers come from) that says why the measures of the question point to different
    categories: a total made by a few rows against the typical row, or a share against the amount it is a share of. None when
    they all point to the same one, or when nothing explains the difference."""
    others = leads_apart(answer, plan)
    if not others:
        return None
    told = [answer, *others]

    def name(fact):
        return local_label(leader_of(fact, plan.ledger)[1].replace("_", " "), language)

    def first(*kinds):
        return next((f for f in told if standing(f) in kinds), None)

    def apart(one, other):
        return one is not None and other is not None and name(one) != name(other)

    few = next((f for f in told if f.aggregation == "sum" and 0 < 2 * f.params.get("amount_rows", 0) < f.params.get("valued_rows", 0)), None)
    typical, share, trend, rank = first("median"), first("share_change"), first("trend"), first("rank", "sum")
    if apart(few, typical) and _worded(language, "apart_few_rows"):
        made, rows = (_count(f"{few.id}.{key}", definition, few.params[key], plan.ledger, few.measure) for key, definition in (
            ("amount_rows", f"Rows of {name(few)} with any {few.measure}"), ("valued_rows", f"Rows of {name(few)} with a value of {few.measure}")))
        return phrase(language, "apart_few_rows", label=_measure_label(few, question, language), subject=name(few), value=number(made, language),
                      rows=number(rows, language), other=name(typical), other_label=_measure_label(typical, question, language)), made.id, rows.id
    if apart(share, trend) and _worded(language, "apart_share"):
        return phrase(language, "apart_share", subject=name(share), other=name(trend), label=_measure_label(trend, question, language)), None
    if apart(rank, share) and _worded(language, "apart_rank"):
        return phrase(language, "apart_rank", subject=name(rank), other=name(share)), None
    high = next((f for f in others if standing(f) in ("sum", "median", "mean")), None)
    if standing(answer) in ("sum", "median", "mean") and high and _worded(language, "apart"):
        return phrase(language, "apart", subject=name(answer), label=_measure_label(answer, question, language), other=name(high),
                      other_label=_measure_label(high, question, language)), None
    return None


def _also_leading(answer, plan):
    """(fact, category) for what the first step leaves out: the categories that lead by another measure of the question, then
    one whose trend runs the other way."""
    lead = leader_of(answer, plan.ledger)
    against = opposite_trend(plan, lead[0]) if lead else None
    told = {lead[1]} if lead else set()
    for fact in [*leads_apart(answer, plan), *([against] if against else [])]:
        held = (fact.subspace or fact.focus)[0].value if fact.type != "F05" else fact.params["categories"][0]
        if held not in told and (fact.type != "F08" or separated(fact)):
            yield fact, held


def _start_together(answer, plan, actions, language):
    """The first row of actions for a summary that has just said that the measures point to different categories: all those the
    closing slide acts on, by name only, because the cards hold their numbers. [text, fact ids], or None."""
    lead = leader_of(answer, plan.ledger)
    if lead is None or actions[0][1] != answer.id or not _worded(language, "start_and_also"):
        return None
    acted = {ids[0] for _, *ids in actions[1:]}
    others = {held: fact.id for fact, held in _also_leading(answer, plan) if fact.id in acted}
    if not others:
        return None
    subject, *names = (local_label(str(name).replace("_", " "), language) for name in (lead[1], *others))
    text = phrase(language, "start_and_also", subject=subject, others=listed(names, language))
    return [text, answer.id, next(iter(others.values()))] if slides.fits_takeaway(text, language) else None


def _focus_change(figure, answer, plan, question, language):
    """(sentences, the longest first, fact ids) where a picture sets off another category than the one before it, because it
    shows another measure of the question, and the summary explains why the two differ. Without it the reader sees the accent
    move for no reason."""
    if answer is None or figure.placement != "body" or not _worded(language, "focus_changed") or not _why_apart(answer, plan, question, language):
        return None
    fact, earlier = plan.ledger.get(figure.title_fact_id), []
    for other in plan.body():
        if other is figure:
            break
        if other.spec.emphasis.targets:
            earlier.append(other)
    if not earlier:
        return None
    before, last = plan.ledger.get(earlier[-1].title_fact_id), earlier[-1].spec.emphasis.targets
    now, then = leader_of(fact, plan.ledger), leader_of(before, plan.ledger)
    explained = {f.id for f in [answer, *leads_apart(answer, plan)]}
    if (None in (now, then) or now[0] != then[0] or now[1] in last or then[1] in figure.spec.emphasis.targets
            or not {fact.id, before.id} <= explained):
        return None
    (subject, label), (other, other_label) = ((local_label(lead[1].replace("_", " "), language), _measure_label(f, question, language))
                                              for lead, f in ((now, fact), (then, before)))
    return [phrase(language, key, label=label, subject=subject, other_label=other_label, other=other)
            for key in ("focus_changed", "focus_changed_brief") if _worded(language, key)], [fact.id, before.id]


def _also_actions(answer, plan, question, inputs):
    """The next steps for what the first one leaves out: a category that leads by another measure of the question, one whose
    trend runs the other way, and the leading category of another column the question names."""
    language, ledger, actions = inputs.language, plan.ledger, []
    told = set()
    for fact, held in _also_leading(answer, plan):
        if held in told:
            continue
        key = f"also_{fact.type}_{fact.direction}" if fact.type in ("F08", "F16") else "action_rank_change" if standing(fact) == "rank" else "also_highest"
        if not _worded(language, key):
            continue
        told.add(held)
        per = fact.params.get("per") or phrase(language, "default_per")
        actions.append((phrase(language, key, subject=local_label(held.replace("_", " "), language), label=_measure_label(fact, question, language),
                               value=number(fact, language), size=size(fact, language), per=per, every=pack(language).get("every", {}).get(per, "")), fact.id))
    asked = {item.field for item in question.breakdowns}
    for figure in plan.body() if _worded(language, "action_by") else []:
        fact = ledger.get(figure.title_fact_id)
        first = leader_of(fact, ledger) if fact.type in ("F04", "F05") else None
        if first and fact.measure == answer.measure and first[0] in asked and first[0] != answer.breakdown and answer.breakdown in asked:
            actions.append((phrase(language, "action_by", field=local_label(inputs.labels.get(first[0], first[0]).replace("_", " "), language),
                                   value=number(fact, language), subject=local_label(first[1].replace("_", " "), language)), fact.id))
    return actions


def _open_names(plan, question, language):
    """What stays open, where it holds a number of the question itself ("why build 7.2 slowed team D"): it states no result."""
    def digits(text):
        return set(re.findall(r"\d+(?:[.,]\d+)*", text))

    asked = digits(" ".join([question.raw, *(sq.text for sq in question.sub_questions if sq.source == "user")]))
    return [form for text in map(ascii_minus, left_open(plan)) if digits(text) and digits(text) <= asked
            for form in dict.fromkeys((text, local_label(text, language)))]


def open_words(plan, ledger, profile, names, language):
    """What nothing in the data answers, as far as a slide can say it: without a number that no fact supports."""
    said = [text for text in map(ascii_minus, left_open(plan)) if not problems(text, ledger, profile, names=names)]
    return local_label(" · ".join(said), language) if said else ""


def _limits(inputs, question, analysis, ledger, plan, answer=None, profile=None, drawn=(), names=()):
    lang = inputs.language
    tr = partial(phrase, lang)

    limits = []
    # Beside a median by group, or beside how many units went which way, "the main result" would read as that answer. The
    # tests are about the means.
    about = "_means" if answer is not None and (answer in asked_by_group(question, ledger) or ".units_" in answer.id) else ""
    for r in analysis.results:
        limits.extend(r.limitations)
        for d in r.diagnostics:
            if d.triggered:
                limits.append(d.limitation or d.premise)
        for result in r.agreement.values():
            if result["verdict"] in ("partly", "disagree"):
                limits.append(tr(result["verdict"] + about, method=_method_name(r, lang)))
    limits.extend(lim for f in ledger.facts for lim in f.limitations)
    # The engine also copies each disagreement's technical basis to the parent facts.
    limits = [s for s in limits if not s.startswith("A cross-check by another method (")]
    if missing := missing_line(answer, ledger, profile, lang, question):
        limits = [s for s in limits if match_rule("shorten", s) != "missing_rows"]
        limits.append(missing[0])
    if unit := unit_line(answer, ledger, lang, question):
        limits.append(unit[0])
    limits.extend(_left_out(plan, ledger, profile, lang, question))
    if answer and claim_kind(answer) == "pair_change" and "units_up" in answer.params:
        limits.append(tr("pair_equal_weight"))
    # The engine's own further questions are no gap in a report that has an answer. They stay in the records.
    whole, partly = _open(question, analysis, plan, inputs, drawn, engine=answer is None)
    if whole:
        limits.append(tr("missing", question=" · ".join(whole)))
    limits.extend(tr("missing", question=f"{scope}: {label}") for label, scope in partly)
    if answer and claim_kind(answer) == "gap":
        # A gap to a plan is counted, not estimated from groups: its limit is what the split cannot say, not a random draw.
        limits = [*answer.limitations, *limits]
    elif not inputs.randomized and not any(match_rule("shorten", s) == "timing" for s in limits):
        if _only_describes(answer, plan):
            limits.append(tr("descriptive"))        # after what this data limits: it holds for every total
        else:
            limits.insert(0, tr("random"))
    limits[:0] = _cutoff_limits(answer, plan, question, lang)
    told = [stretch_limit(f, lang, question) for f in ledger.facts if row_level_only(f)]
    limits = [line for s in limits for line in (told if told and match_rule("shorten", s) == "stretch_rows" else [s])]
    limits = list(dict.fromkeys(s if s in told else _brief(s, lang, ledger) for s in limits))
    # Observational scope and exploratory findings qualify the same inference.
    for qualifier in ("random", "descriptive", "subgroup"):
        if tr(qualifier) in limits and tr("explored") in limits:
            limits[limits.index(tr(qualifier))] += " · " + tr("explored")
            limits.remove(tr("explored"))
    if left := open_words(plan, ledger, profile, names, lang):
        limits.insert(0, tr("missing", question=left))      # before any other limit: the reader asked for this
    return limits or [tr("scope")]


def _chart_title(figure, fact, question, language, claim, previous):
    """Give secondary views their own reading, even when the model repeats a claim."""
    key = title_key(figure, fact)
    if not key and claim_kind(fact) == "subgroup_count" and claim in previous:
        references = figure.spec.options.get("reference_lines", [])
        if "null_value" in references:
            key = "forest_null"
        elif fact.params.get("overall_estimate") in references:
            key = "forest_overall"
    if key:
        claim = template(fact, language, question, key=key)
    if claim in previous:
        item = load_selection_rules().registry.get(figure.spec.registry_id)
        chart = getattr(item, "name_" + language).partition(" (")[0]
        alternative = phrase(language, "chart_result", chart=chart, value=number(fact, language))
        if not re.search(r"\d", chart) and not title_errors(alternative, language):
            claim = alternative
    previous.add(claim)
    return claim


def _table_guide(figure, lead, language):
    table = figure.record.profile_snapshot.get("table")
    if table == "variance_by_segment" and (lead.value.unit != "%" or figure.spec.options.get("value_unit") == "%"):
        return None
    return pack(language)["table_guides"].get(table)


def _chart_guide(spec, language):
    """How to read a chart in a few words. What was made from the data to draw it says more than the marks it uses: the dots
    of a mean-difference plot are read against its lines, not for clusters."""
    registry, chart = load_selection_rules().registry, getattr(spec, "registry_id", "")
    made = registry.get(chart).draw_options.get("transform") if registry.has(chart) else None
    return config.load_text(language)["chart_guides"].get(made) or config.phrase(language, "chart_guides", spec.draw_function)


def _named_interval(fact, language):
    """The interval with what it is the interval of: the periods of a trend with their own n, or the two groups of one pair
    among several."""
    context, kind = fact_context(fact, language), claim_kind(fact)
    if kind == "correlation" and fact.params.get("slope_low") is not None:      # the slope prints its own interval below the picture
        return phrase(language, "correlation_interval", interval=interval(fact, language))
    name = context.get("stretch" if kind == "stretch_trend" else "minus" if kind == "pair_difference" else "", "")
    if name and kind == "stretch_trend" and fact.value.n is not None:
        name += " " + config.phrase(language, "deck", "sample_size", n=format_number(fact.value.n, 0)) + ","
    return " ".join(filter(None, (name, interval(fact, language))))


def _drawn_interval(figure, fact, language):
    """Does the axis title of the picture print the interval of this very estimate? Another interval there does not count."""
    v = fact.value
    if v.ci_low is None:
        return False
    # The picture writes the range with a dash, so the kind of interval and both bounds are looked for, not the phrase of a slide.
    bounds = [format_number(x + 0.0, display(fact, language)[0]) for x in (v.ci_low, v.ci_high)]
    kind = pack(language)["intervals"][v.ci_kind]
    return any(kind in title and re.search(r"(?<![\d.,-])" + r"\s*\D{1,4}?\s*".join(map(re.escape, bounds)) + r"(?![\d.,]*\d)", title)
               for title in (ascii_minus(str(figure.spec.options.get(key) or "")) for key in ("x_label", "y_label", "value_axis_label")))


def _within_budget(language, *texts):
    """Is the text beside a picture short enough? The section name and the source line are not counted, nor are the bounds of
    an interval: they are part of their number."""
    limits = config.load_limits()["evidence_slide"]
    combined = without_intervals(" ".join(texts), language)
    return (len(combined.split()) <= limits["max_words_outside_figure"].get(language, float("inf"))
            and len(combined) <= limits["max_chars_outside_figure"].get(language, float("inf")))


def _sums_up(fact, shown):
    """Is this the combined share of the leading categories, beside the share of the first one in large print? The few marks
    of the picture next to it say as much."""
    return shown is not None and (fact.type, shown.type) == ("F05", "F04") and (fact.measure, fact.breakdown, fact.subspace) == (
        shown.measure, shown.breakdown, shown.subspace)


def _is_median_of_all(fact, lead):
    return (claim_kind(fact), fact.measure, bool(fact.focus)) == ("summary_median", lead.measure, False)          # not the one of a period


def _notes(figure, plan, claims, language, title, shown=None, question=None, moved=None):
    """The notes: what the picture's other facts say, one line per fact, less the one `shown` as a large number and what only
    adds up the marks. An estimate has its interval in the same line, or in the source line where that names its period.
    `moved` says why the picture sets off another category than the last one (see _focus_change). It comes first, and takes
    the place of the median of all rows."""
    lines, ids = [], []
    large, lead = plan.ledger.get(shown) if shown else None, plan.ledger.get(figure.title_fact_id)
    noted = [fid for fid in note_fact_ids(figure, plan) if fid != shown and not _sums_up(plan.ledger.get(fid), large)]
    if moved and (reason := next((form for form in moved[0] if _within_budget(language, title, form)), None)):
        lines, ids = [reason], list(moved[1])
        noted = [fid for fid in noted if not _is_median_of_all(plan.ledger.get(fid), lead)]
    for fid in noted:
        fact = plan.ledger.get(fid)
        own = template(fact, language, question)
        line = claims.get(f"note/{figure.spec.id}/{fid}") or own
        if _is_median_of_all(fact, lead) and lead.params.get("statistic") == "median":
            # Beside the medians of the groups it has to say that it is the one of all.
            line = own = template(fact, language, question, key="summary_median_all")
        brief = [template(fact, language, key=f"{wording_kind(fact)}_{form}")
                 for form in ("brief", "short")] if claim_kind(fact) == "subgroup_gap" else []            # beside a forest the interval says more than the measure
        if _same_part(lead, fact) and _worded(language, "F04_within_twin"):         # the title names the part: here the other group and its share
            twin = phrase(language, "F04_within_twin", group=group_and_part(fact, language)["group"], value=number(fact, language))
            line, brief = twin if line == own else line, [twin]
        trend = f"{wording_kind(fact)}_{fact.direction}_brief"
        if fact.type == "F08" and line == own and fact.measure == lead.measure:
            # The title names the measure: whose, how much and how sure.
            told = signed_line(fact, language, question, measure_told=True) or (template(fact, language, key=trend) if _worded(language, trend) else "")
            line, brief = told or line, [line]
        stretch = claim_kind(fact) == "stretch_trend"       # the source line gives both periods with their n and interval
        if stretch:
            line = template(fact, language, key="stretch_note" + ("_rows" if row_level_only(fact) else "" if separated(fact) else "_unclear"))
        # A model sentence that is too long gives way to the engine's shorter one before the length guide is broken.
        forms = [line, *brief, own, template(fact, language)]
        forms = [form if stretch else with_interval(form, fact, language, question) for form in forms]
        # The fullest form that leaves room for the next note, else the fullest one there is room for.
        after = [template(plan.ledger.get(other), language) for other in noted[noted.index(fid) + 1:][:1]]
        text = next((t for rest in (after, []) for t in forms if _within_budget(language, title, *lines, t, *rest)), None)
        if text is None and not lines and not shown:
            text = forms[0]    # the panel was planned for a note: show one, and let the deck check report the length
        if text and len(lines) < config.load_limits()["evidence_slide"]["max_annotations"]:
            lines.append(text)
            ids.append(fid)
    return lines, ids


def _reading(figure, lead, language, title, notes, bridge="", careful=(), sample="", focused=False):
    """(subtitle, footer): the interval and the reading guide stand under a one-line title, after a cue of how the picture
    follows from the last one when there is room for it.
    Under a title that wraps there is no room, so both join the sample size in the source line.
    `sample` says the n of the whole picture. An interval that stands beside the picture (`focused`) is not
    repeated."""
    fixed = partial(config.phrase, language, "deck")
    v = lead.value
    sample = [*([sample] if sample else []), *careful]
    stated = any(value(lead, language) in title for value in (number, size))     # a fall can be told without its sign
    named = _named_interval(lead, language) if v.ci_low is not None else ""
    ci = [named] if named and (stated or claim_kind(lead) == "stretch_trend") and not focused else []
    if ci and named != interval(lead, language):        # it stays with the picture when the header goes
        sample, ci = [*sample, *ci], []
    # In the source line it can outlast its title, so the interval of one group's value says whose it is.
    whose = local_label(lead.focus[0].value.replace("_", " "), language) if lead.type == "F01" and len(lead.focus) == 1 else ""
    below = [f"{whose} {text}" for text in ci] if whose else ci
    guide = []
    if figure.spec.how_to_read:
        text = _table_guide(figure, lead, language) or _chart_guide(figure.spec, language)
        guide = [fixed("how_to_read", text=text), text]        # without its label when the budget is short
    if not slides.title_fits_one_line(title, language):
        return None, [*sample, *below, *guide[:1]]
    slot = config.slot("evidence", "subtitle")
    options = [*(([g, *ci], []) for g in guide), (ci, guide[:1])]
    if bridge:
        # The cue never pushes the guide or the interval out of the header.
        options = [([bridge, *options[0][0]], []), *(options if guide or ci else [])]
    for parts, rest in options:
        subtitle = " · ".join(parts)
        if subtitle and _within_budget(language, title, *notes, subtitle) and slides.fits_one_line(
                "subtitle", slot, subtitle, language):
            return subtitle, [*sample, *rest]
    return None, [*sample, *below, *guide[:1]]


def _threshold(inputs, fact, ledger):
    """The minimum worthwhile effect the person gave for this measure, as a fact of the ledger, or None. Never supposed."""
    target = next((t for t in inputs.targets if t.kind == "minimum_effect" and t.measure == fact.measure), None)
    if target is None:
        return None
    limit = abs(target.value)           # in the unit the difference is reported in: pp for a rate
    if all(f.id != MINIMUM_EFFECT for f in ledger.facts):
        decimals = max(fact.value.display_decimals, decimal_places(limit))
        ledger.facts.append(Fact(
            id=MINIMUM_EFFECT, type="F01", definition="Minimum worthwhile effect given with the question", measure=fact.measure,
            value=FactValue(number=limit, unit=fact.value.unit, display_decimals=decimals), code_ref="inputs.targets"))
    return limit


def _actions(answer, question, profile, ledger, inputs, plan=None):
    """What to do next, each with the fact its number comes from (None: it states no number). With `plan`, also what the main
    pictures say of other categories than the one to start with."""
    language = inputs.language
    tr = partial(phrase, language)
    actions = []
    flagged = {c.id.partition(".")[0]: c for c in [*profile.quality_checks, *ledger.trust_checks]
               if c.status == "attention"}
    if plan is not None and _only_describes(answer, plan):
        # Few rows make an estimate unsure. A total, a share or a rank counts the rows there are: the flag stays with the checks.
        flagged.pop("sample_size", None)
    parts, offsets = material_parts(answer, question, ledger) if answer else ([], [])
    most = config.load_limits()["bullets"]["max_items"]
    # One panel holds the parts of a gap, what offsets them and what the data still needs.
    room = max(1, most - bool(offsets) - bool(flagged.keys() - {"duplicate_rows"}) - bool(ledger.get("@rows_removed").value.number))
    grounded = _grounded_actions(answer, ledger, profile, language, question) if answer else []
    # Groups that hold the same cases, which no column links: a leading share is no place to start, and the flagged check of
    # the observations says the same as this step.
    unlinked = answer is not None and answer.params.get("unpaired_repeat") and _worded(language, "action_unpaired")
    if unlinked:
        actions.append((tr("action_unpaired"), None))
        flagged.pop("row_independence", None)
    first = answer
    if answer and claim_kind(answer) == "total_change":     # the change was split: its largest part says where to look
        first = max((f for f in ledger.facts if f.measure == answer.measure and claim_kind(f) in SPLIT_PARTS),
                    key=lambda f: abs(f.value.number), default=answer)
    for fact in parts[:room] if parts else [first] if answer and not unlinked and claim_kind(answer) not in OWN_ACTIONS else []:
        kind = match_rule("definitions", fact.definition) or fact.type
        shift = shift_of(fact, ledger) if parts else None
        label = local_label(label_for(fact, question), language)
        subject = local_label(fact.focus[0].value, language) if fact.focus else label
        key = {"F08": "trend" if separated(fact) else "trend_uncertain", "F06": "rank", "F04": "rank"}.get(kind, "result")
        if fact.type == "F17" and fact.focus and kind != "category_change":
            # The part of one category in the gap to a plan: its own amount goes to the owner of the plan.
            stem = "variance_shift" if shift else "variance" if fact is parts[0] else "variance_part"
            key = f"{stem}_{fact.direction}" if f"action_{stem}_{fact.direction}" in pack(language)["templates"] else stem
        elif f"action_{kind}" in pack(language)["templates"]:
            key = kind
        elif kind == "overall_index" and "process_stability" in flagged:
            key = "quality"
        elif kind in ("F02", "F02_share_change") and fact.params.get("baseline"):
            key = "equivalent" if fact.params.get("equivalent") else "difference"
        if key == "correlation":
            label = name_and_unit(fact.measure, label)[0]
        if key == "result" and inputs.model_design and fact.focus and fact.focus[0].field == "metric":
            # A predictive model's statistic can have a different scale from its outcome.
            label = subject.replace("_", " ")
        if key in ("rank", "F05", "F16"):
            if start := _start_action(fact, question, profile, language):
                actions.append((start, fact.id))
                continue
            key = "result" if key == "rank" else key        # not the first of its ranking, so no place to start
        per = fact.params.get("per") or tr("default_per")
        if kind == "forecast":
            per = fact.definition.partition(" per ")[2].partition(",")[0] or per
        rule = decision_rule(fact, language, randomized=bool(inputs.randomized and fact.causal_language_allowed),
                             threshold=_threshold(inputs, fact, ledger)) if key in ("difference", "result") else None
        if key == "result" and kind == "change":
            key = "total_change"        # a change between two periods is no level the measure could stay near
        context = fact_context(shift or fact, language)
        share = _share_of_gap(fact, ledger) if parts and fact is not parts[0] else None        # the largest one has it on its card
        amount = number(fact, language) + (f" ({tr('share_of_net', value=number(share, language))})" if share and not share.params["offsets"] else "")
        text = (rule or tr(form_for("action_" + key, label, language), subject=subject, possessive=possessive(subject), label=label,
                                   value=amount, plan=plan_name(fact, language), at=context.get("at", ""),
                                   x_name=context.get("x_name", ""), stretch=context.get("stretch", ""), every=pack(language).get("every", {}).get(per, tr("default_every") if language == "ko" else ""),
                                   measure="" if fact.value.unit else fact.measure, per=per,
                                   **{name: context[name] for name in ("base", "pair", "whole") if name in context}))
        if "segment" in context:            # the difference inside one group is no result for the others
            text = tr("action_inside", segment=context["segment"], action=text[:1].lower() + text[1:])
        actions.append((text, fact.id, *([share.id] if share else []), *([shift.id] if shift else [])))
    if offsets:
        share = _share_of_gap(offsets[0], ledger)
        actions.append((tr("action_offset_share" if share else "action_offset", subject=local_label(offsets[0].focus[0].value, language),
                           value=number(offsets[0], language), share=number(share, language) if share else ""),
                        offsets[0].id, *([share.id] if share else [])))
    if plan is not None and answer is not None and not parts and not unlinked:
        actions += _also_actions(answer, plan, question, inputs)
    actions += [action for action in grounded if action[0] not in {text for text, *_ in actions}]
    if "process_stability" in flagged:
        actions.append((tr("action_stability"), None))
    elif "excluded" in flagged:
        actions.append((tr("action_excluded"), None))
    else:
        other = next((c for key, c in flagged.items() if key != "duplicate_rows"), None)
        if other:
            actions.append((tr("action_check", check=_check_label(other, language)), None))
    removed = ledger.get("@rows_removed")
    if removed.value.number:
        actions.append((tr("action_duplicates", value=number(removed)), removed.id))
    return actions or [(tr("validate"), None)]


def _unused_column(fact, question, profile, language):
    """A column of categories that the question has not asked about, as a reader calls it, to split the leading group by. None
    when the data has none left."""
    used = {fact.breakdown, fact.measure, *(item.field for item in [*question.breakdowns, *question.measures, *question.filters])}
    names = [local_label(c.name.replace("_", " "), language) for c in profile.columns
             if c.type in ("N", "O") and not c.is_identifier and c.name not in used and 1 < c.n_unique < profile.n_rows]
    return next((name for name in names if not foreign(name, language) and not re.search(r"\d", name)), None)


def _start_action(fact, question, profile, language):
    """The step that follows from a ranking, a share or a share that moved: the group to start with, and a further split only
    where the data has a column for it. None for a fact that names no leading group."""
    tr = partial(phrase, language)
    label = named_statistic(fact, local_label(label_for(fact, question), language), language)
    subject = local_label(fact.focus[0].value.replace("_", " "), language) if fact.focus else ""
    leaders = leading_categories(fact, language) or ([subject] if fact.type == "F04" and subject else [])
    if fact.type in ("F04", "F05"):
        side, first = match_rule("gross_sides", fact.definition), fact.params.get("rank") in (None, 1)
        if fact.type == "F04" and not side and leaders and (not first or fact.subspace):
            inside = group_and_part(fact, language)
            return tr("action_within", **inside, value=number(fact, language)) if inside and first else tr(
                "action_share", subject=subject, value=number(fact, language))
        if not leaders or fact.subspace or side:
            return None
        whole = tr("whole_total") if fact.aggregation == "count" or foreign(label, language) else label
        words = dict(leaders=listed(leaders, language), lead=leaders[0], whole=whole, value=number(fact, language))
        text = tr("action_lead" if len(leaders) > 1 else "action_lead_one", **words)
        if len(leaders) > 1 and not slides.fits_takeaway(text, language):
            text = tr("action_lead_short", **words)
    elif not subject:
        return None
    elif fact.type == "F16":
        change = {"higher": "increase", "lower": "decrease"}.get(fact.direction, fact.direction)
        key = f"action_F16_{change}"
        text = tr(key if key in pack(language)["templates"] else "action_F16", subject=subject, value=number(fact, language), size=size(fact, language))
    elif fact.type == "F06" and fact.params.get("rank") in (None, 1):
        text = tr("action_rank_count" if wording_kind(fact) == "F06_count" else "action_rank", subject=subject, label=label, value=number(fact, language))
    else:
        return None
    column = _unused_column(fact, question, profile, language)
    longer = tr("action_split", action=text, column=column) if column else text
    return longer if slides.fits_takeaway(longer, language) else text


# Claims whose value is no level to return to ("stays near 4 subgroups"): `_grounded_actions` says what follows from them.
OWN_ACTIONS = ("subgroup_count", "adjusted_tests", "goal_gap", "level_points", *STRETCHES)
SPLIT_PARTS = ("mix_part", "within_part", "category_change")       # what a change between two periods is made of


def _grounded_actions(answer, ledger, profile, language, question):
    """What the other results behind the answer ask for: a missed goal, a group that goes the other way or stays unclear, a
    trend after the date the question names, and results that are still missing."""
    tr, actions = partial(phrase, language), []
    same = [f for f in ledger.facts if f.measure == answer.measure]
    for fact in same:
        kind, context = claim_kind(fact), fact_context(fact, language)
        if kind == "goal_gap" and (not separated(fact) or fact.params.get("goal_met") is not True):
            # A goal without a known side is only at a distance: neither missed nor met.
            side = "_unclear" if not separated(fact) else f"_{fact.direction}" if fact.params.get("goal_met") is False else ""
            subject = local_label(fact.focus[0].value.replace("_", " "), language) if fact.focus else local_label(
                label_for(fact, question), language)
            actions.append((tr("action_goal_gap" + side, subject=subject, goal=context["goal"], value=number(fact, language),
                               size=size(fact, language)), fact.id, GOAL))
        elif kind == "stretch_trend" and claim_kind(answer) in STRETCHES and fact.params.get("stretch") == "after":
            per = fact.params["per"]
            actions.append((tr("action_stretch_trend" if separated(fact) else "action_trend_uncertain", value=number(fact, language), per=per, stretch=context["stretch"],
                               every=pack(language).get("every", {}).get(per, "")), fact.id))
        elif kind == "level_points" and fact is answer:
            actions.append((tr("action_level_points", value=number(fact, language)), fact.id))
        elif kind == "adjusted_tests" and fact is answer and fact.value.number:
            actions.append((tr("action_varies", varies=context["varies"]), fact.id))
    if against := [f for f in ledger.facts if claim_kind(f) == "unit_change" and f.measure == answer.measure]:
        names = listed([local_label(f.focus[0].value, language) for f in against], language)
        actions.append((tr("action_against", names=names), against[0].id))
    counts, opposite = [f for f in same if claim_kind(f) == "subgroup_count"], False
    if counts:
        count, overall = counts[0].params, counts[0].params.get("overall_estimate")
        effects = {f"{f.subspace[0].field} = {f.subspace[0].value}": f for f in same if f.subspace and "interaction_p" in f.params}
        clear, leaning, agreeing = ([effects[name] for name in count.get(key) or () if name in effects]
                                    for key in ("exceptions", "uncertain_opposite", "agreeing"))
        # Unclear by itself, and yet its interval leaves out the result of the whole: that result does not hold here.
        departs = [f for f in leaning if overall is not None and not f.value.ci_low <= overall <= f.value.ci_high]
        few, opposite = agreeing if wording_kind(counts[0]).endswith("_few") else [], bool(clear or departs)
        for key, found in (("exception", clear), ("departs", departs), ("clear", few)):
            if found:
                fact = max(found, key=lambda f: abs(f.value.number))
                actions.append((tr(f"action_{key}", segment=fact_context(fact, language)["segment"], value=number(fact, language)), fact.id))
                break
        if not clear and counts[0] is answer and (unclear := fact_context(answer, language).get("unclear")):
            tests = next((f for f in same if claim_kind(f) == "adjusted_tests" and not f.value.number), None)
            if tests and not opposite:      # unclear by itself, and not clearly another result than in the others
                actions.append((tr("action_alike", alike=fact_context(tests, language)["alike"]), tests.id))
            else:
                actions.append((tr("action_unclear", unclear=unclear), answer.id))
    if claim_kind(answer) == "adjusted_tests" and not answer.value.number and not opposite:
        actions.insert(0, (tr("action_alike", alike=fact_context(answer, language)["alike"]), answer.id))
    if missing := _missing_outcomes(answer, ledger, profile):
        rows = missing[0]
        if rows.value.number >= rules()["semantic"]["missing_share"] * min(_group_sizes(same) or [profile.n_rows]):
            actions.append((tr("action_missing", value=number(rows, language), label=local_label(label_for(answer, question), language)),
                            rows.id))
    return actions


def _leading_group(answer, ledger):
    """(the clear difference inside one subgroup that is the largest, all differences inside the same column) when the
    result of the whole is clear in the smaller part of the subgroups only, or None. A group that goes the other way, and an
    answer that is about the subgroups, are told in their own words."""
    if answer is None or answer.type != "F02" or answer.subspace:
        return None
    same = [f for f in ledger.facts if f.measure == answer.measure]
    count = next((f for f in same if claim_kind(f) == "subgroup_count"), None)
    if count is None or not wording_kind(count).endswith("_few"):
        return None
    effects = [f for f in same if f.type == "F02" and f.method_id == count.method_id and len(f.subspace) == 1 and "interaction_p" in f.params]
    clear = [f for f in effects if f"{f.subspace[0].field} = {f.subspace[0].value}" in count.params["agreeing"]]
    if not clear:
        return None
    lead = max(clear, key=lambda f: abs(f.value.number))
    return lead, [f for f in effects if f.subspace[0].field == lead.subspace[0].field]


def split_lines(answer, ledger, language):
    """(sentences, the fact their numbers come from) for the note beside a picture of the whole groups: in which subgroup the
    difference stands out and how large it is there, where it stays unclear, and whether the subgroups differ from each other
    at all. The fullest sentence first, each shorter one its beginning. None where no subgroup has to be singled out."""
    if not (found := _leading_group(answer, ledger)):
        return None
    lead, groups = found
    called = lambda f: local_label(f.subspace[0].value.replace("_", " "), language)      # noqa: E731
    field = local_label(lead.subspace[0].field.replace("_", " "), language)
    forms = [phrase(language, "split_lead", field=field[:1].upper() + field[1:], segment=called(lead), value=number(lead, language),
                    interval=interval(lead, language, with_unit=False))]
    if all(abs(lead.value.number) >= abs(f.value.number) for f in groups):              # an unclear one can be larger
        forms.append(forms[-1] + phrase(language, "split_largest"))
    if unclear := [called(f) for f in groups if not separated(f)]:
        forms.append(forms[-1] + phrase(language, "split_unclear", unclear=listed(unclear, language)))
    p, alpha = lead.params["interaction_p"], config.read_registry_yaml("insight", "detectors.yaml")["significance_level"]["value"]
    if p is not None and p >= alpha:
        # Without the words that they do not clearly differ, "the largest" would read as a finding about the groups.
        forms = [forms[0], forms[-1] + phrase(language, "split_alike")]
    return forms[::-1], lead


def _name_leading_group(actions, answer, ledger, language):
    """The step that follows from a difference names the group to start with, so that this is not lost where only the first
    steps find room. The number of that group stands beside the picture and not here."""
    found = _leading_group(answer, ledger)
    if not found or not actions or actions[0][1] != answer.id:
        return actions
    segment = fact_context(found[0], language)["segment"]
    own = phrase(language, "action_clear", segment=segment, value=number(found[0], language))
    if own not in [text for text, *_ in actions]:
        return actions
    return [(phrase(language, "start_with", action=actions[0][0], segment=segment), *actions[0][1:]),
            *(action for action in actions[1:] if action[0] != own)]


def _group_sizes(facts):
    return next((list(sizes.values()) for f in facts if (sizes := f.params.get("rows_by_group"))), None)


def _capability(answer, ledger, language):
    """(verdict, fact id) of a capability index against the guideline, or None."""
    index, meets = answer.definition.partition(" ")[0], answer.params.get("meets_guideline")
    if index not in ("Cpk", "Ppk") or meets is None:
        return None
    guideline = ledger.get("@guideline")
    return phrase(language, "capability_met" if meets else "capability_below", index=index,
                  value=number(guideline, language)), guideline.id


def _supporting(answer, story, claims, question, language, *, notes=False):
    """(claim, fact) of the body pictures that say something other than the answer, in deck order, after the facts the
    conclusion is read with. A single row or a test statistic comes last.
    With `notes`, the facts noted beside the pictures follow, and facts without wording of their own are left out."""
    plan = story.figures
    found = sorted(((f"title/{f.spec.id}", f.title_fact_id) for f in plan.body()),
                   key=lambda item: scope_kind(plan.ledger.get(item[1])) in SUPPORTING_KINDS)
    found = [(None, fid) for fid in story.support_ids] + found
    if notes:
        found += [(f"note/{f.spec.id}/{fid}", fid) for f in plan.body() for fid in note_fact_ids(f, plan)]

    def identity(fact):                 # the same change in two groups is two findings
        return fact.measure, number(fact, language), *((part.field, part.value) for part in fact.subspace)

    seen, kept = {identity(answer)}, []
    for key, fid in found:
        fact = plan.ledger.get(fid)
        if identity(fact) in seen or match_rule("definitions", fact.definition) == "logrank" or notes and only_counts(fact, answer):
            continue
        claim = claims.get(key) or template(fact, language, question)
        if notes and is_generic(claim, fact, language):
            continue
        seen.add(identity(fact))
        kept.append((claim, fact))
    return kept


def _card_sample(fact, ledger):
    """The fact whose n a card prints. A card stands alone, so the amount of one category counts the rows of that category.
    The picture of all categories counts them all (sample_fact)."""
    if fact.type in ("F03", "F17") and fact.focus and fact.value.n is not None:
        return fact
    if fact.type in ("F06", "F12") and fact.focus and fact.aggregation in ("sum", "mean", "median"):
        rows = fact.params.get("category_rows")         # not known: no n, since that of all categories would read as its own
        if not rows:
            return None
        counted = _count(f"{fact.id}.rows", f"Rows with {fact.breakdown} = {fact.focus[0].value}", rows, ledger, fact.measure)
        counted.value.n = rows
        return counted
    if fact.type == "F01" and fact.focus and fact.value.n is not None and fact.aggregation != "count":
        return fact                                     # a count of its rows would stand there twice, so it says of how many
    return sample_fact(fact, ledger)


def _sample_words(fact, ledger, language):
    """The n of a card or a picture in words. A trend, a shift and a change of the mix are read from periods, not from rows."""
    n, p = format_number(fact.value.n, 0), fact.params
    # A trend fitted on rows counts rows, whatever period its slope is told in.
    by_rows = p.get("n_periods", fact.value.n) != fact.value.n or claim_kind(fact) == "stretch_jump"
    periods = fact.type in ("F08", "F09", "F16") and not by_rows and bool(p.keys() & {"grain", "per", "first_window"})
    if periods or claim_kind(fact) == "anomaly_count":
        # The facts of one measure over the same number of periods share their length: a trend states it, a mix does not.
        grain = p.get("grain") or p.get("per") or next(
            (other for f in ledger.facts if f.type in ("F08", "F09") and (f.measure, f.value.n) == (fact.measure, fact.value.n)
             and (other := f.params.get("grain") or f.params.get("per"))), None)
        grains = pack(language)["grains"]
        unit = grains.get(grain) or (phrase(language, "periods") if periods else None)
        if unit:
            return phrase(language, "sample_periods", n=n, unit=unit + ("s" if language == "en" and grain in grains else ""))
    return config.phrase(language, "deck", "sample_size", n=n)


def _own_wholes(figure, fact, ledger, profile, language):
    """(text, facts) with the sample behind each group of a picture whose shares are taken within the groups, or None. The n
    of the title is that of one group. Where every group holds the same units, how many units the rows hold follows."""
    if fact.type != "F04" or len(fact.subspace) != 1:
        return None
    own = fact.subspace[0]
    drawn = {str(value) for name in figure.table.select_dtypes(exclude="number") for value in figure.table[name].dropna()}
    groups = [f for f in ledger.facts if f.type == "F01" and not f.subspace and f.value.n is not None
              and (f.method_id, f.measure, f.aggregation) == (fact.method_id, fact.measure, fact.aggregation)
              and [part.field for part in f.focus] == [own.field] and str(f.focus[0].value) in drawn]
    if len(groups) < 2 or own.value not in {f.focus[0].value for f in groups}:
        return None
    sizes = [config.phrase(language, "deck", "sample_size", n=format_number(f.value.n, 0)) for f in groups]
    text = (config.phrase(language, "samples", "each_group", size=sizes[0]) if len(set(sizes)) == 1 else
            " · ".join(f"{local_label(f.focus[0].value.replace('_', ' '), language)} {size}" for f, size in zip(groups, sizes)))
    units = population_line(ledger, profile, language) if fact.params.get("unpaired_repeat") else None
    return (f"{text} · {units[0]}", [*groups, *units[1]]) if units else (text, groups)


def _plan_total(fact, ledger):
    """The planned total that a total gap is measured from, when it covers the same rows, or None."""
    reference = fact.params.get("reference")
    if claim_kind(fact) != "gap" or fact.focus or fact.subspace or not isinstance(reference, str):
        return None
    return next((f for f in ledger.facts if f.type == "F01" and f.definition.startswith(f"Total {reference} over all rows")
                 and (f.measure, f.method_id, f.value.n) == (fact.measure, fact.method_id, fact.value.n)), None)


def _share_of_gap(fact, ledger):
    """How much of the total gap this category makes up, or offsets, as a fact of the ledger. None for any other fact."""
    share = fact.params.get("share_of_net_pct")
    if fact.type != "F17" or not fact.focus or not share:
        return None
    key = f"{fact.id}.share_of_net"
    known = next((f for f in ledger.facts if f.id == key), None)
    if known is None:
        verb = "makes up" if share > 0 else "offsets"
        known = Fact(id=key, type="F04", definition=f"Part of the net gap that {fact.breakdown} = {fact.focus[0].value} {verb}",
                     measure=fact.measure, breakdown=fact.breakdown, focus=fact.focus, params={"offsets": share < 0},
                     value=FactValue(number=abs(share), unit="%", display_decimals=1, n=fact.value.n),
                     code_ref="slideengine.story.deck:_share_of_gap")
        ledger.facts.append(known)
    return known


def _pair_share(total, question, ledger):
    """(first part, second part, their share of everything on the side of the gap, that sum before the other side offsets
    it), or None. The last two are facts of the ledger."""
    if total is None or not (pair := leading_pair(total, question, ledger)):
        return None
    first, second, whole = pair                     # the parts are amounts, also when the total is told in percent of the plan
    share = 100 * (first.value.number + second.value.number) / whole
    key = f"{total.id}.leading_pair"
    known = next((f for f in ledger.facts if f.id == key), None)
    if known is None:
        known = Fact(id=key, type="F04", measure=total.measure, breakdown=first.breakdown,
                     definition=f"Part of all gaps on the side of the total that {first.focus[0].value} and {second.focus[0].value} make up",
                     value=FactValue(number=share, unit="%", display_decimals=1), code_ref="slideengine.story.deck:_pair_share")
        ledger.facts.append(known)
    base = next((f for f in ledger.facts if "gap_side" in f.params and (f.measure, f.breakdown) == (total.measure, first.breakdown)
                 and f.value.unit == first.value.unit and math.isclose(f.value.number, whole)), None)
    if base is None:
        base = Fact(id=f"{key}.base", type="F17", measure=total.measure, breakdown=first.breakdown, aggregation="sum",
                    definition=f"Sum of all gaps by {first.breakdown} on the side of the total, before the other side offsets it",
                    params={"gap_side": "above" if whole > 0 else "below"},
                    value=FactValue(number=whole, unit=first.value.unit, display_decimals=first.value.display_decimals),
                    code_ref="slideengine.story.deck:_pair_share")
        ledger.facts.append(base)
    return first, second, known, base


def _pair_action(answer, question, ledger, language):
    """The next step for the two parts that make up an overrun: [text, fact ids]. Their joint share is one of the sum before
    offsets, not of the net gap in the title, so the text gives that sum where two lines of the summary hold it. None when no
    two parts stand out."""
    pair = _pair_share(answer, question, ledger)
    if pair is None or answer.value.number <= 0:
        return None
    names = [local_label(f.focus[0].value, language) for f in pair[:2]]
    words = partial(config.phrase, language, "summary", first=names[0], second=names[1], plan=plan_name(answer, language),
                    value=number(pair[2], language))
    text = words("pair_action_of", total=number(pair[3], language))
    return [text, pair[2].id, pair[3].id] if slides.fits_takeaway(text, language) else [words("pair_action"), pair[2].id]


def _gap_percent(fact, ledger):
    """The same total gap in percent of the plan, or None."""
    return next((f for f in ledger.facts if claim_kind(f) == "gap" and f.value.unit == "%" and not f.focus and not f.subspace
                 and (f.measure, f.method_id, f.params.get("reference")) == (fact.measure, fact.method_id, fact.params.get("reference"))), None)


def _ratio_basis(fact, ledger, language, question=None):
    """(words, facts) for the amount and the plan behind the percentage of one category, so that a reader can check it
    against bars that show amounts. The same for the share of a sum: its amount and its whole. None for any other fact."""
    if amounts := share_amounts(fact, ledger):
        return basis_amounts(amounts, language, "amounts_of", label=re.sub(r"\s*\([^()]*\)$", "", named_statistic(
            fact, local_label(label_for(fact, question), language), language)))
    if fact.type != "F03" or fact.value.unit != "%" or not fact.focus or fact.subspace:
        return None
    amount = next((f for f in ledger.facts if f.type == "F17" and (f.measure, f.method_id, f.focus) == (fact.measure, fact.method_id, fact.focus)
                   and isinstance(f.params.get("reference"), (int, float)) and f.value.unit != "%"), None)
    if amount is None or not amount.value.number:
        return None
    key = f"{amount.id}.plan"
    if all(f.id != key for f in ledger.facts):
        ledger.facts.append(Fact(
            id=key, type="F01", definition=f"Plan for {amount.breakdown} = {amount.focus[0].value}", measure=amount.measure,
            aggregation="sum", value=FactValue(number=float(amount.params["reference"]), unit=amount.value.unit, n=amount.value.n,
                                               display_decimals=amount.value.display_decimals), code_ref="slideengine.story.deck:_ratio_basis"))
    plan = ledger.get(key)
    return config.phrase(language, "summary", "ratio_above" if amount.value.number > 0 else "ratio_below", value=size(amount, language),
                         plan=plan_name(fact, language), base=number(plan, language)), [amount, plan]


def _metric(claim, fact, question, language, careful=(), *, ledger):
    """A card: the claim's own words name the metric and the comparison, then the interval or the sample."""
    name, value, context = metric_parts(claim, fact, language, question)
    basis = interval(fact, language)
    sample = None if basis else _card_sample(fact, ledger)
    if sample:
        basis = _sample_words(sample, ledger, language)
    whole, counted, _ = fact.id.rpartition(".units_")
    if counted and (units := _unit_line(ledger.get(whole), ledger, language)):
        # "6 of 8 teams" holds the sample already. What the reader misses is the other two.
        basis, sample = units[0], ledger.get(next(fid for fid in units[1] if fid != fact.id))
    if plan := _plan_total(fact, ledger):       # "against a budget of 27,000,000 USD"
        context, sample = phrase(language, "against_total", plan=plan_name(fact, language), value=number(plan, language)), plan
        if percent := _gap_percent(fact, ledger):       # the size of the gap against the plan needs no arithmetic by the reader
            context = config.phrase(language, "summary", "against_share", context=context, value=number(percent, language))
    elif share := _share_of_gap(fact, ledger):
        part = phrase(language, "offset_of_net" if share.params["offsets"] else "share_of_net", value=number(share, language))
        context = config.phrase(language, "summary", "against_part", context=context, share=part) if context else part
        sample = share
    elif share_amounts(fact, ledger):           # the share and what it is of: a sum has no n that says how large it is
        context, basis = _ratio_basis(fact, ledger, language, question)[0], ""
    parts = [part for part in (context, basis, *careful) if part]
    if not parts:
        measure = local_label(label_for(fact, question), language)
        parts = [measure] if measure and measure.casefold() not in name.casefold() else [phrase(language, "scope")]
    return slides.Metric(name, value, parts, fact.id, sample.id if sample else None)


def _has_exceptions(fact):
    return claim_kind(fact) == "subgroup_count" and bool(fact.params.get("exceptions"))


def _counts_tests(fact):
    return claim_kind(fact) == "adjusted_tests"


def _unnamed(claim, fact, language):
    """Which subgroups are uncertain, for a claim that had no room to say it, or None."""
    unclear = fact_context(fact, language).get("unclear") if claim_kind(fact) == "subgroup_count" else None
    return phrase(language, "subgroups_named", unclear=unclear) if unclear and unclear not in claim else None


def _leading_amount(answer, ledger):
    """The amount of the largest category behind a share of a sum, or None."""
    return next((f for f in ledger.facts if f.type == "F06" and f.params.get("rank") == 1 and f.focus and f.value.unit != "%"
                 and (f.measure, f.breakdown, f.subspace, f.aggregation)
                 == (answer.measure, answer.breakdown, answer.subspace, answer.aggregation)), None)


def _same_part(answer, fact):
    """Is this the share of the same part in another group?"""
    return (answer.type == fact.type == "F04" and bool(answer.subspace) and (fact.measure, fact.breakdown, fact.focus) == (
        answer.measure, answer.breakdown, answer.focus) and fact.subspace != answer.subspace
        and [part.field for part in fact.subspace] == [part.field for part in answer.subspace])


def _executive(answer, story, claims, question, profile, language, limits, actions):
    """(metric cards, takeaway rows). A statement is a card or a row, never both."""
    word = partial(config.phrase, language, "summary")
    ledger = story.figures.ledger
    others = _supporting(answer, story, claims, question, language, notes=True)
    if (amounts := share_amounts(answer, ledger)) and (lead := _leading_amount(answer, ledger)):
        # The total of another measure beside a share would be read as its whole. The amount of the largest category says more.
        kept = [(claim, fact) for claim, fact in others if not (
            fact.type == "F01" and fact.aggregation == "sum" and not fact.focus and fact.measure != answer.measure)]
        if len(kept) < len(others):
            others = [*kept, (template(lead, language, question), lead)] if all(lead.id != fact.id for _, fact in kept) else kept
    # The same part of another group is what the answer is compared with, so it is a card before anything else.
    twins = [item for item in others if _same_part(answer, item[1])][:2]
    others = [*twins, *(item for item in others if item not in twins)]
    apart = _why_apart(answer, story.figures, question, language)
    evidence = _capability(answer, ledger, language) or apart
    # How many tests held is no number to read an answer from: the title says what it means, and the differences get the cards.
    counts_tests = _counts_tests(answer) and len(others) > 1
    if evidence is None and len(others) > (2 if counts_tests else len(twins)):
        # Two cards stand beside the answer. The row holds a lasting shift when there is one, else the groups that do not
        # follow the whole, else by what the difference varies, else the next fact.
        shift = next((i for told in (is_level_shift, _has_exceptions, _counts_tests) for i, (_, fact) in enumerate(others) if told(fact)),
                     min(2, len(others) - 1))
        claim, fact = others.pop(shift)
        evidence = " · ".join(filter(None, (with_interval(claim, fact, language, question), _unnamed(claim, fact, language)))), fact.id
        if (amounts := share_amounts(fact, ledger)) and not states_amounts(claim, amounts, language):
            evidence = f"{claim} {basis_amounts(amounts, language, 'basis_amounts')[0]}", fact.id, amounts[1].id
        if claim_kind(answer) == "gap" and fact.type != "F17" and len(others) > 2 and others[2][1].type == "F17":
            # The second largest part of the gap has no card, so it is told with the shift.
            also, part = others.pop(2)
            evidence = f"{also} · {evidence[0]}", part.id, fact.id
    if evidence is None and (units := _unit_line(answer, ledger, language)):
        evidence = units[0], *units[1][:2]
    metrics = [_metric(claim, fact, question, language, cautions(fact, ledger, profile, (), language), ledger=ledger)
               for claim, fact in [*([] if counts_tests else [(claims["conclusion"], answer)]), *others[:2]]]
    if len(metrics) == 1:
        used, received = ledger.get("@rows_analysed"), ledger.get("@rows_in_file")
        metrics.append(slides.Metric(word("rows_label"), number(used), [word("rows_context", n=number(received))],
                                     used.id, received.id))
    # What holds for any observational or exploratory result stands with the limits. Here only what this result has to be read with.
    general = {*(phrase(language, key) for key in ("random", "descriptive", "explored", "scope")), config.phrase(language, "deck", "unknown_limit")}
    caveat = next((text for text in limits if not re.search(r"\d", text) and not set(text.split(" · ")) <= general), None)
    given = MINIMUM_EFFECT if any(f.id == MINIMUM_EFFECT for f in ledger.facts) else None
    first = (_pair_action(answer, question, ledger, language) or apart and _start_together(answer, story.figures, actions, language)
             or [*actions[0], given])
    rows = [slides.Takeaway(word("decision"), *first[:3], role="action")]
    if caveat:
        rows.append(slides.Takeaway(word("caveat"), caveat))
    elif not evidence and len(actions) > 1:
        rows.append(slides.Takeaway(word("decision"), *actions[1][:3], role="action"))
    if evidence:
        rows.insert(0, slides.Takeaway(word("finding"), *evidence))
    return metrics, rows


def _fit_waterfalls(plan, language):
    """Give signed amounts separate rows when adjacent columns cannot contain their labels."""
    fonts = tuple(config.fonts_for(language))
    size = config.font_size("chart_text")
    for figure in plan.figures:
        spec = figure.spec
        opts = spec.options
        if spec.draw_function != "waterfall" or not opts.get("value_labels", True) or "orientation" in opts:
            continue
        box = config.slot(layout_for(figure, plan), "figure")
        values = figure.table[spec.fields["value"]].dropna()
        if values.empty or len(values) * line_height_px(size, "default") > box.height:
            continue
        totals = [index in (0, len(values) - 1) for index in range(len(values))]
        labels, _ = _wf_labels(values, totals, opts.get("value_decimals"), opts.get("value_unit", ""), language)
        if max(text_width_px(label, fonts, size) for label in labels) > box.width / len(values):
            opts["orientation"] = "h"
            if spec.how_to_read:
                spec.how_to_read = config.phrase(language, "chart_guides", spec.draw_function)
            for point in figure.record.points:
                if point.name == "arrangement":
                    point.chosen += "; orientation=h"
                    point.reason += ". Amount labels need separate rows at the slide width"


def _bind_titles(deck, claims, bound, ledger, profile, language, names):
    """Tell the number check which number of a title states which fact, for titles about several facts. A title whose
    numbers are not those of its facts is not bound: the check holds it against its own fact alone and repairs it."""
    spans = {claims[key]: found.spans for key, found in bound.items()}
    for slide in deck:
        for element in slide.elements:
            if isinstance(element, TextElement) and element.role == "title" and element.text in spans:
                told = element.model_copy(update={"spans": [span.model_copy() for span in spans[element.text]]})
                if span_problems(told, ledger, profile, language, names=names):
                    continue
                element.spans = told.spans
                element.fact_ids = list(dict.fromkeys([*element.fact_ids, *(span.fact_id for span in element.spans)]))
                slide.fact_ids = list(dict.fromkeys([*slide.fact_ids, *element.fact_ids]))


def _bind_falls(deck, actions, ledger, language):
    """Tell the number check which fall a next step gives the size of: "fell by 6.8" states a change of -6.8."""
    bound = {}
    for text, *ids in actions:
        fact = ledger.get(ids[0]) if ids and ids[0] else None
        if fact is not None and fact.direction in ("decrease", "lower") and (fact.value.number or 0) < 0:
            try:
                bound[text] = bind_numbers(text, [(fact, "number")], language)
            except ValueError:
                continue                # it states other numbers too, or none
    for element in (e for slide in deck for e in slide.elements if isinstance(e, TextElement) and not e.spans):
        start, spans = 0, []
        for line in element.text.split("\n"):
            spans += [span.model_copy(update={"start": span.start + start, "end": span.end + start}) for span in bound.get(line, [])
                      if span.fact_id in element.fact_ids]
            start += len(line) + 1
        element.spans = spans


def _unexplained(answer, inputs, language):
    """A note to the author when the answer compares groups whose names nothing explains.

    A reader who is new to the subject cannot know what "Front Two" stands for. A one-word name such as "East" is
    left alone, and so is a name that the reference text or the question itself mentions.
    """
    base = answer.params.get("baseline") if answer else None
    if base and answer.params.get("pair_label") and answer.params.get("before"):
        # Two readings of the same unit are columns, not groups: what the author calls them explains them.
        said = {*inputs.labels, *(pair.after for pair in inputs.pairs if pair.label)}
        unknown = [name.replace("_", " ") for name in (answer.params["after"], answer.params["before"])
                   if name not in said and "_" in name and name.replace("_", " ").casefold() not in inputs.question.casefold()]
        return [phrase(language, "unexplained", names=", ".join(unknown))] if unknown else []
    if not isinstance(base, str) or not answer.focus:
        return []
    explained = " ".join([inputs.question, read_reference_text(inputs) or ""]).casefold()
    names = [name.replace("_", " ") for name in (*(part.value for part in answer.focus), base) if isinstance(name, str)]
    unknown = [name for name in dict.fromkeys(names) if len(name.split()) > 1 and name.casefold() not in explained]
    return [phrase(language, "unexplained", names=", ".join(unknown))] if unknown else []


def build_deck(inputs, question, profile, analysis, figure_plan, diagrams, llm=None, *, report=None) -> DeckSpec:
    """Pass a StoryReport to collect the export inputs, verification evidence and decisions."""
    report = report if report is not None else StoryReport()
    lang, ledger = inputs.language, figure_plan.ledger
    fixed = partial(config.phrase, lang, "deck")
    tr = partial(phrase, lang)
    _state_slopes(ledger)
    _state_quantities(ledger, question, figure_plan, profile)
    state_ranks(figure_plan)
    story = plan_story(inputs, question, analysis, figure_plan)
    figure_plan = story.figures             # what follows draws and writes the published pictures only
    if story.conclusion:
        _, fault = decision_purpose(next((sq for sq in question.sub_questions if sq.id == story.conclusion.section_id), None), lang)
        if fault:
            report.issues.append(f"The closing slide leaves out what the answer to {story.conclusion.section_id} is for: {fault}")
    answer = ledger.get(story.conclusion.fact_ids[0]) if story.conclusion else None
    net_flows = _state_net_flows(ledger, figure_plan)
    for fact in ledger.facts:
        fact.value.display_decimals, fact.value.unit = display(fact, lang)
    _unit_counts(ledger)
    _state_goal(ledger)
    _fit_waterfalls(figure_plan, lang)
    declared = [*_declared_names(inputs, ledger), *_open_names(figure_plan, question, lang)]
    report.names = [*declared, *column_names(profile)]
    report.prepare(figure_plan, diagrams, inputs, profile)
    report.omitted.extend(f"{x.exhibit_id}: {x.reason}" for x in figure_plan.without_chart if x.placement == "body")
    groups, appendix = defaultdict(list), []
    requests = {"conclusion": answer} if answer else {}
    for f in figure_plan.figures:
        if f.spec.id not in report.tables:
            continue
        if f.placement == "body":
            groups[next(iter(f.sub_question_ids), None)].append(f)
        else:
            appendix.append(f)
        requests[f"title/{f.spec.id}"] = ledger.get(f.title_fact_id)
        if layout_for(f, figure_plan) != "appendix":
            for fid in f.annotation_fact_ids:
                requests[f"note/{f.spec.id}/{fid}"] = ledger.get(fid)
    bound = {}
    # A total gap names its largest part in the title of the summary: the question asks how much, and where.
    lead = [ledger.get(fid) for fid in story.support_ids[:1]] if answer and claim_kind(answer) == "gap" else []
    if figure_plan.answer is not None:      # so does an answer of several facts
        lead = [ledger.get(fid) for fid in figure_plan.answer.main.fact_ids[1:]] or lead
    printed = {key: report.printed_text(key.removeprefix("title/"), lang) for key, fact in requests.items()
               if key.startswith("title/") and (share_counts(fact) or share_amounts(fact, ledger) or fact.params.keys() & {"first_window", "span_from"})}
    claims = write_claims(requests, lang, question, llm, report.paths, report.issues, ledger=ledger, bound=bound,
                          leads={"conclusion": lead}, printed=printed)
    totals = {}                             # picture -> its total, which moves below the net flow in the title
    for name, facts in net_flows.items():
        key = f"title/{name}"
        if key in claims and (titled := _net_flow_title(facts, lang)):
            totals[name] = bound[key].plain if key in bound else claims[key]
            claims[key], spans = titled
            bound[key] = Bound(spans, totals[name])
            report.paths.append(f"{key} ({facts[0].id}): net flow, the total below it")
    # Only the title of a slide states several facts. Cards, rows and points keep one number and its fact each.
    single = {**claims, **{key: found.plain for key, found in bound.items()}}
    report.issues.extend(_unexplained(answer, inputs, lang))
    label = label_for(answer, question) if answer else question.measures[0].field.replace("_", " ")
    cover = ascii_minus(inputs.question.strip().rstrip("."))
    if problems(cover, ledger, profile, names=report.names) or title_errors(cover, lang, claim=False):
        key = "cover_" + question.question_type
        cover = tr(key if key in pack(lang)["templates"] else "cover", label=label)
    # The name with its sheet ("ops.xlsx [sheet: Finance]"), unless it holds a number that no fact supports or the mark
    # that separates the parts of the source line.
    source = next((name for name in (profile.source, inputs.data_path.name)
                   if name and " · " not in name and not problems(name, ledger, profile)), tr("source"))
    period = _period(profile, fixed)
    subtitle = f"{period} · {source}" if period else source
    if subtitle and not problems(subtitle, ledger, profile):
        deck = [slides.cover_slide("S01", cover, subtitle=subtitle)]
    else:
        deck = [slides.cover_slide("S01", cover)]

    def add(layout, title, *, points=None, point_ids=None, note_ids=None, **kwargs):
        page = len(deck) + 1
        slide = slides.content_slide(f"S{page:02d}", layout, lang, title=title, page=page,
                                     points=points, **kwargs)
        for e in slide.elements:
            if isinstance(e, TextElement):
                if e.id == "body":
                    e.fact_ids = point_ids or []
                    if layout == "next_steps" and point_ids:
                        e.role = "action"       # numbers from these facts only, as in the decision panel
                if e.id == "annotation":
                    e.fact_ids = note_ids or []
        if points and not slides.fit_body(slide, lang) and len(points) > 1:
            # Reflow to another slide without dropping a check or shrinking past the theme floor.
            if layout == "checks":
                add(layout, title, points=points[:-1], **kwargs)
                add("checks_text", title, points=points[-1:])
                return
            if layout in ("limits", "next_steps", "checks_text"):
                middle = len(points) // 2
                ids = point_ids if layout == "next_steps" else None
                add(layout, title, points=points[:middle], point_ids=ids)
                add(layout, title, points=points[middle:], point_ids=ids)
                return
        if kwargs.get("notes"):
            slides.fit_annotation(slide, lang)
        deck.append(slide)
        return slide

    def pages(layout, title, points, ids=None):
        count = config.load_limits()["bullets"]["max_items"]
        remaining = len(points)
        while remaining:
            page_count = (remaining + count - 1) // count
            take = (remaining + page_count - 1) // page_count
            add(layout, title, points=points[:take], point_ids=ids)
            points, remaining = points[take:], remaining - take

    def decide(limits, actions):
        """One slide with a panel of actions and a panel of limits. What finds no room follows on slides of its own.
        The panel carries the facts its actions state, so a number of another fact cannot stand in for theirs."""
        words = partial(config.phrase, lang, "decision_and_limits")
        texts = [text for text, *_ in actions]
        given = [MINIMUM_EFFECT] if any(f.id == MINIMUM_EFFECT for f in ledger.facts) else []
        stated = list(dict.fromkeys([*(fid for _, *ids in actions for fid in ids if fid), *given]))
        note = story.conclusion.decision_note if story.conclusion else ""
        if note and len(texts) < config.load_limits()["bullets"]["max_items"]:
            _, fits = slides.decision_slide("S00", lang, title=words("title"), page=1, decision=slides.Points(
                words("decision"), [*texts, note]), limits=slides.Points(words("limits"), limits))
            texts = [*texts, note] if fits else texts       # the actions matter more than what they are for
        for count in range(config.load_limits()["bullets"]["max_items"], 0, -1):
            page = len(deck) + 1
            slide, fits = slides.decision_slide(
                f"S{page:02d}", lang, title=words("title"), page=page,
                decision=slides.Points(words("decision"), texts[:count], stated),
                limits=slides.Points(words("limits"), limits[:count]))
            if fits:
                break
        deck.append(slide)
        pages("limits", fixed("limits"), limits[count:])
        pages("next_steps", fixed("next_steps"), texts[count:], stated)

    def tabulate(rows):
        words = partial(config.phrase, lang, "methods_table")
        while rows:
            page = len(deck) + 1
            slide, placed = slides.methods_slide(f"S{page:02d}", lang, title=words("title"), page=page,
                                                 header=(words("method"), words("purpose"), words("status")), rows=rows)
            deck.append(slide)
            rows = rows[placed:]

    limits = _limits(inputs, question, analysis, ledger, figure_plan, answer, profile, report.tables, report.names)
    actions = _actions(answer, question, profile, ledger, inputs, figure_plan)
    methods = _methods(analysis, ledger, profile, lang)
    registry = load_selection_rules().registry
    key_requested = rules()["key_figure"] in {registry.get(chart).id for chart in inputs.requested_charts}

    if answer:
        title = claims["conclusion"]
        if (kind := match_rule("definitions", answer.definition)) in ("hazard", "hazard_change"):
            v, same = answer.value, 1 if kind == "hazard" else 0        # the value at which both groups fare alike
            direction = "uncertain"
            if v.ci_high is not None and v.ci_high < same:
                direction = "longer"
            elif v.ci_low is not None and v.ci_low > same:
                direction = "shorter"
            title = template(answer, lang, question, key=direction + ("" if kind == "hazard" else "_change"))
            report.paths.append(f"conclusion: survival comparison ({direction})")
        if match_rule("definitions", answer.definition) == "overall_index" and any(
                match_rule("shorten", s) == "stability" for s in answer.limitations):
            title = template(answer, lang, question, key="unstable")
            report.paths.append("conclusion: template with failed stability check")
        if figure_plan.answer is not None and not figure_plan.answer.main.fact_ids:
            # The nearest result stands below. As a title it would pass for the answer.
            left = open_words(figure_plan, ledger, profile, report.names, lang)
            title = tr("not_answered", missing=left)
            title = title if left and not title_errors(title, lang, claim=False) else tr("unavailable")
            report.paths.append("conclusion: no fact answers the question")
        if key_requested:       # the single number as a picture is drawn only for those who ask for it by name
            key = report.key_picture(answer, ledger, profile, lang, f"S{len(deck)+1:02d}")
            supports = [_capability(answer, ledger, lang)]
            if answer.value.ci_low is not None:
                supports.append((interval(answer, lang), answer.id))
            supports += [(with_interval(claim, fact, lang, question), fact.id)
                         for claim, fact in _supporting(answer, story, single, question, lang)]
            supports = [s for s in supports if s] or [(tr("scope"), answer.id)]
            supports = supports[:config.load_limits()["conclusion"]["max_points"]]
            add("conclusion_with_figure" if key else "conclusion", title, figure_id=key,
                fact_ids=[answer.id], points=[s for s, _ in supports], point_ids=[fid for _, fid in supports])
        else:
            metrics, rows = _executive(answer, story, single, question, profile, lang, limits, actions)
            sample = ledger.get("@rows_analysed")
            scope = " · ".join(filter(None, (period, config.phrase(lang, "summary", "rows_analyzed", n=number(sample)))))
            one_line = slides.title_fits_one_line(title, lang)
            deck.append(slides.executive_slide(
                f"S{len(deck)+1:02d}", lang, title=title, page=len(deck) + 1, metrics=metrics, takeaways=rows,
                fact_ids=[answer.id], subtitle=scope if one_line else None, subtitle_fact_ids=[sample.id],
                source=source if one_line else f"{source} · {scope}"))
    else:
        add("conclusion", tr("unavailable"), points=[tr("scope")])

    flow = next((s.id for s in report.scenes if s.template == "count_flow"), None)
    checks, details = _checks(question, profile, ledger, lang, report, answer,
                              _blank_categories(question, figure_plan, profile, ledger, lang, report.tables))
    first_check = len(deck)
    # One or two methods are named in the source line here. More, or longer ones, get the table in the appendix.
    names = " · ".join(dict.fromkeys(purpose for _, purpose, _ in methods)) or tr("method")
    footer = f"{source} · {fixed('method')}: {names}"
    folded = len(methods) < 3 and slides.fits_one_line(
        "source", config.slot("checks", "source"), fixed("source", source=footer), lang)
    add("checks" if flow else "checks_text", config.phrase(lang, "checks_slide", "title"), figure_id=flow, points=checks,
        source=footer if folded else source)
    deck[first_check].notes = details

    previous_titles = set()
    stated = [ledger.get(f.title_fact_id) for f in figure_plan.figures if f.spec.id in report.tables]

    def evidence(f):
        fact = ledger.get(f.title_fact_id)
        title = _chart_title(f, fact, question, lang, claims[f"title/{f.spec.id}"], previous_titles)
        layout = layout_for(f, figure_plan)
        # A slide of a few marks sets one more number large. Its words count toward the text beside the picture.
        focus_id = focus_fact_id(f, figure_plan) if layout == "evidence_focus" else None
        focus = focused = None
        if focus_id:
            number_fact = ledger.get(focus_id)
            focused = focus_id == fact.id
            words = single.get(f"title/{f.spec.id}", title) if focused else template(number_fact, lang, question)
            focus = _metric(words, number_fact, question, lang, ledger=ledger)
            if focused:         # the title already says what the number is compared with
                focus.context = [interval(fact, lang)]
            while len(focus.context) > 1 and not _within_budget(lang, title, focus.name, focus.value, *focus.context):
                focus.context.pop(0)
        aside = [focus.name, focus.value, " · ".join(focus.context)] if focus else []
        noted = "annotation" in config.load_layouts()["layouts"][layout]["slots"]
        moved = _focus_change(f, answer, figure_plan, question, lang)
        lines, ids = _notes(f, figure_plan, claims, lang, " ".join([title, *aside]), focus_id, question, moved) if noted else ([], [])
        message = story.message(f.spec.id)
        # Without a note, or without room in it, the reason goes where the cue from one picture to the next stands, else below.
        bridge = moved[0][-1] if moved and not set(moved[0]) & set(lines) else message.bridge if message else ""
        careful = cautions(fact, ledger, profile, stated, lang)
        left_out = rows_without_category(fact, ledger, profile)
        if left_out:
            careful.append(tr("no_category", field=local_label(fact.breakdown.replace("_", " "), lang), value=number(left_out)))
        if named := _unnamed(title, fact, lang):
            careful.append(named)
        units = _unit_line(fact, ledger, lang)
        if units:
            careful.append(units[0])
            if fact.value.unit in ("%", "pp"):      # a mean of shares is not the share of all records
                careful.append(tr("pair_equal_weight"))
        unclassified = _unclassified(fact, ledger, profile)
        careful += [tr("no_category", field=local_label(field.replace("_", " "), lang), value=number(rows, lang)) for field, rows in unclassified]
        if claim_kind(fact) == "subgroup_count" and (minus := subtraction(fact, lang)) and not any(minus in line for line in lines):
            careful.append(tr("differences_are", minus=minus))
        # Both sides of a date have their own interval, and one of several pairs has its own spread.
        sides = [ledger.get(fid) for fid in ids if claim_kind(ledger.get(fid)) == "stretch_trend"]
        beside = [_named_interval(side, lang) for side in sides]
        if focused and claim_kind(fact) == "pair_difference":      # it stays with the picture where the large number goes
            beside.append(_named_interval(fact, lang))
        spreads = _spreads(fact, ledger)
        beside += [slope_line(ledger.get(fid), lang) for fid in ids if claim_kind(ledger.get(fid)) == "correlation_slope"
                   and (text := interval(ledger.get(fid), lang, with_unit=False)) and not any(text in line for line in lines)]
        if spreads:
            beside.append(tr("unequal_spread", other=number(spreads[0], lang).removesuffix(spreads[0].value.unit).strip(), baseline=number(spreads[1], lang)))
        careful = [text for text in careful if not any(text in line for line in lines)]
        # A picture of the subgroups shows all of them, also when its title is about one.
        subgroups = next((f for f in ledger.facts if fact.subspace and f.method_id == fact.method_id and f.measure == fact.measure and claim_kind(f) == "subgroup_count"), fact)
        sample = sample_fact(subgroups, ledger)
        counted = _sample_words(sample, ledger, lang) if sample and not sides else ""
        based = basis_line(subgroups, ledger, lang) if claim_kind(subgroups) == "subgroup_count" else None
        based = None if based and foreign(based[0], lang) else based
        if based:               # how many of all rows are compared, and why not all: that holds the n as well
            counted = based[0]
        wholes = _own_wholes(f, fact, ledger, profile, lang)
        if wholes:
            counted = wholes[0]
        pair =_pair_share(answer, question, ledger) if ".gross." in fact.id and answer else None
        if pair:
            careful.append(config.phrase(lang, "summary", "pair_share", first=local_label(pair[0].focus[0].value, lang),
                                         second=local_label(pair[1].focus[0].value, lang), value=number(pair[2], lang)))
        ratio = (totals[f.spec.id], [fact]) if title == claims[f"title/{f.spec.id}"] and f.spec.id in totals else _ratio_basis(
            fact, ledger, lang, question)
        if ratio and fact.type != "F03" and states_amounts(title, ratio[1], lang):
            ratio = None
        subtitle, reading = _reading(f, fact, lang, title, [*aside, *lines], ratio[0] if ratio else bridge,
                                     careful, counted, bool(focused) or _drawn_interval(f, fact, lang))
        if ratio and ratio[0] not in (subtitle or ""):      # the numbers behind the title before how to read the picture
            if subtitle and _within_budget(lang, title, *aside, *lines, ratio[0]) and slides.fits_one_line(
                    "subtitle", config.slot("evidence", "subtitle"), ratio[0], lang):
                subtitle, reading = ratio[0], [*reading, subtitle]
            else:
                reading.insert(0, ratio[0])
        more = [*(ratio[1] if ratio else []), *(pair[2:3] if pair else []), *(ledger.get(fid) for fid in (based[1] if based else [])),
                *(wholes[1] if wholes else [])]
        above = bool(moved) and moved[0][-1] in (subtitle or "")
        below = bool(moved) and not above and not set(moved[0]) & set(lines)
        if below:
            reading.append(moved[0][-1])
        reading = [*reading, *beside]
        guide = fixed("how_to_read", text="")
        if beside:      # what the numbers are comes before how to read the picture
            reading = [part for part in reading if not part.startswith(guide)]
        if message:
            message.claim = title
        slide = add(layout, title, figure_id=f.spec.id, fact_ids=[fact.id], notes=lines, note_ids=ids, focus=focus,
                    kicker="appendix" if f.placement == "appendix" else None, subtitle=subtitle,
                    subtitle_fact_ids=list(dict.fromkeys([fact.id, *(x.id for x in (ratio[1] if ratio else [])), *(moved[1] if above else [])])),
                    source=" · ".join([source, *reading]),
                    source_fact_ids=list(dict.fromkeys([fact.id, *(f.id for f in (sample, left_out, *more, *sides, *spreads, *(ledger.get(fid) for fid in ids if claim_kind(ledger.get(fid)) == "correlation_slope"), *(rows for _, rows in unclassified)) if f),
                                                         *(units[1] if units else []), *(moved[1] if below else [])])),
                    sub_question_id=next(iter(f.sub_question_ids), None))
        slide.fact_ids = list(dict.fromkeys([fact.id, *([focus_id] if focus_id else []), *ids]))
        if f.placement == "appendix":
            slide.kind = "appendix"
        slide.notes = f.spec.how_to_read or ""
        if slide.notes:
            fallback = _chart_guide(f.spec, lang) if lang == "ko" else slide.notes
            slide.notes = _table_guide(f, fact, lang) or fallback
        report.decisions.records.append(f.record.model_copy(update={"slide_id": slide.id}))

    for group in groups.values():
        for f in group:
            evidence(f)
    for scene in report.scenes:
        if scene.id != flow:
            add("evidence_wide", tr("driver" if scene.template == "driver_tree" else "diagram"),
                source=inputs.reference_text_path.name if inputs.reference_text_path and scene.template != "driver_tree"
                else source, figure_id=scene.id)
    steps = _name_leading_group(actions, answer, ledger, lang)
    decide(limits, steps)
    for f in appendix:
        evidence(f)
    # An absorbed chart was chosen too: it stays in the decision log, on the slide of the chart that shows its message.
    slide_of = {record.chart_id: record.slide_id for record in report.decisions.records}
    report.decisions.records.extend(f.record.model_copy(update={"slide_id": slide_of[f.record.merged_into]})
                                    for f in story.absorbed if f.record.merged_into in slide_of)
    if not folded:
        tabulate([*methods, *_basis_rows(question, analysis, figure_plan, ledger, inputs, answer, report.tables)])
    _bind_titles(deck, claims, bound, ledger, profile, lang, report.names)
    _bind_falls(deck, [*actions, *steps], ledger, lang)
    result = DeckSpec(language=lang, title=cover, slides=deck, names=declared)
    check_numbers(result, ledger, profile, report.audit)
    for slide in deck:
        slides.settle_header(slide, lang)      # a repaired title can need the subtitle's room
    for slide in deck:
        for e in slide.elements:
            if isinstance(e, TextElement) and e.role not in ("page_number", "source"):
                for line in e.text.splitlines():
                    origin = next((key for key, claim in claims.items() if line.startswith(claim)), "template")
                    if e.role == "cover_title" and line == inputs.question:
                        origin = "input question"
                    report.paths.append(f"{slide.id}/{e.id} ({origin}) — {line}")
    return result
