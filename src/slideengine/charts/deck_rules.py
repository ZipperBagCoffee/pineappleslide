"""Deck-level rules: what one chart decision takes from the others.

Research doc 16 section 5.4 and doc 17 section 7.2; the rules and their sources are in
`registry/charts/deck_rules.yaml`. Built here:

  DK-1  same kind of comparison, same form      applied while a chart is chosen (select.py keeps the anchors)
  DK-2  same measure, same value-axis range     sets the shared range and writes it into the record
  DK-4  the accent colour keeps its meaning     an item emphasised once stays emphasised where each item has its own
                                                colour; elsewhere, and for a change of subject, the chart is flagged
  DK-8  one change at a time between two charts  counts what changes and flags two or more

A rule that changes a decision says so in that chart's record (rule id in the point it touched).
A rule that only flags leaves the decision as it is and adds a note for the story stage.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..specs import Fact
from ..specs.record import ChartDecisionRecord, DecisionPoint
from .rules_extra import SelectionRules
from .select import ChartDecision


def _with_point(record: ChartDecisionRecord, name: str, *, rule: str, note: str, chosen: str | None = None) -> ChartDecisionRecord:
    points = []
    for point in record.points:
        if point.name == name:
            point = DecisionPoint(name=name, chosen=chosen if chosen is not None else point.chosen,
                                  reason=f"{point.reason}; {rule}: {note}", rules=[*point.rules, rule])
        points.append(point)
    return record.model_copy(update={"points": points})


def _value_range(decision: ChartDecision) -> tuple[float, float] | None:
    """Smallest and largest number among the quantity columns the chart's fields name (value, bounds, references).
    Columns a drawing function reads from the table without a field (for example the history next to a forecast)
    are not covered: the range is the least the value axis must span, not a limit to cut the axis at."""
    if decision.value_column is None:
        return None
    columns = [c for c in dict.fromkeys(decision.spec.fields.values())
               if c in decision.table.columns and pd.api.types.is_numeric_dtype(decision.table[c])
               and not pd.api.types.is_bool_dtype(decision.table[c])
               and decision.shape.get("category_type") is not None and c != _axis_column(decision)]
    values = pd.concat([pd.to_numeric(decision.table[c], errors="coerce") for c in columns]).dropna() if columns else pd.Series(dtype=float)
    return (float(values.min()), float(values.max())) if len(values) else None


def _axis_column(decision: ChartDecision) -> str | None:
    """A numeric column that serves as the category axis (subgroup numbers, durations) is not a plotted value."""
    labels = [c for c in decision.spec.fields.values() if c in decision.table.columns
              and decision.table[c].nunique() == len(decision.table) and c != decision.value_column
              and pd.api.types.is_integer_dtype(decision.table[c])]
    return labels[0] if labels else None


# Charts whose drawing function gives every emphasised group the same accent: the groups are bands, or dots picked out
# of a gray cloud. tests/engine/test_d21_focus.py compares this with what the functions draw.
GROUPS_SHARE_ACCENT = frozenset({"box", "bubble", "scatter", "strip", "symbol_map"})


def _told_apart_by_color(decision: ChartDecision) -> set[str]:
    """The items of a chart that each have a color of their own: lines, stacked parts, overlaid curves. Items that are
    places on an axis or panels share one accent, so a second one in it would read as a second subject of the chart."""
    spec = decision.spec
    roles = ["color"]
    if not (spec.draw_function == "radar" and spec.options.get("small_multiples")):
        roles.append("series")
    if spec.draw_function not in GROUPS_SHARE_ACCENT:
        roles.append("group")
    columns = [spec.fields.get(role) for role in roles]
    return {str(v) for column in columns if column in decision.table.columns
            and not pd.api.types.is_numeric_dtype(decision.table[column]) for v in decision.table[column].dropna().unique()}


def _axis_key(decision: ChartDecision, lead: Fact) -> tuple[Any, ...]:
    """Charts with the same key plot the same quantity on the value axis: the same measure in the same form and
    unit, split the same way. A total per month and a total per region of one measure are different quantities
    (one mark stands for something else), so the kind of category axis and what it splits by are part of the key."""
    split = sorted(column for role, column in decision.spec.fields.items()
                   if column != decision.value_column and not pd.api.types.is_numeric_dtype(decision.table[column]))
    return (lead.measure, decision.spec.transform, decision.spec.options.get("value_unit", ""),
            decision.shape.get("category_type"), lead.breakdown or "", tuple(split))


def apply_deck_rules(decisions: list[ChartDecision], leads: dict[str, Fact], rules: SelectionRules) -> tuple[dict[str, tuple[float, float]], list[str]]:
    """Apply DK-2, DK-4 and DK-8 to the body charts, in deck order. Changes `decisions` in place (records, emphasis,
    flags) and returns (chart id -> shared value-axis range, notes for the story stage)."""
    notes: list[str] = []
    ranges: dict[str, tuple[float, float]] = {}

    # DK-2: one value-axis range for charts of the same quantity.
    groups: dict[tuple[Any, ...], list[ChartDecision]] = {}
    for decision in decisions:
        if _value_range(decision) is not None:
            groups.setdefault(_axis_key(decision, leads[decision.spec.id]), []).append(decision)
    for key, members in groups.items():
        if len(members) < 2:
            continue
        whole = [m for m in members if not leads[m.spec.id].subspace]
        narrow = [m for m in members if leads[m.spec.id].subspace]
        if len(whole) >= 2:
            low = min(_value_range(m)[0] for m in whole)
            high = max(_value_range(m)[1] for m in whole)
            ids = ", ".join(m.spec.id for m in whole)
            for member in whole:
                ranges[member.spec.id] = (low, high)
                member.record = _with_point(member.record, "arrangement", rule="DK-2",
                                            note=f"value axis shared with {ids}: {low:g} to {high:g}")
        for member in narrow:
            member.record = _with_point(member.record, "arrangement", rule="DK-2",
                                        note="exception recorded: this chart shows a narrower scope than the other charts "
                                             "of the measure, so it keeps its own value-axis range")

    # DK-4: an emphasised item keeps its emphasis where it has a color of its own beside the chart's subject; otherwise a
    # different emphasised item of the same field is a change of subject.
    limit = rules.emphasis_max
    seen: dict[str, tuple[str, list[str]]] = {}          # field -> (chart id, emphasised labels) since the last change
    for decision in decisions:
        lead = leads[decision.spec.id]
        fields = [f.field for f in [*lead.focus, *lead.subspace]]
        targets = list(decision.spec.emphasis.targets)
        for field_name in dict.fromkeys(fields):
            if field_name in seen and targets:
                first_chart, earlier = seen[field_name]
                labels = _told_apart_by_color(decision)
                kept = [label for label in earlier if label in labels and label not in targets]
                if kept and len(targets) + len(kept) <= limit:
                    targets = targets + kept
                    decision.spec = decision.spec.model_copy(update={
                        "emphasis": decision.spec.emphasis.model_copy(update={"targets": targets})})
                    decision.record = _with_point(decision.record, "emphasis", rule="DK-4", chosen=", ".join(targets),
                                                  note=f"{', '.join(kept)} stays emphasised as on {first_chart}")
                elif set(targets) != set(earlier):
                    decision.flags.append("DK-4")
                    decision.record = _with_point(decision.record, "emphasis", rule="DK-4",
                                                  note=f"the accent moves from {', '.join(earlier)} (on {first_chart}) to "
                                                       f"{', '.join(targets)}: the text must say that the subject changes")
                    notes.append(f"{decision.spec.id}: DK-4, the emphasised {field_name} changes from {', '.join(earlier)} "
                                 f"to {', '.join(targets)}")
                    seen[field_name] = (decision.spec.id, targets)      # the next chart is read after this one
            if targets and field_name not in seen:
                seen[field_name] = (decision.spec.id, targets)

    # DK-8: count what changes from one chart to the next.
    rule = rules.deck["DK-8"]
    most = rule.max_changes["value"]
    for before, after in zip(decisions, decisions[1:]):
        a, b = leads[before.spec.id], leads[after.spec.id]
        compared = {
            "measure": (a.measure, b.measure),
            "breakdown": (a.breakdown or "", b.breakdown or ""),
            "transform": (before.spec.transform, after.spec.transform),
            "chart": (before.spec.registry_id, after.spec.registry_id),
        }
        changed = [name for name in rule.counted if compared[name][0] != compared[name][1]]
        if len(changed) > most:
            after.flags.append("DK-8")
            after.record = _with_point(after.record, "title_annotation", rule="DK-8",
                                       note=f"{len(changed)} things change from {before.spec.id} ({', '.join(changed)}): "
                                            "the story needs a bridging sentence or slide here")
            notes.append(f"{after.spec.id}: DK-8, {', '.join(changed)} change from {before.spec.id}")
    return ranges, notes
