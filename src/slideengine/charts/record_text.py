"""The decision log as text a person reads: one paragraph per chart (`record/decisions.md`).

The sentences are built from the record itself and from the rule texts in the registry files
(research doc 16 section 6.2: the record is a by-product of the decision, not a generated explanation).
"""

from __future__ import annotations

from ..specs.record import ChartDecisionRecord, DecisionLog
from .rules_extra import SelectionRules, load_selection_rules

_SHOWN = ("n_rows", "n_categories", "category_type", "n_series", "n_measures", "n_time_points", "regular_interval",
          "n_groups", "obs_per_group", "has_negative", "sums_to_whole", "has_interval", "has_target", "audience", "read_mode")


def _name(rules: SelectionRules, registry_id: str) -> str:
    item = rules.registry.get(registry_id)
    return f"{item.name_en} ({item.id}, {item.aliases[0]})"


_GUIDE = {"slide": "on the slide", "notes": "in the speaker notes only, not on the slide", "none": "not shown"}


def _on_the_slide(snapshot: dict) -> list[str]:
    """What the finished slide has of the planned notes and the planned reading guide (story/planner.py `settle_records`)."""
    shown, left_out = snapshot.get("annotations_shown", []), snapshot.get("annotations_not_shown", [])
    parts = [f"{label}: {', '.join(ids)}" for label, ids in (("shown", shown), ("planned, not shown", left_out)) if ids]
    lines = [f"Annotations on the finished slide: {'; '.join(parts)}."] if parts else []
    if guide := snapshot.get("guide_shown"):
        lines.append(f"How-to-read note: {_GUIDE[guide]}.")
    return lines


def _paragraph(record: ChartDecisionRecord, rules: SelectionRules) -> str:
    points = {point.name: point for point in record.points}
    path = {"method": f"method path (standard chart of {record.method_id})", "intent": "intent path (decision table)",
            "requested": "asked for by name"}[record.path]
    data = ", ".join(f"{name}={record.profile_snapshot[name]}" for name in _SHOWN if name in record.profile_snapshot)
    fired = "; ".join(f"{rule}: {rules.rule_text(rule)}" for rule in record.decisive_rules)
    others = [c for c in record.candidates if c.rank != 1]
    passed = [f"{_name(rules, c.registry_id)} ranked {c.rank}" for c in sorted(
        (c for c in others if c.passed_hard_rules), key=lambda c: (c.rank or 0, c.registry_id))]
    removed = [f"{_name(rules, c.registry_id)} removed by {c.removed_by} ({rules.rule_text(c.removed_by)})"
               for c in others if not c.passed_hard_rules]
    lost = "; ".join(passed + removed) or "none"
    settled = _on_the_slide(record.profile_snapshot)
    sentences = [
        f"**{record.slide_id} / {record.chart_id}: {_name(rules, record.chosen)}.**",
        f"Why this chart: {points['chart'].reason}.",
        f"Read intent: {record.intent}, read mode {record.read_mode}"
        + (f", for sub-question {record.sub_question_id}" if record.sub_question_id else "")
        + (f" (question words: \"{record.question_span}\")" if record.question_span else "")
        + f"; title fact {record.fact_id}; {path}.",
        f"Data conditions: {data}.",
        f"Rules that decided: {fired}.",
        f"Other candidates: {lost}.",
        f"Transform: {points['transform'].chosen} ({points['transform'].reason}) [{', '.join(points['transform'].rules)}].",
        f"Arrangement: {points['arrangement'].chosen} ({points['arrangement'].reason})"
        + (f" [{', '.join(points['arrangement'].rules)}]." if points['arrangement'].rules else "."),
        f"Emphasis: {points['emphasis'].chosen} ({points['emphasis'].reason}) [{', '.join(points['emphasis'].rules)}].",
        f"Title and annotations{' planned' if settled else ''}: {points['title_annotation'].chosen} "
        f"({points['title_annotation'].reason}) [{', '.join(points['title_annotation'].rules)}].",
        *settled,
    ]
    if record.merged_into:
        sentences.append(f"Selected but not drawn: {record.merged_into} on this slide shows its message "
                         f"({record.profile_snapshot['merge_reason']}).")
    for change in record.complexity_adjustments:
        sentences.append(f"Audience: {change.dial} changed from {change.changed_from} to {change.changed_to} ({change.because}).")
    return " ".join(sentences)


def decisions_markdown(log: DecisionLog, title: str = "Chart decisions") -> str:
    """One paragraph per chart: why this chart, read intent, data conditions, rules that fired, candidates that
    lost and why, and the five decision points."""
    rules = load_selection_rules()
    lines = [f"# {title}", "",
             "One paragraph per chart, in deck order. Rule ids refer to the files in `slideengine/registry/charts/` "
             "(decision rows A1 to K2, hard rules HR, deck rules DK, selection rules).", ""]
    for record in log.records:
        lines += [_paragraph(record, rules), ""]
    return "\n".join(lines)
