"""Method selection: the decision table (registry/methods/decision_table.yaml) applied to
each sub-question and measure. Research doc 18, section 8.2 steps 2 and 3.

Nothing here knows a method by name. A row fires when its `when` conditions hold;
what fired, and why a sub-question got no method, is kept for the decision record.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..specs import SubQuestion
from .context import DataContext, MeasureContext
from .registry import DecisionRow, MethodRef, MethodRegistry, holds

# Decision-table variables that say the person declared how a measure is analysed.
DECLARED = ("paired_change", "paired_agreement", "multi_pair", "transition")


@dataclass
class PlannedRun:
    ref: MethodRef
    role: str                                 # check | main | cross_check
    measure: MeasureContext
    rows: list[str] = field(default_factory=list)            # decision rows (or diagnostics) that asked for it
    sub_questions: list[SubQuestion] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)         # for a cross-check: run ids of what it checks

    @property
    def run_id(self) -> str:
        variant = f"-{self.ref.variant}" if self.ref.variant else ""
        uses = f"@{self.ref.uses}" if self.ref.uses else ""
        return f"{self.ref.id}{variant}{uses}.{self.measure.key}"


@dataclass
class SelectionRecord:
    """What the decision table said for one sub-question and measure."""

    sub_question: str
    measure: str
    rows: list[str]                           # rows that fired
    methods: list[str]
    not_fired: list[str]                      # rows that matched the question but not the data, with the condition that failed
    not_run: list[str]                        # methods chosen but not run, with the reason


@dataclass
class Plan:
    runs: dict[str, PlannedRun]               # by run id, in the order they are run within a role
    records: list[SelectionRecord]

    def of_role(self, role: str) -> list[PlannedRun]:
        return [run for run in self.runs.values() if run.role == role]


def _failed_condition(row: DecisionRow, values: dict, registry: MethodRegistry) -> str | None:
    # A declared study owns the measure. Generic comparisons, PCA and summaries
    # otherwise compete with its primary rows or analyse repeated rows independently.
    if values["domain_design"] and not any(c.var == "domain_design" for c in row.when):
        return "a domain-specific analysis was declared"
    # The same holds for a measure declared as a pair, a family of pairs or a move between states.
    for name in DECLARED:
        if values[name] and not any(c.var == name for c in row.when):
            return f"the measure is declared for another analysis ({name})"
    for condition in row.when:
        if not holds(condition, values, registry.limits):
            shown = condition.value
            if isinstance(shown, dict):
                shown = registry.limits.get(shown["limit"])
            return f"{condition.var} {condition.op} {shown} does not hold (it is {values[condition.var]})"
    return None


def _asks_for_the_row(row: DecisionRow, values: dict, registry: MethodRegistry) -> bool:
    """Explain a miss only for the question and model design actually requested."""
    conditions = ("fact_types", "basis", "question_type", "model_tasks", "causal_design", "domain_design", *DECLARED)
    question_side = [c for c in row.when if c.var in conditions]
    return bool(question_side) and all(holds(c, values, registry.limits) for c in question_side)


def select(context: DataContext, registry: MethodRegistry) -> Plan:
    plan = Plan(runs={}, records=[])
    role_rank = {"check": 0, "main": 1, "cross_check": 2}

    def add(ref: MethodRef, role: str, measure: MeasureContext, row_id: str, sub_question: SubQuestion,
            parent: str | None, record: SelectionRecord) -> str | None:
        if ref.needs:
            record.not_run.append(f"{ref.key} ({row_id}): needs {ref.needs}")
            return None
        if not registry.is_implemented(ref):
            record.not_run.append(f"{ref.key} ({row_id}): not implemented yet")
            return None
        run = PlannedRun(ref=ref, role=role, measure=measure)
        known = plan.runs.setdefault(run.run_id, run)
        if role_rank[role] < role_rank[known.role]:
            known.role = role                              # a method that is also a main method runs as one
        if row_id not in known.rows:
            known.rows.append(row_id)
        if sub_question.id not in [sq.id for sq in known.sub_questions]:
            known.sub_questions.append(sub_question)
        if parent and parent not in known.parents and parent != known.run_id:
            known.parents.append(parent)
        if ref.key not in record.methods:
            record.methods.append(ref.key)
        return known.run_id

    for measure in context.measures:
        for sub_question in context.spec.sub_questions:
            if not measure.answers_for(sub_question.measures):
                continue
            values = context.variables(sub_question, measure)
            record = SelectionRecord(sub_question=sub_question.id, measure=measure.key, rows=[], methods=[],
                                     not_fired=[], not_run=[])
            for table in registry.decision.tables:
                primary = None
                for row in registry.decision.rows_of(table.id):
                    if not row.auto:
                        continue
                    failed = _failed_condition(row, values, registry)
                    if row.kind == "primary" and primary:
                        if failed is None:
                            record.not_fired.append(f"{row.id}: {primary} takes precedence in table {table.id}")
                        continue
                    if failed is not None:
                        if _asks_for_the_row(row, values, registry):
                            record.not_fired.append(f"{row.id}: {failed}")
                        continue
                    if row.kind == "primary":
                        primary = row.id
                    record.rows.append(row.id)
                    for ref in row.checks:
                        add(ref, "check", measure, row.id, sub_question, None, record)
                    last_main = None
                    for ref in row.methods:
                        if all(holds(c, values, registry.limits) for c in ref.when):
                            last_main = add(ref, "main", measure, row.id, sub_question, None, record) or last_main
                    for ref in row.cross_checks:
                        if last_main is None:
                            record.not_run.append(f"{ref.key} ({row.id}): the method it would cross-check did not run")
                        elif all(holds(c, values, registry.limits) for c in ref.when):
                            add(ref, "cross_check", measure, row.id, sub_question, last_main, record)
                        else:
                            record.not_run.append(f"{ref.key} ({row.id}): its condition does not hold for this data")
            plan.records.append(record)
    if any(measure.declared for measure in context.measures):
        # Pairs and moves split one question over several measures: an answer by any of them is an answer.
        answered = {record.sub_question for record in plan.records if record.methods}
        plan.records = [r for r in plan.records if r.methods or r.sub_question not in answered]
    # A sub-question limited to measures nothing holds still gets its record, so it is reported as unanswered.
    known = {record.sub_question for record in plan.records}
    for sub_question in context.spec.sub_questions:
        if sub_question.id not in known:
            plan.records.append(SelectionRecord(
                sub_question=sub_question.id, measure=", ".join(sub_question.measures), rows=[], methods=[],
                not_fired=["no analysed measure is among those the sub-question names"], not_run=[]))
    return plan
