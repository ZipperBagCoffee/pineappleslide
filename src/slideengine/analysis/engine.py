"""Stage 3: analysis. Decision table -> run -> premise diagnostics -> fact ledger.

    run_analysis(frame, profile, question_spec, inputs) -> AnalysisOutput

The engine picks methods from the decision table, runs them, lets each premise
diagnostic add a cross-check and a limit sentence (it never swaps the main method),
compares every cross-check with what it checks and writes every number into the
fact ledger with its definition, interval, sample size, method and the function that
computed it.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..specs import DataProfile, Fact, FactLedger, FactValue, QualityCheck, QuestionSpec, RunInputs, SpecError
from ..specs.question import FieldValue
from ..units import uncertainty_decimals
from .base import FactDraft, MethodOutput, MethodTask, NotApplicable, attention, passed
from .context import DataContext, build_context
from .registry import ChartLink, Diagnostic, MethodRegistry, holds, load_method_registry
from .select import PlannedRun, SelectionRecord, select


@dataclass
class DiagnosticOutcome:
    id: str
    premise: str
    triggered: bool
    limitation: str | None                    # the limit sentence, when triggered
    added_runs: list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    """One method run: what it answers, why it ran, its facts and the tables its standard charts take."""

    id: str
    method_id: str
    variant: str | None
    role: str                                 # check | main | cross_check
    measure: str
    answers: list[str]                        # sub-question ids
    selected_by: list[str]                    # decision row ids or diagnostic ids that fired
    reason: str
    fact_ids: list[str]
    tables: dict[str, pd.DataFrame]
    charts: list[ChartLink]                   # standard output charts: chart id, table, chart role -> column
    exclusions: dict[str, int] = field(default_factory=dict)
    diagnostics: list[DiagnosticOutcome] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    cross_check_of: list[str] = field(default_factory=list)      # ids of the results this one cross-checks
    agreement: dict[str, dict[str, str]] = field(default_factory=dict)   # checked result id -> verdict and basis
    headline_ids: list[str] = field(default_factory=list)        # the facts that state its result, where the method marks them


@dataclass
class AnalysisOutput:
    ledger: FactLedger
    results: list[AnalysisResult]
    selection: list[SelectionRecord]          # per sub-question and measure: rows fired, and why not
    not_run: list[str]                        # methods chosen but not run, with the reason

    def result(self, result_id: str) -> AnalysisResult:
        for result in self.results:
            if result.id == result_id:
                return result
        raise KeyError(f"no analysis result {result_id!r} (results: {', '.join(r.id for r in self.results)})")

    def unanswered(self) -> list[SelectionRecord]:
        """Sub-questions for which no method ran."""
        return [record for record in self.selection if not record.methods]


def run_analysis(
    frame: pd.DataFrame, profile: DataProfile, question_spec: QuestionSpec, inputs: RunInputs,
) -> AnalysisOutput:
    registry = load_method_registry()
    if not question_spec.sub_questions:
        raise SpecError("the question spec has no sub-questions; the analysis stage selects methods per sub-question")
    context = build_context(frame, profile, question_spec, inputs, registry.limits)
    if len(context.frame) < profile.n_rows:
        _state_part(profile, context.frame)
    return _Run(context, registry).run()


def _state_part(profile: DataProfile, frame: pd.DataFrame) -> None:
    """The question leaves out a part of the table: what a slide says of the rows, their dates, blanks and zeros is about the
    rows analysed. The dates of the whole table stay with its columns, where compose compares the questions of two sections."""
    profile.n_rows_analysed = len(frame)
    if profile.period():
        dates = frame[profile.time_field].dropna()
        profile.dates_analysed = (str(dates.min())[:10], str(dates.max())[:10]) if len(dates) else None
    for column in (c for c in profile.columns if c.type != "T"):
        values = frame[column.name]
        column.missing_count = int(values.isna().sum())
        if column.zero_rate is not None:
            column.zero_rate = float((values.dropna() == 0).mean()) if column.missing_count < len(values) else 0.0


class _Run:
    def __init__(self, context: DataContext, registry: MethodRegistry):
        self.context, self.registry = context, registry
        self.plan = select(context, registry)
        self.exclusions = {}
        self.outputs: dict[str, MethodOutput] = {}
        self.diagnostics: dict[str, list[DiagnosticOutcome]] = {}
        self.extra_limits: dict[str, list[str]] = {}
        self.agreement: dict[str, dict[str, dict[str, str]]] = {}
        self.trust_checks: list[QualityCheck] = []
        if context.dependence:
            self.trust_checks.append(attention("row_independence", "Independent observations", context.dependence))
        self.not_run = [note for record in self.plan.records for note in record.not_run]

    # ------------------------------------------------------------ running

    def run(self) -> AnalysisOutput:
        for role in ("check", "main"):
            for run in self.plan.of_role(role):
                self._execute(run, None)
        for run in self.plan.of_role("main"):
            if run.run_id in self.outputs:
                self._diagnose(run)
        for run in self.plan.of_role("cross_check"):
            parent = next((p for p in run.parents if p in self.outputs), None)
            if parent is None:
                self.not_run.append(f"{run.ref.key}: the result it would cross-check is missing")
            else:
                self._execute(run, self.outputs[parent])
                if run.run_id in self.outputs:
                    self._diagnose(run)
        for run in self.plan.runs.values():
            if run.run_id in self.outputs:
                for parent in run.parents:
                    if parent in self.outputs:
                        self._compare(parent, run)
        return self._assemble()

    def _execute(self, run: PlannedRun, main: MethodOutput | None) -> None:
        task = MethodTask(data=self.context, measure=run.measure, ref=run.ref, role=run.role, main=main)
        try:
            output = self.registry.function(run.ref)(task)
        except NotApplicable as exc:
            self.not_run.append(f"{run.ref.key} ({', '.join(run.rows)}): {exc}")
            return
        finally:
            for index, (reason, count) in enumerate(task.exclusions.items()):
                if count:
                    self._add_trust_checks([attention(f"excluded.{run.run_id}.{index}",
                        "Excluded observations", f"{run.run_id}: {count} excluded ({reason}).")], run)
        self.exclusions[run.run_id] = task.exclusions
        missing_periods = task.missing_periods()
        unit = self.context.row_unit and {k: v for k, v in asdict(self.context.row_unit).items() if v is not None}
        repeated = self.context.repeated_units
        if repeated and not self.context.unpaired_repeat:       # a number of rows is no number of these units in any group
            unit = None
        place = self.context.missing_place(run.measure) if any(task.exclusions.values()) else None
        for draft in output.facts:
            if unit:
                draft.params["row_unit"] = unit
            if repeated:
                draft.params["repeated_units"] = asdict(repeated)
            if place:
                draft.params["missing_in"] = place
            draft.params["exclusions"] = task.exclusions
            draft.params["dropped_missing"] = sum(n for why, n in task.exclusions.items() if why.startswith("missing "))
            if task.missing_by_group and draft.breakdown == self.context.group.column:
                draft.params.update(missing_by_group=task.missing_by_group, rows_by_group=task.rows_by_group,
                                    missing_periods=missing_periods)
        if run.role == "main" and (note := task.missing_note(place)):
            output.limitations.append(note)
        self.outputs[run.run_id] = output
        self._add_trust_checks(output.trust_checks, run)

    def _diagnose(self, run: PlannedRun) -> None:
        """Premise diagnostics of a main method: a failed one adds cross-check runs and a limit sentence."""
        output = self.outputs[run.run_id]
        for diagnostic in self.registry.diagnostics_for(run.ref):
            missing = [c.stat for c in diagnostic.trigger if c.stat not in output.stats]
            if missing:
                raise SpecError(f"diagnostic {diagnostic.id}: method {run.ref.key} does not report {', '.join(missing)}")
            if any(output.stats[c.stat] is None for c in diagnostic.trigger):
                detail = f"{diagnostic.premise} could not be checked."
                self.extra_limits.setdefault(run.run_id, []).append(detail)
                if diagnostic.trust_check:
                    text = diagnostic.trust_check
                    self._add_trust_checks([attention(text.id, text.label, detail)], run)
                continue
            triggered = all(holds(c, output.stats, self.registry.limits) for c in diagnostic.trigger)
            outcome = DiagnosticOutcome(id=diagnostic.id, premise=diagnostic.premise, triggered=triggered,
                                        limitation=diagnostic.limitation.format(**output.stats) if triggered else None)
            self._diagnostic_trust_check(diagnostic, outcome, output, run)
            if triggered:
                self.extra_limits.setdefault(run.run_id, []).append(outcome.limitation)
                for ref in diagnostic.add_methods:
                    if not all(holds(c, output.stats, self.registry.limits) for c in ref.when):
                        continue
                    added = PlannedRun(ref=ref, role="cross_check", measure=run.measure, rows=[diagnostic.id],
                                       sub_questions=list(run.sub_questions), parents=[run.run_id])
                    known = self.plan.runs.setdefault(added.run_id, added)
                    if known is not added:
                        known.rows.append(diagnostic.id)
                        known.parents.append(run.run_id)
                    outcome.added_runs.append(added.run_id)
            self.diagnostics.setdefault(run.run_id, []).append(outcome)

    def _diagnostic_trust_check(self, diagnostic: Diagnostic, outcome: DiagnosticOutcome, output: MethodOutput,
                                run: PlannedRun) -> None:
        text = diagnostic.trust_check
        if text is None:
            return
        check = (attention(text.id, text.label, outcome.limitation) if outcome.triggered
                 else passed(text.id, text.label, text.passed_detail.format(**output.stats)))
        self._add_trust_checks([check], run)

    def _add_trust_checks(self, checks: list[QualityCheck], run: PlannedRun) -> None:
        for check in checks:
            same_id = [known for known in self.trust_checks if known.id == check.id]
            if any(known.detail == check.detail for known in same_id):
                continue
            self.trust_checks.append(check.model_copy(update={"id": f"{check.id}.{run.measure.key}"}) if same_id else check)

    # ------------------------------------------------------------ cross-check agreement

    def _compare(self, parent_id: str, cross: PlannedRun) -> None:
        """Agreement of a cross-check with the result it checks (the rule is an engine proposal): agree = same
        direction, the cross-check estimate inside the main interval and the same statement about the
        no-effect value; partly = same direction only; disagree = opposite."""
        main, other = self.outputs[parent_id], self.outputs[cross.run_id]
        verdict, basis = other.verdict or _agreement(main, other)
        self.agreement.setdefault(parent_id, {})[cross.run_id] = {"verdict": verdict, "basis": basis}
        name = self.registry.get(cross.ref.id).name_en
        if verdict == "disagree":
            self.extra_limits.setdefault(parent_id, []).append(
                f"A cross-check by another method ({name}) does not support this result: {basis}. Treat it as unconfirmed.")
        elif verdict == "partly":
            self.extra_limits.setdefault(parent_id, []).append(
                f"A cross-check by another method ({name}) agrees on the direction but not on the size or certainty: {basis}.")

    # ------------------------------------------------------------ ledger

    def _assemble(self) -> AnalysisOutput:
        inputs, context = self.context.inputs, self.context
        randomized = inputs.randomized is True
        srm_failed = any(output.stats.get("srm_mismatch") == 1.0 for output in self.outputs.values())
        fact_ids: dict[str, list[str]] = {}
        headline_ids: dict[str, list[str]] = {}
        for run_id, output in self.outputs.items():
            drafts = [d for d in output.facts if _finite(d.number)]
            run = self.plan.runs[run_id]
            fact_ids[run_id] = [f"{run_id}.{d.key}" for d in drafts]
            headline_ids[run_id] = [f"{run_id}.{d.key}" for d in drafts if d.headline] or fact_ids[run_id]

        facts: list[Fact] = []
        results: list[AnalysisResult] = []
        assumptions = list(context.assumptions)
        for run_id, output in self.outputs.items():
            run = self.plan.runs[run_id]
            implementation = self.registry.get(run.ref.id).variant(run.ref.variant)
            limitations = _unique(implementation.limitations + output.limitations + self.extra_limits.get(run_id, []))
            if srm_failed:
                limitations.append("The assignment ratio check failed, so the comparison between the groups cannot be trusted.")
            children = [child for child in self.plan.runs.values() if run_id in child.parents and child.run_id in self.outputs]
            checked_by = [fid for child in children for fid in headline_ids[child.run_id]]
            diagnostics = self.diagnostics.get(run_id, [])
            shared_checks = {}
            if diagnostics:
                shared_checks["diagnostics"] = {d.id: "triggered" if d.triggered else "passed" for d in diagnostics}
            if run_id in self.agreement:
                shared_checks["cross_checks"] = {child: v["verdict"] for child, v in self.agreement[run_id].items()}
            for draft in output.facts:
                if not _finite(draft.number):
                    continue
                fact_id = f"{run_id}.{draft.key}"
                linked = fact_id in headline_ids[run_id]
                facts.append(_fact(
                    fact_id, draft, run, implementation.function, limitations,
                    checks={**draft.checks, **(shared_checks if linked else {})},
                    cross_checks=checked_by if linked else [],
                    causal=randomized and draft.compares_groups and not srm_failed))
            assumptions += output.assumptions
            # Standalone exploratory analyses get their own diagnostics but
            # cannot supply a primary answer when the story falls back to main results.
            role = "check" if output.stats.get("exploratory") else run.role
            results.append(AnalysisResult(
                id=run_id, method_id=run.ref.id, variant=run.ref.variant, role=role, measure=run.measure.field,
                answers=[sq.id for sq in run.sub_questions], selected_by=list(run.rows),
                reason="; ".join(self._why(row_id) for row_id in run.rows),
                fact_ids=fact_ids[run_id], tables=output.tables, charts=list(implementation.charts),
                exclusions=self.exclusions[run_id], diagnostics=diagnostics, limitations=limitations, cross_check_of=list(run.parents),
                agreement={parent: self.agreement[parent][run_id] for parent in run.parents
                           if run_id in self.agreement.get(parent, {})},
                headline_ids=[f"{run_id}.{d.key}" for d in output.facts if d.headline and _finite(d.number)]))
        if not randomized:
            given = "not given" if inputs.randomized is None else "false"
            assumptions.append(
                f"Random assignment was not stated (randomized: {given}). Every result is read as a description or an "
                "association; cause-and-effect wording is not allowed.")
        ledger = FactLedger(facts=facts, trust_checks=self.trust_checks, assumptions=_unique(assumptions))
        return AnalysisOutput(ledger=ledger, results=results, selection=self.plan.records, not_run=_unique(self.not_run))

    def _why(self, row_id: str) -> str:
        for row in self.registry.decision.rows:
            if row.id == row_id:
                return f"{row.id}: {row.question}"
        for diagnostic in self.registry.diagnostics:
            if diagnostic.id == row_id:
                return f"{diagnostic.id}: premise check failed ({diagnostic.premise})"
        return row_id


# ---------------------------------------------------------------- helpers

def _unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _finite(value: Any) -> bool:
    return value is not None and isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(value)


def _plain(value: Any) -> Any:
    """Numpy and pandas values as plain Python, so that a fact can be written to JSON; NaN becomes None."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, pd.Period)):
        return str(value)
    return value


def _fact(fact_id: str, draft: FactDraft, run: PlannedRun, code_ref: str, limitations: list[str],
          checks: dict[str, Any], cross_checks: list[str], causal: bool) -> Fact:
    interval = draft.ci if draft.ci and all(_finite(v) for v in draft.ci) else None
    decimals = int(draft.decimals)
    if interval and draft.ci_kind == "confidence" and draft.unit not in ("%", "pp"):      # shares keep their set decimals
        decimals = uncertainty_decimals(abs(interval[1] - interval[0]) / 2, decimals)
    value = FactValue(
        number=float(draft.number), unit=draft.unit, display_decimals=max(0, min(6, decimals)),
        n=int(draft.n) if draft.n is not None else None,
        ci_low=float(interval[0]) if interval else None, ci_high=float(interval[1]) if interval else None,
        ci_level=draft.ci_level if interval else None, ci_kind=draft.ci_kind if interval else None)
    allowed = [sq.id for sq in run.sub_questions if draft.type in sq.allowed_fact_types]
    return Fact(
        id=fact_id, type=draft.type, definition=draft.definition, measure=draft.measure or run.measure.field,
        aggregation=draft.aggregation, breakdown=draft.breakdown,
        subspace=[FieldValue(field=f, value=str(v)) for f, v in draft.subspace],
        focus=[FieldValue(field=f, value=str(v)) for f, v in draft.focus],
        value=value, direction=draft.direction,
        params=_plain({**run.measure.stated_in(draft.definition), **draft.params, "selected_by": run.rows,
                       **({"variant": run.ref.variant} if run.ref.variant else {})}),
        method_id=run.ref.id, code_ref=code_ref,
        answers=draft.answers or allowed or [sq.id for sq in run.sub_questions],
        checks=_plain(checks), causal_language_allowed=causal, cross_checks=cross_checks, limitations=limitations)


def _certain(fact: FactDraft) -> bool | None:
    """Does this estimate rule out 'no difference'? The method's own verdict counts first: it may hold a correction
    for several comparisons that the interval of one of them does not."""
    if isinstance(verdict := fact.params.get("rejects_null"), bool):
        return verdict
    return None if fact.ci is None else fact.ci[0] > fact.null_value or fact.ci[1] < fact.null_value


def _agreement(main: MethodOutput, other: MethodOutput) -> tuple[str, str]:
    head, cross = main.headline(), other.headline()
    if head is None:
        return "not_comparable", "the checked result has no single estimate to compare with"
    main_certain = _certain(head)
    if cross is None:
        if other.rejects_null is None or main_certain is None:
            return "not_comparable", "the cross-check gives no estimate or test to compare"
        if other.rejects_null == main_certain:
            return "agree", "the test and the interval say the same about 'no difference'"
        return "partly", "the test and the interval differ on whether 'no difference' is ruled out"
    main_side, cross_side = np.sign(head.number - head.null_value), np.sign(cross.number - cross.null_value)
    if main_side * cross_side < 0:
        return "disagree", "the two estimates point in opposite directions"
    cross_certain = _certain(cross)
    if cross_certain is None:
        cross_certain = other.rejects_null
    same_certainty = cross_certain is None or main_certain is None or cross_certain == main_certain
    if head.scale != cross.scale or head.ci is None:
        if same_certainty:
            return "agree", "same direction (the two estimates are on different scales, so sizes are not compared)"
        return "partly", "same direction, but only one of the two rules out 'no difference'"
    inside = head.ci[0] <= cross.number <= head.ci[1]
    if inside and same_certainty:
        return "agree", "same direction, the cross-check estimate lies inside the main interval"
    if not inside:
        return "partly", "same direction, but the cross-check estimate lies outside the main interval"
    return "partly", "same direction, but only one of the two rules out 'no difference'"


# ---------------------------------------------------------------- xlsx Facts sheet

FACTS_COLUMNS = [
    "fact_id", "type", "definition", "value", "unit", "decimals", "interval_low", "interval_high", "interval_level",
    "interval_kind", "n", "direction", "method_id", "method", "computed_by", "answers", "causal_wording_allowed",
    "cross_checked_by", "limits",
]


def ledger_table(ledger: FactLedger) -> pd.DataFrame:
    """The ledger as one table: the `Facts` sheet of the xlsx (one row per fact)."""
    registry = load_method_registry()
    rows = []
    for fact in ledger.facts:
        value = fact.value
        rows.append({
            "fact_id": fact.id, "type": fact.type, "definition": fact.definition, "value": value.number,
            "unit": value.unit, "decimals": value.display_decimals, "interval_low": value.ci_low if value.ci_low is not None else fact.params.get("interval_low"),
            "interval_high": value.ci_high if value.ci_high is not None else fact.params.get("interval_high"),
            "interval_level": value.ci_level or fact.params.get("interval_level"), "interval_kind": value.ci_kind or fact.params.get("interval_kind"),
            "n": value.n, "direction": fact.direction, "method_id": fact.method_id,
            "method": registry.get(fact.method_id).name_en if fact.method_id else None,
            "computed_by": fact.code_ref, "answers": ", ".join(fact.answers),
            "causal_wording_allowed": fact.causal_language_allowed,
            "cross_checked_by": ", ".join(fact.cross_checks), "limits": " ".join(fact.limitations),
        })
    return pd.DataFrame(rows, columns=FACTS_COLUMNS)
