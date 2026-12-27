"""Stage 2: the question moved into a closed frame (research doc 17, sections 2, 3 and 10).

The language model proposes the values; this module checks them against the frame
and the data profile. A wrong answer is sent back once with the reasons. A second
wrong answer stops the run and says what stayed unclear. A ready question spec
file skips the model. Intent comes from the wording of the question, never from
the column types (doc 17, section 10.3 R1): the engine fills no intent itself.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from string import Template
from typing import Any, get_args

from ..config import read_registry_yaml
from ..specs import (
    INTENTS,
    Assumption,
    ColumnProfile,
    DataProfile,
    QuestionSpec,
    RunInputs,
    SpecError,
    SubQuestion,
    load_spec,
    load_spec_file,
)
from ..specs import PairedSpec
from ..specs import question as frame
from ..specs.question import Measure
from .decompose import closure_gaps, decompose, with_agenda
from .frames import cue_types, higher_type, load_frames, load_templates
from .llm import LlmClient

TASK = "question_spec"
_ENGINE_KEYS = ("raw", "audience", "mode", "sub_questions")     # filled by the engine, not the model
_DATE = re.compile(r"^\d{4}(-\d{2}){0,2}$")
_NEEDS_NUMBERS = ("sum", "mean", "median", "min", "max", "rate")
_VALUES_PER_OP = {"eq": 1, "ne": 1, "gt": 1, "ge": 1, "lt": 1, "le": 1, "between": 2}


@dataclass
class _Reading:
    """A model answer that passed every check."""

    spec: QuestionSpec
    extras: list[SubQuestion] = field(default_factory=list)
    mixed_types: list[str] = field(default_factory=list)


def build_question_spec(inputs: RunInputs, profile: DataProfile, llm: LlmClient | None) -> QuestionSpec:
    if inputs.question_spec_path is not None:
        return _from_file(inputs, profile)
    if llm is None:
        raise SpecError("no language model and no ready question spec: give one of them")

    prompt = build_prompt(inputs, profile)
    answer = llm.complete_json(TASK, prompt)
    reading, problems = _read_answer(answer, inputs, profile)
    if reading is None:
        retry = Template(read_registry_yaml("question", "prompts.yaml")["question_spec_retry"]).substitute(
            prompt=prompt,
            previous=json.dumps(answer, ensure_ascii=False, indent=2),
            problems="\n".join(f"- {problem}" for problem in problems),
        )
        answer = llm.complete_json(TASK, retry)
        reading, problems = _read_answer(answer, inputs, profile)
    if reading is None:
        raise SpecError(
            "the question could not be moved into a question spec: the model's answer was rejected twice.\n"
            "What stays unclear:\n" + "\n".join(f"  - {problem}" for problem in problems) + "\n"
            "Name the columns in the question, or give a ready question spec (--question-spec)."
        )
    return _finish(reading, as_asked(inputs, reading.spec, profile), profile)


def as_asked(inputs: RunInputs, spec: QuestionSpec, profile: DataProfile) -> RunInputs:
    """The inputs with what the question says of the columns, as if the person had declared it: which two it compares, and
    that one of a few whole numbers (defects per part, a score from 1 to 5) is measured. What a person declared stays as it
    is. Such a column was profiled as labels, and a table with a pair keeps identical rows, so the caller reads the data
    again when this changed."""
    roles, pairs = dict(inputs.column_roles), [] if inputs.pairs else spec.pairs
    unit = next((pair.unit for pair in pairs if pair.unit), None)
    if unit and "unit_id" not in roles.values():
        roles.setdefault(unit, "unit_id")
    paired = {name for pair in [*inputs.pairs, *pairs] for name in (pair.before, pair.after)}
    for measure in spec.measures:
        if measure.field not in paired and _measures_labels(measure, profile.column(measure.field)):
            roles.setdefault(measure.field, "outcome")
    if not pairs and roles == inputs.column_roles:
        return inputs
    pairs = inputs.pairs or [PairedSpec(before=pair.before, after=pair.after, label=inputs.labels.get(pair.after, "")) for pair in pairs]
    try:
        return load_spec(RunInputs, {**inputs.model_dump(), "pairs": pairs, "column_roles": roles}, "run inputs")
    except SpecError:
        return inputs                   # the person declared another analysis, which this cannot join


# ---------------------------------------------------------------- prompt

def build_prompt(inputs: RunInputs, profile: DataProfile) -> str:
    frames, templates = load_frames(), load_templates()
    limits = frames["limits"]
    generic = {"measure": "the measure", "scope": "", "vs_basis": " against the comparison basis",
               "by": " by the breakdown"}
    standard = [
        f"{qtype}: " + " / ".join(entry["text"].format(**generic) for entry in block["sub_questions"])
        for qtype, block in templates["templates"].items()
    ]
    return Template(read_registry_yaml("question", "prompts.yaml")["question_spec"]).substitute(
        question=inputs.question,
        n_rows=profile.n_rows,
        source=profile.source,
        columns="\n".join(_column_line(c, limits["sample_values_in_prompt"]) for c in profile.columns),
        given="\n".join(_given_lines(inputs)),
        question_types=_described(get_args(frame.QuestionType), frames["question_types"], "question_types"),
        intents=_described(INTENTS, frames["intents"], "intents"),
        tasks=_described(frames["tasks"], frames["tasks"], "tasks"),
        aggregations=" | ".join(get_args(frame.Aggregation)),
        filter_ops=" | ".join(get_args(frame.FilterOp)),
        bases=" | ".join(get_args(frame.ComparisonBasis)),
        cardinalities=" | ".join(get_args(frame.Cardinality)),
        grains=" | ".join(frames["time_grains"]) + " | null",
        fact_types=_described(frames["fact_types"], frames["fact_types"], "fact_types"),
        default_rules=_described(frames["default_rules"], frames["default_rules"], "default_rules"),
        max_interpretations=limits["max_interpretations"],
        max_extra=limits["max_llm_sub_questions"],
        standard_sub_questions="\n".join(standard),
    )


def _described(names: Any, descriptions: dict[str, str], what: str) -> str:
    missing = [name for name in names if name not in descriptions]
    if missing:
        raise SpecError(f"registry/question/frames.yaml: {what} has no description for {', '.join(missing)}")
    return "\n".join(f"- {name}: {descriptions[name]}" for name in names)


def _column_line(column: ColumnProfile, n_samples: int) -> str:
    kind = column.type + (" identifier" if column.is_identifier else "")
    if column.type in ("N", "O"):
        labels = [label for label, _ in column.top_values[:n_samples]]
        more = column.n_unique - len(labels)
        holds = f"{column.n_unique} distinct values: {', '.join(labels)}" + (f" (and {more} more)" if more > 0 else "")
    elif column.type == "Q":
        holds = ("no values" if column.min is None
                 else f"min {column.min:g}, max {column.max:g}, mean {column.mean:g}")
    else:
        holds = f"{column.time_start} to {column.time_end}, {column.n_time_points} time points"
        holds += f", {column.grain} steps" if column.grain else ""
    if column.missing_count:
        holds += f"; {column.missing_rate * 100:.1f} % missing"
    return f"- {column.name} | {kind} | {column.semantic or '-'} | {holds}"


def _given_lines(inputs: RunInputs) -> list[str]:
    lines = []
    if inputs.row_meaning:
        lines.append(f"- one row is: {inputs.row_meaning}")
    for column, role in inputs.column_roles.items():
        lines.append(f"- column {column} is the {role}")
    for target in inputs.targets:
        lines.append(f"- {target.kind} for {target.measure}: {target.value:g}")
    for pair in inputs.pairs:
        lines.append(f"- {pair.before} and {pair.after} are two readings of the same unit ({pair.purpose})")
    for item in inputs.agenda:
        lines.append(f"- sub-question already on the agenda: {item.ask}")
    if inputs.requested_charts:
        lines.append(f"- charts asked for: {', '.join(inputs.requested_charts)}")
    return lines or ["- nothing beyond the question and the data"]


# ---------------------------------------------------------------- checking an answer

def _read_answer(
    answer: dict[str, Any], inputs: RunInputs, profile: DataProfile,
) -> tuple[_Reading | None, list[str]]:
    """Validate a model answer. Returns (reading, []) or (None, the reasons it was rejected)."""
    frames = load_frames()
    data = {key: value for key, value in answer.items() if key not in _ENGINE_KEYS}
    extras_raw = data.pop("extra_sub_questions", [])
    mixed_types = data.pop("mixed_types", [])
    data.update(raw=inputs.question, audience=inputs.audience, mode=inputs.purpose)
    try:
        spec = load_spec(QuestionSpec, data, "answer")
    except SpecError as exc:
        # Outside the frame. Name unknown columns in the same round: only one retry is allowed.
        return None, _error_lines(exc) + _unknown_columns(data, profile)

    problems = check_against_data(spec, profile) + _check_grounding(spec, inputs.question, frames)
    if answer.get("sub_questions"):
        problems.append("sub_questions: the engine fills this; put your own in extra_sub_questions")

    allowed_types = [t for t in frames["question_types"] if t != "mixed"]
    if not isinstance(mixed_types, list) or any(t not in allowed_types for t in mixed_types):
        problems.append(f"mixed_types: must be a list of {', '.join(allowed_types)} (got {mixed_types!r})")
        mixed_types = []
    elif spec.question_type == "mixed" and len(mixed_types) < 2:
        problems.append("mixed_types: a mixed question must list the two or more types it combines")

    extras: list[SubQuestion] = []
    limit = frames["limits"]["max_llm_sub_questions"]
    if not isinstance(extras_raw, list):
        problems.append("extra_sub_questions: must be a list")
    elif len(extras_raw) > limit:
        problems.append(f"extra_sub_questions: at most {limit} are allowed (got {len(extras_raw)})")
    else:
        for index, raw in enumerate(extras_raw):
            where = f"extra_sub_questions[{index}]"
            try:
                extra = load_spec(SubQuestion, {**raw, "id": where, "source": "llm"} if isinstance(raw, dict) else raw,
                                  where)
            except SpecError as exc:
                problems += [f"{where}.{line}" for line in _error_lines(exc)]
                continue
            problems += closure_gaps(extra)
            extras.append(extra)

    if problems:
        return None, problems
    return _Reading(spec, extras, mixed_types), []


def _unknown_columns(data: dict[str, Any], profile: DataProfile) -> list[str]:
    """Column names in a raw answer that the data does not have (used when the answer broke the frame)."""
    columns = ", ".join(c.name for c in profile.columns)
    time = data.get("time")
    slots = [(key, item) for key in ("measures", "breakdowns", "filters", "focus")
             for item in (data.get(key) if isinstance(data.get(key), list) else [])]
    slots += [("time", time)] if isinstance(time, dict) else []
    return [
        f"{key}: {item['field']!r} is not a column of the data (columns: {columns})"
        for key, item in slots
        if isinstance(item, dict) and isinstance(item.get("field"), str) and not profile.has_column(item["field"])
    ]


def _error_lines(error: SpecError) -> list[str]:
    return [line.strip().removeprefix("- ") for line in str(error).splitlines()[1:]]


def check_against_data(spec: QuestionSpec, profile: DataProfile) -> list[str]:
    """What in a question spec does not fit the data or the closed frame. Empty = it fits."""
    frames = load_frames()
    problems: list[str] = []
    columns = ", ".join(c.name for c in profile.columns)

    def column(where: str, name: str) -> ColumnProfile | None:
        if profile.has_column(name):
            return profile.column(name)
        problems.append(f"{where}: {name!r} is not a column of the data (columns: {columns})")
        return None

    def values_exist(where: str, col: ColumnProfile, values: list[str]) -> None:
        labels = [label for label, _ in col.top_values]
        if col.type in ("N", "O") and len(labels) == col.n_unique:        # the profile holds every value
            for value in values:
                if value not in labels:
                    problems.append(f"{where}: {value!r} is not a value of {col.name} (values: {', '.join(labels)})")

    for task in spec.task_chain:
        if task not in frames["tasks"]:
            problems.append(f"task_chain: {task!r} is not an allowed task ({', '.join(frames['tasks'])})")

    for i, measure in enumerate(spec.measures):
        col = column(f"measures[{i}].field", measure.field)
        # A yes/no column can be summed or averaged (the share of "yes"), and so can a few whole numbers; other labels cannot.
        if (col is not None and measure.aggregation in _NEEDS_NUMBERS
                and col.type != "Q" and col.semantic != "flag" and not _measures_labels(measure, col)):
            problems.append(f"measures[{i}].aggregation: {measure.aggregation!r} needs a quantitative or a yes/no "
                            f"column, but {col.name} is type {col.type} (use 'count' or 'count_distinct')")
        for alternative in measure.alternatives:
            if alternative == measure.field:
                problems.append(f"measures[{i}].alternatives: {alternative!r} is the chosen column itself")
            else:
                column(f"measures[{i}].alternatives", alternative)

    for i, breakdown in enumerate(spec.breakdowns):
        column(f"breakdowns[{i}].field", breakdown.field)

    for i, flt in enumerate(spec.filters):
        col = column(f"filters[{i}].field", flt.field)
        wanted = _VALUES_PER_OP.get(flt.op)
        if wanted is not None and len(flt.values) != wanted:
            problems.append(f"filters[{i}].values: op {flt.op!r} takes {wanted} value(s), got {len(flt.values)}")
        if flt.op == "in" and not flt.values:
            problems.append(f"filters[{i}].values: op 'in' needs at least one value")
        if col is not None and flt.op in ("eq", "ne", "in"):
            values_exist(f"filters[{i}].values", col, flt.values)

    for i, focus in enumerate(spec.focus):
        col = column(f"focus[{i}].field", focus.field)
        if col is not None:
            values_exist(f"focus[{i}].value", col, [focus.value])

    for i, pair in enumerate(spec.pairs):
        for end in ("before", "after"):
            col = column(f"pairs[{i}].{end}", getattr(pair, end))
            if col is not None and not _holds_numbers(col):
                problems.append(f"pairs[{i}].{end}: {col.name} holds no numbers, so no unit has a change between two such columns")
        if pair.unit:
            column(f"pairs[{i}].unit", pair.unit)
        if pair.before == pair.after:
            problems.append(f"pairs[{i}]: before and after are the same column ({pair.before})")

    if spec.time is not None:
        col = column("time.field", spec.time.field)
        if col is not None and col.type != "T":
            time_columns = ", ".join(c.name for c in profile.columns if c.type == "T") or "none"
            problems.append(f"time.field: {col.name} is type {col.type}, not a time column (time columns: {time_columns})")
        if spec.time.grain is not None and spec.time.grain not in frames["time_grains"]:
            problems.append(f"time.grain: {spec.time.grain!r} is not one of {', '.join(frames['time_grains'])}")
        for name in ("start", "end"):
            value = getattr(spec.time, name)
            if value is not None and not _DATE.match(value):
                problems.append(f"time.{name}: {value!r} is not written as YYYY, YYYY-MM or YYYY-MM-DD")
    return problems


def _holds_numbers(column: ColumnProfile) -> bool:
    """A few whole numbers, such as a score from 1 to 5, are profiled as labels and can be subtracted all the same."""
    return column.type == "Q" or bool(column.top_values) and len(column.top_values) == column.n_unique and all(
        re.fullmatch(r"[-+]?\d+(\.\d+)?", label) for label, _ in column.top_values)


def _measures_labels(measure: Measure, column: ColumnProfile) -> bool:
    """Does the question measure a column of a few whole numbers that was profiled as labels?"""
    return (measure.aggregation in _NEEDS_NUMBERS and measure.aggregation != "rate" and column.type != "Q"
            and column.semantic != "flag" and not column.is_identifier and _holds_numbers(column))


def _check_grounding(spec: QuestionSpec, question: str, frames: dict[str, Any]) -> list[str]:
    """Checks only a model answer has to pass: every claim about the question is tied to its words,
    and an ambiguous reading carries its alternatives (doc 17, section 10.3 R2 and R3)."""
    problems: list[str] = []
    if not spec.task_chain:
        problems.append(f"task_chain: must name at least one task ({', '.join(frames['tasks'])})")
    haystack = _squash(question)
    slots = [(f"measures[{i}]", m) for i, m in enumerate(spec.measures)]
    slots += [(f"breakdowns[{i}]", b) for i, b in enumerate(spec.breakdowns)]
    slots += [(f"filters[{i}]", f) for i, f in enumerate(spec.filters)]
    for where, slot in slots:
        if slot.evidence_span and _squash(slot.evidence_span) not in haystack:
            problems.append(f"{where}.evidence_span: {slot.evidence_span!r} is not text from the question")
        if slot.match_type == "explicit" and not slot.evidence_span:
            problems.append(f"{where}.evidence_span: an explicit match needs the words of the question it rests on")

    ids = [reading.id for reading in spec.interpretations]
    minimum = frames["limits"]["min_readings_when_ambiguous"]
    if len(set(ids)) != len(ids):
        problems.append(f"interpretations: ids must differ (got {', '.join(ids)})")
    if spec.interpretations and len(spec.interpretations) < minimum:
        problems.append(f"interpretations: list the chosen reading and at least one other ({minimum} or more), "
                        "or leave the list empty when only one reading is reasonable")
    if spec.interpretations and not (spec.chosen_interpretation_reason or "").strip():
        problems.append("chosen_interpretation_reason: say why the first reading was chosen")
    if not spec.interpretations and any(m.alternatives for m in spec.measures):
        problems.append("interpretations: a measure lists alternative columns, so the question has more than "
                        "one reading; list the readings")

    allowed_rules = frames["default_rules"]
    for i, entry in enumerate(spec.assumption_log):
        if entry.rule_id not in allowed_rules:
            problems.append(f"assumption_log[{i}].rule_id: {entry.rule_id!r} is not one of {', '.join(allowed_rules)}")
    return problems


def _squash(text: str) -> str:
    return " ".join(text.casefold().split())


# ---------------------------------------------------------------- finishing

def _finish(reading: _Reading, inputs: RunInputs, profile: DataProfile) -> QuestionSpec:
    spec = reading.spec
    log = list(spec.assumption_log)

    # R2: a slot the model marked as a default is logged even when the model did not log it.
    slots = [(f"measures[{i}]", m.field, m.alternatives) for i, m in enumerate(spec.measures)
             if m.match_type == "default"]
    slots += [(f"breakdowns[{i}]", b.field, []) for i, b in enumerate(spec.breakdowns) if b.match_type == "default"]
    slots += [(f"filters[{i}]", f.field, []) for i, f in enumerate(spec.filters) if f.match_type == "default"]
    for where, chosen, alternatives in slots:
        if not any(entry.slot.startswith(where) for entry in log):
            log.append(Assumption(slot=f"{where}.field", chosen=chosen, rule_id="R2", alternatives=alternatives))

    # Cross-check the model's question type with the cue words; the higher type wins, both are logged.
    question_type = spec.question_type
    cues = cue_types(inputs.question)
    if cues and question_type != "mixed" and cues[0] != question_type:
        chosen = higher_type(cues[0], question_type)
        other = question_type if chosen == cues[0] else cues[0]
        log.append(Assumption(slot="question_type", chosen=chosen, rule_id="CUE", alternatives=[other]))
        question_type = chosen

    spec, declared_log = _with_declared_measures(spec.model_copy(update={"question_type": question_type}), inputs, profile)
    log += declared_log
    spec, counted_log = _without_counts_of_one(spec, inputs, profile)
    log += counted_log
    sub_questions, split_log = decompose(spec, profile, inputs, reading.extras, reading.mixed_types)
    final = spec.model_copy(update={"assumption_log": log + split_log, "sub_questions": sub_questions})
    return load_spec(QuestionSpec, final.model_dump(mode="json"), "question spec")


def _from_file(inputs: RunInputs, profile: DataProfile) -> QuestionSpec:
    """A ready question spec: no model call. It must still fit the data."""
    path = inputs.question_spec_path
    spec = load_spec_file(QuestionSpec, path)
    problems = check_against_data(spec, profile)
    problems += [gap for sub_question in spec.sub_questions for gap in closure_gaps(sub_question)]
    if problems:
        raise SpecError(f"question spec {path} does not fit the data:\n" + "\n".join(f"  - {p}" for p in problems))
    inputs = as_asked(inputs, spec, profile)
    spec, log = _with_declared_measures(spec, inputs, profile)
    if spec.sub_questions:
        sub_questions, split_log = with_agenda(spec.sub_questions, spec, profile, inputs)
    else:
        sub_questions, split_log = decompose(spec, profile, inputs)
    final = spec.model_copy(update={"assumption_log": spec.assumption_log + log + split_log, "sub_questions": sub_questions})
    return load_spec(QuestionSpec, final.model_dump(mode="json"), f"question spec {path}")


def _without_counts_of_one(
    spec: QuestionSpec, inputs: RunInputs, profile: DataProfile,
) -> tuple[QuestionSpec, list[Assumption]]:
    """"How many teams got faster?" counts teams and names them, and can be read as a count for each team. Where every row is
    a team of its own, that count is 1 for all of them, and the largest of them is no finding. Numbers by team stay."""
    paired = {name for pair in [*inputs.pairs, *spec.pairs] for name in (pair.before, pair.after)}
    if not all(m.aggregation in ("count", "count_distinct") or m.field in paired for m in spec.measures):
        return spec, []
    alone = [b.field for b in spec.breakdowns if profile.column(b.field).n_unique == profile.n_rows]
    kept = [b for b in spec.breakdowns if b.field not in alone]
    return spec.model_copy(update={"breakdowns": kept}), [
        Assumption(slot="breakdowns", chosen=f"not by {name}: every row has its own", rule_id="UNIT", alternatives=[])
        for name in alone]


def _with_declared_measures(
    spec: QuestionSpec, inputs: RunInputs, profile: DataProfile,
) -> tuple[QuestionSpec, list[Assumption]]:
    """Measures the person declared outside the question (pairs, a state move, agenda columns) join the spec,
    so that no later stage drops them. Each one the question did not name is logged."""
    measures, log = list(spec.measures), []

    def add(field: str, aggregation: str, slot: str, chosen: str, rule_id: str) -> None:
        if any(measure.field == field for measure in measures):
            return
        measures.append(Measure(field=field, aggregation=aggregation, match_type="default"))
        entry = Assumption(slot=slot, chosen=chosen, rule_id=rule_id, alternatives=[])
        if entry not in log:
            log.append(entry)

    for pair in inputs.pairs:
        add(pair.after, "mean", "measures.pairs", "the later column of each declared pair", "PAIR")
    if inputs.has_transition:
        after = next(column for column, role in inputs.column_roles.items() if role == "state_to")
        add(after, "count", "measures.states", "the state after the move", "STATE")
    declared = {name for pair in inputs.pairs for name in (pair.id, pair.before, pair.after)}
    if inputs.has_transition:
        declared |= {column for column, role in inputs.column_roles.items() if role in ("state_from", "state_to")}
    for name in (name for item in inputs.agenda for name in item.measures):
        if name not in declared and profile.has_column(name):       # an unknown name is refused in agenda.py
            add(name, "mean" if profile.column(name).type == "Q" else "count",
                "measures.agenda", "the columns the agenda names", "AGENDA")
    return spec.model_copy(update={"measures": measures}), log
