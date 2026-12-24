"""Splits a question into sub-questions (research doc 17, sections 2.5 and 3.2).

The skeleton is the standard sub-questions of the question type, kept as data in
registry/question/sub_question_templates.yaml. The engine fills their blanks
(measure, comparison basis, scope) from the question spec. The language model may
add at most two more. An agenda the person gives replaces or follows them (agenda.py). Every sub-question must be closed: a task chain, one to
three fact types and one comparison. One that cannot be closed is left out and
the reason goes into the assumption log.
"""

from __future__ import annotations

from typing import Any

from ..specs import (
    Assumption,
    Comparison,
    DataProfile,
    QuestionSpec,
    RunInputs,
    SpecError,
    SubQuestion,
    load_spec,
)
from .agenda import agenda_questions
from .frames import cue_types, load_frames, load_templates

_TIME_BASES = ("prev_period", "yoy")


def decompose(
    spec: QuestionSpec,
    profile: DataProfile,
    inputs: RunInputs,
    extras: list[SubQuestion] | None = None,
    mixed_types: list[str] | None = None,
) -> tuple[list[SubQuestion], list[Assumption]]:
    """Return (sub-questions, assumption log entries the split produced)."""
    if inputs.agenda and inputs.agenda_mode == "replace":
        return with_agenda([], spec, profile, inputs)
    templates, frames = load_templates(), load_frames()
    log: list[Assumption] = []
    known = _what_is_known(spec, profile, inputs, templates)
    words = _blank_values(spec, inputs, templates["wording"])

    sub_questions: list[SubQuestion] = []
    for entry in _standard_entries(spec, mixed_types or [], templates, log):
        comparison = _comparison(entry, spec, known, log)
        unmet = [need for need in entry.get("needs", [])
                 if not (comparison.basis != "none" if need == "basis" else known[need][0])]
        if unmet:
            reasons = "; ".join(_basis_reason() if need == "basis" else known[need][1] for need in unmet)
            log.append(Assumption(slot=f"sub_questions.{entry['key']}", chosen=f"left out: {reasons}",
                                  rule_id="R5", alternatives=[]))
            continue
        basis_words = templates["wording"]["basis"][comparison.basis]
        filled = {**words, "vs_basis": basis_words}
        sub_questions.append(load_spec(SubQuestion, {
            "id": f"SQ{len(sub_questions) + 1}",
            "text": entry["text"].format(**filled),
            "question_type": entry["key"].split(".")[0],
            "task_chain": entry["task_chain"],
            "allowed_fact_types": entry["allowed_fact_types"],
            "comparison": comparison.model_dump(),
            "decides": entry["decides"].format(**filled) if entry.get("decides") else None,
            "source": "template",
        }, f"standard sub-question {entry['key']}"))

    limit = frames["limits"]["max_llm_sub_questions"]
    if len(extras or []) > limit:
        raise SpecError(f"{len(extras or [])} extra sub-questions were proposed; at most {limit} are allowed")
    for extra in extras or []:
        sub_questions.append(extra.model_copy(update={"id": f"SQ{len(sub_questions) + 1}", "source": "llm"}))

    gaps = [gap for sq in sub_questions for gap in closure_gaps(sq)]
    if gaps:
        raise SpecError("sub-questions are not closed:\n" + "\n".join(f"  - {gap}" for gap in gaps))
    sub_questions, agenda_log = with_agenda(sub_questions, spec, profile, inputs)
    return sub_questions, log + [entry for entry in agenda_log if entry not in log]


def with_agenda(
    sub_questions: list[SubQuestion], spec: QuestionSpec, profile: DataProfile, inputs: RunInputs,
) -> tuple[list[SubQuestion], list[Assumption]]:
    """Add the person's sub-questions after the given ones, or put them in their place (agenda_mode).
    They come on top of the limit on extra sub-questions: that limit holds the model back, not the person."""
    if not inputs.agenda:
        return sub_questions, []
    known = _what_is_known(spec, profile, inputs, load_templates())
    kept = [] if inputs.agenda_mode == "replace" else list(sub_questions)
    asked, log = agenda_questions(inputs, profile, {sq.id for sq in kept},
                                  lambda entry, entries: _comparison(entry, spec, known, entries))
    chosen = "the agenda replaces the standard sub-questions" if not kept else "the agenda follows the standard sub-questions"
    return kept + asked, [Assumption(slot="sub_questions", chosen=chosen, rule_id="AGENDA", alternatives=[]), *log]


def closure_gaps(sub_question: SubQuestion) -> list[str]:
    """What keeps a sub-question from being closed (doc 17, section 10.3 R5). Empty = closed."""
    frames = load_frames()
    gaps = []
    if not sub_question.text.strip():
        gaps.append(f"{sub_question.id}: no text")
    if not sub_question.task_chain:
        gaps.append(f"{sub_question.id}: task_chain is empty (allowed: {', '.join(frames['tasks'])})")
    for task in sub_question.task_chain:
        if task not in frames["tasks"]:
            gaps.append(f"{sub_question.id}: task {task!r} is not an allowed task ({', '.join(frames['tasks'])})")
    for fact_type in sub_question.allowed_fact_types:
        if fact_type not in frames["fact_types"]:
            gaps.append(f"{sub_question.id}: fact type {fact_type!r} is not an allowed fact type (F01 to F18)")
    if sub_question.question_type not in load_templates()["templates"]:
        gaps.append(f"{sub_question.id}: question_type {sub_question.question_type!r} must be one of W1 to W5")
    return gaps


def _standard_entries(
    spec: QuestionSpec, mixed_types: list[str], templates: dict[str, Any], log: list[Assumption],
) -> list[dict[str, Any]]:
    by_key = {entry["key"]: entry for block in templates["templates"].values() for entry in block["sub_questions"]}
    types = [spec.question_type]
    if spec.question_type == "mixed":
        # The types a mixed question combines: the model's list, else the cue words, else W1.
        types = [t for t in mixed_types if t in templates["templates"]] or cue_types(spec.raw) or ["W1"]
        log.append(Assumption(slot="question_type", chosen=" + ".join(types), rule_id="MIXED", alternatives=[]))
    keys: list[str] = []
    for qtype in types:
        block = templates["templates"][qtype]
        keys += block.get("prepend", []) + [entry["key"] for entry in block["sub_questions"]]
    return [by_key[key] for key in dict.fromkeys(keys)]


def _what_is_known(
    spec: QuestionSpec, profile: DataProfile, inputs: RunInputs, templates: dict[str, Any],
) -> dict[str, tuple[bool, str]]:
    """For each need a template can name: is it met, and the reason to log when it is not."""
    measures = {m.field for m in spec.measures}
    # A declared pair or move compares two readings of the same unit: that comparison needs no category column.
    has_category = bool(spec.breakdowns or inputs.pairs) or inputs.has_transition or any(
        c.type in ("N", "O") and not c.is_identifier for c in profile.columns)
    has_target = any(t.measure in measures and t.kind in templates["target_kinds"] for t in inputs.targets)
    return {
        "time": (spec.time is not None or profile.time_field is not None,
                 "the question spec names no time column and the data has no single time axis"),
        "category": (has_category, "the question names no breakdown and the data has no category column"),
        "target": (has_target, f"no target was given for {', '.join(sorted(measures))}"),
    }


def _basis_reason() -> str:
    return "no comparison basis: the question names none, no target was given and there is no time axis"


def _comparison(
    entry: dict[str, Any], spec: QuestionSpec, known: dict[str, tuple[bool, str]], log: list[Assumption],
) -> Comparison:
    wanted = entry["comparison"]
    if wanted["basis"] != "from_question":
        return Comparison(basis=wanted["basis"], cardinality=wanted["cardinality"])
    if spec.comparison.basis != "none":
        return spec.comparison
    usable = [
        basis for basis in wanted.get("fallback", [])
        if (known["target"][0] if basis == "target" else known["time"][0] if basis in _TIME_BASES else True)
    ]
    if not usable:
        return Comparison(basis="none", cardinality=wanted["cardinality"])
    entry_log = Assumption(slot="comparison.basis", chosen=usable[0], rule_id="D4", alternatives=usable[1:])
    if entry_log not in log:
        log.append(entry_log)
    return Comparison(basis=usable[0], cardinality=wanted["cardinality"])


def _blank_values(spec: QuestionSpec, inputs: RunInputs, wording: dict[str, Any]) -> dict[str, str]:
    measure = wording["join"].join(
        wording["aggregation"][m.aggregation].format(field=m.field) for m in spec.measures)
    if spec.breakdowns:
        by = wording["by"].format(fields=wording["join"].join(b.field for b in spec.breakdowns))
    else:
        by = wording["by_states" if inputs.has_transition else "by_pairs" if inputs.pairs else "by_unknown"]
    parts = [
        wording["filter"].format(
            field=f.field, op=wording["filter_ops"][f.op],
            values=(wording["join"] if f.op == "between" else wording["list_join"]).join(f.values))
        for f in spec.filters
    ]
    scope = wording["scope_prefix"] + wording["list_join"].join(parts) if parts else ""
    if spec.time is not None and (spec.time.start or spec.time.end):
        if spec.time.start and spec.time.end:
            span = wording["scope_time"].format(start=spec.time.start, end=spec.time.end)
        elif spec.time.start:
            span = wording["scope_time_from"].format(start=spec.time.start)
        else:
            span = wording["scope_time_to"].format(end=spec.time.end)
        scope += (wording["list_join"] if scope else " ") + span
    return {"measure": measure, "scope": scope, "by": by}
