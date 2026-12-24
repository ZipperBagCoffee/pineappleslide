"""The person's own sub-questions, closed the way the standard ones are (registry/question/agenda.yaml).

The words stay as written and the order stays as given. What a sub-question lacks to be closed (task chain, fact
types, comparison) comes from the intent the person names, else from cue words in the text.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from ..config import read_registry_yaml
from ..specs import AgendaItem, Assumption, Comparison, DataProfile, RunInputs, SpecError, SubQuestion, load_spec
from .frames import cue_types, load_templates


@lru_cache(maxsize=None)
def load_agenda_rules() -> dict[str, Any]:
    return read_registry_yaml("question", "agenda.yaml")


def agenda_questions(
    inputs: RunInputs, profile: DataProfile, taken: set[str],
    compare: Callable[[dict[str, Any], list[Assumption]], Comparison],
) -> tuple[list[SubQuestion], list[Assumption]]:
    """One closed sub-question per agenda item, in order. `taken` holds the ids already in use; `compare` picks the
    comparison basis of a standard sub-question the way decompose does."""
    log: list[Assumption] = []
    questions = []
    number = len(taken)
    for item in inputs.agenda:
        number += 1
        while f"SQ{number}" in taken:
            number += 1
        measures = _scope(item, inputs, profile)
        name, frame = _frame(item, measures, inputs)
        if item.intent is None:
            entry = Assumption(slot="agenda.intent", chosen=name, rule_id="AGENDA", alternatives=[])
            if entry not in log:
                log.append(entry)
        standard = _standard(frame["template"])
        questions.append(load_spec(SubQuestion, {
            "id": f"SQ{number}", "text": item.ask.strip(), "question_type": frame["template"].split(".")[0],
            "task_chain": frame.get("task_chain", standard["task_chain"]),
            "allowed_fact_types": frame.get("fact_types", standard["allowed_fact_types"]),
            "comparison": compare(standard, log).model_dump(),
            # Asking is the decision to know: a question of the person never counts as a side issue.
            "decides": item.decides.strip() or item.ask.strip(),
            "source": "user", "measures": measures,
        }, f"agenda item {item.ask!r}"))
    return questions, log


def _standard(key: str) -> dict[str, Any]:
    return next(entry for block in load_templates()["templates"].values() for entry in block["sub_questions"]
                if entry["key"] == key)


def _scope(item: AgendaItem, inputs: RunInputs, profile: DataProfile) -> list[str]:
    """The columns or pair ids the item is limited to. A name the data does not have stops the run."""
    pairs = [pair.id for pair in inputs.pairs]
    unknown = [name for name in item.measures if name not in pairs and not profile.has_column(name)]
    if unknown:
        raise SpecError(f"agenda item {item.ask!r}: {', '.join(unknown)} is neither a column nor a pair id "
                        f"(columns: {', '.join(c.name for c in profile.columns)}"
                        + (f"; pairs: {', '.join(pairs)}" if pairs else "") + ")")
    names = list(dict.fromkeys(item.measures))
    if inputs.has_transition:                    # a move is analysed under the state it ends in
        ends = {role: column for column, role in inputs.column_roles.items()}
        if ends["state_from"] in names and ends["state_to"] not in names:
            names.append(ends["state_to"])
    return names


def _frame(item: AgendaItem, measures: list[str], inputs: RunInputs) -> tuple[str, dict[str, Any]]:
    rules = load_agenda_rules()
    if item.intent is not None:
        return item.intent, rules["frames"][item.intent]
    name = _read(item.ask, rules)
    for kind, columns in _declared(inputs).items():
        swap = rules["declared"][kind]
        if name in swap["instead_of"] and (not measures or columns & set(measures)):
            frame = rules["frames"][swap["frame"]]
            return swap["frame"], {**frame, "fact_types": swap["fact_types"]} if "fact_types" in swap else frame
    return name, rules["frames"][name]


def _declared(inputs: RunInputs) -> dict[str, set[str]]:
    """The declared analyses and the names a sub-question can ask about them by."""
    found = {}
    if inputs.has_transition:
        found["transition"] = {c for c, role in inputs.column_roles.items() if role in ("state_from", "state_to")}
    if inputs.pairs:
        found["pairs"] = {name for pair in inputs.pairs for name in (pair.id, pair.before, pair.after)}
    return found


def _read(ask: str, rules: dict[str, Any]) -> str:
    text = ask.lower()
    words = set(re.findall(r"[a-z]+", text))
    types = cue_types(ask)
    for cue in rules["cues"]:
        if (cue["frame"] in types or words & set(cue.get("words", []))
                or any(phrase in text for phrase in cue.get("phrases", []))):
            return cue["frame"]
    return rules["default"]
