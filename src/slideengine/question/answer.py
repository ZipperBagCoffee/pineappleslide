"""Which of the calculated facts answer the question, and what none of them says.

The analysis links facts to a question by their type, and facts of one type can say quite different things: the mean before
a change, the change itself, how many units went which way. So the model that read the question also reads the list of
facts. It returns ids only. It writes no number, and an id that is not in the list is dropped.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from string import Template
from typing import Any, Sequence

from ..config import read_registry_yaml
from ..specs import Fact, QuestionSpec, RunInputs
from .llm import LlmClient, LlmError

TASK = "answer"
QUESTION = "Q"              # the id of the question itself; the further questions keep their own
MOST = 3                    # the first slide has three cards
_LANGUAGES = {"en": "English", "ko": "Korean"}


@dataclass
class Asked:
    """One question, the facts that answer it (the most direct first) and what no fact says of it. `of_person`: the person
    asked it. The others were added when the question was read, and nobody waits for them."""

    id: str
    text: str
    fact_ids: list[str]
    missing: list[str]
    of_person: bool = True


@dataclass
class Answer:
    asked: list[Asked]

    @property
    def main(self) -> Asked:
        return self.asked[0]

    @property
    def fact_ids(self) -> list[str]:
        """The facts that answer what the person asked, those of the question itself first."""
        return list(dict.fromkeys(fid for item in self.asked if item.of_person for fid in item.fact_ids))

    def to_dict(self) -> list[dict[str, Any]]:
        return [asdict(item) for item in self.asked]


def choose_answer(client: LlmClient | None, spec: QuestionSpec, inputs: RunInputs, facts: Sequence[Fact]) -> Answer | None:
    """None: there is no model to ask, or it gave nothing usable. The rules of the story stage choose then."""
    if client is None:
        return None
    further = {sq.id: sq for sq in spec.sub_questions if sq.source != "template"}      # those in free words
    asked = {QUESTION: spec.raw, **{key: sq.text for key, sq in further.items()}}
    added = {key for key, sq in further.items() if sq.source != "user"}
    if not facts:
        return Answer([Asked(key, text, [], [text], key not in added) for key, text in asked.items()])
    try:
        reply = client.complete_json(TASK, build_answer_prompt(asked, inputs.language, facts))
    except LlmError:
        return None
    return _read(reply, asked, added, {fact.id for fact in facts})


def build_answer_prompt(asked: dict[str, str], language: str, facts: Sequence[Fact]) -> str:
    return Template(read_registry_yaml("question", "prompts.yaml")[TASK]).substitute(
        asked="\n".join(f"{key}: {text}" for key, text in asked.items()), facts="\n".join(map(_line, facts)), most=MOST,
        language=_LANGUAGES.get(language, language),
        shape=", ".join(f'{json.dumps(key)}: {{"answer": ["..."], "missing": ["..."]}}' for key in asked))


def _line(fact: Fact) -> str:
    value = fact.value
    about = ", ".join(f"{part.field} = {part.value}" for part in (*fact.subspace, *fact.focus))
    span = f" ({value.ci_low:.6g} to {value.ci_high:.6g})" if value.ci_low is not None and value.ci_high is not None else ""
    return " | ".join([fact.id, fact.definition + (f" [{about}]" if about else ""), f"{value.number:.6g} {value.unit or ''}".strip() + span,
                       f"n = {value.n:g}" if value.n else "-"])


def _read(reply: Any, asked: dict[str, str], added: set[str], known: set[str]) -> Answer | None:
    items = []
    for key, text in asked.items():
        entry = reply.get(key) if isinstance(reply, dict) else None
        if not isinstance(entry, dict):
            if key in added:
                continue                    # a question of the engine's own: the person's have their answers all the same
            return None
        named, missing = ([str(item).strip() for item in _listed(entry.get(name)) if str(item).strip()] for name in ("answer", "missing"))
        found = [fid for fid in dict.fromkeys(named) if fid in known][:MOST]
        if named and not found and key not in added:
            return None                     # it answered with ids of its own: nothing to rely on
        items.append(Asked(key, text, found, missing if found or missing else [text], key not in added))
    return Answer(items)


def _listed(value: Any) -> list:
    """One text where a list was asked for is a list of one, and not its letters."""
    return [value] if isinstance(value, str) else value if isinstance(value, list) else []
