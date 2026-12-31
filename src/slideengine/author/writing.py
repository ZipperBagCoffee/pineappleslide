"""Has the pages written, and sent back until every number is a fact, every table exists and everything fits its page."""

from __future__ import annotations

import json
from typing import Any, Callable

from ..draw.icons import ICONS
from .analysis import Findings
from .ask import GaveUp, Model, Unusable, prompt, settings
from .brief import Brief, describe
from .evidence import Evidence, Known, describe_facts, describe_tables, known_numbers
from .pages import build_deck
from .story import COVER, Story, read_story, story_problems


def write_story(model: Model, brief: Brief, findings: Findings) -> Story:
    task = story_task(brief, findings)
    return settle(model, model.ask("story", task, _first_draft), brief, findings, task)


def _first_draft(answer: dict[str, Any]) -> Story:
    """The pages as they are written first. The engine makes the cover of `title` and `answer`; who lists it among the pages as well has
    written it twice, and the reader would find the first page again on the second."""
    if isinstance(pages := answer.get("pages"), list):
        answer = {**answer, "pages": [page for page in pages if not (isinstance(page, dict) and page.get("id") == "cover")]}
    return read_story(answer)


def faults_in(story: Story, brief: Brief, evidence: Evidence, known: Known, before: Story | None = None) -> list[str]:
    """What stops the engine in these pages: a wrong name or number, and what does not fit. Only pages without a wrong name can be laid out. What was so `before` somebody changed
    the pages is no fault of theirs."""
    def new(faults: Callable[[Story], list[str]]) -> list[str]:
        held = faults(before) if before else []
        return [line for line in faults(story) if line not in held]
    return new(lambda pages: story_problems(pages, evidence, known)) or new(
        lambda pages: [f"page {page}: {line}" for page, lines in build_deck(pages, evidence, brief.language)[2].items() for line in lines])


def story_task(brief: Brief, findings: Findings) -> str:
    """Everything the writer of the pages has to know. The editor of the finished pages gets the same."""
    evidence = findings.evidence
    return prompt("story", sources=describe(brief.sources), findings=findings.in_words(), facts=describe_facts(evidence), tables=describe_tables(evidence),
                  icons=", ".join(sorted(ICONS)), **brief.words())


def settle(model: Model, story: Story, brief: Brief, findings: Findings, task: str, before: Story | None = None) -> Story:
    """The story once nothing in it stops the engine. Only pages with a fault are written again."""
    known = known_numbers(brief.question, brief.context, brief.sources, findings.evidence)
    with model.step():
        for left in range(settings()["rounds"]["story"], -1, -1):
            if not (problems := faults_in(story, brief, findings.evidence, known, before)):
                return story
            if left:
                model.say(f"  {len(problems)} faults in the pages go back to the writer")
                story = model.ask("story", prompt("story_fix", before=task, story=as_json(story), problems="\n".join(f"- {line}" for line in problems)),
                                  lambda answer: merged(story, answer))
        raise GaveUp("the pages still cannot be used:\n" + "\n".join(problems))


def as_json(story: Story) -> str:
    return json.dumps(story.model_dump(exclude_defaults=True), ensure_ascii=False)


def merged(story: Story, answer: dict[str, Any]) -> Story:
    """The story with the parts of an answer put in. A page replaces the page with its id; a new id goes after the page before it
    in the answer; `order` puts the pages in a new order and leaves out the ones it does not name. Of a picture that the story
    holds, only the name and what changes has to be given. The notes of a page hold until the answer gives them anew, and so does a cover for which it gives nothing but blanks."""
    whole = story.model_dump(exclude_none=True)
    answer = _with_pictures(answer, {picture.name: picture.model_dump(exclude_none=True) for _, picture in story.pictures()})
    whole.update({key: answer[key] for key in ("look",) if answer.get(key) is not None})             # [] clears it
    whole.update({key: answer[key] for key in COVER if answer.get(key) is not None and str(answer[key]).strip()})
    pages, place = {page["id"]: page for page in whole["pages"]}, [page["id"] for page in whole["pages"]]
    given = answer.get("pages") or []
    if not isinstance(given, list) or not all(isinstance(page, dict) and isinstance(page.get("id"), str) for page in given):
        raise Unusable("'pages' must be a list of complete pages, each with its id")
    if any(page["id"] == "cover" for page in given):
        raise Unusable("the cover is none of 'pages': what changes on it stands beside them, as 'title' and 'answer'")
    if len({page["id"] for page in given}) != len(given):
        raise Unusable("'pages' holds a page twice; every page is given once, complete")
    before = None
    for page in given:
        if page["id"] not in pages:
            place.insert(place.index(before) + 1 if before in place else len(place), page["id"])
        old = pages.get(page["id"], {})
        pages[page["id"]] = {**page, **{key: old[key] for key in ("context", "notes", "part", "kicker") if page.get(key) is None and key in old}}
        before = page["id"]
    if order := answer.get("order"):
        if not isinstance(order, list) or not all(isinstance(name, str) for name in order) or not set(order) <= set(pages) or len(set(order)) != len(order):
            raise Unusable(f"'order' must name every page to keep once, out of: {', '.join(pages)}")
        place = order
    return read_story({**whole, "pages": [pages[name] for name in place]})


def _with_pictures(part: Any, known: dict[str, dict[str, Any]]) -> Any:
    if isinstance(part, list):
        return [_with_pictures(item, known) for item in part]
    if not isinstance(part, dict):
        return part
    if part.get("kind") == "picture":
        old = known.get(str(part.get("name")), {})
        if old.get("counts") and "counts" not in part and (part.get("shows") or part.get("form")):          # another picture under its name
            old = {}
        return {**old, **part}
    return {key: _with_pictures(value, known) for key, value in part.items()}
