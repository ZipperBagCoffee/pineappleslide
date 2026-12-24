"""One question to the model at a time. The answer counts when the engine can use it; what is wrong goes back to the model."""

from __future__ import annotations

import json
import string
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any, TypeVar

from ..config import read_registry_yaml
from ..question.llm import ClaudeCliClient, Images, LlmClient, LlmFailed, LlmUnreadable, RecordingClient
from ..specs import SpecError

T = TypeVar("T")


class Unusable(Exception):
    """An answer the engine cannot use. The text says what is wrong, for the model to correct."""


class Doubtful(Unusable):
    """An answer the engine can use, with something in it that looks like an oversight. It goes back once; what the model says then is meant so. As something the
    engine cannot use it cost a whole edit of the hotel report: three answers in a row had left out words that had once answered an objection (D025)."""

    def __init__(self, message: str, value: Any) -> None:
        super().__init__(message)
        self.value = value


@lru_cache(maxsize=None)
def settings() -> dict[str, Any]:
    return read_registry_yaml("author", "settings.yaml")


def claude_client() -> ClaudeCliClient:
    return ClaudeCliClient({**read_registry_yaml("question", "llm.yaml")["claude_cli"], **settings()["model"]})


@lru_cache(maxsize=None)
def _prompts() -> dict[str, str]:
    return read_registry_yaml("author", "prompts.yaml")


def prompt(name: str, **words: Any) -> str:
    """A prompt of registry/author/prompts.yaml with its `$blanks` filled. Every blank must be given, and nothing else."""
    frame = string.Template(_prompts()[name])
    blanks = set(frame.get_identifiers())
    if blanks != set(words):
        raise SpecError(f"prompt {name!r}: blanks {sorted(blanks ^ set(words))} do not match")
    return frame.substitute({key: str(value) for key, value in words.items()})


class GaveUp(SpecError):
    """A step that the model did not get right in all its rounds. Who can do without the step goes on; else the run ends with it."""

    def __init__(self, message: str) -> None:
        super().__init__(f"{message}\nThe same command tries this step again and keeps everything before it.")
        self.problem = message
        self.set_aside: Callable[[], None] = lambda: None       # the answers of the step: from the record they would end the next run too


@dataclass
class Model:
    client: LlmClient
    say: Callable[[str], None] = print          # progress for the person
    asked: list[str] = field(default_factory=list)
    told: list[str] = field(default_factory=list)       # what went on without a usable answer: who gets the report has to know

    @contextmanager
    def step(self) -> Iterator[None]:
        """When the step inside gives up, the error knows its answers, and those of the largest step it ends."""
        recorder = self.client if isinstance(self.client, RecordingClient) else None
        since = len(recorder.given) if recorder else 0
        try:
            yield
        except GaveUp as error:
            if recorder:
                error.set_aside = partial(recorder.set_aside, since, threading.get_ident())
            raise

    def ask(self, task: str, words: str, read: Callable[[dict[str, Any]], T], images: Images = (), tries: int | None = None) -> T:
        """What `read` makes of the answer. `read` raises Unusable to send the answer back with the reasons, and Doubtful to do so only once."""
        with self.step():
            return self._asked(task, words, read, images, tries)

    def _asked(self, task: str, words: str, read: Callable[[dict[str, Any]], T], images: Images, tries: int | None) -> T:
        tries, said, problem, doubted = tries or int(settings()["rounds"]["answer"]), None, "", []
        for left in range(tries - 1, -1, -1):
            again = "" if not problem else (
                f"\n\nYour last answer could not be used.\n{problem}\n"
                + (f"Your last answer was:\n{json.dumps(said, ensure_ascii=False)}\n" if said is not None else "")
                + "Answer again with the complete, corrected JSON object.")
            self.asked.append(task)
            try:
                said = self._answer(task, words + again, images)
            except LlmUnreadable as error:
                said, problem = None, str(error)
                continue
            try:
                return read(said)
            except Doubtful as doubt:
                if doubted or not left:
                    return doubt.value
                problem, doubted = str(doubt), [doubt.value]
            except Unusable as error:
                problem = str(error)
            except (TypeError, KeyError, AttributeError) as error:                    # a field of another kind than was asked for
                problem = f"It does not have the form that was asked for ({type(error).__name__}: {error})."
        if doubted:                                         # it could be used, and nothing better came
            return doubted[0]
        raise GaveUp(f"the model gave no usable answer to {task!r} in {tries} tries. Last problem:\n{problem}")

    def _answer(self, task: str, words: str, images: Images) -> dict[str, Any]:
        """The answer, waited for when a call fails for a reason that may pass: a report asks dozens of questions."""
        for pause in (*settings()["pauses"], None):
            try:
                return self.client.complete_json(task, words, images) if images else self.client.complete_json(task, words)
            except LlmFailed as error:
                if pause is None:
                    raise SpecError(f"{error}\nEverything answered so far is kept. The same command goes on from here.") from None
                self.say(f"  no answer to {task!r}, trying again in {pause} s ({' '.join(str(error).split())[-160:]})")
                time.sleep(pause)
        raise AssertionError("unreachable")


def lines(answer: dict[str, Any], key: str) -> list[str]:
    """A field that holds a list of sentences; one sentence alone is a list of one."""
    value = answer.get(key) or []
    value = [value] if isinstance(value, str) else value
    if not isinstance(value, list) or not all(isinstance(line, str) for line in value):
        raise Unusable(f"the field {key!r} must be a list of texts")
    return value


def need(answer: dict[str, Any], key: str, kind: type | tuple[type, ...], *, optional: bool = False) -> Any:
    """One field of an answer, of the right kind. To Python `true` is a number; to whoever asked for one it is none."""
    value = answer.get(key)
    if value is None and optional:
        return None
    kinds = (kind,) if isinstance(kind, type) else kind
    if not isinstance(value, kinds) or isinstance(value, bool) and bool not in kinds:
        wanted = " or ".join(k.__name__ for k in kinds)
        raise Unusable(f"the field {key!r} must be a {wanted}, got {type(value).__name__}")
    return value
