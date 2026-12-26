"""One question to the model at a time. The answer counts when the engine can use it; what is wrong goes back to the model."""

from __future__ import annotations

import json
import string
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any, TypeVar

from ..config import read_registry_yaml
from ..question.llm import CliClient, Images, LlmClient, LlmFailed, LlmUnreadable, RecordingClient, halted, pause, tool_client
from ..specs import SpecError

T = TypeVar("T")


class Unusable(Exception):
    """An answer the engine cannot use. The text says what is wrong, for the model to correct. `value`: what the engine takes all the same when no better answer
    comes, where the whole answer would be lost for something that does no harm."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__(message)
        self.value = value


class Doubtful(Unusable):
    """An answer the engine can use, with something in it that looks like an oversight. It goes back once; what the model says then is meant so. As something the
    engine cannot use it cost a whole edit of the hotel report: three answers in a row had left out words that had once answered an objection (D025)."""

    def __init__(self, message: str, value: Any) -> None:
        super().__init__(message, value)


@lru_cache(maxsize=None)
def settings() -> dict[str, Any]:
    return read_registry_yaml("author", "settings.yaml")


def model_client(tool: str | None = None, model: str | None = None, effort: str | None = None) -> CliClient:
    """The command line tool that is asked, with the model and the effort the person wants. Not chosen: the first tool there is, and what it takes itself."""
    chosen = {key: value for key, value in (("model", model), ("effort", effort)) if value}
    return tool_client(tool, {**settings()["model"], **chosen})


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
        tries, said, problem, doubted, at_last = tries or int(settings()["rounds"]["answer"]), None, "", [], []
        left = tries
        while left:
            left -= 1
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
                return read(deepcopy(said))                 # who reads it may change it, and it goes back as it came
            except Doubtful as doubt:
                if doubted:
                    return doubt.value
                problem, doubted, left = str(doubt), [doubt.value], max(left, 1)        # it is told of the doubt also in its last try
            except Unusable as error:
                problem, at_last = str(error), at_last if error.value is None else [error.value]
            except SpecError:                               # a ValueError too, but not one of the answer
                raise
            except (TypeError, KeyError, AttributeError, ValueError) as error:        # a field of another kind than was asked for, or one nobody can read
                problem = f"It does not have the form that was asked for ({type(error).__name__}: {error})."
        if doubted or at_last:                              # it could be used, and nothing better came
            return (doubted or at_last)[0]
        raise GaveUp(f"the model gave no usable answer to {task!r} in {tries} tries. Last problem:\n{problem}")

    def _answer(self, task: str, words: str, images: Images) -> dict[str, Any]:
        """The answer, waited for when a call fails for a reason that may pass: a report asks dozens of questions."""
        for seconds in (*settings()["pauses"], None):
            try:
                return self.client.complete_json(task, words, images) if images else self.client.complete_json(task, words)
            except LlmFailed as error:
                if seconds is None:
                    raise SpecError(f"{error}\nEverything answered so far is kept. The same command goes on from here.") from None
                self.say(f"  no answer to {task!r}, trying again in {seconds} s ({' '.join(str(error).split())[-160:]})")
                pause(seconds)
        raise AssertionError("unreachable")


def together(jobs: Sequence[Callable[[], T]], workers: int | None = None) -> list[T]:
    """What these jobs give, done at the same time. The first that fails ends it for those that have not begun; Ctrl+C also for the calls that are waited for."""
    if not jobs:
        return []
    with ThreadPoolExecutor(workers or len(jobs)) as pool:
        futures = [pool.submit(job) for job in jobs]
        try:
            running = futures
            while running:                                  # in short waits: on Windows nothing interrupts a long one
                done, running = wait(futures, timeout=0.5, return_when=FIRST_EXCEPTION)
                if error := next((error for future in done if (error := future.exception())), None):
                    raise error
        except KeyboardInterrupt:
            with halted():
                pool.shutdown(cancel_futures=True)
            raise
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
        return [future.result() for future in futures]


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
    if optional and value in (None, ""):
        return None
    kinds = (kind,) if isinstance(kind, type) else kind
    if not isinstance(value, kinds) or isinstance(value, bool) and bool not in kinds:
        wanted = " or ".join(k.__name__ for k in kinds)
        raise Unusable(f"the field {key!r} must be a {wanted}, got {type(value).__name__}")
    return value
