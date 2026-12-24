"""Language model connection: one interface, three implementations.

    ClaudeCliClient   asks the model through the `claude` command line tool
    ReplayClient      answers from recorded files, no model involved
    RecordingClient   wraps either and writes every call to <out>/record/llm/

Every stage that needs the model (question spec, wording, diagram structure) goes
through `complete_json(task, prompt) -> dict`. The model's answer is outside input:
it is checked here to be one JSON object, and each stage validates the content.
A stage that has the model look at pictures passes them as `images`. The record of such a
call is found by its words and the content of its pictures: the same words about new
pictures are a new call.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from ..config import read_registry_yaml
from ..specs import RunInputs, SpecError

RECORD_SUBDIR = ("record", "llm")
Images = Sequence[tuple[str, Path]]         # (what the prompt calls it, png file)


class LlmError(SpecError):
    """The model could not be reached, or its answer was not a JSON object."""


class LlmUnreadable(LlmError):
    """An answer came, but it is not the one JSON object that was asked for."""


class LlmFailed(LlmError):
    """The call ended without an answer. It may work later: the service is busy, the connection broke, a limit was reached."""


class LlmClient(Protocol):
    def complete_json(self, task: str, prompt: str, images: Images = ()) -> dict[str, Any]:
        """Send one prompt and the pictures it speaks about; return the JSON object the model answered with."""


# ---------------------------------------------------------------- records on disk

def call_hash(task: str, prompt: str) -> str:
    return hashlib.sha256(f"{task}\n{prompt}".encode("utf-8")).hexdigest()


def _asked(prompt: str, images: Images) -> str:
    """What a call asked: its words and which pictures it showed."""
    return prompt + "".join(f"\n[{label}] sha256 {hashlib.sha256(Path(path).read_bytes()).hexdigest()}" for label, path in images)


def record_file_name(task: str, prompt: str, times: int = 1) -> str:
    """The file of the answer to one question. Asked twice in one run, because the first answer changed nothing, each answer keeps its own."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", task).strip("_") or "task"
    return f"{slug}-{call_hash(task, prompt)[:16]}{f'-{times}' if times > 1 else ''}.json"


def extract_json(text: str, what: str) -> dict[str, Any]:
    """The one JSON object in a model answer; prose or a code fence around it is dropped."""
    start, end = text.find("{"), text.rfind("}")
    head = text.strip()[:120]
    if start == -1 or end <= start:
        raise LlmUnreadable(f"{what}: the answer contains no JSON object (it starts: {head!r})")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LlmUnreadable(f"{what}: the answer is not valid JSON ({exc}); it starts: {head!r}") from None
    if not isinstance(data, dict):
        raise LlmUnreadable(f"{what}: the answer is JSON but not an object (it starts: {head!r})")
    return data


# ---------------------------------------------------------------- Claude command line

class ClaudeCliClient:
    """Calls `claude -p` with a temporary folder outside the project as working folder,
    so the project's CLAUDE.md, settings and hooks do not reach the call."""

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self.settings = settings or read_registry_yaml("question", "llm.yaml")["claude_cli"]
        self.calls: list[dict[str, Any]] = []       # task, seconds and usage of every answered call

    def command(self, executable: str, *, images: bool = False) -> list[str]:
        command = [
            executable,
            "-p",                              # print the answer and exit; the prompt comes on stdin
            # one JSON envelope with the answer in "result"; pictures only go in as a stream of JSON messages
            *(["--input-format", "stream-json", "--output-format", "stream-json", "--verbose"] if images
              else ["--output-format", "json"]),
            "--tools", "",                     # no built-in tools: words and pictures in, text out
            "--safe-mode",                     # no CLAUDE.md, plugins, hooks, skills or MCP servers
            "--no-session-persistence",        # leave no session file behind
            "--system-prompt", self.settings["system_prompt"],
        ]
        if self.settings.get("model"):
            command += ["--model", str(self.settings["model"])]
        if self.settings.get("effort"):
            command += ["--effort", str(self.settings["effort"])]
        return command

    def complete_json(self, task: str, prompt: str, images: Images = ()) -> dict[str, Any]:
        name, timeout = self.settings["executable"], self.settings["timeout_seconds"]
        executable = shutil.which(name)
        if executable is None:
            raise LlmError(
                f"the {name!r} command was not found on PATH, so the language model cannot be called. "
                "Install Claude Code, or run with recorded answers (--llm replay) or a ready question spec."
            )
        workdir, started = tempfile.mkdtemp(prefix="slideengine-llm-"), time.monotonic()
        try:
            done = subprocess.run(
                self.command(executable, images=bool(images)), input=_message(prompt, images) if images else prompt,
                capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=workdir, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            raise LlmFailed(f"the model did not answer task {task!r} within {timeout} seconds") from None
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        if done.returncode != 0:
            said = (done.stderr.strip() or done.stdout.strip())[-600:]
            raise LlmFailed(f"the {name!r} command failed for task {task!r} (exit code {done.returncode}): {said}")
        text, envelope = _answer_text(_envelope(done.stdout) if images else done.stdout, task)
        self.calls.append({"task": task, "seconds": round(time.monotonic() - started, 1), "cost_usd": envelope.get("total_cost_usd"),
                           "model": ", ".join(envelope.get("modelUsage") or {}) or None})
        return extract_json(text, f"the model's answer to task {task!r}")


def _message(prompt: str, images: Images) -> str:
    """One user message with every picture under its name, then the prompt."""
    content: list[dict[str, Any]] = []
    for name, path in images:
        data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        content += [{"type": "text", "text": f"[{name}]"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}]
    content.append({"type": "text", "text": prompt})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def _envelope(stdout: str) -> str:
    """The result message of a stream of JSON messages; the whole output when there is none, so that the error shows it."""
    for line in reversed(stdout.splitlines()):
        if line.startswith("{") and '"type":"result"' in line.replace(" ", ""):
            return line
    return stdout


def _answer_text(stdout: str, task: str) -> tuple[str, dict[str, Any]]:
    """The model's text out of the command line tool's JSON envelope, and the envelope."""
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError:
        raise LlmError(
            f"the claude command did not print its JSON envelope for task {task!r} "
            f"(output starts: {stdout.strip()[:200]!r})"
        ) from None
    if not isinstance(envelope, dict) or not isinstance(envelope.get("result"), str):
        raise LlmError(f"the claude command's output for task {task!r} has no text result: {str(envelope)[:300]}")
    if envelope.get("is_error"):
        raise LlmFailed(f"the model reported an error for task {task!r}: {envelope['result'][:600]}")
    return envelope["result"], envelope


# ---------------------------------------------------------------- replay and recording

class ReplayClient:
    """Answers from files written by RecordingClient, found by the hash of task and prompt."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.given: Counter[str] = Counter()
        if not self.directory.is_dir():
            raise LlmError(f"replay folder not found: {self.directory}")

    def complete_json(self, task: str, prompt: str, images: Images = ()) -> dict[str, Any]:
        asked = _asked(prompt, images)
        path = self.directory / record_file_name(task, asked)
        self.given[path.name] += 1
        if (again := self.directory / record_file_name(task, asked, self.given[path.name])).is_file():
            path = again
        if not path.is_file():
            recorded = sorted(p.name for p in self.directory.glob("*.json") if not p.name.endswith(".error.json"))
            raise LlmError(
                f"no recorded answer for task {task!r} in {self.directory} (expected file {path.name}). "
                f"The prompt differs from every recorded one: the question, the data or the prompt wording "
                f"changed since recording. Recorded files: {', '.join(recorded) or 'none'}. "
                "Record again with a real call (--llm claude)."
            )
        return _recorded(path, call_hash(task, asked))


def _recorded(path: Path, asked: str) -> dict[str, Any]:
    """The answer in this file, which must be to the question with this hash."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise LlmError(f"recorded answer {path} is not valid JSON ({exc})") from None
    if not isinstance(record, dict) or not isinstance(record.get("response"), dict) and "unreadable" not in record:
        raise LlmError(f"recorded answer {path} has no 'response' object")
    if record.get("prompt_sha256") != asked:
        raise LlmError(f"recorded answer {path} belongs to a different prompt (hash mismatch)")
    if "unreadable" in record:
        raise LlmUnreadable(record["unreadable"])
    return record["response"]


class RecordingClient:
    """Passes calls through and saves task, prompt and answer (or the error) of each one.

    `resume`: a call whose answer is already in the record is not made again, so a run that stopped goes on where it was. `record`: where the
    record lies when it is not the one of this folder."""

    def __init__(self, inner: LlmClient, out_dir: Path, *, resume: bool = False, record: Path | None = None) -> None:
        self.inner, self.resume = inner, resume
        self.directory = (record or Path(out_dir) / RECORD_SUBDIR[0]) / RECORD_SUBDIR[1]
        self.given: list[tuple[int, str]] = []          # thread and file of every answer of this run, in order
        self.asked: Counter[str] = Counter()

    def complete_json(self, task: str, prompt: str, images: Images = ()) -> dict[str, Any]:
        asked = _asked(prompt, images)
        record: dict[str, Any] = {"task": task, "prompt_sha256": call_hash(task, asked), "prompt": prompt}
        question = record_file_name(task, asked)
        self.asked[question] += 1
        name = record_file_name(task, asked, self.asked[question])
        self.given.append((threading.get_ident(), name))
        if self.resume and (self.directory / name).is_file():
            return _recorded(self.directory / name, call_hash(task, asked))
        if images:
            record["pictures"] = asked[len(prompt):].strip().splitlines()
        try:
            record["response"] = self.inner.complete_json(task, prompt, images) if images else self.inner.complete_json(task, prompt)
        except LlmUnreadable as exc:                    # an answer all the same: the next question follows from it, also when the run goes on later
            self._write(name, {**record, "unreadable": str(exc)})
            raise
        except LlmError as exc:
            self.asked[question] -= 1                   # no answer: when it is asked again, that is still the same time
            record["error"] = str(exc)
            self._write(name.removesuffix(".json") + ".error.json", record)
            raise
        self._write(name, record)
        return record["response"]

    def set_aside(self, since: int, thread: int) -> None:
        """What this thread was answered from number `since` on led nowhere: kept to look at, but the next run asks again."""
        for asker, name in self.given[since:]:
            if asker == thread and (self.directory / name).is_file():
                (self.directory / name).replace(self.directory / (name.removesuffix(".json") + ".unused.json"))

    def _write(self, name: str, record: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        part = self.directory / f"{name}.part"              # a run that is stopped while it writes leaves no half answer for the next one
        part.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        part.replace(self.directory / name)


def client_for(inputs: RunInputs) -> LlmClient | None:
    """The client the run inputs ask for. None when the run uses no model (a ready question spec)."""
    if inputs.llm == "none":
        return None
    inner: LlmClient = ReplayClient(inputs.replay_dir) if inputs.llm == "replay" else ClaudeCliClient()
    return RecordingClient(inner, inputs.out_dir)
