"""Language model connection: one interface and what stands behind it.

    ClaudeCliClient, CodexCliClient, AgyCliClient
                      ask a model through the command line tool `claude`, `codex` or `agy`
    ReplayClient      answers from recorded files, no model involved
    RecordingClient   wraps any of them and writes every call to <out>/record/llm/

Every stage that needs the model goes
through `complete_json(task, prompt) -> dict`. The model's answer is outside input:
it is checked here to be one JSON object, and each stage validates the content.
A stage that has the model look at pictures passes them as `images`. The record of such a
call is found by its words and the content of its pictures: the same words about new
pictures are a new call.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Iterator, Sequence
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
    except (ValueError, RecursionError) as exc:             # also a number of thousands of digits, or brackets without end
        raise LlmUnreadable(f"{what}: the answer is not valid JSON ({exc}); it starts: {head!r}") from None
    if not isinstance(data, dict):
        raise LlmUnreadable(f"{what}: the answer is JSON but not an object (it starts: {head!r})")
    return data


# ---------------------------------------------------------------- command line tools

class CliClient:
    """Asks the model through a command line tool that the person is signed in to. Each call runs in a temporary folder of its own, outside the
    project, with the engine's words instead of the tool's and nothing of what the person has set up for other work: no project rules, hooks,
    plugins or memory."""

    name = ""                                       # as in registry/question/llm.yaml

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self.settings = {**llm_settings(self.name), **(settings or {})}
        self.calls: list[dict[str, Any]] = []       # task, seconds and what was spent on every answered call

    def complete_json(self, task: str, prompt: str, images: Images = ()) -> dict[str, Any]:
        executable, timeout = shutil.which(self.settings["executable"]), self.settings["timeout_seconds"]
        if executable is None:
            raise LlmError(f"the {self.name!r} command was not found on PATH, so the language model cannot be called. {_instead(self.name, self.settings['install'])}")
        folder, started = Path(tempfile.mkdtemp(prefix="slideengine-llm-")), time.monotonic()
        try:
            command, words, own = self.prepared(executable, prompt, images, folder)
            done = run_tool(command, words, folder / WORK if (folder / WORK).is_dir() else folder, {**os.environ, **own}, timeout)
        except subprocess.TimeoutExpired:
            raise LlmFailed(f"the model did not answer task {task!r} within {timeout} seconds") from None
        except OSError as error:
            raise LlmFailed(f"the {self.name!r} command could not be started for task {task!r} ({executable}: {error})") from None        # it may be renewing itself
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        try:
            text, spent = self.answer(done, task, images, words)
        except (AttributeError, IndexError, KeyError, TypeError) as error:      # an event of another form than this tool prints today
            raise self.failed(task, f"its output has an unexpected form ({type(error).__name__}: {error}): {done.stdout.strip() or done.stderr}", done.returncode) from None
        self.calls.append({"task": task, "seconds": round(time.monotonic() - started, 1), "cost_usd": None, "tokens": None,
                           "model": self.settings.get("model") or f"the default model of {self.name}", **spent})
        return extract_json(text, f"the model's answer to task {task!r}")

    def limits(self) -> str:
        """What the person has to know about the calls on this computer, or nothing."""
        return ""

    def prepared(self, executable: str, prompt: str, images: Images, folder: Path) -> tuple[list[str], str, dict[str, str]]:
        """The command, what it reads from stdin, and its own environment variables. What it needs as files is put into `folder`."""
        raise NotImplementedError

    def answer(self, done: subprocess.CompletedProcess[str], task: str, images: Images, words: str) -> tuple[str, dict[str, Any]]:
        """The model's text, and what it cost as far as the tool tells. `words` is what it read from stdin."""
        raise NotImplementedError

    def failed(self, task: str, said: str, code: int = 0) -> LlmFailed:
        said = said.strip() if len(said.strip()) <= 800 else f"{said.strip()[:400]} ... {said.strip()[-400:]}"
        return LlmFailed(f"the {self.name!r} command failed for task {task!r}{f' (exit code {code})' if code else ''}: {said}")

    def chosen(self, *options: str) -> list[str]:
        """The model and the effort the person asked for; without them the tool takes its own."""
        return [part for option in options for part in (f"--{option}", str(self.settings[option])) if self.settings.get(option)]


ENDING = 5                                          # seconds that a tool which was ended gets to go away
WORK = "work"                                       # the working folder, when the call needs others beside it


class ClaudeCliClient(CliClient):
    """`claude -p`"""

    name = "claude"

    def prepared(self, executable: str, prompt: str, images: Images, folder: Path) -> tuple[list[str], str, dict[str, str]]:
        return [
            executable,
            "-p",                              # print the answer and exit; the prompt comes on stdin
            # one JSON envelope with the answer in "result"; pictures only go in as a stream of JSON messages
            *(["--input-format", "stream-json", "--output-format", "stream-json", "--verbose"] if images
              else ["--output-format", "json"]),
            "--tools", "",                     # no built-in tools: words and pictures in, text out
            "--safe-mode",                     # no CLAUDE.md, plugins, hooks, skills or MCP servers
            "--no-session-persistence",        # leave no session file behind
            "--system-prompt", f"{self.settings['system_prompt']} {self.settings['no_tools']}",
            *self.chosen("model", "effort"),
        ], _message(prompt, images) if images else prompt, {"DISABLE_PROMPT_CACHING": "1"}       # kept for a next turn a prompt costs twice as much, and here there is none

    def answer(self, done: subprocess.CompletedProcess[str], task: str, images: Images, words: str) -> tuple[str, dict[str, Any]]:
        if done.returncode:
            raise self.failed(task, done.stderr.strip() or done.stdout, done.returncode)
        stdout = done.stdout
        if images:                             # the result message of the stream; the whole output when there is none, so that the error shows it
            stdout = next((json.dumps(event) for event in reversed(_events(stdout)) if event.get("type") == "result"), stdout)
        try:
            envelope = json.loads(stdout)
        except json.JSONDecodeError:
            raise LlmError(f"the claude command did not print its JSON envelope for task {task!r} (output starts: {stdout.strip()[:200]!r})") from None
        if not isinstance(envelope, dict) or not isinstance(envelope.get("result"), str):
            raise LlmError(f"the claude command's output for task {task!r} has no text result: {str(envelope)[:300]}")
        if envelope.get("is_error"):
            raise LlmFailed(f"the model reported an error for task {task!r}: {envelope['result'][:600]}")
        models = ", ".join(envelope.get("modelUsage") or {})
        return envelope["result"], {"cost_usd": envelope.get("total_cost_usd"), **({"model": models} if models else {})}


class CodexCliClient(CliClient):
    """`codex exec`"""

    name = "codex"

    def prepared(self, executable: str, prompt: str, images: Images, folder: Path) -> tuple[list[str], str, dict[str, str]]:
        (folder / "instructions.md").write_text(f"{self.settings['system_prompt']} {self.settings['no_tools']}", encoding="utf-8")
        shown = _as_files(images, folder)
        named = f"The pictures that come with this message are, in this order: {', '.join(f'[{label}]' for label, _ in shown)}.\n\n" if shown else ""
        return [
            executable, "exec",
            "--json",                          # one JSON event a line
            "--ephemeral",                     # leave no session file behind
            "--skip-git-repo-check",
            "--ignore-user-config", "--ignore-rules",
            *(part for feature in ("hooks", "plugins", "apps", "shell_tool") for part in ("--disable", feature)),
            "--no-subagents", "--web-search", "disabled", "--sandbox", "read-only",
            "-c", "model_instructions_file=instructions.md",
            *self.chosen("model", "effort"),
            *(part for _, path in shown for part in ("-i", path.name)),
            "-",                               # the prompt comes on stdin
        ], named + prompt, {}

    def answer(self, done: subprocess.CompletedProcess[str], task: str, images: Images, words: str) -> tuple[str, dict[str, Any]]:
        events = _events(done.stdout)
        wrong = [event.get("message") or (event.get("error") or {}).get("message") for event in events if event.get("type") in ("error", "turn.failed")]
        if done.returncode or not any(event.get("type") == "turn.completed" for event in events):
            raise self.failed(task, next(filter(None, reversed(wrong)), None) or done.stderr.strip() or done.stdout, done.returncode)
        said = [item["text"] for event in events if (item := event.get("item") or {}).get("type") == "agent_message" and event["type"] == "item.completed"]
        used = next(event for event in reversed(events) if event.get("type") == "turn.completed").get("usage") or {}
        return said[-1] if said else "", {"tokens": (used.get("input_tokens") or 0) + (used.get("output_tokens") or 0)}


class AgyCliClient(CliClient):
    """`agy --print`, the command line tool of Antigravity"""

    name = "agy"

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        super().__init__(settings)
        self.asking = threading.Lock()
        self.own_home: bool | None = None           # whether it is still signed in to the same account with a home folder that holds nothing

    def prepared(self, executable: str, prompt: str, images: Images, folder: Path) -> tuple[list[str], str, dict[str, str]]:
        (agents := folder / WORK / ".agents" / "agents").mkdir(parents=True)
        (folder / "home").mkdir()
        shown = _as_files(images, folder / WORK)
        # An agent without the words and the tools of the tool itself. It takes no pictures with a message, but can open them as files.
        (agents / "slideengine.md").write_text(
            "---\nname: slideengine\ndescription: Answers one task with one JSON object.\n" + ("tools:\n  - read_file\n" if shown else "tools: []\n")
            + f"excludeDefaultComponents: true\n---\n{self.settings['system_prompt']}{'' if shown else ' ' + self.settings['no_tools']}\n", encoding="utf-8")
        named = "".join(f"[{label}] is the picture {path}\n" for label, path in shown) + ("\n" if shown else "")
        open_them = "\n\nNow open every picture named at the top with read_file and look at it. Then answer the whole task with the one JSON object it asks for."
        messages = _messages(named + prompt + (open_them if shown else ""), self.settings["message_bytes"])
        home = self._home(executable, folder)
        return [
            executable, "--agent", "slideengine",
            "--input-format", "stream-json", "--output-format", "stream-json",      # so the prompt can come on stdin
            "--disable-slash-commands",
            *self.chosen("model", "effort"),
            "--print=",
        ], "".join(json.dumps({"event": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}) + "\n" for text in messages), {**home, "AGY_CLI_DISABLE_AUTO_UPDATE": "true"}

    def _home(self, executable: str, folder: Path) -> dict[str, str]:
        """The home folder of a call: one that holds nothing. Where the sign-in lies in the person's own, that has to do, and also where agy would
        go on with another account without it: one from an earlier sign-in may still be kept outside the home folder."""
        home = {name: str(folder / "home") for name in ("HOME", "USERPROFILE")}

        def status(place: dict[str, str]) -> subprocess.CompletedProcess[str]:
            return run_tool([executable, "login", "--status"], "", folder, {**os.environ, **place}, 60)
        with self.asking:
            if self.own_home is None:
                self.own_home = (empty := status(home)).returncode == 0 and status({}).stdout == empty.stdout      # it names the account
        return home if self.own_home else {}

    def limits(self) -> str:
        if (executable := shutil.which(self.settings["executable"])) is None:
            return ""
        with tempfile.TemporaryDirectory(prefix="slideengine-llm-", ignore_cleanup_errors=True) as folder:
            (Path(folder) / "home").mkdir()
            try:
                empty = self._home(executable, Path(folder))
            except (OSError, subprocess.TimeoutExpired):    # the first call tells it better
                return ""
        return "" if empty else ("agy is signed in to your account only with your own home folder here. So what you have set up there for agy, such as rules, plugins and memory, goes along with every "
                                 "call and may color the report. --llm claude and --llm codex leave such things out")

    def answer(self, done: subprocess.CompletedProcess[str], task: str, images: Images, words: str) -> tuple[str, dict[str, Any]]:
        events = _events(done.stdout)
        results = [event.get("result") or {} for event in events if event.get("event") == "result"]                 # one for each message, the last with the tokens of all
        result = next((each for each in results if each.get("status") != "SUCCESS"), results[-1] if results else {})
        marks = [json.loads(line)["message"]["content"][0]["text"].rpartition(MARK)[2] for line in words.splitlines()[:-1]]
        if done.returncode or result.get("status") != "SUCCESS":
            raise self.failed(task, str(result.get("error") or "") or done.stderr.strip() or done.stdout, done.returncode)
        if len(results) != len(marks) + 1:
            raise self.failed(task, f"it gave {len(results)} answers to {len(marks) + 1} messages, so nobody knows which of them is the one to the task")
        if cut := [str(number) for number, (mark, each) in enumerate(zip(marks, results), 1) if mark not in str(each.get("response"))]:       # who names it, in whatever form, has read to there
            raise self.failed(task, f"it did not read part {', '.join(cut)} of the task to the end")
        if _mark_in(result.get("response")) in marks:
            raise self.failed(task, "in the place of the answer it gave the mark of an earlier part once more")
        steps = [event.get("step_update") or {} for event in events]
        opened = " ".join(json.dumps(step.get("tool_info")) for step in steps if step.get("tool_name") == "read_file" and step.get("state") == "DONE")
        if unseen := [label for number, (label, _) in enumerate(images, 1) if _file_name(number) not in opened]:
            raise LlmUnreadable(f"You did not open {', '.join(f'[{label}]' for label in unseen)} before you answered. Open every picture first")
        return result.get("response") or "", {"tokens": (result.get("usage") or {}).get("total_tokens")}


LETTER = 4                                          # bytes of the longest letter in UTF-8
MARK = "\n\nMark: "                                  # after it a part of a long task ends with a word that only who read it to the end can name


def _mark_in(answer: Any) -> str | None:
    """The mark an answer gives in the form that was agreed, {"mark": "..."}, or None. One that only holds it somewhere may be about something else."""
    try:
        said = extract_json(str(answer), "a part")
    except LlmUnreadable:
        return None
    return str(said["mark"]) if set(said) == {"mark"} else None


def _messages(task: str, most: int) -> list[str]:
    """The task as one message, or in several when it is longer than so many bytes. Of a message that is too long a tool drops the end without a word, and there
    stands what form the answer is to have. So no message is longer, with the words around a part in it, and its mark is made from its number too: parts can be alike."""
    whole = len(task.encode("utf-8"))
    if whole <= most:
        return [task]

    def message(number: int, of: int, part: str) -> str:
        return (f"Part {number} of {of} of one task, divided only for its length; the next part goes on exactly where this one ends. Do not begin the task yet. "
                f'Answer only {{"mark": "..."}} with the mark that stands at the end of this part.\n\n{part}{MARK}{hashlib.sha256(f"{number} {part}".encode("utf-8")).hexdigest()[:8]}')
    *before, last = _in_parts(task, most - len(message(whole, whole, "").encode("utf-8")))          # there are never more parts than bytes
    of = len(before) + 1
    return [*(message(number, of, part) for number, part in enumerate(before, 1)), f"Part {of} of {of}, the last one. Answer the whole task now.\n\n{last}"]


def _in_parts(text: str, most: int) -> list[str]:
    """The text in pieces of at most so many bytes, cut where a line ends if there is such a place."""
    if most < LETTER:
        raise LlmError(f"message_bytes in registry/question/llm.yaml is too small: beside the words around it a part of a long task has {most} bytes left, and one letter takes up to {LETTER}")
    rest, parts = text.encode("utf-8"), []
    while len(rest) > most:
        end = rest.rfind(b"\n", 0, most) + 1 or most
        while rest[end] & 0xC0 == 0x80:                     # never within a letter
            end -= 1
        parts.append(rest[:end].decode("utf-8"))
        rest = rest[end:]
    return [*parts, rest.decode("utf-8")]


def llm_settings(tool: str) -> dict[str, Any]:
    """What registry/question/llm.yaml says for this tool."""
    known = read_registry_yaml("question", "llm.yaml")
    return {**{key: value for key, value in known.items() if key != "tools"}, **known["tools"][tool]}


def tool_client(tool: str | None = None, settings: dict[str, Any] | None = None) -> CliClient:
    """The client of this tool; without a name, of the first one that this computer has."""
    clients: dict[str, type[CliClient]] = {"claude": ClaudeCliClient, "codex": CodexCliClient, "agy": AgyCliClient}
    return clients[tool or next(iter(_there()), "claude")](settings)


def _there() -> list[str]:
    return [name for name in read_registry_yaml("question", "llm.yaml")["tools"] if shutil.which(llm_settings(name)["executable"])]


def _instead(tool: str, install: str) -> str:
    others = " or ".join(f"--llm {name}" for name in _there() if name != tool)
    return f"Install {install}" + (f", or use a tool that is there: {others}." if others else ". `run`, `change` and `quick` can also use another tool: see --llm in --help.")


def run_tool(command: list[str], words: str, folder: Path, environment: dict[str, str], timeout: float) -> subprocess.CompletedProcess[str]:
    """Runs a command with `words` on its stdin. When it takes too long it is ended with everything it started: a tool may be a script that starts
    the real one, which would go on and keep the pipes open."""
    apart = {} if os.name == "nt" else {"start_new_session": True}
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                               cwd=folder, env=environment, **apart)
    until, more = time.monotonic() + timeout, words
    try:
        while True:
            try:
                out, err = process.communicate(more, timeout=max(0.0, min(1.0, until - time.monotonic())))
                break
            except subprocess.TimeoutExpired:               # only a short wait can be ended by Ctrl+C, on Windows and in a thread
                more = None                                 # it has the words
                if _HALTED.is_set():
                    raise KeyboardInterrupt from None
                if time.monotonic() >= until:
                    raise
    except BaseException:
        _end(process)
        raise
    return subprocess.CompletedProcess(command, process.returncode, out, err)


def _end(process: subprocess.Popen[str]) -> None:
    """Ends a tool and what it started. What got away from it may hold the pipes open, and nobody waits long for that."""
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, timeout=ENDING)
        else:
            os.killpg(process.pid, signal.SIGKILL)
    process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.communicate(timeout=ENDING)


_HALTED = threading.Event()                         # Ctrl+C reaches the main thread alone, and the others have to be told


@contextlib.contextmanager
def halted() -> Iterator[None]:
    """Inside of this every tool that another thread waits for is ended, no pause is waited out, and whoever asks gets a KeyboardInterrupt. Another thread that
    has threads of its own is one of those, and does not take it back while the main thread still waits for the others."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    _HALTED.set()
    try:
        yield
    finally:
        _HALTED.clear()


def pause(seconds: float) -> None:
    """Waits; Ctrl+C ends it in every thread."""
    if threading.current_thread() is threading.main_thread():
        time.sleep(seconds)
    elif _HALTED.wait(seconds):
        raise KeyboardInterrupt


def _message(prompt: str, images: Images) -> str:
    """One user message with every picture under its name, then the prompt."""
    content: list[dict[str, Any]] = []
    for name, path in images:
        data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
        content += [{"type": "text", "text": f"[{name}]"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}]
    content.append({"type": "text", "text": prompt})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def _file_name(number: int) -> str:
    return f"picture_{number:03d}.png"


def _as_files(images: Images, folder: Path) -> list[tuple[str, Path]]:
    """The pictures of a call as files in its folder, each with what the prompt calls it."""
    return [(label, Path(shutil.copyfile(path, folder / _file_name(number)))) for number, (label, path) in enumerate(images, 1)]


def _events(stdout: str) -> list[dict[str, Any]]:
    """The messages of a tool that prints one JSON object a line."""
    found = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line) if line.startswith("{") else None
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            found.append(event)
    return found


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
                "Record again with a real call (without --llm replay)."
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
    inner: LlmClient = ReplayClient(inputs.replay_dir) if inputs.llm == "replay" else tool_client(None if inputs.llm == "auto" else inputs.llm)
    return RecordingClient(inner, inputs.out_dir)
