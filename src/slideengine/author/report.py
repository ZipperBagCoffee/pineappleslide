"""One report from a question and data files: `make_report`."""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from .. import __version__, config
from ..question.llm import LlmClient, RecordingClient
from ..render.export import BUNDLE_DIR, RECORD_DIR, ExportResult, check_tools
from ..specs import SpecError
from ..verify.same import what_changed
from .analysis import NO_TESTS, Findings, analyse, check_again
from .ask import GaveUp, Model, model_client, prompt
from .brief import Brief, Source, read_sources, settle_titles
from .evidence import fill, known_numbers
from .output import (ANALYSIS_DIR, ASKED_NAME, CHANGED, CHANGES_NAME, FOUND_NAME, MORE_DATA, PLAN_NAME, READ_AS, SPENT_NAME, SUMMARY_NAME, Report, changes_in, keep_given, load_bundle,
                     mend, move_in, place_for, plan_of, summary_of, take_back, write_analysis, write_report)
from .review import Review
from .standalone import read_given
from .turns import alone
from .writing import settle, story_task, write_story

LATER = "After reading the plan of the report the person said: "


def make_report(question: str, data: list[Path], out_dir: Path, *, language: str = "en", audience: str = "", context: str = "",
                client: LlmClient | None = None, say: Callable[[str], None] = print, verify: bool = True, plan: bool = False, change: str = "") -> ExportResult | Path:
    """Write the five files and the record into `out_dir`. `client` is who is asked: a command line tool, the first one there is when none is given.

    Every answer of the model is kept in the record. Started again with the same question, data and folder, a report goes on
    where it stopped, and a finished one comes out the same. With `plan` it stops before anything is drawn and gives the file that says what the report will hold;
    `change` is what the person says to that."""
    if not question.strip():
        raise SpecError("the question is empty")
    config.load_text(language)                              # says which languages there are
    check_tools(language)
    started, out_dir = time.monotonic(), Path(out_dir).resolve()
    client = client or model_client()
    tell = lambda line: say(f"[{(time.monotonic() - started) / 60:4.1f} min] {line}")       # noqa: E731
    brief = Brief(question.strip(), read_sources(data), language, audience.strip(), context.strip())
    asked = _asked(brief)
    with alone(out_dir):
        return _make(brief, asked, out_dir, client, started, tell, verify, plan=plan, change=change.strip())


def change_report(finished: Path, wishes: dict[int, str], out_dir: Path, *, client: LlmClient | None = None, say: Callable[[str], None] = print, verify: bool = True) -> tuple[ExportResult, list[str]]:
    """The finished report in this folder with these pages, by their number, changed as the person wants them, written into another folder. All it needs is in the record. Also says which
    pages are others now and why, and that the rest is the same."""
    started, finished, out_dir = time.monotonic(), Path(finished).resolve(), Path(out_dir).resolve()
    if finished == out_dir:
        raise SpecError("--out is the folder of the finished report. Choose another one: the report stays as it is, and the new one is set beside it")
    mend(finished)
    record = finished / RECORD_DIR
    found, data = _read(record / FOUND_NAME), record / ANALYSIS_DIR / "data"
    if not (asked := _read(record / ASKED_NAME)) or not (data / "tables.json").is_file():
        raise SpecError(f"{record.as_posix()} does not hold what the report was made from ({ASKED_NAME} and {ANALYSIS_DIR}/data), so its pages cannot be changed")
    check_tools(asked["language"])
    if not (record / BUNDLE_DIR).is_dir():
        raise SpecError(f"the report in {finished.as_posix()} is not finished: there is only its plan. The same `run` without --plan finishes it, and `run --change` changes the plan")
    report = load_bundle(record / BUNDLE_DIR)
    if beyond := [number for number in wishes if not 1 <= number <= len(report.story.pages) + 1]:
        raise SpecError(f"there is no page {', '.join(map(str, beyond))}: the report has pages 1 to {len(report.story.pages) + 1}")
    client = client or model_client()
    tell = lambda line: say(f"[{(time.monotonic() - started) / 60:4.1f} min] {line}")       # noqa: E731
    asked = {**asked, "changed": [*asked.get("changed", []), *([number, wish] for number, wish in wishes.items())]}
    said = [*(f"{LATER}{words}" for words in _read(record / CHANGES_NAME)), *(wish for _number, wish in asked["changed"])]          # a number the person names there may stand on a page
    context = "\n\n".join(filter(None, [asked["context"], *said]))
    tables, notes = read_given(data), found.get("notes of the files", {})
    sources = [Source(source["table"], source["file"], tables[source["table"]], notes.get(source["table"], []), sha256=source["sha256"], guessed=[source[READ_AS]] if source.get(READ_AS) else [])
               for source in report.sources]
    brief = Brief(asked["question"], sources, asked["language"], asked["audience"], context)
    lacks = found.get("lacks") or found.get("understanding", {}).get("lacks", [])         # up to version 0.2.16 it stood in there
    findings = Findings(found.get("steps", []), found.get("answer") or fill(report.story.answer, report.evidence).text, report.evidence, report.analysis, found.get("runs", 0),
                        found.get("hangs on", []), lacks, found.get("could be wrong", []), found.get("tested") or NO_TESTS)
    because: dict[str, str] = {}
    lines: list[str] = []

    def made(model: Model, brief: Brief, place: Path, tell: Callable[[str], None]) -> tuple[Findings, Report]:
        shutil.copytree(data, place / ANALYSIS_DIR / "data", dirs_exist_ok=True)
        if (record / CHANGES_NAME).is_file():
            shutil.copyfile(record / CHANGES_NAME, place / CHANGES_NAME)
        for name in ("tests.py", "tests.txt"):              # how the answer was tested: it is the same answer
            if (record / "author" / name).is_file():
                (place / "author").mkdir(exist_ok=True)
                shutil.copyfile(record / "author" / name, place / "author" / name)
        review = Review(model, brief, findings, report, place / "author")
        tell(f"changing page {', '.join(map(str, wishes))} of {len(report.story.pages) + 1}")
        review.change(wishes)
        because.update(review.because)
        return _finished(brief, review, place)

    def told(result: ExportResult, new: Report) -> dict[str, list[str]]:
        asked_for = {report.names()[number - 1]: because.pop(report.names()[number - 1], "") for number in wishes}
        if bool(new.unsettled()) != bool(report.unsettled()):
            for name in {*new.names()[1:]} - {*asked_for}:
                because.setdefault(name, "Its corner says now that this is a draft" if new.unsettled() else "Its corner no longer says that this is a draft")
        lines[:] = what_changed(finished, result.out_dir, report, new, asked_for, because, lambda folder: write_report(report, folder, verify=False))
        return {CHANGED: [f"- {line}" for line in lines]}
    with alone(out_dir):
        return _make(brief, asked, out_dir, client, started, tell, verify, made=made, more=told), lines


def _read(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _make(brief: Brief, asked: dict[str, Any], out_dir: Path, client: LlmClient, started: float, tell: Callable[[str], None], verify: bool, *, plan: bool = False, change: str = "",
          made: Callable[..., tuple[Findings, Report]] | None = None, more: Callable[[ExportResult, Report], dict[str, list[str]]] = lambda result, report: {}) -> ExportResult | Path:
    place = place_for(out_dir, asked, change)
    changes = changes_in(place, change)
    model = Model(RecordingClient(client, out_dir, resume=True, record=place), tell)
    if name := getattr(client, "name", ""):
        tell(f"the question and what the engine reads in the data go to the model through `{name}`")
        if limits := client.limits():
            tell(limits)
            model.told.append(limits)
    before = json.loads((place / SPENT_NAME).read_text(encoding="utf-8")) if (place / SPENT_NAME).is_file() else {"minutes": 0, "calls": []}

    def spent() -> tuple[float, list[dict[str, Any]]]:
        """Minutes and calls of all runs that this report took: one that stopped at the plan is a part of it."""
        return before["minutes"] + (time.monotonic() - started) / 60, [*before["calls"], *getattr(client, "calls", [])]
    try:
        done = made(model, brief, place, tell) if made else _made(model, brief, place, tell, changes, plan)
    except GaveUp as error:
        error.set_aside()                                   # from the record these answers would end the next run too
        raise
    finally:
        (place / SPENT_NAME).write_text(json.dumps(dict(zip(("minutes", "calls"), spent()))), encoding="utf-8")
    if done is None:
        tell(f"stopped before anything is drawn: {len(spent()[1])} calls to the model{_spent(spent()[1])}")
        return place / PLAN_NAME
    findings, report = done
    tell("5/5 writing and checking the files")

    def add(record: Path, result: ExportResult) -> None:
        write_analysis(findings.code, record / ANALYSIS_DIR)
        (record / SUMMARY_NAME).write_text(summary_of(report, result, {**_told(findings, report, model, *reversed(spent()), changes_in(place)), **more(result, report)}), encoding="utf-8")
    result = write_report(report, out_dir, verify=verify, checks={"analysis": check_again(findings.code, findings.evidence, brief.tables())}, add=add,
                          settle=lambda swap: move_in(place, out_dir, swap))
    tell(f"done: {len(spent()[1])} calls to the model{_spent(spent()[1])}")
    return result


def _asked(brief: Brief) -> dict[str, Any]:
    """What makes this report another one than a second report in the same folder."""
    return {"question": brief.question, "context": brief.context, "audience": brief.audience, "language": brief.language,
            "data": [[source.file, source.name, source.sha256] for source in brief.sources]}


def _made(model: Model, brief: Brief, place: Path, tell: Callable[[str], None], changes: list[str], plan: bool) -> tuple[Findings, Report] | None:
    """The answer and the pages that explain it, checked and drawn, with `changes`, what the person said to the plan, taken up before the drawing. None when only the `plan` is
    wanted. All that is kept of the way there lies in `place`."""
    settle_titles(model, brief)
    for name, table in keep_given(brief.tables(), place / ANALYSIS_DIR).items():
        next(source for source in brief.sources if source.name == name).table = table
    tell(f"1/5 working out the answer from {len(brief.sources)} tables")
    findings = analyse(model, brief, place / "author")
    tell("2/5 writing the pages")
    story = write_story(model, brief, findings)
    sources = [{"file": source.file, "table": source.name, "rows": len(source.table), "columns": len(source.table.columns), "sha256": source.sha256, READ_AS: " ".join(source.guessed)}
               for source in brief.sources]
    review = Review(model, brief, findings, Report(brief.question, brief.language, story, findings.evidence, {}, sources, findings.code,
                                                   known_numbers(brief.question, brief.context, brief.sources, findings.evidence), made=date.today().isoformat()), place / "author")
    for said in changes:
        tell(f"  changing it for what was said to the plan: {' '.join(said.split())[:100]}")
        brief.context = f"{brief.context}\n\n{LATER}{said}".strip()
        try:
            findings = analyse(model, brief, place / "author", (review.findings, prompt("corrected", said=said)))
            review.take_up(said, findings, settle(model, review.report.story, brief, findings, story_task(brief, findings)))
        except GaveUp as error:
            take_back(place, said)
            error.args = (f"{error}\nWithout --change the report is made from the plan as it was before you said: {said}",)
            raise
    (place / PLAN_NAME).write_text(plan_of(review.report, _thoughts(review.findings, review.report), changes), encoding="utf-8")
    if plan:
        return None
    tell(f"3/5 drawing {len(review.report.story.pictures())} pictures for {len(review.report.story.pages)} pages")
    review.draw()
    tell("4/5 checking the finished pages against the raw data")
    review.check()
    return _finished(brief, review, place)


def _finished(brief: Brief, review: Review, place: Path) -> tuple[Findings, Report]:
    findings = review.findings
    (place / FOUND_NAME).write_text(json.dumps({"hangs on": findings.conditions, "could be wrong": findings.doubts, "lacks": findings.lacks, "steps": findings.steps, "answer": findings.answer,
                                                "tested": findings.tested, "runs": findings.runs, "notes of the files": {source.name: source.notes for source in brief.sources}},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    return findings, review.report


def _spent(calls: list[dict[str, Any]]) -> str:
    """What these calls took: money where the tool says so, else tokens, else nothing."""
    if cost := sum(call.get("cost_usd") or 0 for call in calls):
        return f", about ${cost:.2f}"
    tokens = sum(call.get("tokens") or 0 for call in calls)
    return f", {tokens / 1000:,.0f} thousand tokens" if tokens else ""


def _thoughts(findings: Findings, report: Report) -> dict[str, list[str]]:
    """What its author thought of the answer."""
    return {name: [f"- {fill(line, report.evidence).text}" for line in said] or [nothing] for name, said, nothing in (
        ("What the answer hangs on", findings.conditions, "Not named."), ("What could be wrong", findings.doubts, "Not named."), (MORE_DATA, findings.lacks, "Nothing named."))}


def _told(findings: Findings, report: Report, model: Model, calls: list[dict[str, Any]], minutes: float, changes: list[str]) -> dict[str, list[str]]:
    """What the summary says that the report itself does not hold: what its author thought of the answer, and how it was made. `changes`: what the person said to the plan."""
    asked = []
    for task, count in (Counter(model.asked) | Counter(call["task"] for call in calls)).items():       # this run may be the second, and an answer from before is asked for without a call
        own = [call for call in calls if call["task"] == task]
        spent = f" ({sum(call['seconds'] for call in own) / 60:.1f} min{_spent(own)})" if own else ""
        asked.append(f"{task} {count}{spent}")
    return {
        **_thoughts(findings, report),
        "How it was made": [f"- slideengine {__version__}, {minutes:.0f} minutes" + f", the numbers are from run {findings.runs} of the analysis" * bool(findings.runs) + ", "
                            f"{sum(picture.drawings for picture in report.pictures.values())} drawings of {len(report.pictures)} pictures",
                            *([f"- {len(calls)} calls to {', '.join(sorted({call['model'] for call in calls if call['model']}))}{_spent(calls)}"] if calls else []),
                            f"- questions to the model, with what the answers took: {', '.join(asked)}",
                            *(f"- said after reading the plan, and taken up before anything was drawn: {' '.join(said.split())}" for said in changes)],
    }
