"""One report from a question and data files: `make_report`."""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import __version__, config
from ..question.llm import LlmClient, RecordingClient
from ..render.export import BUNDLE_DIR, RECORD_DIR, ExportResult, check_tools
from ..specs import SpecError
from ..verify.same import what_changed
from .analysis import NO_TESTS, Findings, analyse, check_again
from .ask import GaveUp, Model, Unusable, model_client, need, prompt
from .brief import Brief, Source, read_sources, settle_titles
from .evidence import Evidence, Known, describe_facts, fill, known_numbers
from .figures import NOT_SEEN
from .output import (ANALYSIS_DIR, ASKED_NAME, CHANGED, CHANGES_NAME, FOUND_NAME, MORE_DATA, PLAN_NAME, READ_AS, SPENT_NAME, SUMMARY_NAME, Report, changes_in, keep_given, load_bundle,
                     mend, move_in, place_for, plan_of, summary_of, write_analysis, write_report)
from .review import Review
from .sheets import page_words
from .standalone import read_given
from .story import says
from .turns import alone
from .writing import settle, story_task, write_story

LATER = "After reading the plan of the report the person said: "
SAW_ONLY = "Somebody who saw only the picture "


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
    findings = Findings({**found.get("understanding", {}), "doubts": found.get("could be wrong", [])}, found.get("steps", []), found.get("answer") or fill(report.story.answer, report.evidence).text,
                        report.evidence, report.analysis, found.get("runs", 0), found.get("hangs on", []), found.get("tested") or NO_TESTS)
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
        return _finished(model, brief, review, place)

    def told(result: ExportResult, new: Report) -> dict[str, list[str]]:
        asked_for = {report.names()[number - 1]: because.pop(report.names()[number - 1], "") for number in wishes}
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
    tell("2/5 writing the pages and counting again in the raw data what they say")
    story = write_story(model, brief, findings)
    sources = [{"file": source.file, "table": source.name, "rows": len(source.table), "columns": len(source.table.columns), "sha256": source.sha256, READ_AS: " ".join(source.guessed)}
               for source in brief.sources]
    review = Review(model, brief, findings, Report(brief.question, brief.language, story, findings.evidence, {}, sources, findings.code,
                                                   known_numbers(brief.question, brief.context, brief.sources, findings.evidence)), place / "author")
    review.recount()
    for said in changes:
        tell(f"  changing it for what was said to the plan: {' '.join(said.split())[:100]}")
        brief.context = f"{brief.context}\n\n{LATER}{said}".strip()
        findings = analyse(model, brief, place / "author", (review.findings, said))
        review.take_up(said, findings, settle(model, review.report.story, brief, findings, story_task(brief, findings)))
    (place / PLAN_NAME).write_text(plan_of(review.report, _thoughts(review.findings, review.report), changes), encoding="utf-8")
    if plan:
        return None
    tell(f"3/5 drawing {len(review.report.story.pictures())} pictures for {len(review.report.story.pages)} pages")
    review.draw()
    tell("4/5 reading the finished pages as a newcomer and as an expert")
    review.improve()
    return _finished(model, brief, review, place)


def _finished(model: Model, brief: Brief, review: Review, place: Path) -> tuple[Findings, Report]:
    findings, left = agreeing(model, brief, review.findings, review.report)
    (place / FOUND_NAME).write_text(json.dumps({"hangs on": findings.conditions, "could be wrong": findings.thought("doubts"), "understanding": findings.understanding, "steps": findings.steps,
                                                "answer": findings.answer, "tested": findings.tested, "runs": findings.runs, "notes of the files": {source.name: source.notes for source in brief.sources}},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    pictures = review.report.pictures
    hard = [f"{SAW_ONLY}{name} {'did not come to what it says' if picture.missed or picture.alone.startswith(NOT_SEEN) else 'had to work out how to read it'}, and it goes out so: look whether its page tells it"
            for name, picture in pictures.items() if picture.missed or picture.puzzled]
    # of a finished report whose pages are changed: what was said of a picture holds until somebody sees it anew
    before = [line for line in review.report.left if not line.startswith(SAW_ONLY) or (name := line.removeprefix(SAW_ONLY).split()[0]) in pictures and not pictures[name].alone]
    return findings, replace(review.report, left=[*before, *left, *hard])


def agreeing(model: Model, brief: Brief, findings: Findings, report: Report) -> tuple[Findings, list[str]]:
    """The findings with conditions and doubts that agree with the pages, and what the person has to know about them. Both were written when the analysis was done;
    since then the pages were counted again and corrected, and the summary must not say another number than they do."""
    conditions, evidence = findings.conditions, report.evidence
    lines, drawn = [*conditions, *findings.thought("doubts")], [label for picture in report.pictures.values() for label in picture.labels]
    known = known_numbers(brief.question, "\n".join([brief.context, *drawn]), brief.sources, evidence)     # a number worked out while drawing stands on a page and is no fact
    if not lines:
        return findings, []
    # what was worked out again may stand in the notes alone
    notes = ["", *(" ".join(fill(page.notes, evidence).text.split()) for page in report.story.pages)]
    pages = [f"{said}\nIts speaker notes: {noted}" if noted else said for said, noted in zip(page_words(report), notes)]

    listed = [f"{number}. {line}" for number, line in enumerate(lines, start=1)]
    words = prompt("summary", question=brief.question, context=brief.words()["context"], pages="\n\n".join(pages), facts=describe_facts(evidence),
                   hangs="\n".join(listed[:len(conditions)]) or "(nothing)", doubts="\n".join(listed[len(conditions):]) or "(nothing)")
    try:
        now, refused = model.ask("summary", words, lambda answer: _corrected(lines, answer, pages, evidence, known))
    except GaveUp:
        return findings, ["Nobody compared what the answer hangs on and what could be wrong with the finished pages: no usable answer came, and both stand in record/summary.md as the analysis left them"]
    if changed := sum(old != new for old, new in zip(lines, now)):
        model.say(f"  {changed} lines of the summary now agree with the pages")
    held, doubted = ([line for line in part if any(map(str.isalnum, line))] for part in (now[:len(conditions)], now[len(conditions):]))
    left = [f"This line of record/summary.md may say something else than the finished pages; no correction that could be used came: {fill(lines[number - 1], evidence).text}" for number in refused]
    return replace(findings, conditions=held, understanding={**findings.understanding, "doubts": doubted}), left


def _corrected(lines: list[str], answer: dict[str, Any], pages: list[str], evidence: Evidence, known: Known) -> tuple[list[str], list[int]]:
    """The lines with other words in the place of those that are not so any more, and the numbers of those that were named and could not be put right. The rest of
    a line stays: asked for whole lines, a model writes them anew, and what the pages do not say is gone. A change also gives the words of a page that contradict the
    line: that no page mentions a thing is no reason to drop the only word on it."""
    changes: dict[int, list[tuple[int, int, str]]] = {}
    wrong: dict[int, list[str]] = {}
    for item in need(answer, "lines", list):
        if not (isinstance(item, dict) and all(isinstance(item.get(key), str) for key in ("was", "now", "says")) and item["was"].strip()
                and all(type(item.get(key)) is int and 1 <= item[key] <= len(there) for key, there in (("line", lines), ("page", pages)))):
            raise Unusable(f"every entry of 'lines' needs its 'line', 1 to {len(lines)}, 'was', 'now' (empty when nothing takes its place), a 'page', 1 to {len(pages)}, and what that 'says'")
        number, was = item["line"], item["was"].strip()
        start, said = lines[number - 1].find(was), changes.setdefault(number, [])
        if lines[number - 1].count(was) != 1:
            problem = f"line {number} does not say {was!r}, or not only once: 'was' gives words that stand there once, letter by letter"
        elif any(start < end and begin < start + len(was) for begin, end, _now in said):
            problem = f"line {number}: two entries change the same words; make one of them"
        elif not says([pages[item["page"] - 1]], item["says"]):
            problem = (f"page {item['page']} does not say {item['says']!r}: 'says' gives the words that contradict line {number}, as they stand there. Where no page contradicts a line it "
                       "stays, also when no page speaks of it")
        else:
            problem = ""
        if problem:
            wrong.setdefault(number, []).append(problem)
        said.append((start, start + len(was), item["now"]))
    now = list(lines)
    for number in changes.keys() - wrong.keys():
        line = lines[number - 1]
        for start, end, words in sorted(changes[number], reverse=True):
            line = f"{line[:start]}{words}{line[end:]}"
        line, had = " ".join(line.split()), fill(lines[number - 1], evidence, known).wrong          # what the analysis typed itself is not the fault of this answer
        if odd := [fault for fault in fill(line, evidence, known).wrong if fault not in had]:
            wrong[number] = [f"line {number}: {fault}" for fault in odd]
        else:
            now[number - 1] = line
    if wrong:
        raise Unusable("\n".join(problem for number in sorted(wrong) for problem in wrong[number]), (now, sorted(wrong)))
    return now, []


def _spent(calls: list[dict[str, Any]]) -> str:
    """What these calls took: money where the tool says so, else tokens, else nothing."""
    if cost := sum(call.get("cost_usd") or 0 for call in calls):
        return f", about ${cost:.2f}"
    tokens = sum(call.get("tokens") or 0 for call in calls)
    return f", {tokens / 1000:,.0f} thousand tokens" if tokens else ""


def _thoughts(findings: Findings, report: Report) -> dict[str, list[str]]:
    """What its author thought of the answer."""
    return {name: [f"- {fill(line, report.evidence).text}" for line in said] or [nothing] for name, said, nothing in (
        ("What the answer hangs on", findings.conditions, "Not named."), ("What could be wrong", findings.thought("doubts"), "Not named."), (MORE_DATA, findings.thought("lacks"), "Nothing named."))}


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
