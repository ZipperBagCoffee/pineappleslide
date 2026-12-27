"""One report from a question and data files: `make_report`."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import __version__, config
from ..question.llm import LlmClient, RecordingClient
from ..render.export import ExportResult
from ..specs import SpecError
from .analysis import Findings, analyse, check_again
from .ask import GaveUp, Model, Unusable, model_client, need, prompt
from .brief import Brief, read_sources, settle_titles
from .evidence import Evidence, Known, describe_facts, fill, known_numbers
from .figures import NOT_SEEN
from .output import ANALYSIS_DIR, MORE_DATA, READ_AS, SUMMARY_NAME, Report, keep_given, move_in, place_for, summary_of, write_analysis, write_report
from .review import Review
from .sheets import page_words
from .story import says
from .turns import alone
from .writing import write_story


def make_report(question: str, data: list[Path], out_dir: Path, *, language: str = "en", audience: str = "", context: str = "",
                client: LlmClient | None = None, say: Callable[[str], None] = print, verify: bool = True) -> ExportResult:
    """Write the five files and the record into `out_dir`. `client` is who is asked: a command line tool, the first one there is when none is given.

    Every answer of the model is kept in the record. Started again with the same question, data and folder, a report goes on
    where it stopped, and a finished one comes out the same."""
    if not question.strip():
        raise SpecError("the question is empty")
    config.load_text(language)                              # says which languages there are
    started, out_dir = time.monotonic(), Path(out_dir).resolve()
    client = client or model_client()
    tell = lambda line: say(f"[{(time.monotonic() - started) / 60:4.1f} min] {line}")       # noqa: E731
    brief = Brief(question.strip(), read_sources(data), language, audience.strip(), context.strip())
    asked = _asked(brief)
    with alone(out_dir):
        return _make(brief, asked, out_dir, client, started, tell, verify)


def _make(brief: Brief, asked: dict[str, Any], out_dir: Path, client: LlmClient, started: float, tell: Callable[[str], None], verify: bool) -> ExportResult:
    place = place_for(out_dir, asked)
    model = Model(RecordingClient(client, out_dir, resume=True, record=place), tell)
    if name := getattr(client, "name", ""):
        tell(f"the question and what the engine reads in the data go to the model through `{name}`")
        if limits := client.limits():
            tell(limits)
            model.told.append(limits)
    try:
        findings, report = _made(model, brief, place, tell)
    except GaveUp as error:
        error.set_aside()                                   # from the record these answers would end the next run too
        raise
    tell("5/5 writing and checking the files")
    calls = getattr(client, "calls", [])

    def add(record: Path, result: ExportResult) -> None:
        write_analysis(findings.code, record / ANALYSIS_DIR)
        (record / SUMMARY_NAME).write_text(summary_of(report, result, _told(findings, report, model, calls, (time.monotonic() - started) / 60)), encoding="utf-8")
    result = write_report(report, out_dir, verify=verify, checks={"analysis": check_again(findings.code, findings.evidence, brief.tables())}, add=add,
                          settle=lambda swap: move_in(place, out_dir, swap))
    tell(f"done: {len(calls)} calls to the model{_spent(calls)}")
    return result


def _asked(brief: Brief) -> dict[str, Any]:
    """What makes this report another one than a second report in the same folder."""
    return {"question": brief.question, "context": brief.context, "audience": brief.audience, "language": brief.language,
            "data": [[source.file, source.name, source.sha256] for source in brief.sources]}


def _made(model: Model, brief: Brief, place: Path, tell: Callable[[str], None]) -> tuple[Findings, Report]:
    """The answer and the pages that explain it, checked and drawn. All that is kept of the way there lies in `place`."""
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
    tell(f"3/5 drawing {len(review.report.story.pictures())} pictures for {len(review.report.story.pages)} pages")
    review.draw()
    tell("4/5 reading the finished pages as a newcomer and as an expert")
    review.improve()
    findings, left = agreeing(model, brief, review.findings, review.report)
    (place / "author" / "summary.json").write_text(json.dumps({"hangs on": findings.conditions, "could be wrong": findings.thought("doubts")}, ensure_ascii=False, indent=1), encoding="utf-8")
    hard = [f"Somebody who saw only the picture {name} did not come to what it says, and it goes out so: look whether its page tells it" for name, picture in review.report.pictures.items()
            if picture.missed or picture.alone.startswith(NOT_SEEN)]
    return findings, replace(review.report, left=[*review.report.left, *left, *hard])


def agreeing(model: Model, brief: Brief, findings: Findings, report: Report) -> tuple[Findings, list[str]]:
    """The findings with conditions and doubts that agree with the pages, and what the person has to know about them. Both were written when the analysis was done;
    since then the pages were counted again and corrected. A report said that a gain is gone between 9 and 15%, and its summary still 15% (hotels, D027)."""
    conditions, evidence = findings.conditions, report.evidence
    lines, drawn = [*conditions, *findings.thought("doubts")], [label for picture in report.pictures.values() for label in picture.labels]
    known = known_numbers(brief.question, "\n".join([brief.context, *drawn]), brief.sources, evidence)     # a number worked out while drawing stands on a page and is no fact
    if not lines:
        return findings, []
    # what was worked out again may stand in the notes alone: a page said nothing of it, its notes 12 and 36 weeks, and the summary still 5 and 12 (hotels, D030)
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
    a line stays: asked for whole lines, a model wrote ten of nineteen anew, and what the pages do not say was gone. So a change also gives the words of a page
    that contradict the line: with "not mentioned" as the reason the only word on what nobody had measured went (D028)."""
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


def _told(findings: Findings, report: Report, model: Model, calls: list[dict[str, Any]], minutes: float) -> dict[str, list[str]]:
    """What the summary says that the report itself does not hold: what its author thought of the answer, and how it was made."""
    asked = []
    for task, count in Counter(model.asked).items():
        own = [call for call in calls if call["task"] == task]
        spent = f" ({sum(call['seconds'] for call in own) / 60:.1f} min{_spent(own)})" if own else ""
        asked.append(f"{task} {count}{spent}")
    return {
        "What the answer hangs on": [f"- {fill(line, report.evidence).text}" for line in findings.conditions] or ["Not named."],
        "What could be wrong": [f"- {fill(line, report.evidence).text}" for line in findings.thought("doubts")] or ["Not named."],
        MORE_DATA: [f"- {fill(line, report.evidence).text}" for line in findings.thought("lacks")] or ["Nothing named."],
        "How it was made": [f"- slideengine {__version__}, {minutes:.0f} minutes, the numbers are from run {findings.runs} of the analysis, "
                            f"{sum(picture.drawings for picture in report.pictures.values())} drawings of {len(report.pictures)} pictures",
                            *([f"- {len(calls)} calls to {', '.join(sorted({call['model'] for call in calls if call['model']}))}{_spent(calls)}"] if calls else []),
                            f"- questions to the model, with what the answers took: {', '.join(asked)}"],
    }
