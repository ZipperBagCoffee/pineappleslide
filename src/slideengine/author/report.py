"""One report from a question and data files: `make_report`."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import __version__, config
from ..question.llm import LlmClient, RecordingClient
from ..render.export import ExportResult
from ..specs import SpecError
from .analysis import Findings, analyse, check_again
from .ask import GaveUp, Model, model_client
from .brief import Brief, read_sources, settle_titles
from .evidence import fill, known_numbers
from .output import ANALYSIS_DIR, READ_AS, SUMMARY_NAME, Report, keep_given, move_in, place_for, summary_of, write_analysis, write_report
from .review import Review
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
    return review.findings, review.report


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
        "What could be wrong": [f"- {line}" for line in findings.thought("doubts")] or ["Not named."],
        "How it was made": [f"- slideengine {__version__}, {minutes:.0f} minutes, the numbers are from run {findings.runs} of the analysis, "
                            f"{sum(picture.drawings for picture in report.pictures.values())} drawings of {len(report.pictures)} pictures",
                            *([f"- {len(calls)} calls to {', '.join(sorted({call['model'] for call in calls if call['model']}))}{_spent(calls)}"] if calls else []),
                            f"- questions to the model, with what the answers took: {', '.join(asked)}"],
    }
