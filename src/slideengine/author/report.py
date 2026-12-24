"""One report from a question and data files: `make_report`."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .. import __version__, config
from ..question.llm import LlmClient, RecordingClient
from ..render.export import RECORD_DIR, ExportResult
from ..specs import SpecError
from .analysis import Findings, analyse, check_again
from .ask import GaveUp, Model, claude_client
from .brief import Brief, read_sources, settle_titles
from .evidence import fill, known_numbers
from .output import ANALYSIS_DIR, READ_AS, SUMMARY_NAME, Report, keep_given, move_in, place_for, write_analysis, write_report
from .review import Review
from .writing import write_story


def make_report(question: str, data: list[Path], out_dir: Path, *, language: str = "en", audience: str = "", context: str = "",
                client: LlmClient | None = None, say: Callable[[str], None] = print, verify: bool = True) -> ExportResult:
    """Write the five files and the record into `out_dir`. `client` answers instead of the model.

    Every answer of the model is kept in the record. Started again with the same question, data and folder, a report goes on
    where it stopped, and a finished one comes out the same."""
    if not question.strip():
        raise SpecError("the question is empty")
    config.load_text(language)                              # says which languages there are
    started, out_dir = time.monotonic(), Path(out_dir).resolve()
    claude = claude_client() if client is None else None
    tell = lambda line: say(f"[{(time.monotonic() - started) / 60:4.1f} min] {line}")       # noqa: E731
    brief = Brief(question.strip(), read_sources(data), language, audience.strip(), context.strip())
    place = place_for(out_dir, _asked(brief))
    model = Model(RecordingClient(client or claude, out_dir, resume=True, record=place), tell)
    try:
        findings, report = _made(model, brief, place, tell)
    except GaveUp as error:
        error.set_aside()                                   # from the record these answers would end the next run too
        raise
    tell("5/5 writing and checking the files")
    result = write_report(report, out_dir, verify=verify, checks={"analysis": check_again(findings.code, findings.evidence, brief.tables())},
                          settle=lambda: write_analysis(findings.code, move_in(place, out_dir) / ANALYSIS_DIR))
    calls = claude.calls if claude else []
    minutes, cost = (time.monotonic() - started) / 60, sum(call["cost_usd"] or 0 for call in calls)
    (out_dir / RECORD_DIR / SUMMARY_NAME).write_text(_summary(report, findings, result, model, calls, minutes, cost), encoding="utf-8")
    tell(f"done: {len(calls)} calls to the model" + (f", about ${cost:.2f}" if cost else ""))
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


def _summary(report: Report, findings: Findings, result: ExportResult, model: Model, calls: list[dict], minutes: float, cost: float) -> str:
    """What the report rests on and how it was made, for whoever wants to check it."""
    evidence = report.evidence
    assumed = [f"- {fact.text}: {fact.means}" for fact in evidence.facts.values() if fact.basis == "assumed"]
    worked = [f"- {picture.name}: {'; '.join(picture.unbacked)}" for picture in report.pictures.values() if picture.unbacked]
    asked = []
    for task, count in Counter(model.asked).items():
        own = [call for call in calls if call["task"] == task]
        spent = f" ({sum(call['seconds'] for call in own) / 60:.1f} min, ${sum(call['cost_usd'] or 0 for call in own):.2f})" if own else ""
        asked.append(f"{task} {count}{spent}")
    parts = {
        "Answer": [fill(report.story.answer, evidence).text],
        "What the answer hangs on": [f"- {fill(line, evidence).text}" for line in findings.conditions] or ["Not named."],
        "Data": [f"- {source['file']}: {source['rows']:,} rows, sha256 {source['sha256']}" for source in report.sources],
        "Assumed, not measured": assumed or ["Nothing."],
        "Where a number comes from": [f"- Sheet Facts of deck_data.xlsx lists the numbers with the slides whose words or pictures use them and those that hold them only in their notes; {ANALYSIS_DIR}/analysis.py works them out again from the data.",
                                      "- What a picture or a table on a slide is made from is in the sheets that sheet Index names beside it; make_charts.py holds the code of each picture."],
        "Numbers worked out while drawing": worked or ["None."],
        "What could be wrong": [f"- {line}" for line in findings.thought("doubts")] or ["Not named."],
        "To look at": [f"- {item.line()}" for item in result.needs_attention] or ["Nothing."],
        "How it was made": [f"- slideengine {__version__}, {minutes:.0f} minutes, the numbers are from run {findings.runs} of the analysis, "
                            f"{sum(picture.drawings for picture in report.pictures.values())} drawings of {len(report.pictures)} pictures",
                            *([f"- {len(calls)} calls to {', '.join(sorted({call['model'] for call in calls if call['model']}))}, about ${cost:.2f}"] if calls else []),
                            f"- questions to the model, with the time and cost of the answers: {', '.join(asked)}"],
    }
    return f"# {report.question}\n\n" + "\n".join(f"## {name}\n\n" + "\n".join(lines) + "\n" for name, lines in parts.items())
