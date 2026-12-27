"""Connect the analysis, picture and story plans to one verified export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config
from .analysis.engine import run_analysis
from .analysis.registry import load_method_registry
from .charts.plan import FigurePlan, plan_figures
from .diagrams.build import plan_diagrams
from .plan_io import record_run
from .profile import profile_data
from .question import LlmError, build_question_spec, client_for
from .question.spec import as_asked
from .render.export import BUNDLE_DIR, RECORD_DIR, Attention, Bundle, ExportResult, check_tools, export_deck, save_bundle
from .specs import RunInputs, dump_spec_file
from .story.deck import build_deck
from .story.material import StoryReport, size
from .story.planner import left_open, part_shown, question_shown
from .story.wording import missing_question, pack, phrase
from .verify.lint import verification
from .verify.semantic import SemanticReport, check_semantic, issue_line


@dataclass
class RunResult:
    export: ExportResult
    unanswered: list[str] = field(default_factory=list)     # what the person asked and no slide says


def run(inputs: RunInputs) -> RunResult:
    out = Path(inputs.out_dir).resolve()
    record = out / RECORD_DIR
    check_tools(inputs.language)
    record_run(inputs)
    client = client_for(inputs)
    frame, profile = profile_data(inputs.data_path, inputs)
    question = build_question_spec(inputs, profile, client)
    if (read := as_asked(inputs, question, profile)) is not inputs:
        inputs = read
        frame, profile = profile_data(inputs.data_path, inputs)
    analysis = run_analysis(frame, profile, question, inputs)
    plan = plan_figures(analysis, question, profile, inputs, size("evidence"), frame=frame, client=client)
    _bind_evidence(plan, inputs.language)
    diagrams = _diagrams(inputs, profile, plan.ledger, client)
    if inputs.reference_text_path:
        record.mkdir(parents=True, exist_ok=True)
        (record / "diagram_evidence.md").write_text(diagrams.evidence_markdown(), encoding="utf-8")
    report = StoryReport()
    # build_deck audits each drawing and checks numbers and directions on the completed slides.
    deck = build_deck(inputs, question, profile, analysis, plan, diagrams, client, report=report)
    _record_inputs(record, profile, question, plan, report, inputs.language, deck)
    findings = verification(deck, report, record, inputs.purpose)
    lint = lint_failures(findings, report)
    semantic = check_semantic(deck, plan.ledger, profile, analysis, question, report.tables)
    dump_spec_file(semantic, record / "semantic.json")
    findings += [issue_line(issue) for issue in semantic.issues]
    save_bundle(Bundle(deck, report.charts, report.scenes, report.tables, plan.ledger, profile, plan.group_colors),
                record / BUNDLE_DIR)
    result = export_deck(deck, report.charts, report.scenes, report.tables, plan.ledger,
                         out_dir=out, language=inputs.language, purpose=inputs.purpose,
                         profile=profile, group_colors=plan.group_colors)
    result.checks.update(deck_checks(lint, semantic))
    _attention(result, findings, report, record)
    return RunResult(result, unanswered(question, plan, deck))


def unanswered(question, plan: FigurePlan, deck) -> list[str]:
    """What the person asked, the question itself first, and the finished slides do not say. The engine's own further
    questions do not count: nobody is waiting for their answer."""
    if plan.answer is not None:
        return left_open(plan, {fid for slide in deck.slides for fid in stated_facts(slide)})
    if not any(slide.kind == "conclusion" and slide.fact_ids for slide in deck.slides):
        return [question.raw]
    shown = {e.figure_id for slide in deck.slides for e in slide.elements if e.kind == "figure"}
    figures = [f for f in plan.figures if f.spec.id in shown]
    return [sq.text for sq in question.sub_questions
            if sq.source == "user" and not question_shown(sq, question, plan.ledger, figures)]


def stated_facts(slide) -> set[str]:
    """The ids of the facts that a slide states, in its title, its words or its pictures' notes."""
    return {*slide.fact_ids, *(fid for e in slide.elements if e.kind == "text" for fid in (*e.fact_ids, *(s.fact_id for s in e.spans)))}


def lint_failures(findings: list[str], report: StoryReport) -> list[str]:
    """The failed checks among what `verification` returned. It lists them first; omitted pictures, replaced sentences
    and items to review follow and are no failures."""
    others = len(report.omitted) + len(report.audit.replacements) + len(report.issues)
    return findings[:len(findings) - others]


def deck_checks(lint: list[str], semantic: SemanticReport) -> dict[str, dict]:
    """The checks of the slides themselves, beside those of the exporter in `ExportResult.checks`."""
    return {"lint": {"failures": lint},
            "semantic": {"failures": [issue_line(i) for i in semantic.issues if i.severity == "blocker"]}}


def _bind_evidence(plan: FigurePlan, language: str) -> None:
    """Label prediction bands. Handover already registers the levels and sheet formulas."""
    levels = load_method_registry().limits.get("time_series.prediction_levels")
    bounds = {f"upper_{round(100 * level)}": level for level in levels}
    for figure in plan.figures:
        spec = figure.spec
        if spec.options.get("band") != "quantile" or "band_labels" in spec.options:
            continue
        columns = [name for role, name in spec.fields.items() if role.startswith("upper")]
        if not columns or not all(name in bounds for name in columns):
            continue
        labels = []
        for name in columns:
            level = bounds[name]
            labels.append(f"{level:.0%} {pack(language)['intervals']['prediction']}")
        # line_band indexes the labels by series for a multi-method baseline.
        if "series" in spec.fields:
            labels *= figure.table[spec.fields["series"]].nunique()
        spec.options["band_labels"] = labels


def _diagrams(inputs, profile, ledger, client):
    # The data answer the quantitative question. The reference can separately
    # explain where that answer is used, without providing any measurements.
    request = inputs
    if inputs.reference_text_path and client is not None:
        context = phrase(inputs.language, "reference_context", question=inputs.question)
        request = inputs.model_copy(update={"question": context})
    try:
        try:
            return plan_diagrams(request, profile, ledger, client)
        except LlmError:
            if inputs.llm != "replay" or request is inputs:
                raise
            # A replay folder may hold an answer that was recorded for the question alone.
            return plan_diagrams(inputs, profile, ledger, client)
    except LlmError as exc:
        # Only the reference diagram needs a model. Keep the row flow and any decomposition.
        diagrams = plan_diagrams(inputs, profile, ledger, None)
        for entry in diagrams.diagrams:
            if entry.decision.case == "reference_text":
                entry.rejected = str(exc)
        return diagrams


def _record_inputs(record, profile, question, plan, report, language, deck=None):
    dump_spec_file(profile, record / "profile.json")
    dump_spec_file(question, record / "question_spec.json")
    dump_spec_file(plan.ledger, record / "ledger.json")
    if plan.answer is not None:
        (record / "answer.json").write_text(json.dumps(plan.answer.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    # Count coverage after the story stage has removed unusable drawings.
    figures = [f for f in plan.figures if f.spec.id in report.tables]
    # A section of a merged report gives no deck: `compose` reads the slides of the finished one (`question_states`).
    page_of = {e.figure_id: slide.id for slide in (deck.slides if deck else ()) for e in slide.elements if e.kind == "figure"}
    report.issues += [phrase(language, "missing", question=text) for text in left_open(plan)]
    read = {item.id: item for item in plan.answer.asked} if plan.answer else {}
    for sq in question.sub_questions:
        if sq.id in read and (read[sq.id].of_person or read[sq.id].fact_ids):
            continue                            # the model that read the facts said what is open of it
        if not question_shown(sq, question, plan.ledger, figures):
            key = "missing"
            if part := part_shown(sq, question, plan.ledger, [f for f in figures if f.spec.id in page_of]):
                slides = ", ".join(sorted({page_of[f.spec.id] for f in part[0]}))
                report.issues.append(f"{sq.id} — {missing_question(sq.text, language)} (partly answered on {slides}: {part[1]})")
                continue
        elif sq.id in plan.needs_attention:
            key = "outside_body"            # answered, but no slide of the main part is about it
        else:
            continue
        report.issues.append(phrase(language, key, question=f"{sq.id} — {missing_question(sq.text, language)}"))
    for item in plan.without_chart:
        if item.placement == "appendix" and item.candidates:
            report.omitted.append(f"{item.exhibit_id}: {item.reason}")


def _attention(result, findings, report, record):
    """Keep the CLI and the saved list identical, including export and comparison failures."""
    checks = config.phrase(result.language, "deck", "data_and_checks")
    fit_issues = {(a.where.replace(" / ", "/"), a.message) for a in result.needs_attention
                  if a.kind == "text_fit"}
    # The story stage has already reported the numbers it could not support.
    result.needs_attention[:] = [a for a in result.needs_attention if a.where != "numbers" or a.message not in findings]
    items = []
    for message in dict.fromkeys(findings):
        # Both lint and export report the same overflow. Keep the exporter's fuller explanation.
        location, _, reason = message.partition(": ")
        if any(location == place and detail.endswith(reason) for place, detail in fit_issues):
            continue
        where = checks if message in report.issues else "record/verification.md"
        if message in report.omitted:
            where += "#pictures-omitted"
        elif message in report.audit.replacements:
            where += "#replacements"
        elif reason.startswith("SEM-"):
            where = "record/semantic.json"
        items.append(Attention("check", where, message))
    result.needs_attention[:0] = items
    (record / "needs_attention.json").write_text(
        json.dumps([asdict(item) for item in result.needs_attention], ensure_ascii=False, indent=2),
        encoding="utf-8")
